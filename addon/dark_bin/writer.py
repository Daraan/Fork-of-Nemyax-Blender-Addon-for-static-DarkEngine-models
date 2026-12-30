"""bpy-free writer for Dark Engine static models (.bin, LGMD v4).

Input: the intermediate model (IR) described in docs/model_ir.md, a plain dict of lists and
numbers (JSON-compatible). Output: the file bytes.

The byte layout and every derived value follow main's exporter (io_scene_dark_bin.py, 0.5.7)
exactly, so the output is byte-identical to tests/fixtures. Stdlib only.
"""

import math
import struct
from struct import pack

MOTION_TYPES = {"none": 0, "rotate": 1, "slide": 2}
# mds_pgon type bits (docs/format_structs.md): primitive 3 = texture map, 0x18 = lit by vertex
# normals. main always wrote 0x1B; the WIP branch's "bright" materials drop the lit bits.
PGON_TMAP = 0x03
PGON_LIT = 0x18


class BinLimitError(ValueError):
    """A count or offset does not fit its field (for example a polygon starting after byte
    65535 of the polygon chunk)."""


class BudgetError(BinLimitError):
    """Polygon or node bytes over the BSP-tree chunk budgets: the one BinLimitError that fewer
    cuts can fix (the relaxed-order fallback retries only this one)."""


def transp_alpha(value):
    """The alpha of the custom property TRANSP. 0 to 1 is the alpha itself. Between 1 and 100 it is BSP.exe's
    number, which BSP.exe writes as value / 100 and the game draws as opacity. 100 is a cutting plane (export_bin);
    faces that are written nevertheless (BSP split and keep) are opaque."""
    value = float(value)
    return value / 100.0 if 1.0 < value <= 100.0 else value


# --- float32 arithmetic as mathutils does it (main used mathutils for these values) ---------

def _f32(x):
    return struct.unpack("<f", pack("<f", x))[0]


def _sub32(a, b):
    return [_f32(x - y) for x, y in zip(a, b)]


def _mag32(v):
    # mathutils Vector.magnitude: float products, double sum, sqrt. Matches mathutils after
    # packing to float32 (checked on 200k random vectors in 4.5.18 and 5.3.1).
    # shortcut: the unpacked double can differ from mathutils in ~1 of 200k cases; only use it
    # where the result is packed to float32 right away (or the max of such values).
    return math.sqrt(sum(_f32(c * c) for c in v))


# --- small encoders --------------------------------------------------------------------------

def _floats(fs):
    return pack(f"<{len(fs)}f", *fs)


def encode_names(names, length):
    """ASCII-escape, truncate to `length`, make unique with a numeric suffix, NUL-pad."""
    new_names = []
    for n in names:
        trail = 0
        new_name = ascii(n)[1:-1][:length]
        while new_name in new_names:
            trail += 1
            trail_str = str(trail)
            new_name = new_name[:(length - len(trail_str))] + trail_str
        new_names.append(new_name)
    return [nn.encode("ascii").ljust(length, b"\x00") for nn in new_names]


def pack_light(xyz):
    """Vertex normal as 3 x 10-bit fixed point (1 sign, 1 integer, 8 fraction bits)."""
    result = 0
    shift = 22
    for f in xyz:
        val = round(f * 256)
        sign = int(val < 0) * 1024
        result |= (sign + val) << shift
        shift -= 10
    return pack("<I", result)


def find_d(n, vs):
    """Plane constant d of n.p + d = 0 through the vertex centroid (doubles, as main)."""
    nx, ny, nz = n
    count = len(vs)
    vx = sum([v[0] for v in vs]) / count
    vy = sum([v[1] for v in vs]) / count
    vz = sum([v[2] for v in vs]) / count
    return -(nx * vx + ny * vy + nz * vz)


def encode_sphere(lo, hi):
    half = [_f32(c * 0.5) for c in _sub32(hi, lo)]
    centre = [_f32(a + h) for a, h in zip(lo, half)]
    return _floats(centre + [_mag32(half)])


def _local_bbox(vertices):
    return ([min(v[i] for v in vertices) for i in range(3)],
            [max(v[i] for v in vertices) for i in range(3)])


def _max_poly_radius(sub):
    vs = sub["vertices"]
    diam = 0.0
    for p in sub["polygons"]:
        pts = [vs[i] for i in p["v"]]
        diam = max([diam, max(_mag32(_sub32(a, b)) for a in pts for b in pts)])
    return diam * 0.5


# --- subobject tree --------------------------------------------------------------------------

def _tree(subs):
    """children lists, previous-sibling links; checks the depth-first order main writes."""
    children = [[] for _ in subs]
    for i, s in enumerate(subs):
        p = s["parent"]
        if i == 0:
            if p is not None:
                raise ValueError("subobject 0 must be the root (parent null)")
            continue
        if p is None or not 0 <= p < i:
            raise ValueError(f"subobject {i}: parent must be an earlier subobject")
        children[p].append(i)
    order = []

    def walk(i):
        order.append(i)
        for c in children[i]:
            walk(c)
    walk(0)
    if order != list(range(len(subs))):
        raise ValueError("subobjects must be in depth-first order (parent, then each child's subtree)")
    prev_sibling = [-1] * len(subs)
    for ch in children:
        for a, b in zip(ch, ch[1:]):
            prev_sibling[b] = a
    return children, prev_sibling


# --- IR transforms --------------------------------------------------------------------------

# WIP branch normal fix: face normal components -0.0 -> 0.0. On by the user's decision
# (2026-12-24). It changes the bytes of 30 existing fixtures (sign bits; nested_glass_boxes.bsp
# also merges two normals), so the fixture tests pin it off (tests/blender/cases.py OPTIONS).
# The double-sided copies never produce -0.0 either way.
# TODO(user): check the files for differences: compare exports with the fix on and off in
# DromEd (negzero_fix_on.bin / negzero_fix_off.bin, a fixture model such as
# nested_glass_boxes), then remove this TODO.
FIX_ZERO_NORMALS = True


def fix_zero_normals(ir):
    """The IR with -0.0 face normal components replaced by 0.0."""
    return dict(ir, subobjects=[
        dict(s, polygons=[dict(p, normal=[0.0 + c for c in p["normal"]]) for p in s["polygons"]])
        for s in ir["subobjects"]])


def double_sided(ir, face_ids=None):
    """Copy every polygon whose material has "double_sided" (Blender custom property DBL):
    reversed corners, opposite face normal, negated light normals ("ln"), same UV per corner.
    The copy follows its original. Done on the IR, so the BSP core sees the copies.
    Returns (ir, face_ids) with face_ids (one entry per polygon, optional) extended alike."""
    dbl = {i for i, m in enumerate(ir["materials"]) if m.get("double_sided")}
    if not dbl:
        return ir, face_ids
    subs, ids, k = [], [] if face_ids is not None else None, 0
    for sub in ir["subobjects"]:
        polys = []
        for p in sub["polygons"]:
            polys.append(p)
            if ids is not None:
                ids.append(face_ids[k])
            k += 1
            if p["mat"] not in dbl:
                continue
            ln = p.get("ln") or [sub["normals"][i] for i in p["v"]]
            # 0.0 - c, not -c: no -0.0 components (they would be new normal entries)
            polys.append({"v": p["v"][::-1], "mat": p["mat"], "uv": p["uv"][::-1],
                          "normal": [0.0 - c for c in p["normal"]],
                          "ln": [[0.0 - c for c in n] for n in ln[::-1]]})
            if "d" in p:
                polys[-1]["d"] = 0.0 - p["d"]
            if ids is not None:
                ids.append(ids[-1])
        subs.append(dict(sub, polygons=polys))
    return dict(ir, subobjects=subs), ids


# --- split planes set by hand ------------------------------------------------------------------

class SplitError(ValueError):
    """Nothing can be written without the faces of the split-and-drop materials. The message is
    for the user."""


def _face_plane(pts):
    """[nx, ny, nz, d] of the plane a face gives (Newell's normal through the centroid), or None
    for a face without area."""
    n = [0.0, 0.0, 0.0]
    for (x1, y1, z1), (x2, y2, z2) in zip(pts, pts[1:] + pts[:1]):
        n[0] += (y1 - y2) * (z1 + z2)
        n[1] += (z1 - z2) * (x1 + x2)
        n[2] += (x1 - x2) * (y1 + y2)
    size = math.sqrt(sum(c * c for c in n))
    diam = max(math.dist(a, b) for a in pts for b in pts)
    if size <= 1e-6 * diam * diam:
        return None
    n = [c / size for c in n]
    return n + [find_d(n, pts)]


def split_off(ir, face_ids=None):
    """Takes out the faces of the materials with "split": "drop" (BSP split and drop). Each leaves
    its plane in its subobject's "split_planes", for the tree builder; the vertices only they used
    and the materials go. A child with no other faces is a helper: no subobject, its planes go to
    its parent. ir["split"] then has {"dropped", "degenerate", "helpers"}.
    Returns (ir, face_ids), the arguments themselves without such a material. Raises SplitError."""
    drop = {i for i, m in enumerate(ir["materials"]) if m.get("split") == "drop"}
    if not drop:
        return ir, face_ids
    names = [m["name"] for m in ir["materials"]]
    subs = ir["subobjects"]
    kept, faces, ids, k = [], [], [] if face_ids is not None else None, 0
    for sub in subs:
        kept.append([])
        faces.append([])
        for p in sub["polygons"]:
            if p["mat"] in drop:  # named by its object, without ids by its material
                who = face_ids[k][0] if face_ids is not None else "material " + names[p["mat"]]
                faces[-1].append((who, [sub["vertices"][v] for v in p["v"]]))
            else:
                kept[-1].append(p)
                if ids is not None:
                    ids.append(face_ids[k])
            k += 1
    dropped = sum(map(len, faces))
    if not any(kept):
        raise SplitError("Nothing written: every face has BSP split and drop (materials: "
                         f"{', '.join(names[i] for i in sorted(drop))}), so nothing is left to export.")
    alive, helpers = [True] * len(subs), []
    for i in reversed(range(len(subs))):  # children before their parents
        if kept[i]:
            continue
        sub = subs[i]
        if any(alive[j] and s["parent"] == i for j, s in enumerate(subs)) or sub.get("vhots"):
            what = "has only split planes (BSP split and drop) but carries other parts or VHots"
            if sub["parent"] is None:
                raise SplitError(f"Nothing written: the root object {sub['name']} {what}. Give it a face"
                                 " that is exported.")
            raise SplitError(f"Nothing written: the helper object {sub['name']} {what}. Parent them to"
                             " another object.")
        m, parent = sub["matrix"], sub["parent"]
        faces[parent] += [(who, [[sum(m[r][c] * v[c] for c in range(3)) + m[r][3] for r in range(3)] for v in f])
                          for who, f in faces[i]]
        alive[i] = False
        helpers.append(sub["name"])
    new_mat = {old: new for new, old in enumerate(i for i in range(len(ir["materials"])) if i not in drop)}
    new_sub, out, degenerate = {None: None}, [], 0
    for i, sub in enumerate(subs):
        if not alive[i]:
            continue
        used = {v for p in kept[i] for v in p["v"]}
        gone = {v for p in sub["polygons"] if p["mat"] in drop for v in p["v"]} - used
        keep = [v for v in range(len(sub["vertices"])) if v not in gone]
        at = {old: new for new, old in enumerate(keep)}
        new_sub[i] = len(out)
        sub = dict(sub, parent=new_sub[sub["parent"]], vertices=[sub["vertices"][v] for v in keep],
                   normals=[sub["normals"][v] for v in keep],
                   polygons=[dict(p, v=[at[v] for v in p["v"]], mat=new_mat[p["mat"]]) for p in kept[i]])
        if faces[i]:
            planes = [(_face_plane(f), who) for who, f in faces[i]]
            degenerate += sum(p is None for p, _ in planes)
            sub["split_planes"] = [p for p, _ in planes if p]
            sub["split_from"] = [who for p, who in planes if p]
        out.append(sub)
    return dict(ir, subobjects=out, materials=[m for i, m in enumerate(ir["materials"]) if i not in drop],
                split={"dropped": dropped, "degenerate": degenerate, "helpers": sorted(helpers)}), ids


# --- per-subobject geometry chunks -----------------------------------------------------------

class _Offsets:
    def __init__(self):
        self.v = self.uv = self.lt = self.n = self.f = 0


def _encode_geometry(sub, offs, bright_mats, slots):
    """Vertex, UV, light, normal and polygon bytes of one subobject. Index numbering is main's:
    first occurrence over vertex order (vertices) or polygon/corner order (the rest).
    Polygons of a material in bright_mats are written unlit (type without PGON_LIT).
    slots: material index -> material slot in the file (_share_slots)."""
    vertices = sub["vertices"]
    vnormals = sub["normals"]
    polys = sub["polygons"]

    v_index = {}
    v_bytes = [pack("<3f", *v) for v in vertices]
    for b in v_bytes:
        v_index.setdefault(b, len(v_index))
    v_bin = [offs.v + v_index[b] for b in v_bytes]

    lt_index = {}
    uv_index = {}
    corner_lt = []
    for p in polys:
        mat = pack("<H", slots.get(p["mat"], p["mat"]))  # a model without materials: number as it is
        lts = []
        # "ln": optional per-corner light normals (BSP fragments), else the vertex normals
        for vi, uv, ln in zip(p["v"], p["uv"], p.get("ln") or [vnormals[i] for i in p["v"]]):
            lt = mat + pack("<H", v_bin[vi]) + pack_light(ln)
            lts.append(lt_index.setdefault(lt, len(lt_index)))
            uv_index.setdefault(tuple(uv), len(uv_index))
        corner_lt.append(lts)

    # main deduplicated UVs by float value but wrote one entry per distinct (index, bytes)
    # pair, sorted. Equal values with different bytes (0.0 and -0.0) give an extra entry.
    uv_entries = set()
    for p in polys:
        for uv in p["uv"]:
            uv_entries.add(pack(">H", offs.uv + uv_index[tuple(uv)]) + pack("<ff", *uv))

    n_index = {}
    for p in polys:
        n_index.setdefault(pack("<3f", *p["normal"]), len(n_index))
    # "plane_normals": optional normals of free BSP split planes (bsp_encode), after the polygons'
    for n in sub.get("plane_normals", ()):
        n_index.setdefault(pack("<3f", *n), len(n_index))

    records = []
    for fi, (p, lts) in enumerate(zip(polys, corner_lt)):
        tx = slots.get(p["mat"], p["mat"])
        ptype = PGON_TMAP | (0 if p["mat"] in bright_mats else PGON_LIT)
        n_idx = offs.n + n_index[pack("<3f", *p["normal"])]
        # "d": optional plane constant (BSP fragments keep their source polygon's plane)
        d = p["d"] if "d" in p else find_d(p["normal"], [vertices[i] for i in p["v"]])
        corners = list(reversed(range(len(p["v"]))))  # engine winding is reversed
        vs = b"".join(pack("<H", v_bin[p["v"][c]]) for c in corners)
        ls = b"".join(pack("<H", offs.lt + lts[c]) for c in corners)
        us = b"".join(pack("<H", offs.uv + uv_index[tuple(p["uv"][c])]) for c in corners)
        records.append(pack("<HHBBHf", offs.f + fi, tx, ptype, len(p["v"]), n_idx, d)
                       + vs + ls + us + pack("B", tx))

    geo = {
        "verts": b"".join(v_index),
        "uvs": b"".join(e[2:] for e in sorted(uv_entries)),
        "lights": b"".join(lt_index),
        "normals": b"".join(n_index),
        "records": records,
        "v_off": offs.v, "lt_off": offs.lt, "n_off": offs.n,
        "num_v": len(v_index), "num_lt": len(lt_index), "num_n": len(n_index),
        "n_index": n_index,
    }
    offs.v += len(v_index)
    offs.uv += len(uv_index)
    offs.lt += len(lt_index)
    offs.n += len(n_index)
    offs.f += len(polys)
    return geo


# --- nodes -----------------------------------------------------------------------------------

def _node_size(children, nfaces):
    size_fs = nfaces * 2
    if len(children) == 1:   # subobject (3) + call (23) + polygon list
        return 26 + size_fs
    if len(children) > 1:    # subobject (3) + one split node (31) per extra child
        return 3 + size_fs + 31 * (len(children) - 1)
    return 22 + size_fs      # subobject (3) + raw (19)


def _raw_node(nf, sphere, addrs):
    return pack("<B16sH", 0, sphere, nf) + addrs


def _call_node(nf, off, sphere, addrs):
    return pack("<B16s3H", 2, sphere, nf, off, 0) + addrs


def _split_node(nf, sphere, n_back, n_front, addrs):
    # Dummy plane (normal 0, d 0): main only used split nodes to reach several children.
    return pack("<B16sHHf3H", 1, sphere, nf, 0, 0, n_back, n_front, 0) + addrs


def _encode_nodes(subs, children, records):
    addr = 0
    node_sizes = []
    addr_chunks = []
    for i in range(len(subs)):
        node_sizes.append(_node_size(children[i], len(records[i])))
        chunk = b""
        for r in records[i]:
            chunk += pack("<H", addr)  # polygon start offset: the u16 limit that binds first
            addr += len(r)
        addr_chunks.append(chunk)
    node_offs = [sum(node_sizes[:a]) for a in range(len(node_sizes) + 1)]
    nodes = []
    for si, sub in enumerate(subs):
        node_bs = pack("<BH", 4, si)
        sphere = encode_sphere(*_local_bbox(sub["vertices"]))
        kids = children[si]
        nbf = len(records[si])
        if len(kids) == 1:
            node_bs += _call_node(nbf, node_offs[kids[0]], sphere, addr_chunks[si])
        elif len(kids) > 2:  # a chain of split nodes, the last one forks to two children
            offs1 = [node_offs[k] for k in kids]
            offs2 = []
            pos = node_offs[si] + 34 + nbf * 2
            for _ in range(len(kids) - 2):
                offs2.append(pos)
                pos += 31
            offs2.append(offs1.pop())
            f_counts = [nbf] + [0] * (len(kids) - 1)
            ac_list = [addr_chunks[si]] + [b""] * (len(kids) - 1)
            for nf, ac, off1, off2 in zip(f_counts, ac_list, offs1, offs2):
                node_bs += _split_node(nf, sphere, off1, off2, ac)
        elif len(kids) == 2:
            node_bs += _split_node(nbf, sphere, node_offs[kids[0]], node_offs[kids[1]],
                                   addr_chunks[si])
        else:
            node_bs += _raw_node(nbf, sphere, addr_chunks[si])
        nodes.append(node_bs)
    return b"".join(nodes), node_offs


# --- materials, subobjects, header -----------------------------------------------------------

def _share_slots(materials):
    """({material index: slot}, one material per slot). Materials that give the same record, such
    as the lit and the bright one of a texture, share a slot."""
    slots, first, out = {}, {}, []
    for i, m in enumerate(materials):
        key = (m["name"], m["alpha"], min(1.0, m.get("emission", 0.0)))
        if key not in first:
            first[key] = len(out)
            out.append(m)
        slots[i] = first[key]
    return slots, out


def _encode_materials(materials):
    names = [m["name"] for m in materials] or ["oh_bugger"]
    # the name is the texture file: materials of one texture keep it, only different names that
    # are equal after 16 characters get a number
    unique = list(dict.fromkeys(names))
    encoded = dict(zip(unique, encode_names(unique, 16)))
    mats = b"".join(encoded[n] + b"\x00" + pack("B", i) + bytes(8) for i, n in enumerate(names))
    if materials:
        aux = b"".join(_floats([m["alpha"], min([1.0, m.get("emission", 0.0)])])
                       for m in materials)
    else:
        aux = bytes(8)
    return mats, aux


def _encode_subobjects(subs, children, prev_sibling, geos, node_offs, names):
    out = b""
    vhot_off = 0
    for i, sub in enumerate(subs):
        motion = sub.get("motion") or {"type": "none", "min": 0.0, "max": 0.0}
        if i == 0:
            xform = [0.0] * 12  # main never stored a root transform
        else:
            m = sub["matrix"]
            xform = [m[0][0], m[1][0], m[2][0], m[0][1], m[1][1], m[2][1],
                     m[0][2], m[1][2], m[2][2], m[0][3], m[1][3], m[2][3]]
        g = geos[i]
        kids = children[i]
        nvh = len(sub.get("vhots", []))
        out += (names[i]
                + pack("b", MOTION_TYPES[motion["type"]])
                + pack("<i", sub.get("joint", -1))
                + _floats([motion["min"], motion["max"]] + xform)
                + pack("<hh", kids[-1] if kids else -1, prev_sibling[i])
                + pack("<10H", vhot_off, nvh, g["v_off"], g["num_v"], g["lt_off"], g["num_lt"],
                       g["n_off"], g["num_n"], node_offs[i], len(kids) - 1 if len(kids) > 1 else 1))
        vhot_off += nvh
    return out


def _encode_header(ir, names0, counts, max_poly_radius, offsets):
    lo, hi = ir["bbox"]["min"], ir["bbox"]["max"]
    radius = _mag32(_sub32(hi, lo)) * 0.5
    mat_flags = (1 if ir.get("use_trans", True) else 0) + (2 if ir.get("use_illum", True) else 0)
    return b"".join([
        b"LGMD\x04\x00\x00\x00",
        names0,
        pack("<f", radius),
        pack("<f", max_poly_radius),
        _floats(list(hi)),
        _floats(list(lo)),
        bytes(12),  # centre relative to parent
        pack("<3H", counts["faces"], counts["verts"], max(0, counts["subs"] - 1)),  # parms
        pack("4B", max(1, counts["mats"]), 0, counts["vhots"], counts["subs"]),
        pack("<15I", offsets["subs"], offsets["mats"], offsets["uvs"], offsets["vhots"],
             offsets["verts"], offsets["lights"], offsets["normals"], offsets["faces"],
             offsets["nodes"], offsets["end"], mat_flags, offsets["matsAux"],
             8,               # bytes per aux material record
             offsets["end"],  # mesh_off
             0),              # submesh_list_off
        b"\x00\x00"])         # number of meshes


PGON_LIMIT = NODE_LIMIT = 65535  # conservative chunk budgets (docs/research/format.md section 1)


def build_bin(ir, encode_nodes=None):
    """Return the .bin bytes for an IR dict. Raises BinLimitError if a field overflows.

    encode_nodes(records, geos) -> (node chunk bytes, node_start per subobject) replaces the
    legacy node layout (BSP trees, bsp_encode.py). Then both chunks must also fit the
    conservative budgets: polygon bytes <= 65535 and node bytes <= 65535."""
    try:
        return _build_bin(ir, encode_nodes)
    except struct.error as e:
        raise BinLimitError(f"model too large for the .bin format: {e}") from e


def _build_bin(ir, encode_nodes=None):
    subs = ir["subobjects"]
    children, prev_sibling = _tree(subs)
    offs = _Offsets()
    bright = frozenset(i for i, m in enumerate(ir["materials"]) if m.get("bright"))
    slots, materials = _share_slots(ir["materials"])
    # a face naming a material without a record would name a texture slot that does not exist
    # (View.exe crashes on it); a model without any material keeps its numbers as they are
    for si, sub in enumerate(subs if slots else ()):
        for pi, p in enumerate(sub["polygons"]):
            if p["mat"] not in slots:
                raise ValueError(f"subobject {si}, polygon {pi}: material {p['mat']} has no material"
                                 f" record (the model has {len(slots)})")
    geos = [_encode_geometry(s, offs, bright, slots) for s in subs]
    records = [g["records"] for g in geos]
    if encode_nodes is None:
        nodes_bs, node_offs = _encode_nodes(subs, children, records)
    else:
        nodes_bs, node_offs = encode_nodes(records, geos)
        pgon_bytes = sum(len(r) for rs in records for r in rs)
        if pgon_bytes > PGON_LIMIT or len(nodes_bs) > NODE_LIMIT:
            raise BudgetError(f"over budget: polygon bytes {pgon_bytes}/{PGON_LIMIT},"
                              f" node bytes {len(nodes_bs)}/{NODE_LIMIT}")
    mats_bs, aux_bs = _encode_materials(materials)
    names = encode_names([s["name"] for s in subs], 8)
    subs_bs = _encode_subobjects(subs, children, prev_sibling, geos, node_offs, names)
    vhots_bs = b"".join(pack("<I", vh["id"]) + _floats(list(vh["pos"]))
                        for s in subs for vh in s.get("vhots", []))
    chunks = [
        ("subs", subs_bs),
        ("mats", mats_bs),
        ("matsAux", aux_bs),
        ("uvs", b"".join(g["uvs"] for g in geos)),
        ("vhots", vhots_bs),
        ("verts", b"".join(g["verts"] for g in geos)),
        ("lights", b"".join(g["lights"] for g in geos)),
        ("normals", b"".join(g["normals"] for g in geos)),
        ("faces", b"".join(b"".join(r) for r in records)),
        ("nodes", nodes_bs),
    ]
    offsets = {}
    pos = 132
    for key, data in chunks:
        offsets[key] = pos
        pos += len(data)
    offsets["end"] = pos
    counts = {"faces": offs.f, "verts": offs.v, "subs": len(subs), "mats": len(materials),
              "vhots": sum(len(s.get("vhots", [])) for s in subs)}
    header = _encode_header(ir, names[0], counts, max(_max_poly_radius(s) for s in subs), offsets)
    return header + b"".join(data for _, data in chunks)
