"""Encode a darkbsp Result into .bin bytes. bpy-free, stdlib only.

    ir --bsp_adapter.build()--> Result (plain lists) --encode(ir, result)--> bytes

Input: the IR the Result was built from (docs/model_ir.md) and the Result as a dict of plain lists
(field names of docs/design/core.md section 3.3; `bsp_adapter.build` converts). Steps:
- apply_result: the IR with each subobject's polygons replaced by the output polygons in
  polygon-chunk order. Cut vertices are appended to their owner subobject. Fragments keep their
  source polygon's material, normal and plane d (bit for bit). UVs and light normals per corner
  (the polygon's "ln", else its vertex normals) come from the corner derivation table (core.md 3.3); a derived light normal is normalised once
  at the end (face normal if shorter than 1e-6). A cut vertex shared by corners with different
  normals still gets one light entry per normal, because lights are per corner ("ln").
- the node chunk is packed from the node table (core.md 3.3, docs/format_structs.md "Nodes");
  the writer's own polygon offsets must equal `poly_offset`, node offsets `node_offset`.
  A free split plane (`node_plane_poly` -1, non-zero normal; `params.free_planes`) gets a normal
  entry in its subobject's range, de-duplicated like polygon normals (writer "plane_normals").
"""

import math
from bisect import bisect_right
from struct import pack

try:
    from . import writer
except ImportError:  # plain-Python tests import the module directly
    import writer


class EncodeError(ValueError):
    """The Result does not fit the IR or breaks a rule the writer relies on."""


def _check(cond, msg):
    if not cond:
        raise EncodeError(msg)


def _lerp(a, b, t):
    return [x + t * (y - x) for x, y in zip(a, b)]


def _unit(v, fallback):
    m = math.sqrt(sum(c * c for c in v))
    return [c / m for c in v] if m >= 1e-6 else list(fallback)


def poly_plane_d(poly, vertices):
    """The f32 plane constant the writer writes for an uncut polygon (bit for bit)."""
    return writer._f32(writer.find_d(poly["normal"], [vertices[i] for i in poly["v"]]))


def _input_tables(ir):
    """Global input numbering (core.md 3.2): polygons, loops and vertices over the subobjects
    in index order."""
    polys, vert_base = [], [0]
    for s, sub in enumerate(ir["subobjects"]):
        polys += [(s, p) for p in sub["polygons"]]
        vert_base.append(vert_base[-1] + len(sub["vertices"]))
    return polys, vert_base


def apply_result(ir, res):
    """IR with the Result's polygons, fragments and cut vertices (see module doc)."""
    subs_in = ir["subobjects"]
    polys, vert_base = _input_tables(ir)
    V = vert_base[-1]

    # per-corner attributes: input loops, then derived corners in topological order
    uv_c, ln_c = [], []
    for s, p in polys:
        uv_c += [list(uv) for uv in p["uv"]]
        ln_c += [list(n) for n in p.get("ln") or (subs_in[s]["normals"][v] for v in p["v"])]
    L = len(uv_c)
    cs, ct = res["corner_src"], res["corner_t"]
    for k, t in enumerate(ct):
        a, b = cs[2 * k], cs[2 * k + 1]
        _check(a < len(uv_c) and b < len(uv_c), f"derived corner {k} refers to a later corner")
        uv_c.append(_lerp(uv_c[a], uv_c[b], t))
        ln_c.append(_lerp(ln_c[a], ln_c[b], t))  # not normalised on the way (core.md 3.3)

    subs = [dict(sub, vertices=list(sub["vertices"]), normals=list(sub["normals"]), polygons=[])
            for sub in subs_in]
    # global vertex id -> (subobject, local index); cut vertices go to their owner's range.
    # new_vert_src is never used for attributes: the core's vertex pool merges by position.
    where = [None] * (V + len(res["new_vert_t"]))
    for g in range(V):
        s = bisect_right(vert_base, g) - 1
        where[g] = (s, g - vert_base[s])
    nv = res["new_vertices"]
    for k, s in enumerate(res["new_vert_subobject"]):
        subs[s]["vertices"].append(nv[3 * k:3 * k + 3])
        subs[s]["normals"].append(None)  # set from the first corner below
        where[V + k] = (s, len(subs[s]["vertices"]) - 1)

    pls, lv, lc = res["poly_loop_start"], res["loop_vertex"], res["loop_corner"]
    last_s = 0
    for q, src_id in enumerate(res["poly_source"]):
        s, p = polys[src_id]
        _check(s >= last_s, f"output polygon {q}: polygon chunk not grouped by subobject")
        last_s = s
        loops = range(pls[q], pls[q + 1])
        _check(len(loops) <= 255, f"output polygon {q} has more than 255 corners")
        vs = [where[lv[i]] for i in loops]
        _check(all(vs_s == s for vs_s, _ in vs), f"output polygon {q} uses another subobject's vertex")
        # input corners keep their vertex normal; derived ones are normalised once, here,
        # falling back to the face normal when too short (core.md 3.3)
        ln = [ln_c[c] if c < L else _unit(ln_c[c], p["normal"]) for c in (lc[i] for i in loops)]
        normals = subs[s]["normals"]
        for (_, i), n in zip(vs, ln):
            if normals[i] is None:  # light entries come from "ln"; this only keeps "normals" filled
                normals[i] = n
        subs[s]["polygons"].append({
            "v": [i for _, i in vs],
            "mat": p["mat"],
            "uv": [uv_c[lc[i]] for i in loops],
            "normal": p["normal"],
            "d": poly_plane_d(p, subs_in[s]["vertices"]),
            "ln": ln,
        })
    return dict(ir, subobjects=subs)


def _free_planes(res):
    """{split node: (subobject, normal)} of the free-plane split nodes. Refuses malformed planes.
    The node chunk is one block per subobject, led by its subobj node (core.md 3.3)."""
    plane, pp = res["node_plane"], res["node_plane_poly"]
    free, s = {}, -1
    for i, (t, a) in enumerate(zip(res["node_type"], res["node_a"])):
        if t == 4:
            s = a
        if t != 1:
            continue
        pl = plane[4 * i:4 * i + 4]
        _check(all(math.isfinite(x) for x in pl), f"node {i}: non-finite split plane {pl}")
        _check(pp[i] >= -1, f"node {i}: plane polygon {pp[i]}")
        if pp[i] >= 0:
            _check(any(pl[:3]), f"node {i}: zero normal on polygon {pp[i]}'s plane")
        elif any(pl[:3]):
            _check(s >= 0, f"node {i}: split node before any subobj node")
            free[i] = (s, pl[:3])
        else:  # fork node: all four zero
            _check(not pl[3], f"node {i}: zero normal with d {pl[3]}")
    return free


def _node_encoder(ir, res, free):
    polys, _ = _input_tables(ir)
    t_, off_, a_, b_ = res["node_type"], res["node_offset"], res["node_a"], res["node_b"]
    plane, pp, sph = res["node_plane"], res["node_plane_poly"], res["node_sphere"]
    ls, lst, before = res["node_list_start"], res["node_list"], res["node_before"]

    def split_plane(i, geos):
        n, d = plane[4 * i:4 * i + 3], plane[4 * i + 3]
        if i in free:
            s, n = free[i]
            return geos[s]["n_off"] + geos[s]["n_index"][pack("<3f", *n)], d
        if pp[i] < 0:  # fork node (core.md 3.3 "Fork nodes"): normal index 0, d 0.0
            return 0, 0.0
        s, p = polys[pp[i]]
        key = pack("<3f", *p["normal"])
        _check(key == pack("<3f", *n), f"node {i}: plane normal differs from polygon {pp[i]}")
        return geos[s]["n_off"] + geos[s]["n_index"][key], d

    def encode(records, geos):
        offs, pos = [], 0
        for r in (r for rs in records for r in rs):
            offs.append(pos)
            pos += len(r)
        _check(offs == list(res["poly_offset"]), "polygon offsets differ from the Result")
        out = bytearray()
        for i, t in enumerate(t_):
            _check(len(out) == off_[i], f"node {i}: offset {len(out)}, Result says {off_[i]}")
            if t == 4:
                out += pack("<BH", 4, a_[i])
                continue
            kids = (a_[i], b_[i]) if t == 1 else (a_[i],) if t == 2 else ()
            _check(all(0 <= j < len(t_) for j in kids), f"node {i}: child {kids} is not a node")
            sphere = pack("<4f", *sph[4 * i:4 * i + 4])
            ids = lst[ls[i]:ls[i + 1]]
            addrs = pack(f"<{len(ids)}H", *(offs[q] for q in ids))
            nb, na = before[i], len(ids) - before[i]
            if t == 0:
                out += pack("<B16sH", 0, sphere, len(ids)) + addrs
            elif t == 1:
                norm, d = split_plane(i, geos)
                out += pack("<B16sHHf3H", 1, sphere, nb, norm, d, off_[a_[i]], off_[b_[i]], na) + addrs
            elif t == 2:
                out += pack("<B16s3H", 2, sphere, nb, off_[a_[i]], na) + addrs
            else:
                raise EncodeError(f"node {i}: unknown node type {t}")
        return bytes(out), [off_[n] for n in res["subobj_node"]]

    return encode


# node bytes without the polygon addresses (2 bytes each): raw, split, call, subobject
NODE_HEAD = {0: 19, 1: 31, 2: 23, 4: 3}


def encode(ir, res, fold=None):
    """The .bin bytes for an IR and the darkbsp Result built from it. Raises
    writer.BinLimitError (over a limit) or EncodeError (inconsistent Result).
    fold(applied IR, res) -> (IR, res): a change to the polygons after the tree, with the node
    lists and all offsets of the Result made to fit (merge_faces.Fold)."""
    try:
        free = _free_planes(res)
        out = apply_result(ir, res)
        for s, n in free.values():
            out["subobjects"][s].setdefault("plane_normals", []).append(n)
        if fold:
            polys, _ = _input_tables(ir)
            for t, pp in zip(res["node_type"], res["node_plane_poly"]):
                if t == 1 and pp >= 0:  # a split plane keeps its normal when its faces lose theirs
                    s, p = polys[pp]
                    out["subobjects"][s].setdefault("plane_normals", []).append(p["normal"])
            out, res = fold(out, res)
        return writer.build_bin(out, _node_encoder(ir, res, free))
    except (IndexError, KeyError) as e:  # an id in the Result points outside the IR or its tables
        raise EncodeError(f"Result does not fit the IR: {e!r}") from e
