"""bpy-free reader for Dark Engine static models (.bin, LGMD v3/v4). Stdlib only.

    python addon/dark_bin/binreader.py model.bin [more.bin ...]   # print a summary
    python addon/dark_bin/binreader.py --roundtrip model.bin      # also check rebuild == file

read_bin(data) parses every section into plain dicts/lists, keeping each field as stored.
write_bin(model) packs them back at the header offsets, so write_bin(read_bin(b)) == b for files
whose sections are contiguous (all files main's exporter writes). summary(model) gives the
metrics used to compare BSP results. Layout: docs/research/format.md, docs/format_structs.md.
"""

import struct
import sys
from struct import calcsize, pack, unpack_from

HEADER_V3 = "<4sI8sff3f3f3fHHHBBBB9II"  # ends after mod_size, 110 bytes
HEADER_V4_EXTRA = "<IIIIIH"            # mat_flags, amat_off, amat_size, mesh_off, submeshlist_off, meshes
HEADER_V4_SHORT = "<III"               # only mat_flags, amat_off, amat_size
HEADER_FIELDS = ["id", "version", "name", "radius", "max_poly_radius",
                 "bbox_max", "bbox_min", "centre",
                 "pgons", "verts", "parms", "mats", "vcalls", "vhots", "subobjs",
                 "subobj_off", "mat_off", "uv_off", "vhot_off", "vert_off", "light_off",
                 "norm_off", "pgon_off", "node_off", "mod_size"]
V4_FIELDS = ["mat_flags", "amat_off", "amat_size", "mesh_off", "submeshlist_off", "meshes"]

SUBOBJ = "<8sBiff12fhh10H"  # 93 bytes
SUBOBJ_FIELDS = ["name", "type", "parm", "min", "max", "xform", "child", "next",
                 "vhot_start", "vhot_num", "point_start", "point_num", "light_start",
                 "light_num", "norm_start", "norm_num", "node_start", "node_num"]
MATERIAL = "<16sBBII"       # 26 bytes: name, type, slot, handle/argb, uv-scale/ipal (raw)
LIGHT = "<HHI"              # material, vertex, packed normal

NODE_RAW, NODE_SPLIT, NODE_CALL, NODE_VCALL, NODE_SUBOBJ = range(5)
NODE_NAMES = {0: "raw", 1: "split", 2: "call", 3: "vcall", 4: "subobj"}


class BinFormatError(ValueError):
    pass


def _group(values, sizes):
    """Split a flat unpack result into fields; a size > 1 makes a list."""
    out, i = [], 0
    for n in sizes:
        out.append(list(values[i:i + n]) if n > 1 else values[i])
        i += n
    return out


def _records(data, start, end, fmt):
    size = calcsize(fmt)
    if (end - start) % size:
        raise BinFormatError(f"section {start}..{end} is not a multiple of {size} bytes")
    return [list(unpack_from(fmt, data, p)) for p in range(start, end, size)]


# --- reading ---------------------------------------------------------------------------------

def _read_header(data):
    if data[:4] != b"LGMD":
        raise BinFormatError(f"not a static model (id {data[:4]!r})")
    vals = unpack_from(HEADER_V3, data)
    sizes = [1, 1, 1, 1, 1, 3, 3, 3] + [1] * 7 + [1] * 10
    h = dict(zip(HEADER_FIELDS, _group(vals, sizes)))
    h["size"] = calcsize(HEADER_V3)
    if h["version"] >= 4:
        # Some v4 files end the header early (BSP.exe: after amat_size, 122 bytes); read what
        # fits before the first section.
        room = min(h["subobj_off"], len(data)) - h["size"]
        for fmt in (HEADER_V4_EXTRA, HEADER_V4_SHORT):
            if room >= calcsize(fmt):
                h.update(zip(V4_FIELDS, unpack_from(fmt, data, h["size"])))
                h["size"] += calcsize(fmt)
                break
    return h


def _read_polygons(data, start, end, version):
    polys = []
    pos = start
    while pos < end:
        index, pdata, ptype, num, norm, d = unpack_from("<HHBBHf", data, pos)
        p = {"offset": pos - start, "index": index, "data": pdata, "type": ptype,
             "num": num, "norm": norm, "d": d}
        q = pos + 12
        p["verts"] = list(unpack_from(f"<{num}H", data, q)); q += 2 * num
        p["lights"] = list(unpack_from(f"<{num}H", data, q)); q += 2 * num
        if ptype & 7 == 3:  # texture mapped
            p["uvs"] = list(unpack_from(f"<{num}H", data, q)); q += 2 * num
        if version >= 4:
            p["mat"] = data[q]; q += 1
        if q > end:
            raise BinFormatError(f"polygon at {pos} runs past the polygon chunk")
        polys.append(p)
        pos = q
    return polys


def _read_nodes(data, start, end):
    nodes = []
    pos = start
    while pos < end:
        t = data[pos]
        n = {"offset": pos - start, "type": t}
        if t == NODE_SUBOBJ:
            (n["subobj"],) = unpack_from("<H", data, pos + 1)
            pos += 3
        elif t == NODE_VCALL:
            sphere = unpack_from("<4f", data, pos + 1)
            (n["index"],) = unpack_from("<H", data, pos + 17)
            n["sphere"] = list(sphere)
            pos += 19
        elif t in (NODE_RAW, NODE_SPLIT, NODE_CALL):
            n["sphere"] = list(unpack_from("<4f", data, pos + 1))
            if t == NODE_RAW:
                (num,) = unpack_from("<H", data, pos + 17)
                n["before"], n["after"], head = num, 0, 19
            elif t == NODE_SPLIT:
                (n["before"], n["norm"], n["d"], n["behind"], n["front"],
                 n["after"]) = unpack_from("<HHfHHH", data, pos + 17)
                head = 31
            else:
                n["before"], n["call"], n["after"] = unpack_from("<3H", data, pos + 17)
                head = 23
            count = n["before"] + n["after"]
            n["polys"] = list(unpack_from(f"<{count}H", data, pos + head))
            pos += head + 2 * count
        else:
            raise BinFormatError(f"unknown node type {t} at node offset {pos - start}")
        if pos > end:
            raise BinFormatError("node runs past the end of the node chunk")
        nodes.append(n)
    return nodes


def read_bin(data):
    h = _read_header(data)
    version = h["version"]
    # Section bounds: each section ends where the next one (by offset) starts.
    starts = {"subobj": h["subobj_off"], "mat": h["mat_off"], "uv": h["uv_off"],
              "vhot": h["vhot_off"], "vert": h["vert_off"], "light": h["light_off"],
              "norm": h["norm_off"], "pgon": h["pgon_off"], "node": h["node_off"]}
    if version >= 4 and h.get("amat_off"):
        starts["amat"] = h["amat_off"]
    ordered = sorted(starts.items(), key=lambda kv: kv[1])
    end_of = {}
    for (k, s), nxt in zip(ordered, ordered[1:] + [("end", len(data))]):
        end_of[k] = nxt[1]
    if h["mod_size"] < len(data) and max(starts.values()) < h["mod_size"]:
        end_of[ordered[-1][0]] = h["mod_size"]

    m = {"header": h}
    m["subobjects"] = [dict(zip(SUBOBJ_FIELDS, _group(r, [1] * 5 + [12] + [1] * 12)))
                       for r in _records(data, starts["subobj"], end_of["subobj"], SUBOBJ)]
    mat_end = starts["mat"] + 26 * h["mats"]
    m["materials"] = _records(data, starts["mat"], mat_end, MATERIAL)
    m["aux"] = []
    if "amat" in starts:
        size = h["amat_size"]
        m["aux"] = [list(unpack_from(f"<{size // 4}f", data, p))
                    for p in range(starts["amat"], end_of["amat"], size)] if size else []
    m["uvs"] = _records(data, starts["uv"], end_of["uv"], "<2f")
    m["vhots"] = _records(data, starts["vhot"], end_of["vhot"], "<I3f")
    m["vertices"] = _records(data, starts["vert"], end_of["vert"], "<3f")
    m["lights"] = _records(data, starts["light"], end_of["light"], LIGHT)
    m["normals"] = _records(data, starts["norm"], end_of["norm"], "<3f")
    m["polygons"] = _read_polygons(data, starts["pgon"], end_of["pgon"], version)
    m["nodes"] = _read_nodes(data, starts["node"], end_of["node"])
    m["size"] = len(data)
    return m


# --- writing (round trip) --------------------------------------------------------------------

def _pack_header(h):
    out = pack(HEADER_V3, h["id"], h["version"], h["name"], h["radius"], h["max_poly_radius"],
               *h["bbox_max"], *h["bbox_min"], *h["centre"],
               *(h[k] for k in HEADER_FIELDS[8:]))
    if h["size"] > len(out):
        fields = [h[k] for k in V4_FIELDS if k in h]
        out += pack(HEADER_V4_EXTRA if len(fields) == len(V4_FIELDS) else HEADER_V4_SHORT, *fields)
    return out


def _pack_polygon(p):
    out = pack("<HHBBHf", p["index"], p["data"], p["type"], p["num"], p["norm"], p["d"])
    out += pack(f"<{p['num']}H", *p["verts"]) + pack(f"<{p['num']}H", *p["lights"])
    if "uvs" in p:
        out += pack(f"<{p['num']}H", *p["uvs"])
    if "mat" in p:
        out += bytes([p["mat"]])
    return out


def _pack_node(n):
    t = n["type"]
    if t == NODE_SUBOBJ:
        return pack("<BH", t, n["subobj"])
    if t == NODE_VCALL:
        return pack("<B4fH", t, *n["sphere"], n["index"])
    if t == NODE_RAW:
        head = pack("<B4fH", t, *n["sphere"], n["before"])
    elif t == NODE_SPLIT:
        head = pack("<B4fHHfHHH", t, *n["sphere"], n["before"], n["norm"], n["d"],
                    n["behind"], n["front"], n["after"])
    else:
        head = pack("<B4f3H", t, *n["sphere"], n["before"], n["call"], n["after"])
    return head + pack(f"<{len(n['polys'])}H", *n["polys"])


def write_bin(m):
    h = m["header"]
    sections = [
        (h["subobj_off"], b"".join(pack(SUBOBJ, s["name"], s["type"], s["parm"], s["min"], s["max"],
                                        *s["xform"], *(s[k] for k in SUBOBJ_FIELDS[6:]))
                                   for s in m["subobjects"])),
        (h["mat_off"], b"".join(pack(MATERIAL, *r) for r in m["materials"])),
        (h["uv_off"], b"".join(pack("<2f", *r) for r in m["uvs"])),
        (h["vhot_off"], b"".join(pack("<I3f", *r) for r in m["vhots"])),
        (h["vert_off"], b"".join(pack("<3f", *r) for r in m["vertices"])),
        (h["light_off"], b"".join(pack(LIGHT, *r) for r in m["lights"])),
        (h["norm_off"], b"".join(pack("<3f", *r) for r in m["normals"])),
        (h["pgon_off"], b"".join(_pack_polygon(p) for p in m["polygons"])),
        (h["node_off"], b"".join(_pack_node(n) for n in m["nodes"])),
    ]
    if m["aux"]:
        sections.append((h["amat_off"], b"".join(pack(f"<{len(a)}f", *a) for a in m["aux"])))
    out = bytearray(m["size"])
    out[:h["size"]] = _pack_header(h)
    for off, data in sections:
        out[off:off + len(data)] = data
    if len(out) != m["size"]:
        raise BinFormatError("sections overlap or run past the file end")
    return bytes(out)


# --- metrics ---------------------------------------------------------------------------------

def tree_depth(m):
    """Longest chain of nodes from node offset 0, following subobject (+3), split (behind,
    front) and call links. A subobject node and the node after it count as two levels."""
    if not m["nodes"]:
        return 0
    by_off = {n["offset"]: n for n in m["nodes"]}

    def kids(off):
        n = by_off[off]
        if n["type"] == NODE_SUBOBJ:
            return [off + 3]
        if n["type"] == NODE_SPLIT:
            return [n["behind"], n["front"]]
        if n["type"] == NODE_CALL:
            return [n["call"]]
        return []

    # Iterative post-order DFS (BSP trees can be deeper than Python's recursion limit).
    depth = {}
    on_path = set()
    stack = [(0, False)]
    while stack:
        off, done = stack.pop()
        if done:
            on_path.discard(off)
            depth[off] = 1 + max((depth[k] for k in kids(off)), default=0)
            continue
        if off in depth:
            continue
        if off in on_path or off not in by_off:
            raise BinFormatError(f"node link to {off} is a loop or does not start a node")
        on_path.add(off)
        stack.append((off, True))
        stack.extend((k, False) for k in kids(off) if k not in depth)
    return depth[0]


def summary(m):
    h = m["header"]
    pgon_bytes = sum(len(_pack_polygon(p)) for p in m["polygons"])
    starts = [p["offset"] for p in m["polygons"]]
    kinds = {}
    for n in m["nodes"]:
        kinds[NODE_NAMES[n["type"]]] = kinds.get(NODE_NAMES[n["type"]], 0) + 1
    refs = [r for n in m["nodes"] for r in n.get("polys", [])]
    return {
        "version": h["version"],
        "polygon_bytes": pgon_bytes,
        "polygons": len(m["polygons"]),
        "max_polygon_start": max(starts) if starts else 0,
        "within_budget": pgon_bytes <= 65535,   # the conservative core budget
        "vertices": len(m["vertices"]),
        "subobjects": len(m["subobjects"]),
        "materials": len(m["materials"]),
        "node_bytes": h["mod_size"] - h["node_off"] if h["mod_size"] > h["node_off"] else None,
        "nodes": len(m["nodes"]),
        "node_types": kinds,
        "polygon_refs": len(refs),
        "unreferenced_polygons": len(set(starts) - set(refs)),
        "tree_depth": tree_depth(m),
    }


def format_summary(name, s):
    kinds = " ".join(f"{k}={v}" for k, v in sorted(s["node_types"].items()))
    return (f"{name}: v{s['version']} polygon_bytes={s['polygon_bytes']}"
            f"{'' if s['within_budget'] else ' (OVER 65535)'} polygons={s['polygons']}"
            f" max_start={s['max_polygon_start']} vertices={s['vertices']}"
            f" subobjects={s['subobjects']} nodes={s['nodes']} ({kinds})"
            f" node_bytes={s['node_bytes']} depth={s['tree_depth']}"
            f" unreferenced={s['unreferenced_polygons']}")


def main(argv):
    roundtrip = "--roundtrip" in argv
    paths = [a for a in argv if a != "--roundtrip"]
    if not paths:
        print(__doc__)
        return 2
    bad = 0
    for path in paths:
        with open(path, "rb") as f:
            data = f.read()
        m = read_bin(data)
        line = format_summary(path, summary(m))
        if roundtrip:
            ok = write_bin(m) == data
            bad += not ok
            line += " roundtrip=" + ("ok" if ok else "FAIL")
        print(line)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
