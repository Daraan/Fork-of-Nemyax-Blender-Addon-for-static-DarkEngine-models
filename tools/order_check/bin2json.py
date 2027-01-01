"""Dump the node table of a Dark Engine .bin as "order-check-model/1" JSON for order_check.

    python -I tools/order_check/bin2json.py MODEL.bin [OUT.json] [--look MASKS]
    tools/order_check/target/release/order_check OUT.json --sweep

Reads the file with the add-on's bpy-free reader. Stdlib only.

- Every polygon is marked translucent: the file is checked as if nothing were depth-tested.
- A split node with normal index 0 and d 0 whose branches lead to nothing but subobject nodes
  is a fork (core.md 3.3) and gets an all-zero plane; it carries no order. Any other plane is
  kept, also when a child subobject lies directly behind it, as BSP.exe writes it.
- "subobjects" gives each subobject's parent (from the child / next links) and its stored
  transform as a row-major 3x4 matrix into the parent's space; a root gets the identity. With
  it the checker follows calls into child subobjects, all joints at rest.
- "--look MASKS" adds what `order_check --look` needs: the texture coordinates, the material of each
  polygon, and per material the alpha of its texture from the folder MASKS (masks.py writes it).
- Polygon planes are the stored normal and d. If most polygons fit n.p - d = 0 better than
  n.p + d = 0, d is negated and "poly_d_sign" says -1. Node planes are passed on as written;
  the checker's --d-sign and --sweep interpret them.
"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "addon", "dark_bin"))
import binreader  # noqa: E402


def convert(data):
    m = binreader.read_bin(data)
    verts, normals = m["vertices"], m["normals"]
    poly_at = {p["offset"]: i for i, p in enumerate(m["polygons"])}
    node_at = {n["offset"]: i for i, n in enumerate(m["nodes"])}

    def plane_error(p, sign):
        n = normals[p["norm"]]
        return sum(abs(sum(a * b for a, b in zip(n, verts[v])) + sign * p["d"]) for v in p["verts"])

    minus = sum(plane_error(p, -1) < plane_error(p, 1) for p in m["polygons"])
    d_sign = -1 if 2 * minus > len(m["polygons"]) else 1
    polygons = [{"verts": p["verts"], "plane": [*normals[p["norm"]], d_sign * p["d"]], "translucent": True}
                for p in m["polygons"]]

    def is_fork(n):
        if n["type"] != binreader.NODE_SPLIT or n["norm"] or n["d"]:
            return False
        behind, front = (m["nodes"][node_at[n[k]]] for k in ("behind", "front"))
        return behind["type"] == binreader.NODE_SUBOBJ and (front["type"] == binreader.NODE_SUBOBJ or is_fork(front))

    nodes = []
    for n in m["nodes"]:
        t = n["type"]
        out = {"type": t}
        if t == binreader.NODE_SUBOBJ:
            out["a"] = n["subobj"]
        elif t in (binreader.NODE_RAW, binreader.NODE_SPLIT, binreader.NODE_CALL):
            out["list"] = [poly_at[o] for o in n["polys"]]
            out["before"] = n["before"]
            if t == binreader.NODE_SPLIT:
                out["a"], out["b"] = node_at[n["behind"]], node_at[n["front"]]
                out["plane"] = [0.0] * 4 if is_fork(n) else [*normals[n["norm"]], n["d"]]
            elif t == binreader.NODE_CALL:
                out["a"] = node_at[n["call"]]
        nodes.append(out)

    rows = {n["a"]: i for i, n in enumerate(nodes) if n["type"] == binreader.NODE_SUBOBJ}
    missing = [s for s in range(len(m["subobjects"])) if s not in rows]
    if missing:
        raise binreader.BinFormatError(f"no subobject node for subobject(s) {missing}")
    subs = m["subobjects"]
    parent = [-1] * len(subs)
    for s, sub in enumerate(subs):
        k = sub["child"]  # the last child; "next" leads to the sibling before it
        while 0 <= k < len(subs) and parent[k] < 0 and k != s:
            parent[k], k = s, subs[k]["next"]
    # the file stores the 3x3 column by column, then the translation; a root stores zeros
    subobjects = [{"parent": parent[s],
                   "matrix": [x[0], x[3], x[6], x[9], x[1], x[4], x[7], x[10], x[2], x[5], x[8], x[11]]
                   if parent[s] >= 0 else [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0]}
                  for s, x in enumerate(sub["xform"] for sub in subs)]
    return {"format": "order-check-model/1", "poly_d_sign": d_sign, "vertices": [list(v) for v in verts],
            "polygons": polygons, "nodes": nodes, "subobj_node": [rows[s] for s in range(len(subs))],
            "subobjects": subobjects}


def add_look(model, data, masks):
    """Adds "uv", "mat" and "masks" to what convert() gave for the same file."""
    m = binreader.read_bin(data)
    with open(os.path.join(masks, "masks.json"), encoding="utf-8") as f:
        known = json.load(f)
    slots = {r[2]: k for k, r in enumerate(m["materials"])}
    for out, p in zip(model["polygons"], m["polygons"]):
        out["mat"] = slots.get(p["mat"])
        out["uv"] = [list(m["uvs"][i]) for i in p["uvs"]] if p["uvs"] else [[0.0, 0.0]] * len(p["verts"])
    names = [r[0].split(b"\0")[0].decode("latin-1").rsplit(".", 1)[0].lower() for r in m["materials"]]
    model["masks"] = [dict(known[n], file=os.path.join(masks, n + ".alpha")) if n in known else None for n in names]
    return model


def main(argv):
    masks = None
    if "--look" in argv[:-1]:
        at = argv.index("--look")
        masks, argv = argv[at + 1], argv[:at] + argv[at + 2:]
    if len(argv) not in (2, 3):
        print(__doc__)
        return 2
    with open(argv[1], "rb") as f:
        data = f.read()
    model = convert(data)
    if masks:
        add_look(model, data, masks)
    text = json.dumps(model)
    if len(argv) == 3:
        with open(argv[2], "w", encoding="utf-8") as f:
            f.write(text)
    else:
        print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
