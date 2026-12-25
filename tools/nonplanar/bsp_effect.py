"""Research tool: what does today's BSP core do with merged (warped) polygons?
(docs/research/nonplanar.md)

    PY -I tools/nonplanar/bsp_effect.py CORE_PYTHON_DIR [--coplanar]

PY: a Python 3.11+ with NumPy (see simulate.py). CORE_PYTHON_DIR holds the darkbsp package with a
built _native.pyd (core/python of a worktree where the core was built). Nothing is changed there.

Each solid goes through bsp_adapter.build (greedy, full mode, planar_tol 0.1, the largest the
core accepts) twice: as modelled, and with its faces merged into convex fans. The core rejects
outlines that are not convex and faces more than 0.1 off plane, so only that class can be tried.

"tree, then fans" is a sketch of the other order of work: the tree is built on the flat faces as
today, then faces and cut pieces that lie in the same face list of one node are merged into fans,
if no face drawn between them has to stay between them.

The last columns are OUR MODEL, NOT THE ENGINE (simulate.py): the written tree is walked as
traversal H0 says, painted without a depth test, and compared with a depth-buffer picture of the
unmerged solid. Wrong pixels, mean / worst of 60 views, for both back-face rules.
"""

import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path[:0] = [HERE, os.path.join(ROOT, "addon", "dark_bin"), sys.argv[1]]
import bsp_adapter  # noqa: E402
import bsp_encode  # noqa: E402
import merge  # noqa: E402
import simulate  # noqa: E402
import solids  # noqa: E402
sys.path.insert(0, os.path.join(ROOT, "tools", "order_check"))
import bin_look  # noqa: E402

IDENTITY = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]]


def to_ir(mesh):
    out = mesh.model()
    vs = out["vertices"]
    return {"schema": "dark-bin-ir/1", "use_trans": True, "use_illum": True,
            "bbox": {"min": [min(v[i] for v in vs) for i in range(3)], "max": [max(v[i] for v in vs) for i in range(3)]},
            "materials": [{"name": "stone", "alpha": 1.0, "emission": 0.0, "transparent": False}] * 2,
            "subobjects": [{"name": "solid", "parent": None, "matrix": IDENTITY,
                            "motion": {"type": "none", "min": 0.0, "max": 0.0}, "joint": -1, "vhots": [],
                            "vertices": vs, "normals": [[0.0, 0.0, 1.0]] * len(vs),
                            "polygons": [apex_last(p) for p in out["polygons"]]}]}


def apex_last(p):
    """The writer stores the corners reversed, so the apex goes last to be stored first."""
    k = (p["apex"] or 0) + 1
    return {"mat": p["mat"], "normal": p["normal"], **{f: p[f][k:] + p[f][:k] for f in ("v", "uv", "ln")}}


def painted(data, reference):
    """Wrong-pixel shares (simulate.wrong_share) of a written .bin, drawn in tree order."""
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "m.bin")
        with open(path, "wb") as f:
            f.write(data)
        polys, m = simulate.from_bin(path), bin_look.load(path)
    for q in m["polygons"]:
        q["plane"] = [0.0, 0.0, 0.0, 1.0]  # draw_order drops nothing: simulate does the culling
    order = lambda eye: [polys[i] for i in bin_look.draw_order(m, list(eye))]  # noqa: E731
    return ["{:5.2f}% /{:5.1f}%".format(*(100 * x for x in simulate.wrong_share(reference, order, c, views=60, size=100)))
            for c in ("plane", "wind")]


def occludes(a, b, eps):
    """core.md 5.1: a can hide b, so b must be drawn before a. a, b: (corners, normal, d), flat."""
    return (any(a[1] @ p + a[2] < -eps for p in b[0]) and any(b[1] @ p + b[2] > eps for p in a[0]))


def merged_after(data, reference, limit=25.0, convex=False):
    """Fans inside each face list of a written tree. -> (faces, polygon bytes, wrong-pixel cells)"""
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "m.bin")
        with open(path, "wb") as f:
            f.write(data)
        polys, m = simulate.from_bin(path), bin_look.load(path)
    raw = simulate.binreader.read_bin(data)
    radius = max(float(abs(p[0]).max()) for p in polys)
    where = {}  # polygon -> (list id, position)
    for ni, node in enumerate(m["nodes"]):
        ids, b = node.get("list", []), node.get("before", 0) if node["type"] != 0 else len(node.get("list", []))
        for k, i in enumerate(ids):
            where[i] = ((ni, k >= b), k)
    lists = {}
    for i, (key, k) in where.items():
        lists.setdefault(key, []).append(i)

    def allow(ids):
        key, last = where[ids[0]][0], max(where[i][1] for i in ids)
        between = [c for c in lists[key] if c not in ids and where[c][1] < last]
        return not any(where[g][1] < where[c][1] and occludes(polys[c], polys[g], 1e-5 * radius)
                       for g in ids for c in between)

    verts, model_polys = [], []
    for i, q in enumerate(raw["polygons"]):  # one vertex entry per corner: uv and light index are its marks
        base = len(verts)
        verts += [raw["vertices"][v] for v in q["verts"]][::-1]
        model_polys.append({"v": list(range(base, base + q["num"])), "mat": (q["data"], where[i][0]),
                            "uv": [[u, lt] for u, lt in zip(q["uvs"], q["lights"])][::-1]})
    mesh = merge.Mesh({"vertices": verts, "polygons": model_polys, "normals": [[0.0, 0.0, 1.0]] * len(verts)})
    assert len(mesh.regions) == len(polys)
    mesh.fans(limit, convex=convex, allow=allow)
    fans = simulate.from_mesh(mesh)
    group = {i: g for g, r in enumerate(mesh.regions) for i in r["ids"]}
    last = {g: max(r["ids"], key=lambda i: where[i][1]) for g, r in enumerate(mesh.regions)}
    for q in m["polygons"]:
        q["plane"] = [0.0, 0.0, 0.0, 1.0]
    order = lambda eye: [fans[group[i]] for i in bin_look.draw_order(m, list(eye)) if last[group[i]] == i]  # noqa: E731
    st = mesh.stats()
    return st["faces"], st["bytes"], ["{:5.2f}% /{:5.1f}%".format(
        *(100 * x for x in simulate.wrong_share(reference, order, c, views=60, size=100))) for c in ("plane", "wind")]


def row(name, label, mesh, reference):
    st = mesh.stats()
    ir = to_ir(mesh)
    res, rep = bsp_adapter.build(ir, mode="full", strategy="greedy", planar_tol=0.1)
    c, b = rep.get("counts", {}), rep.get("budgets", {})
    codes = sorted({e["code"] for e in rep.get("errors", [])})
    warn = {w["code"]: len(w.get("polys", [])) for w in rep.get("warnings", [])}
    result = (f"{c.get('polys_out', '-'):>5} {c.get('cuts', '-'):>5} {b.get('pgon_bytes', '-'):>6}"
              f" {b.get('node_bytes', '-'):>6} {c.get('max_off_plane', 0.0):>7.3f}") if rep.get("ok") else \
        f"refused: {', '.join(codes)}"
    data = bsp_encode.encode(ir, res) if rep.get("ok") else None
    if data:
        result += " | " + " ".join(painted(data, reference))
    print(f"{name:<10} {label:<14} {st['faces']:>5} {st['bytes']:>6} {st['angle']:>5.1f} | {result}"
          f"  {' '.join(f'{k} {v}' for k, v in warn.items())}", flush=True)
    if data and label == "as is":
        for tag, convex in (("convex", True), ("any", False)):
            faces, size, cells = merged_after(data, reference, convex=convex)
            print(f"{'':<10} {'tree, then fans 25 ' + tag:<40} {faces:>5} {'':>5} {size:>6} {'':>14} | {' '.join(cells)}",
                  flush=True)


def from_tree(data):
    """A merge.Mesh of the polygons of a written .bin. Corners match if UV and light index match."""
    raw = simulate.binreader.read_bin(data)
    verts, marks, polys = [], [], []
    for q in raw["polygons"]:
        base = len(verts)
        verts += [raw["vertices"][v] for v in q["verts"]][::-1]
        marks += [[float(lt), 0.0, 0.0] for lt in q["lights"]][::-1]  # the light index stands in for the normal
        polys.append({"v": list(range(base, base + q["num"])), "mat": q["data"],
                      "uv": [raw["uvs"][u] for u in q["uvs"]][::-1]})
    mesh = merge.Mesh({"vertices": verts, "polygons": polys, "normals": marks})
    assert len(mesh.regions) == len(polys)
    for r, q in zip(mesh.regions, raw["polygons"]):  # a piece keeps its face's stored normal: exact test
        r["parts"] = [tuple(raw["normals"][q["norm"]])]
    return mesh


def coplanar_baseline():
    """Coplanar merging only (no folded polygon): before the tree, and of a tree's cut pieces."""
    print("\nCoplanar merging, convex results only. strict = UVs fit one affine map; corners = UVs equal at the"
          " shared corners.")
    print(f"{'model':<16} {'merge':<10} {'faces':>5} {'bytes':>6} | {'out':>5} {'cuts':>5} {'pgon B':>6} {'node B':>6}"
          f" {'T-junctions':>11}")
    for make in (solids.cylinder, solids.barrel, solids.uv_sphere, solids.beveled_box, solids.column, solids.torus):
        source = solids.triangulated(make())
        for label, run in (("none", None), ("strict", True), ("corners", False)):
            mesh = merge.Mesh(source)
            if run is not None:
                mesh.coplanar(affine=run)
            st = mesh.stats()
            _, rep = bsp_adapter.build(to_ir(mesh), mode="full", strategy="greedy")
            c, b = rep["counts"], rep["budgets"]
            print(f"{source['name']:<16} {label:<10} {st['faces']:>5} {st['bytes']:>6} | {c['polys_out']:>5} {c['cuts']:>5}"
                  f" {b['pgon_bytes']:>6} {b['node_bytes']:>6} {c['t_junctions']:>11}", flush=True)
    print("\nCut pieces of a tree merged back (same stored normal, convex result), whole model, lists ignored.")
    print("A piece whose neighbour was cut again has no full edge in common with it (T-vertex): those stay apart.")
    print(f"{'model':<8} {'faces in':>8} {'bytes':>6} | {'pieces':>6} {'bytes':>6} | {'strict':>6} {'bytes':>6} | {'corners':>7} {'bytes':>6}")
    for make in (solids.column, solids.torus, solids.rock):
        source = make()
        first = merge.Mesh(source)
        ir = to_ir(first)
        res, _ = bsp_adapter.build(ir, mode="full", strategy="greedy")
        data = bsp_encode.encode(ir, res)
        cells = []
        for affine in (True, False):
            pieces = from_tree(data)
            before = pieces.stats()
            pieces.coplanar(tol=1e-4, affine=affine)
            cells.append(f"{pieces.stats()['faces']:>7} {pieces.stats()['bytes']:>6}")
        print(f"{source['name']:<8} {first.stats()['faces']:>8} {first.stats()['bytes']:>6} | {before['faces']:>6}"
              f" {before['bytes']:>6} |{' |'.join(cells)}", flush=True)


def main():
    print(f"backend: {bsp_adapter.load().BACKEND}")
    if "--coplanar" in sys.argv:
        return coplanar_baseline()
    print(f"{'model':<10} {'input':<14} {'faces':>5} {'bytes':>6} {'angle':>5} | {'out':>5} {'cuts':>5} {'pgon B':>6}"
          f" {'node B':>6} {'off pl.':>7} | {'plane':>13} {'wind':>13}  warnings")
    for make in (solids.cylinder, solids.barrel, solids.uv_sphere, solids.icosphere, solids.column, solids.torus,
                 solids.rock):
        source = make()
        reference = simulate.from_mesh(merge.Mesh(source))
        for label, limit in (("as is", None), ("fan 12 convex", 12.0), ("fan 25 convex", 25.0)):
            mesh = merge.Mesh(source)
            if limit:
                mesh.coplanar()
                mesh.fans(limit)
            row(source["name"], label, mesh, reference)


if __name__ == "__main__":
    main()
