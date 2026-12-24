"""End to end with the native core and strategy "greedy", on models that force cuts:

    <python 3.11+> tests/wrapper/test_greedy.py
    blender -b --factory-startup --python-exit-code 1 --python tests/wrapper/test_greedy.py

IR -> bsp_adapter.build (darkbsp from core/python, must be the native backend) -> bsp_encode ->
binreader. Plain Python takes the stored IRs (tests/fixtures/ir/*.none); Blender extracts them
from the scenes (tests/blender/cases.py). Cases: cyclic_quads, mixed, foliage_cluster,
dbl_cross (crossing_planes with its material double-sided: a cut crosses a DBL pair) and
ln_fallback (crossing_planes with opposite light normals on the cut edges, so a derived light
normal is zero and falls back to the face normal) and clones (crossing_planes as the root and as
two identical child subobjects: every subobject cut, equal local positions in each).

Checked: report ok, cuts made, both budgets respected and equal to the written chunks; polygon
and vertex counts equal `counts` / `budgets`; every fragment has its source's normal vector and
plane d bit for bit; light normals finite and unit length (float before packing, 10-bit after);
DBL pairs cut alike at shared vertices, never against each other.
"""

import gzip
import json
import math
import os
import sys
from struct import pack

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path[:0] = [os.path.join(REPO, "addon", "dark_bin"), os.path.join(REPO, "core", "python")]
import binreader  # noqa: E402
import bsp_adapter  # noqa: E402
import bsp_encode  # noqa: E402
import darkbsp  # noqa: E402
import writer  # noqa: E402

try:
    import bpy  # noqa: F401
    IN_BLENDER = True
except ImportError:
    IN_BLENDER = False

failures = []


def check(cond, msg):
    print(("PASS " if cond else "FAIL ") + msg)
    if not cond:
        failures.append(msg)


def ir_for(name, double_sided=False):
    """The IR of a model as the exporter makes it (DBL copies included)."""
    if IN_BLENDER:
        sys.path[:0] = [os.path.join(REPO, "tests", "blender"), os.path.join(REPO, "addon")]
        import load_model
        from dark_bin import export_bin
        load_model.build_scene(os.path.join(REPO, "tests", "models", name + ".json"))
        if double_sided:
            bpy.data.materials[0]["DBL"] = 1
        import cases
        ir, msg = export_bin.extract_ir(cases.options("none"))
        assert ir is not None, msg
        return json.loads(json.dumps(ir))
    with gzip.open(os.path.join(REPO, "tests", "fixtures", "ir", name + ".none.json.gz"), "rb") as g:
        ir = json.loads(g.read())
    if double_sided:
        ir["materials"][0]["double_sided"] = True
        ir, _ = writer.double_sided(ir)
    return ir


def unpack_light(v):
    return [((v >> s) & 0x3FF) - (1024 if (v >> s) & 0x200 else 0) for s in (22, 12, 2)]


def run(name, ir):
    tag = f"{name}:"
    res, rep = bsp_adapter.build(ir, strategy="greedy")
    c, b = rep["counts"], rep["budgets"]
    check(rep["ok"] and rep["strategy_used"] == "greedy" and not rep["errors"],
          f"{tag} built ok with greedy ({[e['code'] for e in rep['errors']]})")
    check(c["cuts"] > 0, f"{tag} cuts made ({c['cuts']})")
    check(b["fits"] and b["pgon_bytes"] <= b["pgon_limit"] and b["node_bytes"] <= b["node_limit"],
          f"{tag} budgets respected (polygon {b['pgon_bytes']}, node {b['node_bytes']})")

    fallbacks = []
    unit = bsp_encode._unit
    bsp_encode._unit = lambda v, f: fallbacks.append(v) or unit(v, f) if math.hypot(*v) < 1e-6 else unit(v, f)
    try:
        out_ir = bsp_encode.apply_result(ir, res)
        data = bsp_encode.encode(ir, res)
    finally:
        bsp_encode._unit = unit
    m = binreader.read_bin(data)
    s = binreader.summary(m)
    check((s["polygon_bytes"], s["node_bytes"]) == (b["pgon_bytes"], b["node_bytes"]),
          f"{tag} written chunks == budgets ({s['polygon_bytes']}, {s['node_bytes']})")
    src = res["poly_source"]
    check(len(m["polygons"]) == c["polys_out"] == len(src) and s["unreferenced_polygons"] == 0,
          f"{tag} {len(m['polygons'])} polygons == counts.polys_out, all referenced")
    # budgets.verts counts input + new vertices; the writer then merges equal positions
    n_in = sum(len(sub["vertices"]) for sub in ir["subobjects"])
    distinct = sum(len({pack("<3f", *v) for v in sub["vertices"]}) for sub in out_ir["subobjects"])
    check(len(res["new_vertices"]) // 3 == c["verts_new"] and b["verts"] == n_in + c["verts_new"]
          and len(m["vertices"]) == distinct,
          f"{tag} vertices: {n_in} in + {c['verts_new']} new == budgets.verts {b['verts']}, "
          f"{len(m['vertices'])} written == distinct positions")

    # fragments: source normal vector and plane d bit for bit; one normal index per source
    base = binreader.read_bin(writer.build_bin(ir))
    bad, norm_of = [], {}
    for k, (p, sp) in enumerate(zip(m["polygons"], src)):
        q = base["polygons"][sp]
        if (m["normals"][p["norm"]] != base["normals"][q["norm"]] or pack("<f", p["d"]) != pack("<f", q["d"])
                or norm_of.setdefault(sp, p["norm"]) != p["norm"]):
            bad.append(k)
    check(not bad, f"{tag} fragments keep source normal and d (bad: {bad[:5]})")

    # light normals: unit floats in the IR, unit after 10-bit packing
    lns = [n for sub in out_ir["subobjects"] for p in sub["polygons"] for n in p["ln"]]
    check(all(all(map(math.isfinite, n)) and abs(math.hypot(*n) - 1) < 1e-6 for n in lns),
          f"{tag} {len(lns)} light normals finite, unit length")
    worst = max(abs(math.hypot(*unpack_light(lt[2])) / 256 - 1) for lt in m["lights"])
    check(worst < 0.01, f"{tag} packed light normals unit within 1% (worst {worst:.4f})")
    return res, rep, m, fallbacks


def dbl_pairs(ir):
    """(original, copy) global polygon ids: writer.double_sided puts each copy after its original."""
    dbl = {i for i, mat in enumerate(ir["materials"]) if mat.get("double_sided")}
    polys = [p for sub in ir["subobjects"] for p in sub["polygons"]]
    return [(i, i + 1) for i, p in enumerate(polys) if p["mat"] in dbl and "ln" not in p
            and i + 1 < len(polys) and "ln" in polys[i + 1]]


def check_dbl(name, ir, res, rep, m):
    pairs = dbl_pairs(ir)
    src = res["poly_source"]
    frags = {i: [k for k, s in enumerate(src) if s == i] for pair in pairs for i in pair}

    def corners(k):
        return frozenset(tuple(m["vertices"][v]) for v in m["polygons"][k]["verts"])
    same = all(sorted(map(sorted, map(corners, frags[a]))) == sorted(map(sorted, map(corners, frags[b])))
               for a, b in pairs)
    check(len(pairs) == 2 and same, f"{name}: both DBL pairs cut alike, at shared vertices")
    # the pair whose plane splits is not cut; the other pair is cut once per side
    split_src = {src[p] for t, p in zip(res["node_type"], res["node_plane_poly"]) if t == 1 and p >= 0}
    cut = sorted(len(frags[a]) for a, _ in pairs)
    check(len(split_src) == 1 and any(split_src <= set(pr) for pr in pairs) and cut == [1, 2]
          and rep["counts"]["cuts"] == 2 and rep["counts"]["verts_new"] == 2,
          f"{name}: split on one pair's plane, that pair uncut, the other cut 2 + 2 "
          f"(fragments {cut}, cuts {rep['counts']['cuts']}, new vertices {rep['counts']['verts_new']})")


def main():
    if darkbsp.BACKEND != "native":
        print("FAIL native darkbsp missing: build it with `bash core/build_wheel.sh`")
        raise SystemExit(1)
    where = f"blender {bpy.app.version_string}" if IN_BLENDER else "python " + sys.version.split()[0]
    print(f"darkbsp {darkbsp.version()} {darkbsp.BACKEND} from {darkbsp.__file__} ({where})")
    for name in ("cyclic_quads", "mixed", "foliage_cluster"):
        run(name, ir_for(name))

    ir = ir_for("crossing_planes", double_sided=True)
    res, rep, m, _ = run("dbl_cross", ir)
    check_dbl("dbl_cross", ir, res, rep, m)

    ir = ir_for("crossing_planes")
    for sub in ir["subobjects"]:
        for p in sub["polygons"]:  # +n, -n around the quad: every cut edge lerps to zero
            p["ln"] = [[(-1) ** k * c for c in p["normal"]] for k in range(len(p["v"]))]
    res, rep, m, fallbacks = run("ln_fallback", ir)
    check(len(fallbacks) >= 1, f"ln_fallback: zero light normal fell back to the face normal "
                               f"({len(fallbacks)} corners)")

    # cloned children: the same local cut in three subobjects must give each its own vertices
    ir = ir_for("crossing_planes")
    root = ir["subobjects"][0]
    for k in (1, 2):
        m4 = [[float(i == j) for j in range(4)] for i in range(4)]
        m4[0][3] = 5.0 * k
        ir["subobjects"].append(dict(root, name=f"clone{k}", parent=0, matrix=m4,
                                     motion={"type": "rotate", "min": 0.0, "max": 0.0}))
    try:
        res, rep, m, _ = run("clones", ir)
        check(sorted(res["new_vert_subobject"]) == [0, 0, 1, 1, 2, 2],
              f"clones: 2 cut vertices per subobject {list(res['new_vert_subobject'])}")
    except bsp_encode.EncodeError as e:
        check(False, f"clones: encode refused the Result: {e}")

    print(f"test_greedy ({where}): {len(failures)} failed")
    if failures:
        raise SystemExit(1)


main()
