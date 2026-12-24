"""End to end with the native core and strategy "greedy", on models that force cuts:

    <python 3.11+> tests/wrapper/test_greedy.py
    blender -b --factory-startup --python-exit-code 1 --python tests/wrapper/test_greedy.py

IR -> bsp_adapter.build (darkbsp from core/python, must be the native backend) -> bsp_encode ->
binreader. Plain Python takes the stored IRs (tests/fixtures/ir/*.none); Blender extracts them
from the scenes (tests/blender/cases.py). Cases: cyclic_quads, mixed, foliage_cluster,
dbl_cross (crossing_planes with its material double-sided: a cut crosses a DBL pair) and
ln_fallback (crossing_planes with opposite light normals on the cut edges, so a derived light
normal is zero and falls back to the face normal), clones (crossing_planes as the root and as
two identical child subobjects: every subobject cut, equal local positions in each) and
free_planes (bench/models/bottles_in_crate with and without `free_planes`, and as three cloned
subobjects; plain Python converts the model JSON with testmodel.to_ir; the written file goes
through tools/order_check if that is built) and sweep_planes (level 1: bottles_in_crate without
a cut, foliage_cluster with fewer cuts than at level 0).

Checked: report ok, cuts made, both budgets respected and equal to the written chunks; polygon
and vertex counts equal `counts` / `budgets`; every fragment has its source's normal vector and
plane d bit for bit; light normals finite and unit length (float before packing, 10-bit after);
DBL pairs cut alike at shared vertices, never against each other.
"""

import gzip
import json
import math
import os
import subprocess
import sys
import tempfile
from struct import pack

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path[:0] = [os.path.join(REPO, "addon", "dark_bin"), os.path.join(REPO, "core", "python")]
import binreader  # noqa: E402
import bsp_adapter  # noqa: E402
import bsp_encode  # noqa: E402
import darkbsp  # noqa: E402
import testmodel  # noqa: E402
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


def ir_for(name, double_sided=False, path=None):
    """The IR of a model as the exporter makes it (DBL copies included). `path`: a model JSON
    outside tests/models (plain Python converts it with testmodel.to_ir)."""
    if path and not IN_BLENDER:
        with open(path, encoding="utf-8") as f:
            return testmodel.to_ir(json.load(f))
    if IN_BLENDER:
        sys.path[:0] = [os.path.join(REPO, "tests", "blender"), os.path.join(REPO, "addon")]
        import load_model
        from dark_bin import export_bin
        load_model.build_scene(path or os.path.join(REPO, "tests", "models", name + ".json"))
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


def run(name, ir, free_planes=False, cuts=None, sweep_planes=0):
    """`cuts`: the exact cut count expected; None = at least one."""
    tag = f"{name}:"
    res, rep = bsp_adapter.build(ir, strategy="greedy", free_planes=free_planes,
                                 sweep_planes=sweep_planes)
    c, b = rep["counts"], rep["budgets"]
    check(rep["ok"] and rep["strategy_used"] == "greedy" and not rep["errors"],
          f"{tag} built ok with greedy ({[e['code'] for e in rep['errors']]})")
    check(c["cuts"] > 0 if cuts is None else c["cuts"] == cuts,
          f"{tag} cuts {c['cuts']} (expected {'> 0' if cuts is None else cuts})")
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


ORDER_CHECK = os.path.join(REPO, "tools", "order_check", "target", "release",
                           "order_check" + (".exe" if os.name == "nt" else ""))


def order_check(tag, data):
    """tools/order_check on the written file, as tools/order_check/test_roundtrip.py does."""
    if not os.path.exists(ORDER_CHECK):
        print(f"SKIP {tag} order_check not built (cargo build --release in tools/order_check)")
        return
    sys.path.insert(0, os.path.join(REPO, "tools", "order_check"))
    import bin2json
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "model.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(bin2json.convert(data), f)
        p = subprocess.run([ORDER_CHECK, path], capture_output=True, text=True)
    check(p.returncode == 0 and "hard 0" in p.stdout and "structure 0" in p.stdout,
          f"{tag} order_check exit {p.returncode}: {p.stdout.strip().splitlines()[-1:]}")


def free_plane_nodes(res):
    return [i for i, (t, pp) in enumerate(zip(res["node_type"], res["node_plane_poly"]))
            if t == 1 and pp == -1 and any(res["node_plane"][4 * i:4 * i + 3])]


def check_free_nodes(tag, ir, res, m):
    """Each free split node's normal entry lies in its own subobject's range (owner from the
    read-back node_start, not from the encoder) and reads back bit for bit; every subobject
    writes one normal entry per distinct polygon or free-plane normal (added or reused)."""
    nodes = free_plane_nodes(res)
    by_off = {n["offset"]: n for n in m["nodes"]}
    starts = [sub["node_start"] for sub in m["subobjects"]]
    keys = [{pack("<3f", *p["normal"]) for p in sub["polygons"]}
            for sub in bsp_encode.apply_result(ir, res)["subobjects"]]
    poly_keys = sum(map(len, keys))
    bad, owners = [], []
    for i in nodes:
        off, pl = res["node_offset"][i], res["node_plane"][4 * i:4 * i + 4]
        s = max(k for k, st in enumerate(starts) if st <= off)
        sub, n = m["subobjects"][s], by_off[off]
        owners.append(s)
        keys[s].add(pack("<3f", *pl[:3]))
        if not (sub["norm_start"] <= n["norm"] < sub["norm_start"] + sub["norm_num"]
                and pack("<3f", *m["normals"][n["norm"]]) == pack("<3f", *pl[:3])
                and pack("<f", n["d"]) == pack("<f", pl[3])):
            bad.append(i)
    check(not bad, f"{tag} free split nodes (subobjects {owners}) in their own normal range, "
                   f"core's plane read back (bad: {bad})")
    counts = [sub["norm_num"] for sub in m["subobjects"]]
    check(counts == [len(k) for k in keys],
          f"{tag} normal entries per subobject {counts}: distinct polygon normals + "
          f"{sum(map(len, keys)) - poly_keys} added for free planes")
    return nodes, owners


def check_free_planes(ir):
    """bottles_in_crate: 4 cuts without free planes, 0 with (C's numbers, bench/models/README.md),
    then as root + two cloned children (free nodes in every subobject)."""
    sizes = {}
    for free, cuts in ((False, 4), (True, 0)):
        tag = "free_planes:" if free else "no_free_planes:"
        res, rep, m, _ = run(tag[:-1], ir, free_planes=free, cuts=cuts)
        data = bsp_encode.encode(ir, res)
        sizes[free] = len(data)
        nodes, _ = check_free_nodes(tag, ir, res, m)
        check(bool(nodes) == free, f"{tag} {len(nodes)} free-plane split nodes")
        order_check(tag, data)
    print(f"bottles_in_crate bytes: {sizes[False]} without free planes, {sizes[True]} with")

    # malformed planes are refused
    for what, edit in (("non-finite plane", lambda r, i: r["node_plane"].__setitem__(4 * i, math.nan)),
                       ("zero normal on a polygon plane", lambda r, i: (
                           r["node_plane_poly"].__setitem__(i, 0),
                           r["node_plane"].__setitem__(slice(4 * i, 4 * i + 3), [0.0] * 3)))):
        r = {k: list(v) for k, v in res.items()}
        edit(r, nodes[0])
        try:
            bsp_encode.encode(ir, r)
            check(False, f"free_planes: {what} accepted")
        except bsp_encode.EncodeError as e:
            check(True, f"free_planes: {what} refused ({e})")

    root = ir["subobjects"][0]
    for k in (1, 2):
        m4 = [[float(i == j) for j in range(4)] for i in range(4)]
        m4[0][3] = 5.0 * k
        ir["subobjects"].append(dict(root, name=f"bottle{k}", parent=0, matrix=m4,
                                     motion={"type": "rotate", "min": 0.0, "max": 0.0}))
    res, rep, m, _ = run("free_clones", ir, free_planes=True, cuts=0)
    _, owners = check_free_nodes("free_clones:", ir, res, m)
    check(sorted(set(owners)) == [0, 1, 2], f"free_clones: free split nodes in every subobject {owners}")
    order_check("free_clones:", bsp_encode.encode(ir, res))


def check_sweep_planes(bottles):
    """Sweep planes level 1 are encoded like free planes (node_plane_poly -1, non-zero plane)."""
    for name, ir, cuts in (("bottles_in_crate", bottles, 0), ("foliage_cluster", ir_for("foliage_cluster"), None)):
        tag = f"sweep1_{name}"
        base = bsp_adapter.build(ir, strategy="greedy")[1]["counts"]["cuts"]
        res, rep, m, _ = run(tag, ir, cuts=cuts, sweep_planes=1)
        nodes, _ = check_free_nodes(tag + ":", ir, res, m)
        check(bool(nodes) and rep["counts"]["cuts"] < base,
              f"{tag}: {len(nodes)} plane nodes, cuts {rep['counts']['cuts']} < {base} at level 0")
        order_check(tag + ":", bsp_encode.encode(ir, res))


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

    bottles = os.path.join(REPO, "bench", "models", "bottles_in_crate.json")
    check_free_planes(ir_for("bottles_in_crate", path=bottles))
    check_sweep_planes(ir_for("bottles_in_crate", path=bottles))

    print(f"test_greedy ({where}): {len(failures)} failed")
    if failures:
        raise SystemExit(1)


main()
