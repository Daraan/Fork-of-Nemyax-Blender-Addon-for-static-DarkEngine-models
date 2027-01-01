"""The merge step of the export (addon/dark_bin/merge_faces.py), level "flat":

    python tests/wrapper/test_merge.py        # needs the native darkbsp (core/build_wheel.sh)

Hand-built cases: what merges and what does not (material, UV, light normal, fold, outline,
corner limit, double-sided, doubled vertices), and that everything else passes through untouched.
Then every model of bench/models and tests/models (without big_*), as it is, triangulated and with
each quad cut into 4 (flat and smooth light normals): the merged model has the same area per material, the tree built from it
passes the core's self-check, no polygon is over the corner limit, the choice between the tree with
and without merging is never the worse one, and "Undo BSP cuts" brings the merged faces back.

Level "folded" (merge_faces.Fold): a roof of two faces at several angles; the place in a node's
list; solids and the repo models, where the folded file taken as triangles must be the plain file
and tools/order_check (if built) must give both the same verdict; a sphere that fits the polygon
limit only folded.
"""

import copy
import glob
import json
import math
import os
import re
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path[:0] = [os.path.join(REPO, "addon", "dark_bin"), os.path.join(REPO, "core", "python"),
                os.path.join(REPO, "tools", "order_check")]
sys.path.append(os.path.join(REPO, "tools", "nonplanar"))  # last: it has a merge.py of its own
import bin2json  # noqa: E402
import bin_to_ir  # noqa: E402
import binreader  # noqa: E402
import bsp_adapter  # noqa: E402
import darkbsp  # noqa: E402
import merge_faces  # noqa: E402
import solids  # noqa: E402
import testmodel  # noqa: E402
import unsplit  # noqa: E402
import writer  # noqa: E402

f32 = writer._f32
failures = []


def check(cond, msg):
    if not cond:
        print("FAIL " + msg)
        failures.append(msg)


def model(verts, polys, mats=None, uv=None, materials=1):
    """IR of one subobject. polys: vertex index lists. UV: x / 4, y / 4 unless given per corner."""
    uv = uv or [[[verts[i][0] / 4, verts[i][1] / 4] for i in p] for p in polys]
    return testmodel.to_ir({
        "materials": [{"name": f"m{i}", "transparent": False, "alpha": 1.0} for i in range(materials)],
        "subobjects": [{
            "name": "a", "parent": None, "matrix": [[float(i == j) for j in range(4)] for i in range(4)],
            "motion": {"type": "none", "min": 0.0, "max": 0.0}, "vhots": [],
            "vertices": [[float(c) for c in v] for v in verts],
            "polygons": [{"v": list(p), "mat": mats[i] if mats else 0, "uv": uv[i]}
                         for i, p in enumerate(polys)]}]})


def polys(ir, sub=0):
    return ir["subobjects"][sub]["polygons"]


def cycle(p):
    """Corner list from its smallest vertex on: equal for the same outline and direction."""
    v = p["v"]
    k = v.index(min(v))
    return v[k:] + v[:k]


def area(ir):
    """Area per (subobject, material), each face measured along its own normal."""
    out = {}
    for s, sub in enumerate(ir["subobjects"]):
        for p in sub["polygons"]:
            pts = [sub["vertices"][i] for i in p["v"]]
            a = 0.0
            for q, r in zip(pts[1:], pts[2:]):
                e, g = [q[k] - pts[0][k] for k in range(3)], [r[k] - pts[0][k] for k in range(3)]
                c = (e[1] * g[2] - e[2] * g[1], e[2] * g[0] - e[0] * g[2], e[0] * g[1] - e[1] * g[0])
                a += sum(c[k] * p["normal"][k] for k in range(3)) / 2
            out[s, p["mat"]] = out.get((s, p["mat"]), 0.0) + a
    return out


SQUARE = [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)]
TWO = [[0, 1, 2], [0, 2, 3]]


def test_pair():
    ir = model(SQUARE, TWO)
    before = copy.deepcopy(ir)
    out, src = merge_faces.flat(ir)
    check(ir == before, "the input IR is not changed")
    ps = polys(out)
    check(len(ps) == 1 and cycle(ps[0]) == [0, 1, 2, 3], f"two triangles become the quad: {ps}")
    check(src == [[0, 1]], f"sources {src}")
    p = ps[0]
    check(p["uv"] == [[SQUARE[i][0] / 4, 1.0 - SQUARE[i][1] / 4] for i in p["v"]], "UV per corner kept")
    check(p["ln"] == [[0.0, 0.0, 1.0]] * 4 and p["normal"] == polys(ir)[0]["normal"] and p["mat"] == 0,
          "light normals written per corner, normal and material of the first part")
    check(out["subobjects"][0]["vertices"] is ir["subobjects"][0]["vertices"], "vertices untouched")
    check(merge_faces.MAX_CORNERS == 27, "corner limit 27")


def test_refused():
    """Each change to the pair must stop the merge, and then the IR comes back as it was."""
    def same(name, ir, **kw):
        out, src = merge_faces.flat(ir, **kw)
        check(out is ir and src == [[i] for i in range(len(polys(ir)))], f"no merge: {name}")

    same("two materials", model(SQUARE, TWO, mats=[0, 1], materials=2))
    seam = [[[0, 0], [.25, 0], [.25, .25]], [[.5, 0], [.75, .25], [.5, .25]]]
    same("UV seam", model(SQUARE, TWO, uv=seam))
    bent = [[[0, 0], [.25, 0], [.25, .25]], [[0, 0], [.25, .25], [.1, .25]]]
    same("UV equal on the shared edge but stretched in one part", model(SQUARE, TWO, uv=bent))
    ir = model(SQUARE, TWO)
    polys(ir)[1]["ln"] = [[0.6, 0.0, 0.8], [0.0, 0.0, 1.0], [0.0, 0.0, 1.0]]
    same("light normal differs at a shared corner", ir)
    ir = model(SQUARE, TWO)
    polys(ir)[1]["ln"] = [[0.0, 0.0, 1.0], [0.0, 0.0, 1.0], [0.6, 0.0, 0.8]]
    same("light normal differs at the far corner, and not linearly", ir)
    same("fold", model(SQUARE[:3] + [(0, 1, 0.5)], TWO))
    same("fold of 3e-6, under the core's plane width", model(SQUARE[:3] + [(0, 1, 3e-6)], TWO))
    same("back to back", model(SQUARE, [[0, 1, 2], [2, 1, 0]]))
    same("corner limit", model(SQUARE, TWO), max_corners=3)
    warped = [(0, 0, 0), (1, 0, 0), (1, 1, 0.3), (0, 1, 0), (2, 0, 0)]
    same("a warped face is no part", model(warped, [[0, 1, 2, 3], [1, 4, 2]]))
    dart = [(0, 0, 0), (2, 0, 0), (0.5, 0.5, 0), (0, 2, 0)]
    same("outline not convex", model(dart, [[0, 1, 2], [0, 2, 3]]))


def test_light_rules():
    ir = model(SQUARE[:3] + [(0, 1, 1e-7)], TWO)
    check(len(polys(merge_faces.flat(ir)[0])) == 1, "a fold of float32 rounding size still merges")
    # light normals that are one linear function of the position, but not one value
    ir = model(SQUARE, TWO)
    for p in polys(ir):
        p["ln"] = [[0.05 * SQUARE[i][0], 0.05 * SQUARE[i][1], 1.0] for i in p["v"]]
    check(merge_faces.flat(ir, light="same")[0] is ir, "light 'same': one light normal over the whole face")
    check(len(polys(merge_faces.flat(ir)[0])) == 1, "light 'fit' (the default): a linear change is allowed")
    polys(ir)[1]["ln"][2] = [0.3, 0.0, 1.0]
    check(merge_faces.flat(ir)[0] is ir, "light 'fit': the far corner does not fit")
    check(len(polys(merge_faces.flat(ir, light="corners")[0])) == 1, "light 'corners': shared corners only")


def test_outlines():
    ell = [(0, 0, 0), (1, 0, 0), (2, 0, 0), (0, 1, 0), (1, 1, 0), (2, 1, 0), (0, 2, 0), (1, 2, 0)]
    out, src = merge_faces.flat(model(ell, [[0, 1, 4, 3], [1, 2, 5, 4], [3, 4, 7, 6]]))
    check(sorted(len(p["v"]) for p in polys(out)) == [4, 5] and sorted(map(len, src)) == [1, 2],
          f"L of three squares: two merge, the third would make it concave ({src})")
    V = out["subobjects"][0]["vertices"]
    check(sorted(tuple(V[i]) for i in max(polys(out), key=lambda p: len(p["v"]))["v"])
          == [(0, 0, 0), (0, 1, 0), (1, 1, 0), (2, 0, 0), (2, 1, 0)] and len(V) == 7,
          "the corner in the middle of the long edge goes, the one where the third square ends stays")
    grid = [(x, y, 0) for y in range(4) for x in range(4)]
    quads = [[x + 4 * y, x + 1 + 4 * y, x + 5 + 4 * y, x + 4 + 4 * y] for y in range(3) for x in range(3)]
    ir = model(grid, quads)
    out, src = merge_faces.flat(ir)
    sub = out["subobjects"][0]
    check(len(polys(out)) == 1 and len(polys(out)[0]["v"]) == 4 and src == [list(range(9))],
          f"3 x 3 squares become one square ({src})")
    check(sorted(map(tuple, sub["vertices"])) == [(0, 0, 0), (0, 3, 0), (3, 0, 0), (3, 3, 0)]
          and len(sub["normals"]) == 4, "the 12 vertices no face uses are gone")
    check(area(out) == area(ir), "area kept")
    big = [(x, y, 0) for y in range(9) for x in range(9)]
    out, src = merge_faces.flat(model(big, [[x + 9 * y, x + 1 + 9 * y, x + 10 + 9 * y, x + 9 + 9 * y]
                                            for y in range(8) for x in range(8)]))
    check([len(p["v"]) for p in polys(out)] == [4] and len(out["subobjects"][0]["vertices"]) == 4,
          f"8 x 8 squares become one square, though its outline has 32 corners before the straight ones go ({len(src)})")
    # corners on straight edges of faces that do not merge
    mid = [(0, 0, 0), (1, 0, 0), (1, 1, 0), (1, 2, 0), (0, 2, 0), (2, 0, 0), (2, 2, 0), (2, 1, 0)]
    out, src = merge_faces.flat(model(mid, [[0, 1, 2, 3, 4], [1, 5, 6, 3, 2]], mats=[0, 1], materials=2))
    check([len(p["v"]) for p in polys(out)] == [4, 4] and src == [[0], [1]],
          "a corner in the middle of an edge goes from both faces that have it")
    same = model(mid, [[0, 1, 2, 3, 4], [1, 5, 7, 2], [2, 7, 6, 3]], mats=[0, 1, 1], materials=2)
    seam = copy.deepcopy(same)
    polys(seam)[1]["uv"][3] = [0.9, 0.9]
    polys(seam)[2]["uv"][0] = [0.9, 0.9]
    out, src = merge_faces.flat(seam)
    check(out is seam, "it stays where another face has a real corner there (no face may end inside an edge)")
    out, src = merge_faces.flat(same)
    check([len(p["v"]) for p in polys(out)] == [4, 4] and src == [[0], [1, 2]], f"and goes once those merge ({src})")
    lit = copy.deepcopy(same)
    polys(lit)[0]["ln"] = [[0.0, 0.0, 1.0], [0.0, 0.0, 1.0], [0.6, 0.0, 0.8], [0.0, 0.0, 1.0], [0.0, 0.0, 1.0]]
    out, src = merge_faces.flat(lit)
    check([len(p["v"]) for p in polys(out)] == [5, 5], "it stays if the light normal there is off the line")
    # a slow bend: every corner is close to the line through its neighbours, the whole edge is not
    sag = [(x, -2e-6 * x * (10 - x), 0) for x in range(11)] + [(10, 10, 0), (0, 10, 0)]
    ir = model(sag, [list(range(13))])
    out, _ = merge_faces.flat(ir)
    left = len(polys(out)[0]["v"])
    check(4 < left < 13, f"corners of a slow bend are not all removed ({left} of 13 left)")
    check(all(abs(a - b) < 2e-4 for a, b in zip(area(out).values(), area(ir).values())), "and the area stays")


def test_corner_limit():
    n = 40
    ring = [(math.cos(2 * math.pi * i / n), math.sin(2 * math.pi * i / n), 0) for i in range(n)]
    ir = model(ring, [[0, i, i + 1] for i in range(1, n - 1)])
    for cap in (24, 27):
        out, src = merge_faces.flat(ir, max_corners=cap)
        sizes = sorted(len(p["v"]) for p in polys(out))
        check(max(sizes) == cap and len(sizes) == 2, f"40-gon, limit {cap}: {sizes}")
        check(all(abs(a - b) < 1e-12 for a, b in zip(area(out).values(), area(ir).values())), "area kept")
        check(sorted(i for s in src for i in s) == list(range(n - 2)), "every face in one group")


def test_double_sided():
    ir = model(SQUARE, TWO)
    ir["materials"][0]["double_sided"] = True
    ir, _ = writer.double_sided(ir)
    out, src = merge_faces.flat(ir)
    ps = polys(out)
    check(len(ps) == 2 and src == [[0, 2], [1, 3]], f"a double-sided card: front and back each merge ({src})")
    check(cycle(ps[0]) == [0, 1, 2, 3] and cycle(ps[1]) == [0, 3, 2, 1]
          and ps[1]["normal"] == [0.0, 0.0, -1.0] and ps[1]["ln"] == [[0.0, 0.0, -1.0]] * 4, "the back faces back")


def test_passes_through():
    # doubled vertices (one per face, as from two Blender objects), and a face that cannot take part
    verts = SQUARE[:3] + [(5, 5, 5), (5, 5, 5), (6, 5, 5)] + [SQUARE[0], SQUARE[2], SQUARE[3]]
    ir = model(verts, [[0, 1, 2], [3, 4, 5], [6, 7, 8]], uv=[[[0, 0]] * 3] * 3)
    odd = polys(ir)[1]
    out, src = merge_faces.flat(ir)
    ps = polys(out)
    check(len(ps) == 2 and src == [[0, 2], [1]], f"doubled vertices merge by position ({src})")
    check(ps[1] is odd, "a face with two corners at one place is passed through as it is")
    check(sorted(ps[0]["v"]) == [0, 1, 2, 8], f"original vertex indices are kept ({ps[0]['v']})")
    two = model(SQUARE, TWO)
    two["subobjects"].append(dict(copy.deepcopy(two["subobjects"][0]), name="b", parent=0))
    two["subobjects"][1]["polygons"].pop()
    out, src = merge_faces.flat(two)
    check(src == [[0, 1], [2]] and polys(out, 1) is polys(two, 1), f"polygon ids run over the subobjects ({src})")


def test_report_ids():
    report = {"errors": [{"code": "X", "polys": [1]}], "warnings": [{"code": "Y", "polys": [0, 1]}, {"code": "Z"}]}
    merge_faces.to_input_ids(report, [[0, 3], [1, 2, 4]])
    check(report["errors"][0]["polys"] == [1, 2, 4] and report["warnings"][0]["polys"] == [0, 3, 1, 2, 4],
          "polygon ids of a report are turned back into those before merging")


def test_choice():
    def cand(data, steps, faces):
        return (None, {"counts": {"polys_out": faces}}, data, None, [{}] * steps)

    check(merge_faces.key(cand(b"x" * 9, 0, 5)) < merge_faces.key(cand(None, 0, 1)), "a written file beats none")
    check(merge_faces.key(cand(b"x" * 9, 0, 5)) < merge_faces.key(cand(b"x", 1, 1)), "then the exact order beats a relaxed one")
    loose, band = cand(b"x", 1, 1), cand(b"x", 1, 1)
    loose[1]["warnings"] = [{"code": "ORDER_RELAXED", "pairs": 3}]
    band[1]["self_check"] = {"epsilon_band": 2}
    check(merge_faces.key(cand(b"x" * 9, 1, 5)) < merge_faces.key(loose), "then fewer pairs a relaxed order may draw wrong")
    check(merge_faces.key(cand(b"x" * 9, 1, 5)) < merge_faces.key(band) < merge_faces.key(loose),
          "then fewer pairs placed only within the plane width")
    check(merge_faces.key(cand(b"x" * 9, 1, 4)) < merge_faces.key(cand(b"x", 1, 5)), "then fewer faces")
    check(merge_faces.key(cand(b"x", 1, 4)) < merge_faces.key(cand(b"xx", 1, 4)), "then the smaller file")
    grazed, more = cand(b"x", 0, 4), cand(b"x", 0, 4)
    grazed[1]["graze"] = more[1]["graze"] = 0.001
    more[1]["warnings"] = [{"code": "ORDER_GRAZED", "pairs": 2}]
    wider = cand(b"x", 0, 4)
    wider[1]["graze"] = 0.002
    check(merge_faces.key(cand(b"x" * 9, 0, 5)) < merge_faces.key(grazed) < merge_faces.key(more)
          < merge_faces.key(wider) < merge_faces.key(cand(b"x", 1, 4)),
          "exact order, then the smaller overhang, then fewer pairs it may draw wrong, then relaxed")
    seen, clean = cand(b"x", 0, 4), cand(b"x" * 9, 0, 5)
    seen[1]["visible"], clean[1]["visible"] = {"wrong": 6.0}, {"wrong": 1.21}
    check(merge_faces.key(clean) < merge_faces.key(seen), "the order by what is seen: less wrong beats fewer faces")
    seen[1]["visible"] = {"wrong": 1.24}
    check(merge_faces.key(seen) < merge_faces.key(clean), "but not by less than the report shows")
    # Automatic (BSP tree) on two shapes of one model: one ended with an overhang, one in the order by what is seen
    grazed[1]["rating"], seen[1]["visible"] = {"wrong": 1.5}, {"wrong": 0.6}
    check(merge_faces.key(seen) < merge_faces.key(grazed), "less of the picture wrong beats an overhang")
    seen[1]["visible"] = {"wrong": 2.1}
    check(merge_faces.key(grazed) < merge_faces.key(seen), "and the other way round")
    unchecked = cand(b"x", 0, 4)
    unchecked[1]["self_check"] = None
    check(merge_faces.key(unchecked) == merge_faces.key(cand(b"x", 0, 4)), "a report without a self-check (strategy none)")
    res = {"poly_source": [0, 1, 1], "poly_loop_start": [0, 28, 31, 59]}
    check(merge_faces.over_limit(res, [[0], [1, 2]]) == [2], "a piece of a merged face over 27 corners is found")
    check(merge_faces.over_limit(res, [[0], [1]]) == [], "faces of the model itself are not judged")


# --- with the core -----------------------------------------------------------------------------

def triangulated(ir):
    for s in ir["subobjects"]:
        s["polygons"] = [dict(p, v=[p["v"][i] for i in t], uv=[p["uv"][i] for i in t])
                         for p in s["polygons"] for t in ((0, k, k + 1) for k in range(1, len(p["v"]) - 1))]
    return ir


def shaded(ir, flat=True):
    """As the exporter hands a model over: each face with its own normal (float32), double-sided
    copies in. flat: that normal is the light normal at every corner (Shading: flat); else the
    light normals are those of the vertices (smooth)."""
    for s in ir["subobjects"]:
        for p in s["polygons"]:
            p["normal"] = [f32(c) for c in testmodel.face_normal([s["vertices"][v] for v in p["v"]])]
            if flat:
                p["ln"] = [list(p["normal"])] * len(p["v"])
    return writer.double_sided(ir)[0]


def quartered(ir):
    for s in ir["subobjects"]:
        V, made, out = s["vertices"], {}, []

        def mid(ids):
            key = tuple(sorted(ids))
            if key not in made:
                made[key] = len(V)
                V.append([f32(sum(V[i][a] for i in ids) / len(ids)) for a in range(3)])
                s["normals"].append(s["normals"][ids[0]])
            return made[key]
        for p in s["polygons"]:
            if len(p["v"]) != 4:
                out.append(p)
                continue
            v, uv = p["v"], p["uv"]
            m = [mid((v[i], v[(i + 1) % 4])) for i in range(4)]
            muv = [[f32((a + b) / 2) for a, b in zip(uv[i], uv[(i + 1) % 4])] for i in range(4)]
            c, cuv = mid(tuple(v)), [f32(sum(x[a] for x in uv) / 4) for a in (0, 1)]
            out += [dict(p, v=[v[i], m[i], c, m[i - 1]], uv=[uv[i], muv[i], cuv, muv[i - 1]]) for i in range(4)]
        s["polygons"] = out
    return ir


def models():
    for path in sorted(glob.glob(os.path.join(REPO, "bench", "models", "*.json"))
                       + glob.glob(os.path.join(REPO, "tests", "models", "*.json"))):
        name = os.path.splitext(os.path.basename(path))[0]
        if not name.startswith("big_"):
            with open(path, encoding="utf-8") as f:
                yield name, testmodel.to_ir(json.load(f))


def outline(corners):
    k = min(range(len(corners)), key=lambda i: corners[i:] + corners[:i])
    return tuple(corners[k:] + corners[:k])


def faces(m, polygons):
    return [outline([(tuple(m["vertices"][v]), tuple(m["uvs"][u]), m["lights"][x][2])
                     for v, u, x in zip(p["verts"], p["uvs"], p["lights"])]) for p in polygons]


def warped(report):
    """Input faces the core treats as warped (off their plane by more than the plane width)."""
    return {p for w in report["warnings"] if w["code"] == "OFF_PLANE" for p in w["polys"]}


def test_models():
    irs = list(models())
    check(len(irs) >= 17, "models found")
    args = (None, "greedy", 0.0)
    for variant, change, flat in (("as is", lambda ir: ir, True), ("triangulated", triangulated, True),
                                  ("quartered", quartered, True), ("quartered smooth", quartered, False)):
        total = dict.fromkeys(("faces", "merged", "used", "out plain", "out chosen", "back"), 0)
        for name, ir in irs:
            where = f"{name}, {variant}"
            ir = shaded(change(copy.deepcopy(ir)), flat)
            small, src = merge_faces.flat(ir)
            a, b = area(ir), area(small)
            check(a.keys() == b.keys() and all(abs(a[k] - b[k]) <= 1e-6 * abs(a[k]) for k in a),
                  f"{where}: area per material kept")
            plain = bsp_adapter.fit(ir, *args)
            (m_ir, cand, used), line = merge_faces.better(ir, plain, args)
            check(merge_faces.key(cand) <= merge_faces.key(plain), f"{where}: the choice is never worse")
            check(bool(used) == (cand is not plain) and line.startswith("merge"), f"{where}: {line}")
            total["faces"] += sum(map(len, src))
            total["merged"] += len(src)
            total["used"] += bool(used)
            total["out plain"] += plain[1]["counts"]["polys_out"]
            total["out chosen"] += cand[1]["counts"]["polys_out"]
            if not used:
                continue
            res, report, data = cand[:3]
            sc = report["self_check"]
            check(report["ok"] and not sc["hard"] and not sc["structure"], f"{where}: self-check")
            check(sc["epsilon_band"] <= plain[1]["self_check"]["epsilon_band"],
                  f"{where}: no more pairs that are only placed within the plane width")
            check(warped(report) <= warped(plain[1]) and not merge_faces.over_limit(res, src),
                  f"{where}: no warped face made, none over the corner limit")
            check(set(p for e in report["warnings"] for p in e.get("polys", ())) <= set(range(sum(map(len, src)))),
                  f"{where}: report ids are input ids")
            # Undo BSP cuts brings back the merged faces, not the ones before merging
            m = binreader.read_bin(data)
            back, _ = unsplit.undo_cuts(m)
            have = faces(m, [p for sub in back for p in sub])
            ref = binreader.read_bin(writer.build_bin(m_ir))
            want = faces(ref, ref["polygons"])
            total["back"] += sum(f in have for f in want) - len(want)
        print(f"{variant:17}{total}")
        # smooth: the new vertices have light normals off the line, so their corners stay, and a cut
        # through two of them is a cut through existing corners, which the undo keeps
        # (docs/plans/bin-import.md, section 3)
        known = 4 if variant == "quartered smooth" else 0
        check(-total["back"] <= known, f"{variant}: {-total['back']} merged faces not back after Undo BSP cuts")
        if variant != "as is":
            check(total["used"] >= (14 if known else 19) and total["out chosen"] < total["out plain"],
                  f"{variant}: merging is used")


def test_cube():
    with open(os.path.join(REPO, "tests", "models", "cube_opaque.json"), encoding="utf-8") as f:
        ir = testmodel.to_ir(json.load(f))
    whole = bsp_adapter.fit(shaded(copy.deepcopy(ir)), None, "greedy", 0.0)
    tri, ir = shaded(triangulated(copy.deepcopy(ir))), shaded(ir)
    args = (None, "greedy", 0.0)
    (_, cand, used), line = merge_faces.better(tri, bsp_adapter.fit(tri, *args), args)
    check(used and len(cand[2]) < len(bsp_adapter.fit(tri, *args)[2]), f"triangulated cube: {line}")
    a, b = binreader.summary(binreader.read_bin(cand[2])), binreader.summary(binreader.read_bin(whole[2]))
    check((a["polygons"], a["polygon_bytes"]) == (b["polygons"], b["polygon_bytes"]) == (6, 222),
          f"triangulated cube with merging has the cube's 6 quads ({a['polygons']}, {a['polygon_bytes']})")
    check(line == "merge (flat): 12 faces with 36 corners into 6 with 24", line)
    (_, cand, used), line = merge_faces.better(ir, whole, args)
    check(cand is whole and not used and "nothing" in line, f"cube: {line}")


# --- level "folded" ----------------------------------------------------------------------------

ARGS = (None, "greedy", 0.0)
ORDER_CHECK = os.path.join(REPO, "tools", "order_check", "target", "release",
                           "order_check" + (".exe" if os.name == "nt" else ""))


def roof(angle, **kw):
    """Two quads that meet at a ridge along y; each is turned `angle` degrees from flat."""
    h = math.tan(math.radians(angle))
    verts = [(-1, 0, 0), (0, 0, h), (0, 1, h), (-1, 1, 0), (1, 0, 0), (1, 1, 0)]
    return model(verts, [[0, 1, 2, 3], [1, 4, 5, 2]], **kw)


def read(data):
    m = binreader.read_bin(data)
    return m, [[tuple(m["vertices"][v]) for v in p["verts"]] for p in m["polygons"]]


def off_plane(m, p):
    n = m["normals"][p["norm"]]
    return max(abs(sum(a * b for a, b in zip(n, m["vertices"][v])) + p["d"]) for v in p["verts"])


def tri_area(a, b, c):
    e, g = [b[k] - a[k] for k in range(3)], [c[k] - a[k] for k in range(3)]
    x = (e[1] * g[2] - e[2] * g[1], e[2] * g[0] - e[0] * g[2], e[0] * g[1] - e[1] * g[0])
    return math.sqrt(sum(c * c for c in x)) / 2


def as_parts(where, plain, folded, eps):
    """Every folded polygon of the file, drawn as triangles from its first stored corner, is
    exactly faces of the file without folding: each triangle lies in one of them, and they fill
    it. All other polygons are in both files. Returns the number of folded polygons."""
    m0, p0 = read(plain)
    m1, p1 = read(folded)
    left = {}
    for pts in p0:
        left.setdefault(frozenset(pts), []).append(pts)
    count = 0
    filled = {}
    for p, pts in zip(m1["polygons"], p1):
        same = left.get(frozenset(pts))
        if same:
            same.pop()
            continue
        count += 1
        for b, c in zip(pts[1:], pts[2:]):
            home = [k for k in left if left[k] and {pts[0], b, c} <= k]
            if len(home) != 1:
                check(False, f"{where}: a triangle of a folded polygon lies in {len(home)} faces of the plain file")
                return count
            filled[home[0]] = filled.get(home[0], 0.0) + tri_area(pts[0], b, c)
    for k, got in filled.items():
        pts = left[k].pop()
        want = sum(tri_area(pts[0], b, c) for b, c in zip(pts[1:], pts[2:]))
        check(abs(got - want) <= 1e-6 * want + eps * eps, f"{where}: a part is filled {got} of {want}")
    check(not any(left.values()), f"{where}: {sum(map(len, left.values()))} faces of the plain file are in no polygon")
    return count


def per_triangle(data, eps):
    """order_check model of a file with every polygon that is off its plane replaced, in its
    place in the lists, by its triangles from the first stored corner."""
    m = binreader.read_bin(data)
    j = bin2json.convert(data)
    V, into = j["vertices"], {}
    for k, p in enumerate(m["polygons"]):
        if off_plane(m, p) <= eps:
            continue
        v, stored = p["verts"], m["normals"][p["norm"]]
        into[k] = []
        for b, c in zip(v[1:], v[2:]):
            e, g = [V[b][i] - V[v[0]][i] for i in range(3)], [V[c][i] - V[v[0]][i] for i in range(3)]
            n = [e[1] * g[2] - e[2] * g[1], e[2] * g[0] - e[0] * g[2], e[0] * g[1] - e[1] * g[0]]
            size = math.sqrt(sum(x * x for x in n)) * (1 if sum(x * y for x, y in zip(n, stored)) > 0 else -1)
            n = [x / size for x in n]
            d = -sum(x * y for x, y in zip(n, V[v[0]])) * j["poly_d_sign"]
            tri = {"verts": [v[0], b, c], "plane": [*n, d], "translucent": True}
            if into[k]:
                into[k].append(len(j["polygons"]))
                j["polygons"].append(tri)
            else:  # the first triangle takes the polygon's number: none may be left in no list
                into[k].append(k)
                j["polygons"][k] = tri
    for n in j["nodes"]:
        if "list" in n:
            n["before"] = sum(len(into.get(k, [k])) for k in n["list"][:n["before"]])
            n["list"] = [t for k in n["list"] for t in into.get(k, [k])]
    return j


def verdict(j):
    """order_check's summary of a model: {hard, structure, across subobjects}."""
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "model.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(j, f)
        p = subprocess.run([ORDER_CHECK, path], capture_output=True, text=True)
    line = next((ln for ln in p.stdout.splitlines() if " : hard " in ln), "")
    return dict(re.findall(r"(hard|structure|across subobjects) (\d+)", line)) or p.stdout[-200:]


def test_fold_pair():
    for name, ir, angle, want in (
            ("10 degrees", roof(10), 12, 1), ("20 degrees", roof(20), 12, 2), ("20, limit 25", roof(20), 25, 1),
            ("two materials", roof(10, mats=[0, 1], materials=2), 12, 2),
            ("UV seam", roof(10, uv=[[[0, 0], [1, 0], [1, 1], [0, 1]]] * 2), 12, 2)):
        ir = writer.double_sided(ir)[0]
        plain = bsp_adapter.fit(ir, *ARGS)
        fold = merge_faces.Fold(angle)
        cand = bsp_adapter.fit(ir, *ARGS, fold=fold)
        m, pts = read(cand[2])
        check(len(pts) == want and cand[1]["ok"], f"roof, {name}: {len(pts)} polygons, expected {want}")
        check(cand[1]["counts"].get("polys_written") == want and cand[1]["fold"].startswith("fold ("), cand[1].get("fold"))
        if want == 2:
            check(cand[2] == plain[2] and "nothing to fold" in cand[1]["fold"], f"roof, {name}: the file is the plain one")
        else:
            check(len(pts[0]) == 6 and pts[0][0][0] == 0.0, f"roof, {name}: 6 corners, a ridge corner stored first")
            check(as_parts(f"roof, {name}", plain[2], cand[2], 1e-5) == 1 and "2 faces into 1" in cand[1]["fold"],
                  cand[1]["fold"])
    flat = roof(10)
    for p in polys(flat):
        p["ln"] = [list(p["normal"])] * 4
    check(len(read(bsp_adapter.fit(flat, *ARGS, fold=merge_faces.Fold())[2])[1]) == 2,
          "roof with flat shading: the light normals differ at the ridge, no fold")


def test_fold_order_rule():
    """Faces A and B of a roof and a card C under B, which B can hide. In the list A, C, B the
    fold would draw B before C: refused. In A, B, C nothing passes C."""
    ir = roof(10)
    sub = ir["subobjects"][0]
    sub["vertices"] += [[0.5, 0.2, -1.0], [0.5, 0.8, -1.0], [0.5, 0.8, -0.3], [0.5, 0.2, -0.3]]
    sub["normals"] += [[1.0, 0.0, 0.0]] * 4
    sub["polygons"].insert(1, {"v": [6, 7, 8, 9], "mat": 0, "uv": [[0, 0], [1, 0], [1, 1], [0, 1]],
                               "normal": [1.0, 0.0, 0.0]})
    for p in sub["polygons"]:
        p["ln"] = [sub["normals"][v] for v in p["v"]]
    for order, want in (([0, 1, 2], [0, 1, 2]), ([0, 2, 1], [0, 1]), ([1, 0, 2], [1, 0]), ([2, 1, 0], [2, 1, 0])):
        res = {"node_type": [4, 0], "node_a": [0, 0], "node_list_start": [0, 0, 3], "node_list": order,
               "node_before": [0, 0], "node_offset": [0, 3], "poly_offset": [0, 37, 74]}
        out, new = merge_faces.Fold()(ir, res)
        check(new["node_list"] == want, f"list {order}: {new['node_list']}, expected {want}")
        if len(want) == 2:
            check([len(p["v"]) for p in polys(out)] == [6, 4] and new["poly_offset"] == [0, 49]
                  and new["node_offset"] == [0, 3] and new["node_list_start"] == [0, 0, 2],
                  f"list {order}: polygons and offsets follow")
    res = {"node_type": [4, 1, 0, 0], "node_a": [0, 2, 0, 0], "node_list_start": [0, 0, 3, 3, 3], "node_list": [0, 1, 2],
           "node_before": [1, 1, 0, 0], "node_offset": [0, 3, 40, 59], "poly_offset": [0, 37, 74]}
    ir2 = copy.deepcopy(ir)
    del ir2["subobjects"][0]["polygons"][1]
    ir2["subobjects"][0]["polygons"].insert(0, polys(ir)[1])  # card, roof, roof
    out, new = merge_faces.Fold()(ir2, dict(res, node_list=[1, 0, 2]))
    check(new["node_list"] == [1, 0, 2], "a face before and a face after the children of a node stay apart")
    out, new = merge_faces.Fold()(ir2, dict(res, node_list=[0, 1, 2]))
    check(new["node_list"] == [0, 1] and new["node_before"][1] == 1 and new["node_offset"] == [0, 3, 38, 57],
          f"two faces after the children fold: {new['node_list']}, {new['node_offset']}")


def test_fold_hide_guard():
    """Three triangles around one corner: A flat, B down from it, C up again but still below A.
    A can hide C, so the three may not become one polygon: their order inside it would be fixed.
    Outline, angles and list order would all allow it."""
    verts = [(0, 0, 0), (-2, 1, 0), (-1, 1.2, 0), (0, 1.2, -0.5), (1, 1, -0.2)]
    ir = model(verts, [[0, 4, 3], [0, 3, 2], [0, 2, 1]])  # C, B, A: C is drawn first
    for p in polys(ir):
        p["ln"] = [[0.0, 0.0, 1.0]] * 3
    res = {"node_type": [4, 0], "node_a": [0, 0], "node_list_start": [0, 0, 3], "node_list": [0, 1, 2],
           "node_before": [0, 0], "node_offset": [0, 3], "poly_offset": [0, 31, 62]}
    out, new = merge_faces.Fold(60)(ir, res)
    check(sorted(len(p["v"]) for p in polys(out)) == [3, 4], f"A and C stay apart: {[p['v'] for p in polys(out)]}")
    guard, merge_faces._hides = merge_faces._hides, lambda *a: False
    try:
        out, new = merge_faces.Fold(60)(ir, res)
    finally:
        merge_faces._hides = guard
    check([len(p["v"]) for p in polys(out)] == [5], "without that rule the three would fold into one")


def test_fold_child():
    """A smooth cylinder as a child of a cube: the fold happens in the second block of the
    polygon and node chunks, so every number after it moves."""
    one = [[float(i == j) for j in range(4)] for i in range(4)]
    with open(os.path.join(REPO, "tests", "models", "cube_opaque.json"), encoding="utf-8") as f:
        cube = json.load(f)
    child = dict(solids.cylinder(), name="cyl", parent=0, matrix=[[1.0, 0, 0, 3.0], *one[1:]], vhots=[],
                 motion={"type": "rotate", "min": 0.0, "max": 0.0})
    # another radius: the check below tells faces apart by their corner positions
    twin = {**child, **solids.cylinder(radius=0.8), "name": "cyl2", "matrix": [[1.0, 0, 0, -3.0], *one[1:]]}
    cube["subobjects"] += [child, twin]
    cube["materials"].append(dict(cube["materials"][0], name="cap"))  # the cylinders' caps use material 1
    ir = testmodel.to_ir(cube)
    plain = bsp_adapter.fit(ir, *ARGS)
    cand = bsp_adapter.fit(ir, *ARGS, fold=merge_faces.Fold())
    check(plain[2] and cand[2] and "42 faces into 26" in cand[1]["fold"], f"cube with two cylinders: {cand[1].get('fold')}")
    m = binreader.read_bin(cand[2])
    per_sub, _ = bin_to_ir.subobject_polygons(m)
    check([len(x) for x in per_sub] == [6, 10, 10], f"faces per subobject {[len(x) for x in per_sub]}")
    check(as_parts("cube with two cylinders", plain[2], cand[2], 1e-5) == 16, "16 folded polygons, each exactly its parts")
    if os.path.exists(ORDER_CHECK):
        v0, v1 = verdict(bin2json.convert(plain[2])), verdict(per_triangle(cand[2], 1e-5))
        check(v0 == v1 and isinstance(v1, dict), f"cube with two cylinders: order_check, plain {v0}, folded {v1}")


def solid(make):
    one = [[float(i == j) for j in range(4)] for i in range(4)]
    model = make()
    return testmodel.to_ir({  # a record for every material used (caps: 1)
        "materials": [{"name": "m" if i == 0 else f"m{i}", "transparent": False, "alpha": 1.0}
                      for i in range(1 + max(p["mat"] for p in model["polygons"]))],
        "subobjects": [dict(model, parent=None, matrix=one, motion={"type": "none", "min": 0.0, "max": 0.0},
                            vhots=[])]})


def test_fold_models():
    """Solids and the repo models, smooth light normals. The folded file, taken as triangles, is
    the plain file; the checker gives both the same verdict."""
    items = [(m.func.__name__, solid(m)) for m in solids.ALL] + [(n, writer.double_sided(ir)[0]) for n, ir in models()]
    total, saved = 0, {}
    for name, ir in items:
        for s in ir["subobjects"]:
            for p in s["polygons"]:
                p["normal"] = [f32(c) for c in p["normal"]]
        plain = bsp_adapter.fit(ir, *ARGS)
        cand = bsp_adapter.fit(ir, *ARGS, fold=merge_faces.Fold())
        check(plain[2] and cand[2] and len(cand[4]) <= len(plain[4]), f"{name}: written")
        m, pts = read(cand[2])
        eps = 1e-5 * max(math.dist(a, b) for p in pts for a in p for b in pts[0])
        count = as_parts(name, plain[2], cand[2], eps)
        total += count
        a, b = binreader.summary(binreader.read_bin(plain[2])), binreader.summary(m)
        saved[name] = round(100 * (1 - b["polygon_bytes"] / a["polygon_bytes"]))
        check(max(map(len, pts)) <= merge_faces.MAX_CORNERS or not count, f"{name}: corner limit")
        check((count == 0) == (cand[2] == plain[2]) and len(cand[2]) <= len(plain[2])
              and b["node_bytes"] <= a["node_bytes"], f"{name}: never larger, and the same file if nothing folds")
        check(cand[1]["counts"]["polys_written"] == len(pts), f"{name}: faces counted from the file")
        if count and os.path.exists(ORDER_CHECK):
            v0, v1 = verdict(bin2json.convert(plain[2])), verdict(per_triangle(cand[2], eps))
            check(v0 == v1 and isinstance(v1, dict), f"{name}: order_check, plain {v0}, folded as triangles {v1}")
        if count:  # the importer's undo must cope with folded polygons
            back, stats = unsplit.undo_cuts(m)
            check(stats["after"] <= stats["before"], f"{name}: Undo BSP cuts on the folded file {stats}")
    print(f"folded polygons {total}; polygon bytes saved in %: {saved}")
    if not os.path.exists(ORDER_CHECK):
        print("SKIP order_check not built (cargo build --release in tools/order_check)")
    # the rock gains least: its tree has cuts, and only faces in one list can fold
    check(all(saved[k] >= 15 for k in ("cylinder", "barrel", "uv_sphere")) and saved["rock"] >= 5, "round solids fold")
    check(saved["cube_opaque"] == 0 and saved["beveled_box"] == 0, "boxes do not fold")


def test_fold_rescue():
    """A sphere too big for the polygon limit as it is. Folded, it fits, in the exact order."""
    ir = solid(lambda: solids.uv_sphere(48, 40))
    plain = bsp_adapter.fit(ir, *ARGS)
    check(plain[2] is None and bsp_adapter.size_failed(plain[1]), f"big sphere: too big ({plain[1]['budgets']})")
    cand = bsp_adapter.fit(ir, *ARGS, fold=merge_faces.Fold())
    check(cand[2] is not None and cand[1]["ok"] and not cand[1]["errors"] and cand[4] == [],
          f"big sphere, folded: written without a relaxed step ({cand[1].get('fold')})")
    if cand[2]:
        s = binreader.summary(binreader.read_bin(cand[2]))
        check(s["polygon_bytes"] <= 65535 and merge_faces.key(cand) < merge_faces.key(plain),
              f"big sphere, folded: {s['polygon_bytes']} polygon bytes")
    args = (None, "greedy", 0.0)
    (_, best, _), line = merge_faces.better(ir, cand, args, merge_faces.Fold())
    check(best is cand and line == "merge (flat): nothing to merge", line)


if darkbsp.BACKEND != "native":
    print("FAIL test_merge needs the native darkbsp: bash core/build_wheel.sh")
    sys.exit(1)
for test in (test_pair, test_refused, test_light_rules, test_outlines, test_corner_limit, test_double_sided,
             test_passes_through, test_report_ids, test_choice, test_models, test_cube,
             test_fold_pair, test_fold_order_rule, test_fold_hide_guard, test_fold_child, test_fold_models,
             test_fold_rescue):
    test()
print(f"test_merge: {len(failures)} failed")
sys.exit(bool(failures))
