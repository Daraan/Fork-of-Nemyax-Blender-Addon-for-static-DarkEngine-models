"""Undo BSP cuts, against the core's own record of which piece came from which face:

    python tests/wrapper/test_unsplit.py        # needs the native darkbsp (core/build_wheel.sh)

Every model of bench/models and tests/models (without big_*) is built with the core, written to a
.bin, read back and joined again. Variants: as it is, rotated, triangulated, each quad cut into 4,
all faces double-sided; core settings: greedy, free and sweep planes, relaxed.
A face is "back" if its corners return bit for bit (position, UV, light normal), and "wrong" if
another face has swallowed all its pieces. The few known wrong ones are cuts through two existing
corners (docs/plans/bin-import.md, section 3); their numbers are fixed below.
Also: the writer keeps cut vertices behind the original ones (unsplit relies on it), files without
a tree stay as they are, and the loose rule brings a file with a foreign vertex order back.
"""

import copy
import glob
import gzip
import json
import math
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path[:0] = [os.path.join(REPO, "addon", "dark_bin"), os.path.join(REPO, "core", "python")]
import binreader  # noqa: E402
import bsp_adapter  # noqa: E402
import bsp_encode  # noqa: E402
import darkbsp  # noqa: E402
import testmodel  # noqa: E402
import unsplit  # noqa: E402
import writer  # noqa: E402

f32 = writer._f32
failures = []


def check(cond, msg):
    if not cond:
        print("FAIL " + msg)
        failures.append(msg)


def renormal(ir):
    for s in ir["subobjects"]:
        for p in s["polygons"]:
            p["normal"] = [f32(c) for c in testmodel.face_normal([s["vertices"][v] for v in p["v"]])]
    return ir


def rotated(ir):
    ca, sa, cb, sb = math.cos(0.7), math.sin(0.7), math.cos(0.4), math.sin(0.4)

    def turn(v):
        x, y = ca * v[0] - sa * v[1], sa * v[0] + ca * v[1]
        return [f32(x), f32(cb * y - sb * v[2]), f32(sb * y + cb * v[2])]
    for s in ir["subobjects"]:
        s["vertices"], s["normals"] = [turn(v) for v in s["vertices"]], [turn(v) for v in s["normals"]]
    return renormal(ir)


def triangulated(ir):
    for s in ir["subobjects"]:
        s["polygons"] = [{"v": [p["v"][i] for i in t], "uv": [p["uv"][i] for i in t], "mat": p["mat"]}
                         for p in s["polygons"] for t in ((0, k, k + 1) for k in range(1, len(p["v"]) - 1))]
    return renormal(ir)


def quartered(ir):
    """Each quad becomes 2 x 2 quads: flat neighbours with fitting UVs, the hardest case."""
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
            out += [{"v": [v[i], m[i], c, m[i - 1]], "uv": [uv[i], muv[i], cuv, muv[i - 1]],
                     "mat": p["mat"]} for i in range(4)]
        s["polygons"] = out
    return renormal(ir)


def double_sided(ir):
    for m in ir["materials"]:
        m["double_sided"] = True
    return writer.double_sided(ir)[0]


PLAIN = {"greedy": {}, "sweep": {"free_planes": True, "sweep_planes": 2},
         "relaxed": {"relaxed": {"cut_rule": 1.0, "min_part": 0.0}}}
GREEDY = {"greedy": {}}
# variant: (function, core settings, wrong joins known, faces not back known)
VARIANTS = {"as is": (lambda ir: ir, PLAIN, 0, 0),
            "rotated": (rotated, GREEDY, 0, 0),
            "double-sided": (double_sided, GREEDY, 0, 0),
            "triangulated": (triangulated, PLAIN, 2, 4),
            "quartered": (quartered, GREEDY, 2, 4)}


def outline(corners):
    k = min(range(len(corners)), key=lambda i: corners[i:] + corners[:i])
    return tuple(corners[k:] + corners[:k])


def faces(m, polygons):
    """Corner cycles with position, UV and packed light normal."""
    return [outline([(tuple(m["vertices"][v]), tuple(m["uvs"][u]), m["lights"][x][2])
                     for v, u, x in zip(p["verts"], p["uvs"], p["lights"])]) for p in polygons]


def originals(ir):
    """The same for the input faces, taken from a file written without a tree."""
    m = binreader.read_bin(writer.build_bin(ir))
    return faces(m, m["polygons"])


def run(ir, settings):
    result, report = bsp_adapter.build(ir, strategy="greedy", **settings)
    assert report["ok"], report["errors"]
    m = binreader.read_bin(bsp_encode.encode(ir, result))
    source = result["poly_source"]
    first_cut = [s["point_start"] + len({writer.pack("<3f", *v) for v in sub["vertices"]})
                 for s, sub in zip(m["subobjects"], ir["subobjects"])]
    t = time.perf_counter()
    polys, stats = unsplit.undo_cuts(m)
    t = time.perf_counter() - t
    return m, source, first_cut, [p for sub in polys for p in sub], stats, t


def swallowed(source, polygons):
    """Faces none of whose pieces is left as a polygon: another face has taken them all."""
    return len(set(source) - {source[p["index"]] for p in polygons})


def models():
    for path in sorted(glob.glob(os.path.join(REPO, "bench", "models", "*.json"))
                       + glob.glob(os.path.join(REPO, "tests", "models", "*.json"))):
        name = os.path.splitext(os.path.basename(path))[0]
        if not name.startswith("big_"):
            with open(path, encoding="utf-8") as f:
                yield name, testmodel.to_ir(json.load(f))


def test_models():
    irs = list(models())
    check(len(irs) >= 17, "models found")
    for variant, (change, settings, known_wrong, known_missing) in VARIANTS.items():
        for setting, options in settings.items():
            total = dict.fromkeys(("faces", "in_file", "after", "back", "wrong"), 0)
            slowest = 0.0
            for name, ir in irs:
                ir = change(copy.deepcopy(ir))
                want = originals(ir)
                m, source, first_cut, polys, stats, t = run(ir, options)
                where = f"{name}, {variant}, {setting}"
                slowest = max(slowest, t)
                have = {}
                for f in faces(m, polys):
                    have[f] = have.get(f, 0) + 1
                back = 0
                for f in want:
                    if have.get(f):
                        have[f] -= 1
                        back += 1
                wrong = swallowed(source, polys)
                if len(source) == len(want):
                    check(stats["before"] == stats["after"], f"{where}: nothing was cut, nothing may change")
                check(stats["rule"] != "loose", f"{where}: our own file needs the exact rule, got {stats}")
                # the writer's promise: a vertex that is no original corner comes last
                corners = {c[0] for f in want for c in f}
                for s, bound in zip(m["subobjects"], first_cut):
                    head = m["vertices"][s["point_start"]:bound]
                    check(all(tuple(v) in corners for v in head), f"{where}: cut vertex among the originals")
                for k, v in zip(total, (len(want), len(source), len(polys), back, wrong)):
                    total[k] += v
            print(f"{variant:13}{setting:9}{total}  slowest {slowest * 1000:.0f} ms")
            missing = total["faces"] - total["back"]
            check(total["wrong"] <= known_wrong and missing <= known_missing,
                  f"{variant}, {setting}: {total['wrong']} wrong, {missing} not back")


def test_dtrees():
    """The real tree: 849 warped faces. A fixed distance to the split plane is not enough here."""
    with gzip.open(os.path.join(REPO, "tests", "fixtures", "ir", "dtrees_3b_lod.none.json.gz")) as f:
        ir = json.load(f)
    want = sorted(originals(ir))
    m, source, _, polys, stats, t = run(ir, {"relaxed": {"cut_rule": 1.0, "min_part": 0.05}})
    print(f"dtrees_3b_lod, relaxed: {stats}, {t * 1000:.0f} ms")
    check(len(source) > len(want) and sorted(faces(m, polys)) == want, "every DTrees face is back")


def test_loose():
    """Shuffled vertices and materials from 1, as in files of other tools."""
    ir = next(ir for name, ir in models() if name == "foliage_cluster")
    want = originals(ir)
    m, *_ = run(ir, {})
    n = len(m["vertices"])
    new = [(i * 7919 + 13) % n for i in range(n)]
    assert sorted(new) == list(range(n))
    vertices = [None] * n
    for old, k in enumerate(new):
        vertices[k] = m["vertices"][old]
    m["vertices"] = vertices
    for r in m["materials"]:
        r[2] += 1
    for p in m["polygons"]:
        p["data"] += 1
        p["verts"] = [new[v] for v in p["verts"]]
    polys, stats = unsplit.undo_cuts(m)
    have = faces(m, polys[0])
    back = sum(f in have for f in want)
    print(f"shuffled foliage_cluster: {stats}, {back} of {len(want)} back")
    check(stats["rule"] == "loose" and back == len(want), "loose rule brings shuffled foliage back")


def test_crossed_square():
    """A square cut twice, both cuts ending at vertices of its neighbours: four pieces whose joins
    follow from each other in one pass of _leftovers. This raised StopIteration."""
    flat = [[(0, 1, 0), (.2, 2, 0), (-.2, 2, 0)], [(0, -1, 0), (-.2, -2, 0), (.2, -2, 0)],
            [(1, 0, 0), (2, -.2, 0), (2, .2, 0)], [(-1, 0, 0), (-2, .2, 0), (-2, -.2, 0)]]
    cards = [[(0, -1, -1), (0, 1, -1), (0, 1, 1), (0, -1, 1)], [(-1, 0, -1), (1, 0, -1), (1, 0, 1), (-1, 0, 1)]]
    square = [(-1, -1, 0), (1, -1, 0), (1, 1, 0), (-1, 1, 0)]
    quads = flat + cards + [square]
    points = sorted({p for q in quads for p in q})
    ir = next(copy.deepcopy(ir) for name, ir in models() if name == "cube_opaque")
    ir["subobjects"] = ir["subobjects"][:1]
    ir["subobjects"][0].update(
        vertices=[[f32(c) for c in p] for p in points], normals=[[0.0, 0.0, 1.0]] * len(points),
        polygons=[{"v": [points.index(p) for p in q], "uv": [[f32(p[0] + p[2]), f32(p[1])] for p in q], "mat": 0}
                  for q in quads])
    _, source, _, polys, stats, _ = run(renormal(ir), PLAIN["sweep"])
    print(f"crossed square: {stats}")
    check(list(source).count(6) == 4, "the square is in 4 pieces")
    check(len(polys) < len(source) and not swallowed(source, polys), f"crossed square: {stats}")


if darkbsp.BACKEND != "native":
    print("FAIL test_unsplit needs the native darkbsp: bash core/build_wheel.sh")
    sys.exit(1)
test_models()
test_dtrees()
test_loose()
test_crossed_square()
print(f"test_unsplit: {len(failures)} failed")
sys.exit(bool(failures))
