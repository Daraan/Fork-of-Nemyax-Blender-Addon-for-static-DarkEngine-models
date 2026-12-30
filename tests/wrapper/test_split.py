"""Split planes set by hand (Material > Dark BIN > BSP split planes, or TRANSP 100), without Blender:

    <python 3.11+> tests/wrapper/test_split.py

Models as tests/models JSON -> testmodel.to_ir -> writer.split_off -> bsp_adapter.build -> bsp_encode ->
binreader. Needs the native core (bash core/build_wheel.sh); order_check is used if it is built.
"""

import json
import math
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path[:0] = [os.path.join(REPO, "addon", "dark_bin"), os.path.join(REPO, "core", "python")]
import binreader  # noqa: E402
import bsp_adapter  # noqa: E402
import bsp_encode  # noqa: E402
import darkbsp  # noqa: E402
import merge_faces  # noqa: E402
import testmodel  # noqa: E402
import writer  # noqa: E402

failures = []


def check(cond, msg):
    print(("PASS " if cond else "FAIL ") + msg)
    if not cond:
        failures.append(msg)


IDENTITY = [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]
STONE = {"name": "stone", "transparent": False, "alpha": 1.0}
GLASS = {"name": "glass", "transparent": True, "alpha": 0.5}
DROP = {"name": "cutter", "transparent": False, "alpha": 1.0, "split": "drop"}
KEEP = {"name": "wall", "transparent": False, "alpha": 1.0, "split": "keep"}
TRANSP100 = {"name": "bspexe", "transparent": False, "alpha": 1.0, "props": {"TRANSP": 100}}

# a floor and a wall beside it: each crosses the other's plane, they do not touch
FLOOR = [(-1, -1, 0), (1, -1, 0), (1, 1, 0), (-1, 1, 0)]
WALL = [(3, 0, -1), (5, 0, -1), (5, 0, 1), (3, 0, 1)]
BETWEEN = [(2, -1, -1), (2, 1, -1), (2, 1, 1), (2, -1, 1)]  # in x = 2
FAR = [(100, -1, -1), (100, 1, -1), (100, 1, 1), (100, -1, 1)]  # in x = 100
# two quads that run through each other
CROSS = [[(-1, 0, -1), (1, 0, -1), (1, 0, 1), (-1, 0, 1)], [(0, -1, -1), (0, 1, -1), (0, 1, 1), (0, -1, 1)]]
DIAGONAL = [(-1, 1, -1), (1, -1, -1), (1, -1, 1), (-1, 1, 1)]  # in x + y = 0, cuts both


def sub(faces, name="root", parent=None, matrix=IDENTITY, vhots=()):
    """faces: (corners, material index); every face gets its own vertices."""
    vertices, polygons = [], []
    for corners, mat in faces:
        polygons.append({"v": [len(vertices) + i for i in range(len(corners))], "mat": mat,
                         "uv": [[0, 0], [1, 0], [1, 1], [0, 1]][:len(corners)]})
        vertices += [list(map(float, c)) for c in corners]
    return {"name": name, "parent": parent, "matrix": matrix, "motion": {"type": "none", "min": 0, "max": 0},
            "vhots": list(vhots), "vertices": vertices, "polygons": polygons}


def model(materials, *subs):
    return {"materials": materials, "subobjects": list(subs)}


def to_ir(m):
    ir, _ = writer.split_off(testmodel.to_ir(m))
    return writer.double_sided(ir)[0]


def build(ir, **kw):
    """(report, the written file read back, its bytes)"""
    res, report = bsp_adapter.build(ir, strategy=kw.pop("strategy", "greedy"), **kw)
    check(report["ok"], f"  built ok ({[e['code'] for e in report['errors']]})")
    data = bsp_encode.encode(ir, res)
    return report, binreader.read_bin(data), data


def split_nodes(m):
    """(normal, d) of the split nodes with a plane."""
    return [(tuple(m["normals"][n["norm"]]), n["d"]) for n in m["nodes"] if n["type"] == 1]


ORDER_CHECK = os.path.join(REPO, "tools", "order_check", "target", "release",
                           "order_check" + (".exe" if os.name == "nt" else ""))


def order_ok(tag, data):
    if not os.path.exists(ORDER_CHECK):
        print(f"SKIP {tag} order_check not built")
        return
    sys.path.insert(0, os.path.join(REPO, "tools", "order_check"))
    import bin2json
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "model.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(bin2json.convert(data), f)
        p = subprocess.run([ORDER_CHECK, path], capture_output=True, text=True)
    check(p.returncode == 0, f"{tag} order_check: {p.stdout.strip().splitlines()[-1] if p.stdout else p.stderr[-200:]}")


def check_split_off():
    print("-- writer.split_off")
    ir = testmodel.to_ir(model([STONE], sub([(FLOOR, 0), (WALL, 0)])))
    out, ids = writer.split_off(ir, [7, 8])
    check(out is ir and ids == [7, 8], "no drop material: the IR and ids are untouched")

    ir = testmodel.to_ir(model([STONE, DROP, GLASS], sub([(FLOOR, 0), (BETWEEN, 1), (WALL, 2)])))
    out, ids = writer.split_off(ir, ["floor", "helper", "wall"])
    s = out["subobjects"][0]
    check([m["name"] for m in out["materials"]] == ["stone", "glass"], "the drop material is gone")
    check([p["mat"] for p in s["polygons"]] == [0, 1] and ids == ["floor", "wall"], "its faces are gone, the rest renumbered")
    check(len(s["vertices"]) == len(s["normals"]) == 8 and all(v[0] != 2 for v in s["vertices"])
          and all(max(p["v"]) < 8 for p in s["polygons"]), "and their vertices")
    check(len(s["split_planes"]) == 1 and s["split_planes"][0] in ([1.0, 0.0, 0.0, -2.0], [-1.0, 0.0, 0.0, 2.0]),
          f"the face leaves its plane: {s['split_planes']}")
    check(out["split"] == {"dropped": 1, "degenerate": 0, "helpers": []}, f"counted: {out['split']}")

    sliver = [(2, 0, 0), (2, 0, 1), (2, 0, 2)]
    out, _ = writer.split_off(testmodel.to_ir(model([STONE, DROP], sub([(FLOOR, 0), (sliver, 1)]))))
    check(out["subobjects"][0]["split_planes"] == [] and out["split"]["degenerate"] == 1, "a face without area gives no plane")

    # a child of drop faces only: no moving part, its plane goes into the parent's space
    moved = [[1, 0, 0, 5], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]
    ir = testmodel.to_ir(model([STONE, DROP], sub([(FLOOR, 0)]), sub([(BETWEEN, 1)], "helper", 0, moved),
                               sub([(WALL, 0)], "@s01lid", 0, moved)))
    out, _ = writer.split_off(ir)
    check([s["name"] for s in out["subobjects"]] == ["root", "@s01lid"] and out["subobjects"][1]["parent"] == 0,
          "a helper object is no subobject")
    check(out["subobjects"][0]["split_planes"] in ([[1.0, 0.0, 0.0, -7.0]], [[-1.0, 0.0, 0.0, 7.0]]),
          f"its plane in the parent's space: {out['subobjects'][0]['split_planes']}")
    check(out["split"]["helpers"] == ["helper"], "it is named")

    # a helper below a helper, below a moving part
    ir = testmodel.to_ir(model([STONE, DROP], sub([(FLOOR, 0)]), sub([(WALL, 0)], "@s01lid", 0, moved),
                               sub([(BETWEEN, 1)], "helper", 1, moved), sub([(BETWEEN, 1)], "helper2", 2, moved)))
    out, _ = writer.split_off(ir)
    planes = sorted(abs(p[3]) for p in out["subobjects"][1]["split_planes"])
    check(len(out["subobjects"]) == 2 and planes == [7.0, 12.0] and out["subobjects"][0].get("split_planes", []) == [],
          f"helpers below a moving part: their planes go to it, in its space ({planes})")

    for name, m, word in (
            ("all faces dropped", model([DROP], sub([(BETWEEN, 0)])), "every face"),
            ("a helper that carries a part", model([STONE, DROP], sub([(FLOOR, 0)]), sub([(BETWEEN, 1)], "helper", 0),
                                                   sub([(WALL, 0)], "part", 1)), "helper"),
            ("a helper with a VHot", model([STONE, DROP], sub([(FLOOR, 0)]),
                                           sub([(BETWEEN, 1)], "helper", 0, vhots=[{"id": 1, "pos": [0, 0, 0]}])), "helper"),
            ("a root of drop faces with a part", model([STONE, DROP], sub([(BETWEEN, 1)]), sub([(WALL, 0)], "part", 0)), "root")):
        try:
            writer.split_off(testmodel.to_ir(m))
            check(False, f"{name}: refused")
        except writer.SplitError as e:
            check(word in str(e), f"{name}: refused ({e})")


def check_not_anywhere():
    print("-- dropped faces are nowhere in the file")
    far = dict(DROP, name="elsewhere")
    with_helpers = model([STONE, DROP, far], sub([(FLOOR, 0), (BETWEEN, 1), (WALL, 0), (FAR, 2)]))
    without = model([STONE], sub([(FLOOR, 0), (WALL, 0)]))
    check(writer.build_bin(to_ir(with_helpers)) == writer.build_bin(to_ir(without)),
          "unsorted, the file is the one without the helper faces (bounding box included)")
    for name, extra in (("double-sided drop material", dict(DROP, props={"DBL": 1})), ("TRANSP 100", TRANSP100)):
        m = model([STONE, extra], sub([(FLOOR, 0), (BETWEEN, 1), (WALL, 0)]))
        check(writer.build_bin(to_ir(m)) == writer.build_bin(to_ir(without)), f"{name}: the same")


def check_tree():
    print("-- the tree")
    plain_report, plain, plain_bytes = build(to_ir(model([STONE], sub([(FLOOR, 0), (WALL, 0)]))))
    check(plain_report["counts"]["cuts"] == 1 and "split_planes" not in plain_report and "split" not in plain_report,
          "without a helper: one cut, no split keys in the report")
    for name, helper, written in (("drop", DROP, 2), ("keep", KEEP, 3), ("TRANSP 100", TRANSP100, 2)):
        ir = to_ir(model([STONE, helper], sub([(FLOOR, 0), (BETWEEN, 1), (WALL, 0)])))
        report, m, data = build(ir)
        s = binreader.summary(m)
        check(report["counts"]["cuts"] == 0 and s["polygons"] == written and s["materials"] == 1 + (written == 3)
              and s["unreferenced_polygons"] == 0, f"{name}: no cut, {written} polygons written")
        check([(tuple(map(abs, n)), abs(d)) for n, d in split_nodes(m)] == [((1.0, 0.0, 0.0), 2.0)],
              f"{name}: the tree splits at x = 2: {split_nodes(m)}")
        check(report["split_planes"] == {"given": 1, "used": 1, "cuts": 0, "idle": [], "idle_from": []},
              f"{name}: {report.get('split_planes')}")
        check((len(data) < len(plain_bytes)) == (written == 2), f"{name}: the file {len(data)} against {len(plain_bytes)}")
        order_ok(name, data)

    # DBL on a kept helper: both sides give the same plane
    both = dict(KEEP, props={"DBL": 1})
    report, m, data = build(to_ir(model([STONE, both], sub([(FLOOR, 0), (BETWEEN, 1), (WALL, 0)]))))
    check((report["split_planes"]["given"], report["split_planes"]["used"]) == (1, 1)
          and binreader.summary(m)["polygons"] == 4,
          "a double-sided kept face: one plane, both sides written")
    order_ok("keep DBL", data)

    # two helpers, one of them in front of nothing
    report, m, data = build(to_ir(model([STONE, DROP], sub([(FLOOR, 0), (BETWEEN, 1), (FAR, 1), (WALL, 0)]))))
    check((report["split_planes"]["given"], report["split_planes"]["used"]) == (2, 1)
          and report["split_planes"]["idle_from"] == ["material cutter"], f"one plane without effect, named: {report['split_planes']}")

    # a plane that costs cuts is taken all the same
    for effort in ("greedy", "auto"):
        ir = to_ir(model([STONE, DROP], sub([(CROSS[0], 0), (CROSS[1], 0), (DIAGONAL, 1)])))
        report, m, data = build(ir, strategy=effort, free_planes=True, sweep_planes=1)
        check((report["split_planes"]["used"], report["split_planes"]["cuts"], report["counts"]["cuts"]) == (1, 2, 2),
              f"{effort}: the diagonal helper is used, 2 cuts instead of 1: {report['split_planes']}")
        order_ok(f"diagonal {effort}", data)

    # only see-through faces: the solid ones are not ordered, the plane is for the glass
    ir = to_ir(model([STONE, DROP, GLASS], sub([(FLOOR, 2), (BETWEEN, 1), (WALL, 2)])))
    report, m, data = build(ir, mode="partial")
    check(report["split_planes"]["used"] == 1 and report["counts"]["cuts"] == 0, "Only see-through faces: used for the glass")

    # Leave out hidden faces: a helper is no solid and hides nothing
    ir = dict(to_ir(model([STONE, DROP], sub([(FLOOR, 0), (BETWEEN, 1), (WALL, 0)]))), leave_out_hidden=True)
    report, m, _ = build(ir)
    check(binreader.summary(m)["polygons"] == 2 and report["split_planes"]["used"] == 1, "Leave out hidden faces: the same")


def check_merge():
    print("-- Merge faces")
    halves = [[(2, -1, -1), (2, 0, -1), (2, 0, 1), (2, -1, 1)], [(2, 0, -1), (2, 1, -1), (2, 1, 1), (2, 0, 1)]]
    ir = to_ir(model([STONE, KEEP], sub([(FLOOR, 0), (halves[0], 1), (halves[1], 1), (WALL, 0)])))
    s = ir["subobjects"][0]
    for p in s["polygons"]:  # one texture running over both halves
        if p["mat"] == 1:
            p["uv"] = [[s["vertices"][v][1], s["vertices"][v][2]] for v in p["v"]]
    small, _ = merge_faces.flat(ir)
    check(len(small["subobjects"][0]["polygons"]) == 3, "two kept halves merge")
    report, m, _ = build(small)
    check((report["split_planes"]["given"], report["split_planes"]["used"]) == (1, 1), f"their plane stays: {report['split_planes']}")
    ir = to_ir(model([STONE, DROP], sub([(FLOOR, 0), (FLOOR, 0), (BETWEEN, 1), (WALL, 0)])))
    small, _ = merge_faces.flat(ir)
    check(small["subobjects"][0]["split_planes"] == ir["subobjects"][0]["split_planes"], "merging keeps dropped planes")


def check_report_text():
    print("-- report")
    ir = to_ir(model([STONE, DROP], sub([(FLOOR, 0), (BETWEEN, 1), (FAR, 1), (WALL, 0), ([(2, 0, 0)] * 3, 1)])))
    report, _, _ = build(ir)
    lines = bsp_adapter.report_lines(report)
    text = [m["text"] for m in bsp_adapter.messages(report) if m["level"] == "INFO" and "plit" in m["text"]]
    check("split planes: 2 given, 1 used (0 cuts), 1 had no effect; 3 faces with BSP split and drop not exported" in lines,
          f"report line: {[ln for ln in lines if 'split' in ln]}")
    check(len(text) == 1 and "1 used, 1 had no effect" in text[0] and "3 faces" in text[0] and "no area" in text[0],
          f"panel message: {text}")
    check("a preference, not a forced cut" in text[0] and ": material cutter." in text[0], f"it says which plane and why: {text}")

    # planes are named by the object their face is in, if the exporter knows it
    ir = testmodel.to_ir(model([STONE, DROP, KEEP], sub([(FLOOR, 0), (BETWEEN, 1), (FAR, 1), (WALL, 0),
                                                        ([(200, -1, -1), (200, 1, -1), (200, 1, 1)], 2)])))
    ir, _ = writer.split_off(ir, [("model", 0), ("near", 0), ("far one", 0), ("model", 1), ("model", 2)])
    check(ir["subobjects"][0]["split_from"] == ["near", "far one"], f"{ir['subobjects'][0].get('split_from')}")
    report, _, _ = build(ir)
    check(sorted(report["split_planes"]["idle_from"]) == ["far one", "material wall"], f"{report['split_planes']}")
    check(any("far one" in m["text"] and "material wall" in m["text"] for m in bsp_adapter.messages(report)), "in the panel")

    # many planes: a whole model set to BSP split
    faces = [([(x, -1, 0), (x + 1, -1, 0), (x + 1, 1, x / 8), (x, 1, x / 8)], 1) for x in range(0, 80, 2)]
    report, _, _ = build(to_ir(model([STONE, KEEP], sub([(FLOOR, 0)] + faces))))
    many = [m for m in bsp_adapter.messages(report) if m["level"] == "WARNING" and "split planes" in m["text"]]
    check(report["split_planes"]["given"] > bsp_adapter.MANY_PLANES and len(many) == 1
          and any(ln.startswith("warning: ") and "split planes" in ln for ln in bsp_adapter.report_lines(report)),
          f"many planes warn: {report['split_planes']['given']} {[m['text'] for m in many]}")

    ir = to_ir(model([STONE, DROP], sub([(CROSS[0], 0), (CROSS[1], 0), (DIAGONAL, 1)])))
    report, _, _ = build(ir)
    hint = bsp_adapter.split_hint(report)
    check("2 cuts" in hint, f"a hint for a model that is too big: {hint!r}")
    check(bsp_adapter.split_hint({}) == "", "no hint without split planes")


if __name__ == "__main__":
    assert darkbsp.BACKEND == "native", "needs the native core: bash core/build_wheel.sh"
    for step in (check_split_off, check_not_anywhere, check_tree, check_merge, check_report_text):
        step()
    print(f"{len(failures)} failure(s)")
    sys.exit(1 if failures else 0)
