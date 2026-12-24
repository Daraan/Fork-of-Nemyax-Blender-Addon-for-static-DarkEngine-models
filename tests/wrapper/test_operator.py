"""Headless operator test of the BSP-tree export path (run inside Blender 4.5 / 5.3):

    blender -b --factory-startup --python-exit-code 1 --python tests/wrapper/test_operator.py
    blender -b --python-exit-code 1 --python tests/wrapper/test_operator.py -- --installed

Default: registers addon/dark_bin from the repo. --installed: uses the installed extension
(bl_ext.user_default.dark_bin, see tests/README.md) and checks that its operators are registered.
`darkbsp` is the test fake (tests/wrapper/fake_darkbsp.py) unless the extension brought one, so
"tree" export with strategy "none" must equal the `.none.bin` fixtures byte for byte.
The features cases cover the WIP material switches (DBL copies go through the core; operator
switches off). Also: report fields, over-budget refusal, non-planar repair (on / off), face selection by
polygon id, and a clean refusal when darkbsp is missing.
"""

import os
import sys
import tempfile

import addon_utils
import bmesh
import bpy

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(REPO, "tests", "blender"))
sys.path.insert(0, HERE)
import cases  # noqa: E402
import load_model  # noqa: E402

INSTALLED = "--installed" in sys.argv
if INSTALLED:
    MODULE = "bl_ext.user_default.dark_bin"
    assert addon_utils.check(MODULE)[1], f"{MODULE} is not enabled"
    dark_bin = sys.modules[MODULE]
else:
    sys.path.insert(0, os.path.join(REPO, "addon"))
    import dark_bin
    dark_bin.register()
assert hasattr(bpy.ops.export_scene, "dark_bin") and hasattr(bpy.ops.dark_bin, "select_polys")
export_bin = dark_bin.export_bin

try:
    import darkbsp
except ImportError:
    import fake_darkbsp as darkbsp  # shortcut: replace with core/python/darkbsp when M0 lands
    sys.modules["darkbsp"] = darkbsp
print(f"[op] blender {bpy.app.version_string}, darkbsp backend {darkbsp.BACKEND} from {darkbsp.__file__}")

failures = []
out_dir = tempfile.mkdtemp()
by_name = {name: (setup, overrides) for name, setup, overrides in cases.cases()}


def check(cond, msg):
    print(("[op] PASS " if cond else "[op] FAIL ") + msg)
    if not cond:
        failures.append(msg)


def export(name, setup=True, **props):
    if setup:
        by_name[name][0]()
    path = os.path.join(out_dir, name + ".bin")
    if os.path.exists(path):
        os.remove(path)
    opts = dict(cases.options("tree", by_name[name][1]), bsp_strategy="none", **props)
    try:
        result = bpy.ops.export_scene.dark_bin(filepath=path, **opts)
    except RuntimeError as e:  # {'ERROR'} reports raise in background mode
        result = {"CANCELLED", str(e).strip().splitlines()[0]}
    return result, path


def report():
    return export_bin.LAST_REPORT


# 1. tree path, strategy none == legacy fixtures; report filled
for name in ("cube_opaque", "mixed", "crossing_planes", "nested_glass_boxes", "subobjects",
             "subobjects_joints", "dtrees_3b_lod", "features", "features_off"):
    result, path = export(name)
    with open(path, "rb") as f, open(os.path.join(cases.FIXTURES_DIR, name + ".none.bin"), "rb") as g:
        same = f.read() == g.read()
    lines = report()["lines"]
    text = "\n".join(lines)
    check(result == {"FINISHED"} and same, f"{name}: tree/none == {name}.none.bin")
    check(all(k in text for k in ("backend: " + darkbsp.BACKEND, "polygon bytes: ", "/ 65535",
                                  "node bytes: ", "faces: ", "vertices: ", "cuts: ", "tree depth: ",
                                  "runtime: ")), f"{name}: report fields: {lines}")

# 2. legacy sort still reports
by_name["cube_opaque"][0]()
bpy.ops.export_scene.dark_bin(filepath=os.path.join(out_dir, "legacy.bin"), **cases.options("vgs"))
check(report()["lines"][0].startswith("backend: none (legacy sort)"), f"legacy report: {report()['lines']}")

# 3. over budget: refused, numbers reported
result, path = export("big_over_total")
check("CANCELLED" in result and not os.path.exists(path), f"big_over_total refused ({result})")
check(any("polygon bytes: 65564 / 65535  OVER" in ln for ln in report()["lines"]),
      f"big_over_total report: {report()['lines'][:3]}")


# 4. non-planar faces: repair on (default) and off; select by polygon id
def bent_cube():
    (obj,) = load_model.build_scene(os.path.join(cases.MODELS_DIR, "cube_opaque.json"))
    obj.data.vertices[0].co *= 0.7  # off the plane of all three of its faces
    bent = sorted(p.index for p in obj.data.polygons if 0 in p.vertices)
    return obj, bent


# real model: DTrees has quads up to 0.008 off-plane, within the default planar_tol (core.md 8.1)
result, path = export("dtrees_3b_lod")
s = report()
check(result == {"FINISHED"} and any(c == "OFF_PLANE" for c, _ in s["items"])
      and any(ln.startswith("largest face warp") for ln in s["lines"]),
      f"dtrees_3b_lod: warped faces kept, OFF_PLANE and warp shown: {s['lines'][4:6]}")
result, path = export("dtrees_3b_lod", bsp_planar_tol=0.0, bsp_repair=False)
check("CANCELLED" in result and any(c == "NOT_PLANAR" for c, _ in report()["items"])
      and any("raise Planarity tolerance" in ln for ln in report()["lines"]),
      "dtrees_3b_lod, planar_tol 0, no repair: refused with NOT_PLANAR and the hint")

by_name["bent_cube"] = (bent_cube, {})
obj, bent = bent_cube()
n_faces = len(obj.data.polygons)
result, path = export("bent_cube", setup=False)
s = report()
check(result == {"FINISHED"}, f"bent cube with repair: {result}")
check(any(c == "REPAIRED" and len(p) == 2 * len(bent) for c, p in s["items"]),
      f"bent cube: {len(bent)} faces triangulated, report items {s['items']}")
check(len(obj.data.polygons) == n_faces, "bent cube: the scene mesh is not changed")
check(f"faces: {n_faces + len(bent)}" in "\n".join(s["lines"]), "bent cube: face count after repair")

result, path = export("bent_cube", setup=False, bsp_repair=False)
s = report()
ids = [p for c, p in s["items"] if c == "NOT_PLANAR"]
check("CANCELLED" in result and ids and sorted(ids[0]) == bent, f"bent cube, no repair: refused, NOT_PLANAR {ids}")
bpy.ops.dark_bin.select_polys(ids=",".join(map(str, ids[0])))
bm = bmesh.from_edit_mesh(obj.data)
selected = sorted(f.index for f in bm.faces if f.select)
bpy.ops.object.mode_set(mode="OBJECT")
check(selected == bent, f"select_polys selects faces {selected}")

# planar but concave L-shaped hexagon: NOT_CONVEX, repaired into 4 triangles
def concave():
    load_model.clear_scene()
    me = bpy.data.meshes.new("L")
    me.from_pydata([(0, 0, 0), (2, 0, 0), (2, 1, 0), (1, 1, 0), (1, 2, 0), (0, 2, 0)], [],
                   [(0, 1, 2, 3, 4, 5)])
    bpy.context.collection.objects.link(bpy.data.objects.new("L", me))


by_name["concave"] = (concave, {})
result, path = export("concave")
check(result == {"FINISHED"} and any(c == "REPAIRED" and len(p) == 4 for c, p in report()["items"]),
      f"concave hexagon repaired into 4 triangles: {report()['items']}")
result, path = export("concave", bsp_repair=False)
check("CANCELLED" in result and ("NOT_CONVEX", [0]) in report()["items"],
      f"concave hexagon, no repair: NOT_CONVEX {report()['items']}")

# warped quads in child subobjects (gen2 "arm", gen3 "arma"), whose meshes are not combined with
# the root's: the repair must work there too, and the triangles must carry their own planes
def bent_children():
    objs = load_model.build_scene(os.path.join(cases.MODELS_DIR, "subobjects.json"))
    for o in objs[1:3]:
        o.data.vertices[0].co *= 0.7


by_name["bent_children"] = (bent_children, {})
result, path = export("bent_children", bsp_repair=False)
check("CANCELLED" in result and any(c == "NOT_PLANAR" for c, _ in report()["items"]),
      f"bent children, no repair: NOT_PLANAR {report()['items']}")
# strict tolerance: the triangles must carry their own planes, not the warped quad's
result, path = export("bent_children", bsp_planar_tol=0.0)
s = report()
check(result == {"FINISHED"} and any(c == "REPAIRED" for c, _ in s["items"]),
      f"bent children repaired (planar_tol 0): {result} {s['lines'][-2:]}")

# degenerate quad (two corners at one position): not repairable, refused once, selectable
def degenerate():
    load_model.clear_scene()
    me = bpy.data.meshes.new("D")
    me.from_pydata([(0, 0, 0), (1, 0, 0), (1, 1, 0), (1, 1, 0), (0, 1, 0)], [],
                   [(0, 1, 2, 3), (0, 1, 2, 4)])
    bpy.context.collection.objects.link(bpy.data.objects.new("D", me))


by_name["degenerate"] = (degenerate, {})
result, path = export("degenerate")
s = report()
check("CANCELLED" in result and ("DEGENERATE", [0]) in s["items"]
      and not any(c == "REPAIRED" for c, _ in s["items"])
      and any("dissolve or delete" in ln for ln in s["lines"]),
      f"degenerate face: refused without repair attempt: {s['items']}")

# 5. darkbsp missing: clean refusal
saved = sys.modules.get("darkbsp")
sys.modules["darkbsp"] = None  # import darkbsp -> ImportError
result, path = export("cube_opaque")
sys.modules["darkbsp"] = saved
check("CANCELLED" in result and "darkbsp missing" in report()["lines"][0], f"darkbsp missing: {result}")

print(f"[op] test_operator ({bpy.app.version_string}): {len(failures)} failed")
if failures:
    raise SystemExit(1)
