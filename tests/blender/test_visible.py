"""The draw order "By what is seen", from a Blender scene: few cuts, the report, double-sided faces, a moving
part, a hand split plane, a flat model.

    blender -b --factory-startup --python-exit-code 1 --python tests/blender/test_visible.py

Needs the native core (bash core/build_wheel.sh).
"""

import math
import os
import random
import sys
import tempfile

import bpy

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path[:0] = [os.path.join(ROOT, "addon"), os.path.join(ROOT, "core", "python")]
import dark_bin  # noqa: E402
from dark_bin import binreader, bsp_adapter, export_bin  # noqa: E402

dark_bin.register()
out, bad = tempfile.mkdtemp(prefix="dark_bin_visible"), []


def check(ok, text):
    print("ok  " if ok else "FAIL", text)
    if not ok:
        bad.append(text)


def leaf_material(name="leaf", double=True, **props):
    m = bpy.data.materials.new(name)
    if m.node_tree is None:
        m.use_nodes = True
    m["DBL"] = double
    for key, value in props.items():
        m[key] = value
    return m


def add(name, quads, materials, parent=None):
    """quads: (four corners, material slot)."""
    me = bpy.data.meshes.new(name)
    corners = [c for q, _ in quads for c in q]
    me.from_pydata(corners, [], [range(4 * k, 4 * k + 4) for k in range(len(quads))])
    for m in materials:
        me.materials.append(m)
    layer = me.uv_layers.new(name="UVMap")
    for poly, (_, slot) in zip(me.polygons, quads):
        poly.material_index = slot
        for li, co in zip(poly.loop_indices, ((0, 0), (1, 0), (1, 1), (0, 1))):
            layer.data[li].uv = co
    o = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(o)
    o.parent = parent
    bpy.context.view_layer.update()
    return o


def crown(n=40, seed=3):
    """Cards through each other: every order without cuts is wrong from some side."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    rnd, quads = random.Random(seed), []
    for _ in range(n):
        x, y, z = (rnd.uniform(-4, 4) for _ in range(3))
        t = rnd.uniform(0, math.pi)
        a, b = math.cos(t), math.sin(t)
        quads.append(([(x - a, y - b, z - 1), (x + a, y + b, z - 1), (x + a, y + b, z + 1), (x - a, y - b, z + 1)], 0))
    return quads


def export(name="model", **options):
    path = os.path.join(out, name + ".bin")
    if os.path.exists(path):
        os.remove(path)
    options = {"sorting": "visible", "copy_textures": False, "mtl_files": False, **options}
    result = bpy.ops.export_scene.dark_bin(filepath=path, **options)
    check(result == {"FINISHED"}, f"{name}: exported")
    with open(path, "rb") as f:
        return f.read()


def faces(data):
    return binreader.summary(binreader.read_bin(data))["polygons"]


def panel(level=None):
    return [m["text"] for m in export_bin.LAST_REPORT["messages"] if level in (None, m["level"])]


def check_crown():
    add("tree", crown(), [leaf_material()])
    data = export()
    seen = faces(data)
    check(seen > 80 and export_bin.LAST_REPORT["stats"]["cuts"] == seen - 80, f"every face twice (double-sided), and some cuts: {seen}")
    said = [t for t in panel("WARNING") if t.startswith("Order by what is seen: ")]
    check(len(said) == 1 and "worst side" in said[0], f"the report says what stays wrong: {panel()}")
    check(export() == data, "the same scene gives the same bytes")
    tree = export(sorting="tree")
    check(faces(tree) > 80 and not any("what is seen" in t for t in panel()), "the BSP tree cuts, and says nothing of it")
    # effort and tolerance options belong to the BSP tree only
    check(export(bsp_effort="fast") == data, "Search effort changes nothing")


def check_moving_part():
    o = add("base", crown(24), [leaf_material()])
    part = add("lid@s01", [([(6, -1, 0), (8, -1, 0), (8, 1, 0), (6, 1, 0)], 0)], [leaf_material("lid", False)], o)
    part.location = (0, 0, 1)
    bpy.context.view_layer.update()
    m = binreader.summary(binreader.read_bin(export("parts")))
    check(m["subobjects"] == 2 and m["polygons"] >= 49, f"both parts are written: {m}")


def check_hand_plane():
    quads = crown() + [([(0.1, -5, -5), (0.1, 5, -5), (0.1, 5, 5), (0.1, -5, 5)], 1)]
    m = leaf_material("cutter", False)
    m.dark_split = "DROP"
    add("tree", quads, [leaf_material(), m])
    data = export("hand")
    check(export_bin.LAST_REPORT["stats"]["cuts"] == faces(data) - 80, f"the helper face is not drawn: {faces(data)}")
    check(any("split plane" in t and "1" in t for t in panel("INFO") + panel("WARNING")), f"the report names it: {panel()}")


def check_box():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.mesh.primitive_cube_add()
    bpy.context.object.data.materials.append(leaf_material("wood", False))
    data = export("box")
    check(faces(data) == 6 and any("No wrong order was found" in t for t in panel("INFO")), f"a box is right without a plane: {panel()}")


check("visible" in bsp_adapter.STRATEGIES and bsp_adapter.most_builds("visible") == 1, "one build, no fallbacks")
for step in (check_crown, check_moving_part, check_hand_plane, check_box):
    print("--", step.__name__)
    step()
print(f"{len(bad)} failure(s)")
if bad:
    sys.exit(1)
