"""Split planes set by hand, from a Blender scene: the material setting, TRANSP 100, helper objects,
every draw order, the report.

    blender -b --factory-startup --python-exit-code 1 --python tests/blender/test_split.py

The tree needs the native core (bash core/build_wheel.sh).
"""

import os
import sys
import tempfile

import bpy

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path[:0] = [os.path.join(ROOT, "addon"), os.path.join(ROOT, "core", "python")]
import dark_bin  # noqa: E402
from dark_bin import binreader, export_bin  # noqa: E402

dark_bin.register()
out, bad = tempfile.mkdtemp(prefix="dark_bin_split"), []
SORTS = ("tree", "none", "vgs", "bsp")


def check(ok, text):
    print("ok  " if ok else "FAIL", text)
    if not ok:
        bad.append(text)


FLOOR = [(-1, -1, 0), (1, -1, 0), (1, 1, 0), (-1, 1, 0)]
WALL = [(3, 0, -1), (5, 0, -1), (5, 0, 1), (3, 0, 1)]
BETWEEN = [(2, -1, -1), (2, 1, -1), (2, 1, 1), (2, -1, 1)]  # in x = 2
FAR = [(90, -1, -1), (90, 1, -1), (90, 1, 1), (90, -1, 1)]


def material(name, split=None, **props):
    m = bpy.data.materials.get(name)
    if m:
        return m
    m = bpy.data.materials.new(name)
    if m.node_tree is None:
        m.use_nodes = True
    if split:
        m.dark_split = split
    for key, value in props.items():
        m[key] = value
    return m


def mesh_object(name, faces, parent=None, location=(0, 0, 0), uv=True):
    """faces: (corners, material); own vertices per face unless corners repeat exactly."""
    vertices, polys, mats = [], [], []
    for corners, m in faces:
        ids = []
        for c in corners:
            if c not in vertices:
                vertices.append(c)
            ids.append(vertices.index(c))
        polys.append(ids)
        if m not in mats:
            mats.append(m)
    me = bpy.data.meshes.new(name)
    me.from_pydata(vertices, [], polys)
    for m in mats:
        me.materials.append(m)
    for poly, (_, m) in zip(me.polygons, faces):
        poly.material_index = mats.index(m)
    if uv:
        layer = me.uv_layers.new(name="UVMap")
        for poly in me.polygons:
            for li, co in zip(poly.loop_indices, ((0, 0), (1, 0), (1, 1), (0, 1))):
                layer.data[li].uv = co
    o = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(o)
    o.parent, o.location = parent, location
    bpy.context.view_layer.update()
    return o


def empty_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def base(at=(0, 0, 0)):
    """A floor and a wall beside it: the tree has to cut one of them."""
    empty_scene()
    return mesh_object("model", [(FLOOR, material("stone")), (WALL, material("stone"))], location=at)


def export(name="model", **options):
    """(.bin bytes or None, the report lines or the error message)"""
    path = os.path.join(out, name + ".bin")
    if os.path.exists(path):
        os.remove(path)
    options.setdefault("copy_textures", False)
    options.setdefault("mtl_files", False)
    # without them the tree alone would separate the test's floor and wall without a cut
    options.setdefault("bsp_free_planes", False)
    options.setdefault("bsp_sweep_planes", 0)
    try:
        result = bpy.ops.export_scene.dark_bin(filepath=path, **options)
    except RuntimeError as e:  # an operator that reports an error
        return None, str(e)
    if result != {"FINISHED"}:
        return None, export_bin.LAST_REPORT["result"][1]
    with open(path, "rb") as f:
        return f.read(), "\n".join(export_bin.LAST_REPORT["lines"])


def summary(data):
    return binreader.summary(binreader.read_bin(data))


def panel(level=None):
    return [m["text"] for m in export_bin.LAST_REPORT["messages"] if level in (None, m["level"])]


def check_setting():
    empty_scene()
    m = material("a")
    check(m.dark_split == "NORMAL" and export_bin.split_mode(m) is None, "a new material: Normal")
    for value, mode in ((100, "drop"), (100.0, "drop"), (0.4, None), (1.0, None), (50, None), (0, None), ("glass", None)):
        m["TRANSP"] = value
        check(export_bin.split_mode(m) == mode, f"TRANSP {value!r}: {mode}")
    m["TRANSP"] = 100
    m.dark_split = "KEEP"
    check(export_bin.split_mode(m) == "keep", "the setting wins over TRANSP 100")
    m.dark_split = "DROP"
    del m["TRANSP"]
    check(export_bin.split_mode(m) == "drop" and m["BSP_SPLIT"] == "DROP", "BSP split and drop, a custom property")
    m.dark_split = "NORMAL"
    check("BSP_SPLIT" not in m and export_bin.split_mode(m) is None, "Normal removes it")
    m["BSP_SPLIT"] = "KEEP"  # a script
    check(m.dark_split == "KEEP" and export_bin.split_mode(m) == "keep", "set as a property")
    del m["BSP_SPLIT"]
    m["TRANSP"] = 100
    check(m.dark_split == "DROP", "the menu shows what TRANSP 100 does")
    m.dark_split = "NORMAL"
    check("TRANSP" not in m and export_bin.split_mode(m) is None, "choosing Normal there removes TRANSP 100")
    m["TRANSP"] = 0.5
    m.dark_split = "NORMAL"
    check(m["TRANSP"] == 0.5, "Normal leaves another TRANSP alone")


def check_every_sort():
    for sorting in SORTS:
        base()
        plain, _ = export(sorting=sorting)
        # named before the model: it must not give the model its name; the far one must not move the origin
        mesh_object("A_helper", [(BETWEEN, material("cutter", "DROP"))])
        mesh_object("B_helper", [(FAR, material("cutter", "DROP"))], uv=False)
        data, text = export(sorting=sorting)
        s = summary(data)
        # the old sort cuts the wall itself: 3 faces with and without the helpers
        check(s["polygons"] == (3 if sorting == "bsp" else 2) and s["materials"] == 1 and s["subobjects"] == 1,
              f"{sorting}: the helpers are not in the file")
        check("no UV map" not in text, f"{sorting}: a helper needs no UV map")
        check("2 faces with BSP split and drop not exported" in text, f"{sorting}: the report counts them")
        if sorting == "tree":
            check("cuts: 0," in text and "split planes: 2 given, 1 used (0 cuts), 1 had no effect" in text and data != plain,
                  "tree: no cut, one plane used")
            check(any("1 used, 1 had no effect" in t for t in panel("INFO")), f"tree: in the panel: {panel()}")
        else:
            check(data == plain, f"{sorting}: the same bytes as without the helpers")
            check(any("no effect with this Draw order" in t for t in panel()), f"{sorting}: says the planes do nothing: {panel()}")


def check_origins():
    for origin in ("Center", "World", "Custom"):
        base((1, 2, 3))
        plain, _ = export(sorting="none", use_origin=origin)
        mesh_object("A_helper", [(FAR, material("cutter", "DROP"))])
        data, _ = export(sorting="none", use_origin=origin)
        check(data == plain, f"origin {origin}: the same with a far helper sorted first")


def check_keep_and_transp():
    for name, m, polys in (("keep", lambda: material("wall", "KEEP"), 3),
                           ("TRANSP 100", lambda: material("old", TRANSP=100), 2),
                           ("TRANSP 100 and Keep", lambda: material("old2", "KEEP", TRANSP=100), 3)):
        o = base()
        mesh_object("helper", [(BETWEEN, m())])
        data, text = export()
        check(summary(data)["polygons"] == polys and "cuts: 0," in text and "1 used" in text, f"{name}: {polys} faces, no cut")
    o = base()
    plain, _ = export()
    o.data.materials[0]["TRANSP"] = 0.5  # with a Principled BSDF it is not read, as before
    data, _ = export()
    check(data == plain, "TRANSP 0.5 on a Principled material: unchanged")


def check_same_object():
    """Drop faces in the mesh of the model, sharing an edge with a visible face."""
    empty_scene()
    mesh_object("model", [(FLOOR, material("stone"))])
    plain, _ = export(sorting="none")
    empty_scene()
    flap = [(1, -1, 0), (1, 1, 0), (1, 1, 1), (1, -1, 1)]  # stands on the floor's edge x = 1
    mesh_object("model", [(FLOOR, material("stone")), (flap, material("cutter", "DROP"))])
    data, _ = export(sorting="none", use_origin="World")
    empty_scene()
    mesh_object("model", [(FLOOR, material("stone"))])
    plain, _ = export(sorting="none", use_origin="World")
    check(data == plain, "a drop face on the model's edge changes neither the light nor the vertices")


def check_parented():
    o = base()
    mesh_object("helper", [(BETWEEN, material("cutter", "DROP"))], parent=o)
    data, text = export()
    check(summary(data)["subobjects"] == 1 and "cuts: 0," in text, "a helper child of the model: no moving part, plane used")

    o = base()
    lid = mesh_object("@s01lid", [(FLOOR, material("stone")), (WALL, material("stone"))], parent=o, location=(0, 10, 0))
    plain, plain_text = export()
    mesh_object("helper", [(BETWEEN, material("cutter", "DROP"))], parent=lid)
    data, text = export()
    check(summary(data)["subobjects"] == 2 and "1 used" in text, "a helper child of a moving part: its plane is used there")

    o = base()
    helper = mesh_object("helper", [(BETWEEN, material("cutter", "DROP"))], parent=o)
    mesh_object("part", [(FLOOR, material("stone"))], parent=helper)
    data, msg = export()
    check(data is None and "helper" in msg, f"a helper that carries a part: refused: {msg}")


def check_lost_faces():
    """A face of the model itself set to drop: said as a warning, with object and material."""
    for sorting in ("tree", "none", "bsp"):
        empty_scene()
        mesh_object("crate", [(FLOOR, material("stone")), (WALL, material("stone")), (BETWEEN, material("oops", "DROP"))])
        data, text = export(sorting=sorting)
        check(any("crate" in t and "oops" in t and "1 face" in t for t in panel("WARNING")),
              f"{sorting}: a warning names what is left out: {panel('WARNING')}")
    o = base()
    mesh_object("helper", [(BETWEEN, material("cutter", "DROP"))], parent=o)
    data, text = export()
    got = [t for t in panel("WARNING") if not t.startswith("No texture file")]  # the test's materials have none
    check(not got, f"a helper object needs no warning: {got}")


def check_spare_slot_and_origin():
    base()
    helper = mesh_object("A_helper", [(BETWEEN, material("cutter", "DROP"))])
    helper.data.materials.append(material("spare"))  # a slot that no face uses
    check(export_bin.is_helper(helper), "a spare slot does not stop it being a helper")
    # the model under an Empty, its helper as its child
    for origin in ("Center", "World", "Custom"):
        o = base()
        empty = bpy.data.objects.new("empty", None)
        bpy.context.scene.collection.objects.link(empty)
        empty.location, o.parent = (10, 0, 0), empty
        mesh_object("helper", [(BETWEEN, material("cutter", "DROP"))], parent=o)
        data, text = export(use_origin=origin)
        check("1 used" in text and "cuts: 0," in text,
              f"origin {origin}: the helper's plane is where the model is, under an Empty too")


def check_refused_and_hidden():
    empty_scene()
    mesh_object("helper", [(BETWEEN, material("cutter", "DROP"))])
    data, msg = export()
    check(data is None and "every face" in msg and "cutter" in msg, f"nothing but drop faces, the material named: {msg}")

    o = base()
    helper = mesh_object("helper", [(BETWEEN, material("cutter", "DROP"))], parent=o)
    helper.hide_set(True)
    data, text = export()
    check(any("helper" in t and "not exported" in t for t in panel("WARNING")), f"a hidden helper of the model: {panel()}")


def check_batch():
    o = base()
    mesh_object("loose", [(BETWEEN, material("cutter", "DROP"))])
    mesh_object("childhelper", [(FAR, material("cutter", "DROP"))], parent=o)
    folder = tempfile.mkdtemp(prefix="dark_bin_split_batch")
    result = bpy.ops.export_scene.dark_bin(filepath=os.path.join(folder, "x.bin"), batch=True, copy_textures=False,
                                           mtl_files=False)
    msg = export_bin.LAST_REPORT["result"][1]
    check(result == {"FINISHED"} and sorted(os.listdir(folder)) == ["model.bin"] and "loose" in msg and "Failed" not in msg
          and "Ctrl P" in msg,
          f"batch: a helper without a model is left out, not failed: {msg}")


def check_material_lists():
    o = base()
    mesh_object("helper", [(BETWEEN, material("cutter", "DROP"))])
    export()
    names = [m.name for m in export_bin.LAST_REPORT["materials"]]
    check(names == ["stone"], f"no texture or .mtl for a drop material: {names}")


for step in (check_setting, check_every_sort, check_origins, check_keep_and_transp, check_same_object,
             check_parented, check_lost_faces, check_spare_slot_and_origin, check_refused_and_hidden, check_batch, check_material_lists):
    print("--", step.__name__)
    step()
print(f"{len(bad)} failure(s)")
if bad:
    sys.exit(1)
