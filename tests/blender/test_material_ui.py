"""The experimental .mtl export operator, addon/dark_bin/material_ui.py (run inside Blender 4.5 / 5.3):

    blender -b --factory-startup --python-exit-code 1 --python tests/blender/test_material_ui.py

Called from a script (no popup): menu entry, NEW written, a file that is not ours kept, the alpha of
one material, the report. The popup and progress need a window: tests/blender/gui_material_ui.py.
"""

import os
import sys
import tempfile

import bpy

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "addon"))
import dark_bin  # noqa: E402

dark_bin.register()
from dark_bin import export_bin, material_files as mf, material_ui  # noqa: E402

failures = []


def check(cond, msg):
    print(("PASS " if cond else "FAIL ") + msg)
    if not cond:
        failures.append(msg)


bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.mesh.primitive_cube_add()
cube = bpy.context.active_object
m = bpy.data.materials.new("Wood")
m.use_nodes = True
cube.data.materials.append(m)
d = os.path.join(tempfile.mkdtemp(), "obj", "txt16")
os.makedirs(d)

check(material_ui.menu_func in bpy.types.TOPBAR_MT_file_export._dyn_ui_initialize(), "File > Export entry")
check(m.dark_mtl_alpha == "AUTO", "material alpha: Auto by default")
name = mf.plan(d, [m], [cube]).textures[0].files[-1].name  # an unlinked input: a number, no map
path = os.path.join(d, name)


def export(**kw):
    return bpy.ops.export_scene.dark_mtl(directory=d, **kw)


r = export()
lines = export_bin.LAST_REPORT["lines"]
check(r == {'FINISHED'} and os.path.isfile(path) and f"{name}: written" in lines, f"NEW written: {r} {lines}")
check(lines[0].startswith("Material files (experimental)"), "report says experimental")

with open(path, "w") as f:
    f.write("my own\n")
r = export()
lines = export_bin.LAST_REPORT["lines"]
with open(path) as f:
    kept = f.read()
check(kept == "my own\n" and not [n for n in os.listdir(d) if ".bak" in n]
      and any(ln.startswith(f"warning: {name}: not written") for ln in lines),
      f"script call keeps a file that is not ours, no backup: {lines}")

os.remove(path)
m.dark_mtl_alpha = "ALPHA_KEY"
export()
with open(path) as f:
    check("force_alpha_key" in f.read(), "alpha of one material reaches its .mtl")

try:  # an ERROR report raises in a script call
    bpy.ops.export_scene.dark_mtl(directory=os.path.join(d, "missing"))
    error = ""
except RuntimeError as e:
    error = str(e)
check("does not exist" in error and not material_ui.PENDING, f"missing folder: error, no plan kept: {error}")

dark_bin.unregister()
check(not hasattr(bpy.types.Material, "dark_mtl_alpha"), "unregister removes the material property")
print(f"test_material_ui (blender {bpy.app.version_string}): {len(failures)} failed")
sys.exit(1 if failures else 0)
