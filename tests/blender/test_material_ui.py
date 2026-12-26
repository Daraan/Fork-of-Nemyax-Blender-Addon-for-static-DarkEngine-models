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
lines = list(material_ui.REPORT)
check(r == {'FINISHED'} and os.path.isfile(path) and f"{name}: written" in lines, f"NEW written: {r} {lines}")
check(lines[0] == f"Wrote 1 .mtl file and 0 maps to {os.path.basename(d)}." and lines[1].startswith("Material files (experimental)"),
      f"report: the sentence first, then says experimental {lines[:2]}")

with open(path, "w") as f:
    f.write("my own\n")
r = export()
lines = list(material_ui.REPORT)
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

# two materials, one texture, different needs: a warning for the popup, an error for the second
image = bpy.data.images.new("shared.png", 4, 4)
pair = []
for n, rough in (("A", 0.2), ("B", 0.8)):
    mat = bpy.data.materials.new(n)
    if not mat.node_tree:
        mat.use_nodes = True
    tex = mat.node_tree.nodes.new("ShaderNodeTexImage")
    tex.image = image
    bsdf = mat.node_tree.nodes["Principled BSDF"]
    mat.node_tree.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = rough
    pair.append(mat)
bpy.ops.mesh.primitive_plane_add()
plane = bpy.context.active_object
for mat in pair:
    plane.data.materials.append(mat)
plane.data.polygons[0].material_index = 1  # a plane has one face: B only would hide A
bpy.ops.mesh.primitive_plane_add(location=(3, 0, 0))
extra = bpy.context.active_object
extra.data.materials.append(pair[0])
for o in bpy.context.view_layer.objects:
    o.select_set(o in (plane, extra))
warned = material_ui.warnings(mf.plan(d, *export_bin.gather_materials([extra, plane])[:1], [extra, plane]))
export(export_filter="selected")
lines = list(material_ui.REPORT)
check(len(warned) == 1 and sum(ln.startswith(("warning: A: material B", "warning: B: material A")) for ln in lines) == 1
      and sum(ln.startswith(("error: A:", "error: B:")) for ln in lines) == 1,
      f"same texture, other needs: a warning for the popup, an error for the second: {warned} {lines}")

def error_of(**kw):
    """The text of the ERROR report: it raises in a script call."""
    try:
        bpy.ops.export_scene.dark_mtl(**kw)
    except RuntimeError as e:
        return str(e)
    return ""


error = error_of(directory=os.path.join(d, "missing"))
check("does not exist" in error and not material_ui.PENDING, f"missing folder: error, no plan kept: {error}")

real_listdir = os.listdir


def unreadable(path):
    raise PermissionError(13, "Access is denied", path)


os.listdir = unreadable
try:
    error = error_of(directory=d)
finally:
    os.listdir = real_listdir
check("Access is denied" in error and "Traceback" not in error and not material_ui.PENDING,
      f"unreadable folder: one line, no traceback: {error}")

error = error_of(directory="//")  # the file is not saved: // would be Blender's working folder
check("Save the .blend" in error, f"relative folder in an unsaved file: refused: {error}")


# --- every dialog option reaches the files ------------------------------------------------------

def folder():
    x = os.path.join(tempfile.mkdtemp(), "obj", "txt16")
    os.makedirs(x)
    return x


def read_bytes(folder_, name_):
    with open(os.path.join(folder_, name_), "rb") as f:
        return f.read()


def image_node(mat, name, socket, non_color=False):
    nt = mat.node_tree
    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.image = bpy.data.images.new(name, 4, 4)
    if non_color:
        tex.image.colorspace_settings.name = "Non-Color"
    bsdf = nt.nodes["Principled BSDF"]
    if socket == "Normal":
        nmap = nt.nodes.new("ShaderNodeNormalMap")
        nt.links.new(tex.outputs["Color"], nmap.inputs["Color"])
        nt.links.new(nmap.outputs["Normal"], bsdf.inputs["Normal"])
    else:
        nt.links.new(tex.outputs["Color"], bsdf.inputs[socket])


def only(obj):
    for o in bpy.context.view_layer.objects:
        o.select_set(o is obj)


def made(**kw):
    """Exports the selected objects into a new folder; returns its file names."""
    x = folder()
    bpy.ops.export_scene.dark_mtl(directory=x, export_filter="selected", **kw)
    return x, sorted(os.listdir(x))


bpy.ops.mesh.primitive_plane_add(location=(0, 6, 0))
crate = bpy.context.active_object
cm = bpy.data.materials.new("Crate")
if not cm.node_tree:
    cm.use_nodes = True
image_node(cm, "crate_base.png", "Base Color")
image_node(cm, "crate_rough.png", "Roughness", True)
image_node(cm, "crate_normal.png", "Normal", True)
crate.data.materials.append(cm)
only(crate)

_, names = made(node_texture=True)
_, names_off = made(node_texture=False)
check("crate_base.mtl" in names and "Crate.mtl" in names_off and "Crate.mtl" not in names,
      f"node_texture: image name or material name: {names} {names_off}")

_, images = made(maps="IMAGES")
cm.dark_mtl_alpha = "OPAQUE"  # else FLAGS has nothing to write
_, flags = made(maps="FLAGS")
cm.dark_mtl_alpha = "AUTO"
check("crate_base_s.png" in images and "crate_base_n.png" in images and flags == ["crate_base.mtl"],
      f"maps: Copy images writes maps, No maps only the .mtl: {images} {flags}")


class Fake:
    """The operator's properties and a report() that keeps what it got."""
    def __init__(self, **props):
        self.__dict__.update({"ask": False, "maps": "IMAGES", "green": "UP", "node_texture": True, "size": "0",
                              "export_filter": "selected", **props})
        self.got = []

    def report(self, level, text):
        self.got.append((level, text))


cm.dark_mtl_alpha = "AUTO"
x = folder()
fake = Fake(directory=x, maps="FLAGS")
r = material_ui.ExportDarkMtl.execute(fake, bpy.context)
check(r == {'CANCELLED'} and os.listdir(x) == []
      and fake.got == [({'WARNING'}, "No maps: set Alpha in .mtl on a material (Material > Dark BIN)")],
      f"No maps, every alpha Auto: says where to set it: {fake.got}")
for flt, words in (("selected", "the selected objects. Check Materials of"), ("all", "any object. Add a material")):
    bare = Fake(directory=folder(), export_filter=flt)
    saved = [(o, list(o.data.materials)) for o in bpy.data.objects if o.type == 'MESH']
    for o, _ in saved:
        o.data.materials.clear()
    r = material_ui.ExportDarkMtl.execute(bare, bpy.context)
    for o, ms in saved:
        for mat in ms:
            o.data.materials.append(mat)
    check(r == {'CANCELLED'} and bare.got == [({'WARNING'}, f"No materials found on {words}" + bare.got[0][1].split(words)[1])]
          and bare.got[0][1].endswith("."), f"no material, Materials of {flt}: says where to look {bare.got}")
props = bpy.ops.export_scene.dark_mtl.get_rna_type().properties
check(material_ui.ExportDarkMtl.bl_options == {'PRESET'}
      and all(props[k].is_skip_preset for k in ("directory", "filter_folder", "ask"))
      and not any(props[k].is_skip_preset for k in ("maps", "size", "green", "node_texture", "export_filter")),
      "presets: the options, not the folder and not the popup switch")
up, _ = made(green="UP")
down, _ = made(green="DOWN")
check(read_bytes(up, "crate_base_n.png") != read_bytes(down, "crate_base_n.png")
      and b"top" in read_bytes(up, "crate_base.mtl") and b"bottom" in read_bytes(down, "crate_base.mtl"),
      "green: Up and Down give other normal maps and .mtl text")

bpy.data.images["crate_rough.png"].scale(6, 4)  # not a power of two
x, odd = made()
note = " ".join(material_ui.REPORT)
x, sized = made(size="256")
check("crate_base.mtl" not in odd and "powers of two" in note and "crate_base_s.png" in sized
      and read_bytes(x, "crate_base_s.png")[16:24] == (256).to_bytes(4, "big") * 2,
      f"Map size: 6 x 4 refused, size 256 scales the maps to 256 x 256: {odd} {sized}")
bpy.data.images["crate_rough.png"].scale(4, 4)

bpy.ops.mesh.primitive_plane_add(location=(0, 9, 0))
other = bpy.context.active_object
om = bpy.data.materials.new("Other")
om.use_nodes = True
other.data.materials.append(om)
only(crate)
x = folder()
bpy.ops.export_scene.dark_mtl(directory=x, export_filter="selected")
sel = sorted(os.listdir(x))
x = folder()
bpy.ops.export_scene.dark_mtl(directory=x, export_filter="all")
every = sorted(os.listdir(x))
check("Other.mtl" not in sel and "Other.mtl" in every and "crate_base.mtl" in sel,
      f"export_filter: selected or all: {sel} {every}")

other.name = "@door"  # "@" and no joint number: the sort key used to raise TypeError
only(other)
_, names = made()
check(names == ["Other.mtl"], f"object @door without a number: exported {names}")


# --- the report ----------------------------------------------------------------------------------

class Op:
    def __init__(self):
        self.got = []

    def report(self, level, text):
        self.got.append((level, text))


x = folder()
p = mf.plan(x, [cm], [crate])
for _ in mf.make(p):
    pass
op = Op()
material_ui.finish(op, p, ())
check(op.got and op.got[0][0] == {'INFO'} and op.got[0][1].startswith(f"Wrote 1 .mtl file and ")
      and op.got[0][1].endswith(" maps to " + os.path.basename(x) + "." + export_bin.DETAILS)
      and "crate_base.mtl: written" in material_ui.REPORT, f"report: INFO, one sentence; the files in the panel: {op.got}")
with open(os.path.join(x, "crate_base.mtl"), "w") as f:
    f.write("my own\n")
p = mf.plan(x, [cm], [crate])
for _ in mf.make(p):
    pass
op = Op()
material_ui.finish(op, p, ())
check(op.got and op.got[0][0] == {'WARNING'} and ", 1 warning." in op.got[0][1]
      and any(ln.startswith("warning: crate_base.mtl: not written") for ln in material_ui.REPORT),
      f"report: WARNING, the file not written in the panel: {op.got}")
t = p.textures[0]
note = "Bump direction As in Blender (green points up). Which way the game needs is not tested"
t.notes = [n for n in t.notes if n != note] + [note]
p.textures.append(mf.Texture(**{**t.__dict__, "material": "Twin", "notes": list(t.notes)}))
op = Op()
material_ui.finish(op, p, ())
green = [ln for ln in material_ui.REPORT if "green points up" in ln]
check(green == [f"note: {t.material}, Twin: Bump direction As in Blender (green points up). Which way the game needs is not tested"],
      f"the same note of two materials: once, naming both {green}")

export_bin.LAST_REPORT.update(lines=["bin report"], items=[("x", [1])])
made()
check(export_bin.LAST_REPORT["lines"] == ["bin report"] and export_bin.LAST_REPORT["items"] == [("x", [1])]
      and material_ui.REPORT and material_ui.REPORT[1].startswith("Material files"),
      "the .mtl report is kept apart: the .bin report and its Select buttons stay")

long = "warning: A: material B has the same texture and needs another .mtl. This one follows A " * 2
parts = dark_bin.wrapped([long], 300, 1.0)
check(len(parts) > 1 and all(len(s) <= 41 for s in parts) and " ".join(s.strip() for s in parts) == long.strip(),
      f"report panel: long lines wrapped to the width: {parts}")

dark_bin.unregister()
check(not hasattr(bpy.types.Material, "dark_mtl_alpha"), "unregister removes the material property")
print(f"test_material_ui (blender {bpy.app.version_string}): {len(failures)} failed")
sys.exit(1 if failures else 0)
