"""Only see-through faces sorted, hidden faces left out: textures read, the report, the files.
    blender -b --factory-startup --python-exit-code 1 --python tests/wrapper/test_see_through.py"""
import json
import os
import struct
import subprocess
import sys
import tempfile
import zlib

import bpy
import mathutils as mu
import mathutils.geometry

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path[:0] = [os.path.join(ROOT, "addon"), os.path.join(ROOT, "core", "python")]
import dark_bin  # noqa: E402
from dark_bin import binreader, export_bin, import_bin  # noqa: E402

dark_bin.register()
out, bad = tempfile.mkdtemp(prefix="dark_bin_see"), []


def check(ok, text):
    print("ok  " if ok else "FAIL", text)
    if not ok:
        bad.append(text)


def material(name, alphas=None, opacity=1.0):
    """alphas: the texel alphas (0 to 255) of a texture; None: no texture."""
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    shader = next(n for n in m.node_tree.nodes if n.type == 'BSDF_PRINCIPLED')
    shader.inputs["Alpha"].default_value = opacity
    if alphas:
        image = bpy.data.images.new(name + ".png", 4, 4, alpha=True)
        image.pixels[:] = [c for i in range(16) for c in (1, 1, 1, alphas[i % len(alphas)] / 255)]
        node = m.node_tree.nodes.new('ShaderNodeTexImage')
        node.image = image
        m.node_tree.links.new(node.outputs[0], shader.inputs["Base Color"])
    return m


def box(name, at, size, mat, parent=None):
    bpy.ops.mesh.primitive_cube_add(size=1, location=at)
    o = bpy.context.object
    o.name, o.scale = name, size
    bpy.ops.object.transform_apply(location=False, scale=True)
    o.data.materials.append(mat)
    o.parent = parent
    return o


def scene(*boxes):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    return [box(*b()) if callable(b) else box(*b) for b in boxes]


def export(name, **options):
    path = os.path.join(out, name + ".bin")
    result = bpy.ops.export_scene.dark_bin(filepath=path, copy_textures=False, mtl_files=False, **options)
    assert result == {"FINISHED"}, (name, result, export_bin.LAST_REPORT["lines"])
    with open(path, "rb") as f:
        model = binreader.read_bin(f.read())
    return model, "\n".join(export_bin.LAST_REPORT["lines"])


# a cross of two boxes in several materials
cross = lambda a, b: scene(lambda: ("up", (0, 0, 0), (1, 1, 4), a()), lambda: ("across", (0, 0, 0), (4, .8, .8), b()))
solid = lambda: material("brick", [255])
for name, other, why in (("keyed", lambda: material("leaf", [0, 255]), None),
                         ("soft", lambda: material("web", [255, 255, 254]), "web.png (soft alpha in the texture)"),
                         ("no_texture", lambda: material("plain"), "plain (texture not readable in Blender)"),
                         ("glass", lambda: material("pane", [255], .5), "pane.png (opacity)")):
    cross(solid, other)
    model, text = export(name, bsp_mode="partial")
    check(f"see-through materials: {why or 'none'}" in text.splitlines(), f"{name}: {why}")
    check("cuts: 0," in text, f"{name}: solid faces are not cut")
cross(solid, lambda: material("wood", [255]))
check("cuts: 0," not in export("all")[1], "all faces: cuts")
full = len(export("all")[0]["polygons"])
model, text = export("hidden", bsp_hidden=True)
check("hidden faces: 0 left out completely" in text and "(1 closed" not in text and len(model["polygons"]) < full,
      f"hidden: {len(model['polygons'])} faces of {full}")
cross(solid, lambda: material("wood", [255]))
box("inside", (0, 0, 1), (.5, .5, .5), bpy.data.materials["brick"])
check("hidden faces: 6 left out completely" in export("inside", bsp_hidden=True)[1], "a box inside a solid is left out")
check("SOLID_OVERLAP" not in export("inside", bsp_mode="partial")[1], "no flicker warning without overlap")
scene(lambda: ("wall", (0, 0, 0), (4, 1, 4), solid()), lambda: ("trim", (0, 0, 0), (1, 1, 1), material("wood", [255])))
check("SOLID_OVERLAP 4 solid" in export("flush", bsp_mode="partial")[1], "flicker warning for faces in one plane")
cross(solid, lambda: material("pane", [255], .5))
bpy.data.objects["across"].parent = bpy.data.objects["up"]
bpy.data.objects["across"].name = "@s01pane"
text = export("moving", bsp_mode="partial")[1]
check("SORTED_ALL" in text and "mode full" in text, "moving part with glass: everything sorted, and said so")
cross(solid, lambda: material("wood", [255]))
bpy.data.objects["across"].parent = bpy.data.objects["up"]
bpy.data.objects["across"].name = "@s01wood"
check("mode partial" in export("moving_solid", bsp_mode="partial")[1], "moving part, all solid: stays uncut")
# hidden faces with the other options: a post through a rail loses its middle
def post():
    cross(solid, lambda: material("wood", [255]))


tool = os.path.join(ROOT, "tools", "order_check", "target", "release", "order_check" + (".exe" if os.name == "nt" else ""))
sys.path.insert(0, os.path.join(ROOT, "tools", "order_check"))
import bin2json  # noqa: E402
sizes = {}
for merge in ("OFF", "FLAT", "FOLDED"):
    post()
    model, _ = export("merge_" + merge, bsp_hidden=True, bsp_merge=merge)
    area = lambda f: mu.geometry.area_tri(*f[:3]) + sum(mu.geometry.area_tri(f[0], *f[i:i + 2]) for i in range(2, len(f) - 1))
    sizes[merge] = sum(area([model["vertices"][v] for v in p["verts"]]) for p in model["polygons"])
    if os.path.exists(tool):
        with open(os.path.join(out, "m.json"), "w", encoding="utf-8") as f, open(os.path.join(out, f"merge_{merge}.bin"), "rb") as b:
            json.dump(bin2json.convert(b.read()), f)
        run = subprocess.run([tool, f.name], capture_output=True, text=True)
        check(run.returncode == 0, f"hidden with Merge faces {merge}: order right {run.stdout[-300:] if run.returncode else ''}")
check(max(sizes.values()) - min(sizes.values()) < 1e-4, f"Merge faces does not bring hidden pieces back or lose others: {sizes}")
check(27.6 - 1e-3 < sizes["OFF"] < 32, f"hidden area is missing, visible area is not: {sizes}")  # 32.08 in all, 27.6 visible
post()
check("hidden faces: 0" in export("both", bsp_hidden=True, bsp_mode="partial")[1], "both options at once")
cross(lambda: material("a.gif", [255]), lambda: material("b", [255]))
bpy.data.images["a.gif.png"].name = "a.gif"
check("cannot read): a.gif" in export("gif", bsp_hidden=True)[1], "colour 0 of a GIF may be a hole: it hides nothing")
cross(solid, lambda: material("later", [255]))
bpy.data.materials["later"].node_tree.nodes["Image Texture"].image = bpy.data.images.new("later.png", 8, 8)
check("later.png (texture not readable" in export("placeholder", bsp_mode="partial")[1], "a placeholder picture is not read")
# Blender hides the alpha of a grey picture too (5.x: 16 bits for a pixel)
chunk = lambda kind, data: struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
with open(os.path.join(out, "grey.png"), "wb") as f:  # 2 x 1, grey with alpha 0 and 255
    f.write(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", 2, 1, 8, 4, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(bytes([0, 200, 0, 200, 255]))) + chunk(b"IEND", b""))
grey = bpy.data.images.load(os.path.join(out, "grey.png"))
check(export_bin.texture_alpha(grey) == (False, True), "grey picture with alpha: its holes are seen")
grey.alpha_mode = 'NONE'
check(export_bin.texture_alpha(grey) is None, "grey picture with its alpha switched off: not read")
# the .bin says leaf.png, the only file is leaf.gif, which the game loads: red (colour 0), then green
os.makedirs(os.path.join(out, "txt16"))
with open(os.path.join(out, "txt16", "leaf.gif"), "wb") as f:
    f.write(bytes.fromhex("474946383961 0200 0100 80 00 00 ff0000 00ff00 2c 0000 0000 0200 0100 00 02 02 44 0a 00 3b"))
leaf = import_bin.load_img(os.path.join(out, "x.bin"), "leaf.png", {"fancy_txtrepl": False}, [])
check(leaf.name == "leaf.png" and export_bin.texture_alpha(leaf) == (False, True), "a GIF under another name keeps its hole colour")
print(f"{len(bad)} failed")
sys.exit(bool(bad))
