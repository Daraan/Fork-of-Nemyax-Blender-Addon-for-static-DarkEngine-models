"""EXPERIMENTAL: build the DromEd test package for .mtl files and maps (docs/dev/material-files.md).

    blender -b --factory-startup --python-exit-code 1 --python tools/materials/test_package.py -- \
        --out FOLDER [--core PATH/core/python]

Writes FOLDER/mtl_test.zip: models, textures, maps, .mtl files and a README with the steps. All
pictures are computed here. --core: a folder with the native darkbsp (core/build_wheel.sh), if this
checkout has none; the model with cut faces needs it.
"""

import argparse
import math
import os
import re
import sys
import zipfile

import bpy

sys.dont_write_bytecode = True  # no __pycache__ in the repository
REPO = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
ap = argparse.ArgumentParser(prog="test_package.py", description=__doc__.split("\n\n")[0])
ap.add_argument("--out", required=True)
ap.add_argument("--core", default=os.path.join(REPO, "core", "python"))
args = ap.parse_args(sys.argv[sys.argv.index("--") + 1:])
sys.path[:0] = [os.path.join(REPO, "addon"), args.core]
import dark_bin  # noqa: E402
from dark_bin import export_bin, material_files as mf  # noqa: E402

SIZE = 128
OBJ = os.path.join(args.out, "mtl_test", "obj")
TXT = os.path.join(OBJ, "txt16")
os.makedirs(TXT, exist_ok=True)
dark_bin.register()
for coll in (bpy.data.objects, bpy.data.materials):
    for item in list(coll):
        coll.remove(item)


# --- pictures: functions of (x, y) in pixels, y up, as image planes bottom row first -----------

def plane(f):
    return bytes([max(0, min(255, round(f(x + 0.5, y + 0.5)))) for y in range(SIZE) for x in range(SIZE)])


def arrow(x, y):
    """The yellow arrow near the top of every texture: it points to the top of the image."""
    return (abs(x - 64) < (120 - y) * 0.8 and 108 < y < 120) or (abs(x - 64) < 3 and 96 < y <= 108)


def height(x, y):
    """A dome left of the middle, a small one to its right, and a frame: raised, in pixels."""
    h = 0.0
    for cx, cy, r in ((44, 52, 28), (96, 40, 14)):
        d = (x - cx) ** 2 + (y - cy) ** 2
        h += math.sqrt(1.6 * r * r - d) - math.sqrt(0.6) * r if d < r * r else 0.0
    return h + 3.0 * (1 - min(1.0, max(0.0, (min(x, y, SIZE - x, SIZE - y) - 4) / 4)))


def texture(name, colour=(150, 150, 150), alpha=None):
    """Base texture: plain, so every bump you see comes from the map. Written as PNG and loaded."""
    planes = [plane(lambda x, y, i=i: (230, 200, 40)[i] if arrow(x, y) else colour[i]) for i in range(3)]
    path = os.path.join(TXT, name + ".png")
    with open(path, "wb") as f:
        f.write(mf.png(SIZE, SIZE, planes + ([plane(alpha)] if alpha else [])))
    img = bpy.data.images.load(path)
    img.name = name + ".png"
    return img


def data_image(name, planes, space="Non-Color"):
    img = bpy.data.images.new(name, SIZE, SIZE, alpha=True)
    img.colorspace_settings.name = space
    px = [1.0] * (4 * SIZE * SIZE)
    for i, p in enumerate(planes):
        px[i::4] = [v / 255 for v in p]
    img.pixels.foreach_set(px)
    return img


def normal(x, y, i):
    dx, dy = height(x + 0.5, y) - height(x - 0.5, y), height(x, y + 0.5) - height(x, y - 0.5)
    length = math.sqrt(dx * dx + dy * dy + 1)
    return 127.5 + 127.5 * (-dx, -dy, 1)[i] / length


NORMAL = data_image("bumps", [plane(lambda x, y, i=i: normal(x, y, i)) for i in range(3)])
STEPS = data_image("steps", [plane(lambda x, y: 230 - 60 * (int(x) // 32))] * 3)
SPOTS = data_image("spots", [plane(lambda x, y: 255 if (x - 64) ** 2 + (y - 48) ** 2 < 400 else 0)] * 3, "sRGB")


# --- materials and models ------------------------------------------------------------------------

def material(name, colour=(150, 150, 150), alpha=None, links=(), **values):
    m = bpy.data.materials.new(name)
    if not m.node_tree:
        m.use_nodes = True
    nodes, new = m.node_tree.nodes, m.node_tree.links.new
    bsdf = nodes["Principled BSDF"]
    values = {"Roughness": 1.0, "Specular IOR Level": 0.0, **values}
    for k, v in values.items():
        bsdf.inputs[k].default_value = v
    for socket, img in [("Base Color", texture(name, colour, alpha)), *links]:
        tex = nodes.new("ShaderNodeTexImage")
        tex.image = img
        target = bsdf.inputs[socket]
        if socket == "Normal":
            nm = nodes.new("ShaderNodeNormalMap")
            new(nm.outputs[0], target)
            target = nm.inputs["Color"]
        new(tex.outputs["Color"], target)
    return m


SQUARE = ((0, 0), (1, 0), (1, 1), (0, 1))
MIRROR = ((1, 0), (0, 0), (0, 1), (1, 1))
TURNED = ((0, 1), (0, 0), (1, 0), (1, 1))
UPSIDE = ((1, 1), (0, 1), (0, 0), (1, 0))


def box(name, m, lo, hi, front=(SQUARE,)):
    """A box; front and back are divided into len(front) squares side by side with these UVs."""
    vs, fs, uvs = [], [], []

    def quad(a, b, c, d, uv=SQUARE):
        fs.append(tuple(range(len(vs), len(vs) + 4)))
        vs.extend((a, b, c, d))
        uvs.extend(uv)
    (x0, y0, z0), (x1, y1, z1) = lo, hi
    n = len(front)
    for i, uv in enumerate(front):
        a, b = x0 + (x1 - x0) * i / n, x0 + (x1 - x0) * (i + 1) / n
        quad((a, y0, z0), (b, y0, z0), (b, y0, z1), (a, y0, z1), uv)
        quad((x1 + x0 - a, y1, z0), (x1 + x0 - b, y1, z0), (x1 + x0 - b, y1, z1), (x1 + x0 - a, y1, z1), uv)
    quad((x1, y0, z0), (x1, y1, z0), (x1, y1, z1), (x1, y0, z1))
    quad((x0, y1, z0), (x0, y0, z0), (x0, y0, z1), (x0, y1, z1))
    quad((x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1))
    quad((x0, y1, z0), (x1, y1, z0), (x1, y0, z0), (x0, y0, z0))
    return mesh(name, m, vs, fs, uvs)


def mesh(name, mats, vs, fs, uvs, slots=None):
    me = bpy.data.meshes.new(name)
    me.from_pydata(vs, [], fs)
    me.uv_layers.new(name="UVMap").data.foreach_set("uv", [c for uv in uvs for c in uv])
    for m in mats if isinstance(mats, list) else [mats]:
        me.materials.append(m)
    if slots:
        me.polygons.foreach_set("material_index", slots)
    ob = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(ob)
    return ob


def column(name, m):
    """8 sides, smooth light normals, the texture four times around."""
    n, vs, fs, uvs = 8, [], [], []
    for i in range(n):
        a, b = (2 * math.pi * k / n for k in (i, i + 1))
        fs.append(tuple(range(len(vs), len(vs) + 4)))
        vs += [(2 * math.cos(t), 2 * math.sin(t), z) for t, z in ((a, -1.5), (b, -1.5), (b, 1.5), (a, 1.5))]
        u = i / 2 % 1
        uvs += [(u, 0), (u + 0.5, 0), (u + 0.5, 1), (u, 1)]
    ob = mesh(name, m, vs, fs, uvs)
    bpy.ops.object.select_all(action='DESELECT')
    bpy.context.view_layer.objects.active = ob
    ob.select_set(True)
    bpy.ops.object.mode_set(mode='EDIT')
    bpy.ops.mesh.select_all(action='SELECT')
    bpy.ops.mesh.remove_doubles()  # shared corners, so the light normals are smooth
    bpy.ops.object.mode_set(mode='OBJECT')
    return ob


def two_panels(name, m, behind):
    """A small panel in front of a larger one, both facing -y. The front one comes first in the
    file: wrong for painting in file order, right only with a depth test."""
    vs = [(-1, -1, -1), (1, -1, -1), (1, -1, 1), (-1, -1, 1), (-2, 1, -2), (2, 1, -2), (2, 1, 2), (-2, 1, 2)]
    return mesh(name, [m, behind], vs, [(0, 1, 2, 3), (4, 5, 6, 7)], SQUARE * 2, [0, 1])


def export(ob, sorting="none", **props):
    bpy.ops.object.select_all(action='DESELECT')
    ob.select_set(True)
    path = os.path.join(OBJ, ob.name + ".bin")
    result = bpy.ops.export_scene.dark_bin(filepath=path, sorting=sorting, export_filter="selected",
                                           **{"shading": "FLAT", **props})
    assert result == {'FINISHED'}, ob.name
    return "\n".join(export_bin.LAST_REPORT["lines"])


CUBE = (-2, -2, -2), (2, 2, 2)
NM = [("Normal", NORMAL)]
report = {}


def model(ob, sorting="none", export_with={}, mtl=True, **options):
    """Export, and the .mtl and maps of its first material."""
    report[ob.name] = export(ob, sorting, **export_with)
    if mtl:
        plan = mf.plan(TXT, [ob.data.materials[0]], [ob], **options)
        list(mf.make(plan))
        lines = mf.write(plan)
        assert not any(x.startswith(("error", "warning")) for x in lines), lines


model(box("mt_plain", material("mt_plain"), *CUBE), mtl=False)
model(box("mt_flag", material("mt_flag"), *CUBE), maps="FLAGS", tile_factor=-4)
model(box("mt_num", material("mt_num", **{"Roughness": 0.7, "Specular IOR Level": 1.0}), *CUBE))
model(box("mt_up", material("mt_up", links=NM), *CUBE))
model(box("mt_down", material("mt_down", links=NM), *CUBE), green="DOWN")
model(box("mt_uv", material("mt_uv", links=NM), (-8, -1, -2), (8, 1, 2), (SQUARE, MIRROR, TURNED, UPSIDE)))
model(column("mt_round", material("mt_round", links=NM)), export_with={"shading": "SMOOTH"})
model(column("mt_round_fl", material("mt_round_fl", links=NM)))
unlit = material("mt_bright", links=NM)
unlit["bright"] = 1
model(box("mt_bright", unlit, *CUBE))
model(box("mt_gloss", material("mt_gloss", links=[("Roughness", STEPS)], **{"Specular IOR Level": 1.0}), *CUBE))
model(box("mt_glow", material("mt_glow", links=[("Emission Color", SPOTS)], **{"Emission Strength": 1.0}), *CUBE))
spot = material("mt_glow_map", links=[("Emission Color", SPOTS)], **{"Emission Strength": 1.0})
model(box("mt_glow_map", spot, *CUBE), export_with={"bright": False})
env = material("mt_env", links=[("Roughness", STEPS)], **{"Specular IOR Level": 1.0, "Metallic": 1.0})
model(box("mt_env", env, *CUBE))
# a fin through a block: the BSP step cuts faces that carry the map
cut = material("mt_cut", links=NM)
one, two = box("mt_cut", cut, (-2, -2, -2), (2, 2, 2)), box("fin", cut, (-3, -0.5, -1), (3, 0.5, 3))
bpy.ops.object.select_all(action='DESELECT')
for o in (one, two):
    o.select_set(True)
bpy.context.view_layer.objects.active = one
bpy.ops.object.join()
model(one, "tree")
cuts = int(re.search(r"cuts: (\d+)", report["mt_cut"])[1])
assert cuts, "no cut: this needs the native core, see --core"
# does the order of faces still matter? alpha 0 in the four corners of the small red panel


def corners(x, y):
    return 0 if min(x, SIZE - x) + min(y, SIZE - y) < 24 else 255


behind = material("mt_behind", (40, 150, 60))
for name, alpha, flag in (("mt_ord_opq", None, "OPAQUE"), ("mt_ord_key", corners, "ALPHA_KEY"),
                          ("mt_ord_full", corners, "FULL_ALPHA")):
    model(two_panels(name, material(name, (190, 50, 40), alpha), behind), maps="FLAGS", alpha=flag)

# what Blender shows for two of them, light from above
scene = bpy.context.scene
for o in bpy.data.objects:
    o.hide_render = o.name not in ("mt_up", "mt_uv")
bpy.data.objects["mt_up"].location.x = -11.5
sun = bpy.data.objects.new("sun", bpy.data.lights.new("sun", "SUN"))
sun.data.energy, sun.rotation_euler = 3, (math.radians(35), 0, 0)
camera = bpy.data.objects.new("camera", bpy.data.cameras.new("camera"))
camera.location, camera.rotation_euler = (-2.75, -40, 0), (math.pi / 2, 0, 0)
camera.data.type, camera.data.ortho_scale = "ORTHO", 23
for o in (sun, camera):
    scene.collection.objects.link(o)
scene.camera, scene.render.engine, scene.cycles.samples = camera, "CYCLES", 16
scene.render.resolution_x, scene.render.resolution_y = 920, 200
picture = os.path.join(args.out, "blender_render.png")
scene.render.filepath = picture
bpy.ops.render.render(write_still=True)
with open(picture, "rb") as src, open(os.path.join(args.out, "mtl_test", "blender.png"), "wb") as dst:
    data = src.read()  # without the text chunks: they can hold the path and the date
    at = 8
    dst.write(data[:8])
    while at < len(data):
        end = at + 12 + int.from_bytes(data[at:at + 4], "big")
        if data[at + 4:at + 8] in (b"IHDR", b"PLTE", b"IDAT", b"IEND"):
            dst.write(data[at:end])
        at = end
os.remove(picture)

README = f"""# .mtl test for NewDark 1.29 (HWTL)

EXPERIMENTAL. Nobody has tried these files in the game. Every "should" below follows from NewDark's
documents or is a guess; your answers settle it. All pictures are made by a script.

## Set up

1. Copy the folder `obj` into a mod folder that `mod_path` lists (or into an FM). Textures and .mtl files
   are in `obj/txt16`.
2. Use the DromEd or game exe with HWTL (NewDark 1.29). Look at the objects in game mode.
3. A bare room, about 40 units wide, little ambient light. Create one object per model: Shape > Model Name =
   `mt_up` and so on. Leave space to walk around them.
4. Light A: a normal, static light. Light B: a light with the AnimLight property, above and in front of
   the objects. Relight after every change.

The yellow arrow on each side of a model points to the top of its texture (`mt_uv` turns some on purpose).

## Look at these in this order

| Model | What is in it | Question |
|---|---|---|
| `mt_plain` | no .mtl | The control: a flat grey cube |
| `mt_flag` | .mtl with `tile_factor -4`, no HWTL needed | 4 x 4 arrows per side? If only one, the .mtl files are not found: check the folder first, the rest means nothing |
| `mt_num` | `shader specular` and `shader gloss` as numbers, no maps | Does it shine under light B, unlike `mt_plain`? Then `shader` lines work on objects |
| `mt_up`, `mt_down` | the same bumps; green turned round | Two domes and a raised frame? With light B above, the domes must be bright on the side of the light. Which of the two is right? |
| `mt_uv` | front, from left: normal, mirrored, turned by 90 degrees, upside down | Do the big domes of all four get the light from the same side? A wrong one shows that such UVs fail |
| `mt_cut` | a block with a fin; faces cut by the BSP step ({cuts} cuts) | Do you see seams or jumps in the light across the uncut-looking sides? |
| `mt_round`, `mt_round_fl` | column, 8 sides, the same map; export option Shading: Smooth / Flat | Smooth: round and bumpy at once? Flat: eight bumpy flat sides? If both look the same, HWTL ignores the light normals of the .bin on mapped faces |
| `mt_bright` | material property `bright` (unlit faces) and the bump map | Always full brightness without bumps? Or does HWTL light it? |
| `mt_gloss` | gloss in four steps from left to right | Do the highlights go from wide to small? |
| `mt_glow` | glow map with a round spot, alpha 0 elsewhere; the .bin also says "whole material glows" | Turn all lights off. Only the spot, or the whole side? |
| `mt_glow_map` | the same, .bin exported without *Use Emission* | Only the spot? |
| `mt_env` | metal, reflection 1 | Does it mirror the room? Sharper to the right? |
| `mt_ord_opq`, `mt_ord_key`, `mt_ord_full` | a red panel in front of a green one, in the wrong file order; opaque, `force_alpha_key`, `force_full_alpha` | Look from the red side. Red in front: the engine depth-tests inside the object. Green over red: it does not |

`blender.png`: `mt_up` and the front of `mt_uv` in Blender with a light from above (not the game):

![mt_up and mt_uv in Blender](blender.png)

## Then compare

For `mt_up`, `mt_gloss` and the three `mt_ord_*`:

1. console command `toggle_hwtl_enable`: what changes?
2. light B off, only the static light A: do bumps still show?

## Answers

| Model | HWTL on, light B | HWTL off | only static light |
|---|---|---|---|
""" + "".join(f"| `{n}` | | | |\n" for n in report)
with open(os.path.join(args.out, "mtl_test", "README.md"), "w", encoding="utf-8", newline="\n") as f:
    f.write(README)
with zipfile.ZipFile(os.path.join(args.out, "mtl_test.zip"), "w", zipfile.ZIP_DEFLATED) as z:
    for root, _, names in os.walk(os.path.join(args.out, "mtl_test")):
        for n in sorted(names):
            p = os.path.join(root, n)
            z.write(p, os.path.relpath(p, args.out))
print(f"mt_cut: {cuts}")
print("written:", len(report), "models")
