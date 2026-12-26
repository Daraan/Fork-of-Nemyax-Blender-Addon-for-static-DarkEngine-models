"""Material files (.mtl) and maps, addon/dark_bin/material_files.py (run inside Blender 4.5 / 5.3):

    blender -b --factory-startup --python-exit-code 1 --python tests/blender/test_materials.py

.mtl text, names and clashes, file states and what is kept, bytes of the packed maps (read from the PNG
file itself), row order, green sign, copy and bake, and that the scene and bpy.data stay as they were.
"""

import os
import struct
import sys
import tempfile
import time
import zlib

import bpy

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "addon"))
from dark_bin import export_bin, material_files as mf  # noqa: E402

failures = []


def check(cond, msg):
    print(("PASS " if cond else "FAIL ") + msg)
    if not cond:
        failures.append(msg)


def folder(*parts):
    path = os.path.join(tempfile.mkdtemp(), *(parts or ("obj", "txt16")))
    os.makedirs(path)
    return path


def put(directory, name, data=b"mine"):
    with open(os.path.join(directory, name), "wb") as f:
        f.write(data)


def get(directory, name):
    with open(os.path.join(directory, name), "rb") as f:
        return f.read()


def pixels(data):
    """(width, height, rows from the top, each a list of pixel tuples) of an unfiltered PNG."""
    w, h, _, kind = struct.unpack(">IIBB", data[16:26])
    n = {2: 3, 6: 4}[kind]
    at, idat = 8, b""
    while at < len(data):
        size, tag = struct.unpack(">I4s", data[at:at + 8])
        body = data[at + 8:at + 8 + size]
        assert struct.unpack(">I", data[at + 8 + size:at + 12 + size])[0] == zlib.crc32(tag + body)
        idat += body if tag == b"IDAT" else b""
        at += 12 + size
    raw = zlib.decompress(idat)
    rows = [raw[y * (n * w + 1) + 1:(y + 1) * (n * w + 1)] for y in range(h)]
    return w, h, [[tuple(r[i:i + n]) for i in range(0, len(r), n)] for r in rows]


def image(name, rows, space="Non-Color"):
    """An image from rows of byte tuples, top row first."""
    img = bpy.data.images.new(name, len(rows[0]), len(rows), alpha=True)
    img.colorspace_settings.name = space
    img.pixels.foreach_set([c / 255 for row in reversed(rows) for p in row for c in (*p, 255)[:4]])
    img.update()
    return img


class Mat:
    """A material with a Principled BSDF and a Base Color image; helpers to link its inputs."""
    def __init__(self, name, texture=None, size=4):
        self.m = bpy.data.materials.new(name)
        if not self.m.node_tree:
            self.m.use_nodes = True
        self.nodes, self.links = self.m.node_tree.nodes, self.m.node_tree.links
        self.bsdf = self.nodes["Principled BSDF"]
        self.m.use_fake_user = True  # counts as used
        if texture:
            self.image("Base Color", bpy.data.images.get(texture)
                       or image(texture, [[(90, 90, 90)] * size] * size, "sRGB"))

    def node(self, kind, **values):
        n = self.nodes.new("ShaderNode" + kind)
        for k, v in values.items():
            n.inputs[k].default_value = v
        return n

    def image(self, socket, img):
        n = self.node("TexImage")
        n.image = img
        self.links.new(n.outputs["Color"], self.bsdf.inputs[socket] if isinstance(socket, str) else socket)
        return n

    def normal_map(self, img, strength=1.0):
        n = self.node("NormalMap", Strength=strength)
        self.links.new(n.outputs[0], self.bsdf.inputs["Normal"])
        self.image(n.inputs["Color"], img)
        return n

    def ramp_bump(self, axis, distance):
        """Bump whose height rises along u (0) or v (1)."""
        coord, sep, bump = self.node("TexCoord"), self.node("SeparateXYZ"), self.node("Bump", Distance=distance)
        self.links.new(coord.outputs["UV"], sep.inputs[0])
        self.links.new(sep.outputs[axis], bump.inputs["Height"])
        self.links.new(bump.outputs[0], self.bsdf.inputs["Normal"])

    def set(self, **values):
        for k, v in values.items():
            self.bsdf.inputs[k.replace("_", " ")].default_value = v
        return self


def clear():
    for coll in (bpy.data.materials, bpy.data.images):
        for item in list(coll):
            coll.remove(item)


def one(mat, directory=None, objs=(), **options):
    return mf.plan(directory or folder(), [mat.m], objs, **options)[0]


def files(t):
    return {f.name: f.data for f in t.files}


def body(t):
    """The .mtl's lines without the two header comments."""
    return t.files[-1].data.decode("ascii").split("\n")[2:-1]


# --- flags and numbers: no maps
clear()
a = Mat("Wall", "wood.gif.001")
t = one(a, maps="FLAGS", alpha="ALPHA_KEY", uv_clamp=True, no_mipmap=True, ani_rate=125,
        ani_mode="WRAP REVERSE", tile_factor=-2)
check([f.name for f in t.files] == ["wood.mtl"] and body(t) == [
    "force_alpha_key", "uv_clamp", "no_mipmap", "ani_rate 125", "ani_mode WRAP REVERSE", "tile_factor -2"],
    f"flags only: {body(t)}")
check(one(a, maps="FLAGS").error.startswith("nothing to write"), "no flag, no maps: nothing to write")
a.set(Roughness=0.25, Metallic=0.0, Specular_IOR_Level=0.5)
check(body(one(a, uv_clamp=True)) == ["uv_clamp", ".ifdef HWTL", "shader specular 0.5 0 0",
                                      "shader gloss 0.75 0", ".endif"], "plain inputs: numbers, factor 0, no map")
a.set(Metallic=0.5)
check(body(one(a, specular_scale=2.0))[1:-1] == [
    "shader specular 1 0 0.5", "shader gloss 0.75 0", "shader environment 0.5 0 0 1"], "metallic, specular_scale")
for bad in ({"maps": "bake"}, {"nonsense": 1}, {"size": "4"}):
    try:
        one(a, **bad)
        check(False, f"{bad} refused")
    except ValueError:
        check(True, f"{bad} refused")

# --- names
check([mf.resource_folder(p) for p in (r"C:\T2\Mod\OBJ\txt16", "/x/obj/txt/", "/tmp/txt", "/tmp/out")]
      == ["obj/txt16", "obj/txt", "obj/txt", "obj/txt16"], "resource folder")
name = "a_name_longer_than_16.png"
check(one(Mat("Long", name), uv_clamp=True).base == name[:16], "a long name is cut as in the .bin")
b, c = Mat("Second", "wood.gif.001"), Mat("Other picture", "wood.png")
d = folder()
ts = mf.plan(d, [a.m, b.m], uv_clamp=True)
check(not ts[0].error and "Other picture" in ts[0].notes[0] and "Wall has the same" in ts[1].error,
      f"one .mtl per texture name: {ts[0].notes}, {ts[1].error}")
Mat("Clash", "wood_n.png")
check("named like the texture wood_n" in one(a).error and not one(a, maps="FLAGS", uv_clamp=True).error,
      "map name = another texture's name")
check("cannot be a file name" in one(Mat("Umlaut", "t\u00fcr.png"), uv_clamp=True).error, "name outside ASCII refused")
check("space" in one(Mat("Space", "my wood.png"), uv_clamp=True).notes[0], "space in the name: note")

# --- states, and what write() keeps
clear()
m = Mat("Wall", "wood.png")
rough = image("rough", [[(10,) * 3] * 4] * 4)
m.image("Roughness", rough)
d = folder()
ts = mf.plan(d, [m.m])
check(os.listdir(d) == [] and [f.state for f in ts[0].files] == ["NEW", "NEW"], "plan writes nothing, state NEW")
mf.write(d, ts)
check(sorted(os.listdir(d)) == ["wood.mtl", "wood_s.png"], "new files are written")
check([f.state for f in one(m, d).files] == ["IDENTICAL"] * 2, "again: IDENTICAL")
ts = mf.plan(d, [m.m], uv_clamp=True)
check([f.state for f in ts[0].files] == ["IDENTICAL", "OURS"], "other options: the .mtl is OURS")
put(d, "wood.mtl", get(d, "wood.mtl").replace(b"\n", b"\r\n"))
check(one(m, d, uv_clamp=True).files[-1].state == "OURS", "other line ends: still OURS")
mf.write(d, ts)
check(b"uv_clamp" in get(d, "wood.mtl") and sorted(os.listdir(d)) == ["wood.mtl", "wood_s.png"],
      "OURS is replaced, no backup, nothing left over")
rough.pixels.foreach_set([0.5] * 64)
ts = mf.plan(d, [m.m], tile_factor=2)
edited, old_map = get(d, "wood.mtl").replace(b"uv_clamp", b"no_mipmap"), get(d, "wood_s.png")
put(d, "wood.mtl", edited)  # between plan and write
lines = mf.write(d, ts)
check(get(d, "wood.mtl") == edited and get(d, "wood_s.png") == ts[0].files[0].data != old_map
      and "kept wood.mtl" in lines[1] and len(lines) == 2, f".mtl edited after plan: kept, our map renewed. {lines}")
check(one(m, d).files[-1].state == "FOREIGN", "hand-edited .mtl: FOREIGN")
put(d, "wood.mtl.bak1", b"older")
mf.write(d, ts, backup=["wood.mtl"])
check(get(d, "wood.mtl.bak2") == edited and get(d, "wood.mtl.bak1") == b"older" and b"tile_factor 2" in get(d, "wood.mtl"),
      "named in backup: the edited file is renamed, older backups stay")
png = get(d, "wood_s.png")
put(d, "wood_s.png", png[:-30] + bytes([png[-30] ^ 1]) + png[-29:])
check(one(m, d).files[0].state == "FOREIGN", "changed map: FOREIGN")
os.remove(os.path.join(d, "wood_s.png"))
put(d, "WOOD_S.DDS")
t = one(m, d)
check((t.files[0].state, t.files[0].old) == ("FOREIGN", ["WOOD_S.DDS"]), "a .dds that would hide the map: FOREIGN")
mf.write(d, [t])
check(sorted(os.listdir(d)) == ["WOOD_S.DDS", "wood.mtl", "wood.mtl.bak1", "wood.mtl.bak2"], "it is kept")
d = folder()
put(d, "wood.mtl", b"uv_clamp\n")
check("does not use the new map wood_s" in mf.write(d, [one(m, d)])[-1], "kept .mtl without our map: warning")

# --- maps copied from images: exact bytes, also where alpha is 0; row order
clear()
m = Mat("Wall", "wood.png", 2)
top, bottom = [(200, 100, 230), (128, 128, 255)], [(0, 1, 2), (255, 254, 253)]
nm = m.normal_map(image("n", [top, bottom]), 0.5)
m.image("Roughness", image("r", [[(0,) * 3, (10,) * 3], [(20,) * 3, (255,) * 3]]))
m.image("Emission Color", image("e", [[(0, 0, 0), (9, 50, 3)], [(255, 0, 0), (0, 0, 0)]], "sRGB"))
m.set(Emission_Strength=2.0, Metallic=0.0, Specular_IOR_Level=0.5)
t = one(m)
f = files(t)
check(pixels(f["wood_n.png"]) == (2, 2, [top, bottom]), "normal map: same bytes, top row first")
check(pixels(f["wood_s.png"])[2] == [[(255, 255, 255, 0), (255, 245, 255, 50)],
                                     [(255, 235, 255, 255), (255, 0, 255, 0)]],
      f"specular map: gloss = 255 - roughness, alpha = glow, RGB kept at alpha 0: {pixels(f['wood_s.png'])[2]}")
check(body(t) == [".ifdef HWTL", "# green 255 = towards the top of the image",
                  "shader map normal obj/txt16/wood_n", "shader normal 0.5",
                  "shader map specular obj/txt16/wood_s", "shader specular 0.5 0 0", "shader gloss 1 1",
                  "shader illumination 2 1", ".endif"], f"text with maps: {body(t)}")
f = files(one(m, green="DOWN"))
check(pixels(f["wood_n.png"])[2] == [[(200, 156, 230), (128, 128, 255)], [(0, 255, 2), (255, 2, 253)]],
      f"green DOWN turns green only, flat stays 128: {pixels(f['wood_n.png'])[2]}")
if hasattr(nm, "convention"):  # Blender 5.x
    nm.convention = "DIRECTX"
    check(pixels(files(one(m))["wood_n.png"])[2][0][0] == (200, 156, 230), "a DirectX image is turned for UP")
    nm.convention = "OPENGL"
check("whole material glow by 1 " in t.notes[-1], "glow map: note about the glow in the .bin")
m.m["bright"] = 1
check("unlit" in "".join(one(m).notes) and "unlit" not in "".join(t.notes), "bright and a normal map: note")
del m.m["bright"]
put(d, "file.png", mf.png(2, 2, [bytes([1, 2, 250, 4]), bytes([9, 8, 7, 6]), b"\xc8" * 4, bytes([0, 9, 128, 255])]))
loaded = bpy.data.images.load(os.path.join(d, "file.png"))
loaded.colorspace_settings.name = "Non-Color"
user = nm.inputs["Color"].links[0].from_node
generated, user.image = user.image, loaded
check(pixels(files(one(m))["wood_n.png"])[2] == [[(250, 7, 200), (4, 6, 200)], [(1, 9, 200), (2, 8, 200)]],
      "image loaded from a file with alpha: same RGB")
user.image = generated
m.set(Emission_Strength=0.0)
check("illumination" not in "".join(body(one(m))), "no emission strength: no glow")
odd = Mat("Odd", "odd.png", 3)
odd.image("Roughness", image("r3", [[(0,) * 3] * 3] * 3))
check("powers of two" in one(odd).error and not one(odd, size=4).error, "size not a power of two refused")
check(tuple(bpy.data.images["r3"].size) == (3, 3) and "r3.001" not in bpy.data.images, "scaled on a copy")
odd.bsdf.inputs["Roughness"].links[0].from_node.image.colorspace_settings.name = "sRGB"
check("Color Space" in one(odd, size=4).notes[0], "roughness image as sRGB: left out with a note")

# --- bake; the user's scene has a selection and is in Edit Mode
scene = bpy.context.scene
cube = bpy.context.object
cube.data.materials.append(m.m)
cube.data.polygons.foreach_set("material_index", [len(cube.data.materials) - 1] * 6)
bpy.ops.object.mode_set(mode='EDIT')


def snapshot():
    data = {p.identifier: sorted(i.name for i in getattr(bpy.data, p.identifier))
            for p in bpy.data.bl_rna.properties if p.type == 'COLLECTION'}
    trees = {x.name: ([(n.name, n.bl_idname) for n in x.node_tree.nodes], len(x.node_tree.links),
                      x.node_tree.nodes.active and x.node_tree.nodes.active.name)
             for x in bpy.data.materials if x.node_tree}
    return (data, trees, bpy.context.scene.name, scene.render.engine, scene.cycles.samples,
            [o.name for o in bpy.context.selected_objects], bpy.context.object.name, bpy.context.mode)


state = snapshot()
f = files(one(m, objs=[cube], maps="BAKE"))  # objs: their UVs must be readable in Edit Mode
got, want = pixels(f["wood_n.png"])[2], [top, bottom]
check(got[0][1] == (128, 128, 255), "flat texel bakes to 128 128 255")
m2 = Mat("Smooth", "smooth.png", 16)
ns = image("n2", [[(128 + x * 3, 128 - y * 3, 235) for x in range(16)] for y in range(16)])
m2.normal_map(ns)
m2.image("Roughness", image("r2", [[(x * 16 + y,) * 3 for x in range(16)] for y in range(16)]))
m2.image("Emission Color", image("e2", [[(x * 16 + y, 0, 0) for x in range(16)] for y in range(16)], "sRGB"))
m2.set(Emission_Strength=1.0)
state = snapshot()
copied, baked = files(one(m2)), files(one(m2, maps="BAKE"))
worst = max(abs(p - q) for row, row2 in zip(pixels(copied["smooth_s.png"])[2], pixels(baked["smooth_s.png"])[2])
            for x, y in zip(row, row2) for p, q in zip(x, y))
check(worst <= 1, f"bake = copy for gloss and glow (largest difference {worst} of 255)")


def unit(p):
    v = [c / 127.5 - 1 for c in p]
    s = sum(c * c for c in v) ** 0.5
    return [c / s for c in v]


worst = max(abs(p - q) for row, row2 in zip(pixels(copied["smooth_n.png"])[2], pixels(baked["smooth_n.png"])[2])
            for x, y in zip(row, row2) for p, q in zip(unit(x), unit(y)))
check(worst < 0.02, f"bake = copy for normals, after normalizing (largest difference {worst:.4f})")
check(snapshot() == state, "scene, mode, selection, node trees and bpy.data as before")

m3 = Mat("Bump", "bump.png", 8)
flat = Mat("Flat", "flat.png", 8)
flat.links.new(flat.node("Bump", Height=0.3).outputs[0], flat.bsdf.inputs["Normal"])
t = one(flat, maps="BAKE")
check(any("flat everywhere" in n for n in t.notes), "flat normal map: note")
rows = pixels(files(t)["flat_n.png"])[2]
check({p for r in rows for p in r} == {(128, 128, 255)}, "flat surface: 128 128 255 everywhere")
m3.ramp_bump(1, 0.5)
up, down = (pixels(files(one(m3, maps="BAKE", green=g))["bump_n.png"])[2][4][4] for g in ("UP", "DOWN"))
check(up[1] < 100 and down[1] > 156 and abs(up[0] - 128) <= 1, f"height rises to the top: green UP {up}, DOWN {down}")
m3.ramp_bump(0, 0.5)
right = pixels(files(one(m3, maps="BAKE"))["bump_n.png"])[2][4][4]
check(right[0] < 100 and abs(right[1] - 128) <= 1, f"height rises to the right: red {right}")
bpy.ops.object.mode_set(mode='OBJECT')
cube.data.materials.clear()
cube.data.materials.append(m3.m)
steep = right[0]
cube.scale = (4, 4, 4)
bpy.context.view_layer.update()
shallow = pixels(files(one(m3, objs=[cube], maps="BAKE"))["bump_n.png"])[2][4][4][0]
check(steep < shallow < 128, f"the same bump on a bigger object is flatter: red {steep} against {shallow}")
noise = Mat("Noise", "noise.png")
noise.links.new(noise.node("TexNoise").outputs[0], noise.bsdf.inputs["Roughness"])
check("flat square" in one(noise, maps="BAKE").notes[0] and "needs BAKE" in one(noise).notes[0],
      "procedural texture: BAKE notes the flat square, IMAGES leaves it out")
glow = Mat("Imported", "glow.png").set(Emission_Strength=1.0)  # as the importer builds a plain glow
em, conv = glow.node("Emission", Strength=0.5), glow.node("ShaderToRGB")
glow.links.new(em.outputs[0], conv.inputs[0])
glow.links.new(conv.outputs[0], glow.bsdf.inputs["Emission Color"])
check([f.name for f in one(glow, maps="BAKE").files] == ["glow.mtl"], "the importer's plain glow needs no map")

# --- time at large sizes, for docs/dev/material-files.md
for size in (1024, 2048, 4096):
    px = bytes(range(256)) * (size * size // 256)
    img = bpy.data.images.new("big", size, size, alpha=True)
    t0 = time.perf_counter()
    mf.planes(img)
    t1 = time.perf_counter()
    mf.png(size, size, [px, px, px, px])
    t2 = time.perf_counter()
    bpy.data.images.remove(img)
    print(f"time {size}: read 4 channels {t1 - t0:.2f} s, pack and write PNG {t2 - t1:.2f} s")

print(f"{bpy.app.version_string}: {len(failures)} failure(s)")
sys.exit(1 if failures else 0)
