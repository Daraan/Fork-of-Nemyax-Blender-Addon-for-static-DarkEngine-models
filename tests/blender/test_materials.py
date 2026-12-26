"""Material files (.mtl) and maps, addon/dark_bin/material_files.py (run inside Blender 4.5 / 5.3):

    blender -b --factory-startup --python-exit-code 1 --python tests/blender/test_materials.py

.mtl text, names and clashes, the quick list, progress and cancel, file states and what is kept, failed
writes, bytes of the packed maps (read from the PNG file itself), row order, green sign, copy and bake,
sources that are also outputs, and that the scene and bpy.data stay as they were.
"""

import os
import struct
import sys
import tempfile
import zlib

import addon_utils
import bpy

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "addon"))
import dark_bin  # noqa: E402
from dark_bin import binreader, export_bin, material_files as mf  # noqa: E402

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


def made(directory, mats, objs=(), **options):
    p = mf.plan(directory, mats, objs, **options)
    list(mf.make(p))
    return p


def one(mat, directory=None, objs=(), **options):
    return made(directory or folder(), [mat.m], objs, **options).textures[0]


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
a.set(Roughness=0.0)
check("shader gloss 0.99 0" in body(one(a)), "roughness 0: gloss stays below 1")
for bad in ({"maps": "bake"}, {"nonsense": 1}, {"size": "4"}, {"size": True}, {"per_material": {"Wall": {"maps": "BAKE"}}},
            {"per_material": {"Wall": {"alpha": 1}}}):
    p = mf.plan(folder(), [a.m], **bad)
    check("option" in p.error and not p.textures and mf.write(p) == [f"error: {p.error}"], f"{bad}: {p.error}")
for path in ("", os.path.join(folder(), "nope")):
    check("does not exist" in mf.plan(path, [a.m]).error, f"missing folder {path[-4:]!r}: text, no exception")
two = Mat("Other", "other.png")
p = made(folder(), [a.m, two.m], maps="FLAGS", tile_factor=2, per_material={"Wall": {"tile_factor": 4, "uv_clamp": True}})
check([body(t) for t in p.textures] == [["uv_clamp", "tile_factor 4"], ["tile_factor 2"]], "flags per material")
nothing = Mat("Nothing", None)
nothing.nodes.remove(nothing.bsdf)
check(one(nothing).error == "no Principled BSDF" and body(one(nothing, uv_clamp=True)) == ["uv_clamp"],
      "no Principled BSDF: flags only, or an error")

# --- names
check([mf.resource_folder(p) for p in (r"C:\T2\Mod\OBJ\txt16", "/x/obj/txt/", "/tmp/txt", "/tmp/out")]
      == ["obj/txt16", "obj/txt", "obj/txt", "obj/txt16"], "resource folder")
name = "a_name_longer_than_16.png"
check(one(Mat("Long", name), uv_clamp=True).base == name[:16], "a long name is cut as in the .bin")
b, c = Mat("Second", "wood.gif.001"), Mat("Other picture", "wood.png")
for x in (a, b, c):
    x.set(Roughness=0.0, Metallic=0.5, Specular_IOR_Level=0.5)
d = folder()
ts = mf.plan(d, [a.m, b.m]).textures
check(ts[0].files and not any("needs another" in n for n in ts[0].notes) and not ts[1].files and not ts[1].error
      and ts[1].notes == ["the same files as for material Wall"], f"two materials, one texture, same needs: {ts[1].notes}")
b.set(Roughness=0.25)
ts = made(d, [a.m, b.m]).textures
check(ts[0].files and "Second has the same texture and needs another" in ts[0].notes[0]
      and "needs: shader gloss 0.75 0." in ts[1].error, f"other needs: warning before anything is written. {ts[1].error}")
ts = mf.plan(d, [a.m]).textures
check(sum("Second has the same texture and needs another .mtl: shader gloss 0.75 0." in n for n in ts[0].notes) == 1
      and not any("Other picture" in n for n in ts[0].notes), "the other material is not in the plan: the same warning")
b.set(Roughness=0.0)
b.image("Roughness", image("other source", [[(3,) * 3] * 4] * 4))
a.image("Roughness", image("one source", [[(9,) * 3] * 4] * 4))
check("needs: Roughness from other source" in mf.plan(d, [a.m, b.m]).textures[1].error, "same text, other image: seen")
for x in (a, b):
    x.links.remove(x.bsdf.inputs["Roughness"].links[0])
check("no texture wood " in " ".join(one(a, d).notes), "the texture is not in the folder: note")
put(d, "WOOD.DDS")
check("no texture" not in " ".join(one(a, d).notes), "it is there, with another extension: no note")
Mat("Clash", "wood_n.png")
check("named like the texture wood_n" in one(a).error and not one(a, maps="FLAGS", uv_clamp=True).error,
      "map name = another texture's name")
check("cannot be a file name" in one(Mat("Umlaut", "t\u00fcr.png"), uv_clamp=True).error, "name outside ASCII refused")
# the names in a real .bin, with the exporter's option on and off
dark_bin.register()
clear()
bpy.data.objects["Cube"].hide_set(True)
picks = [("brick", "brick.png"), ("brick copy", "brick.png.001"), ("wood.001", "wood.tga.002"), ("plain", None),
         ("mat_longer_than_16_a", "a_name_longer_than_16_a.png"), ("mat_longer_than_16_b", "a_name_longer_than_16_b.png"),
         ("Stone.gif.004", None)]
mats = [Mat(*x).m for x in picks]
me = bpy.data.meshes.new("strip")
me.from_pydata([(x, y, 0) for x in range(len(mats) + 1) for y in (0, 1)], [],
               [(2 * i, 2 * i + 2, 2 * i + 3, 2 * i + 1) for i in range(len(mats))])
me.uv_layers.new()
for x in mats:
    me.materials.append(x)
me.polygons.foreach_set("material_index", range(len(mats)))
strip = bpy.data.objects.new("strip", me)
bpy.context.scene.collection.objects.link(strip)
bpy.context.view_layer.update()
for flag in (True, False):
    path = os.path.join(folder(), "strip.bin")
    bpy.ops.export_scene.dark_bin(filepath=path, node_texture=flag, sorting="none")
    with open(path, "rb") as f:
        written = [x[0].rstrip(b"\0").decode("ascii") for x in binreader.read_bin(f.read())["materials"]]
    p = made(folder(), export_bin.gather_materials([strip])[0], maps="IMAGES", node_texture=flag)
    mtls = list(dict.fromkeys(t.base for t in p.textures))  # two materials, one texture: one entry
    check(mtls == [os.path.splitext(x)[0] for x in written] and not any(t.error for t in p.textures)
          and {f.name for t in p.textures for f in t.files} == {os.path.splitext(x)[0] + ".mtl" for x in written},
          f"option {flag}: .bin {written}, .mtl {mtls}")
check("probably does not count" in " ".join(mf.plan(folder(), [mats[2]], node_texture=False).textures[0].notes),
      "material name wood.001 as texture name: note")
bpy.data.objects.remove(strip)
bpy.data.meshes.remove(me)
bpy.data.objects["Cube"].hide_set(False)
check("space" in one(Mat("Space", "my wood.png"), uv_clamp=True).notes[0], "space in the name: note")

# --- quick list, progress, cancel
clear()
m = Mat("Wall", "wood.png")
rough = image("rough", [[(10,) * 3] * 4] * 4)
m.image("Roughness", rough)
n = Mat("Door", "door.png")
n.image("Metallic", rough)
d = folder()
real = mf.planes, mf.baked_maps
mf.planes = mf.baked_maps = None  # a call would fail
plans = [mf.plan(d, [m.m, n.m], maps=k) for k in ("IMAGES", "BAKE")]
mf.planes, mf.baked_maps = real
for p in plans:
    check([[(f.name, f.state, f.data is None) for f in t.files] for t in p.textures] == [
        [("wood_s.png", "NEW", True), ("wood.mtl", "NEW", False)],
        [("door_s.png", "NEW", True), ("door.mtl", "NEW", False)]], "plan() lists all files, reads no pixels, bakes nothing")
check("not made yet" in mf.write(plans[0])[0] and os.listdir(d) == [], "write() before make() writes nothing")
steps = mf.make(plans[1])
check([next(steps), next(steps)] == [(0, 2, "Wall"), (1, 2, "Door")], "make() says how far it is")
images = len(bpy.data.images)
steps.close()
check(plans[1].textures[0].files[0].data and plans[1].textures[1].files[0].data is None
      and len(bpy.data.images) == images and len(bpy.data.scenes) == 1 and os.listdir(d) == [],
      "cancelled after the first material: nothing written, nothing left in Blender")
p = mf.plan(d, [m.m, n.m])
n.m.name = "Gate"
m.links.remove(m.bsdf.inputs["Roughness"].links[0])
list(mf.make(p))
check("changed" in p.textures[0].error and "renamed" in p.textures[1].error, "materials changed since plan(): errors")
n.m.name = "Door"
m.image("Roughness", rough)
p = made(d, [m.m, n.m])
check([type(f.data) for t in p.textures for f in t.files] == [bytes] * 4
      and not any(isinstance(v, bpy.types.ID) for t in p.textures for v in vars(t).values()), "a plan holds text and bytes only")

# --- states, and what write() keeps
d = folder()
p = made(d, [m.m])
check(os.listdir(d) == [] and [f.state for f in p.textures[0].files] == ["NEW", "NEW"], "plan writes nothing, state NEW")
mf.write(p)
check(sorted(os.listdir(d)) == ["wood.mtl", "wood_s.png"], "new files are written")
check([f.state for f in one(m, d).files] == ["IDENTICAL"] * 2, "again: IDENTICAL")
check([f.state for f in mf.plan(d, [m.m]).textures[0].files] == ["OURS", "IDENTICAL"], "before make() a map of ours is OURS")
p = made(d, [m.m], uv_clamp=True)
check([f.state for f in p.textures[0].files] == ["IDENTICAL", "OURS"], "other options: the .mtl is OURS")
put(d, "wood.mtl", get(d, "wood.mtl").replace(b"\n", b"\r\n"))
check(one(m, d, uv_clamp=True).files[-1].state == "OURS", "other line ends: still OURS")
mf.write(p)
check(b"uv_clamp" in get(d, "wood.mtl") and sorted(os.listdir(d)) == ["wood.mtl", "wood_s.png"],
      "OURS is replaced, no backup, nothing left over")
rough.pixels.foreach_set([0.5] * 64)
p = made(d, [m.m], tile_factor=2)
edited, old_map = get(d, "wood.mtl").replace(b"uv_clamp", b"no_mipmap"), get(d, "wood_s.png")
put(d, "wood.mtl", edited)  # between plan and write
lines = mf.write(p)
check(get(d, "wood.mtl") == edited and get(d, "wood_s.png") == p.textures[0].files[0].data != old_map
      and "kept wood.mtl" in lines[1] and len(lines) == 2, f".mtl edited after plan: kept, our map renewed. {lines}")
f = one(m, d).files[-1]
check((f.state, f.why) == ("FOREIGN", "edited, or not ours"), "hand-edited .mtl: FOREIGN")
put(d, "wood.mtl.bak1", b"older")
mf.write(p, backup=["wood.mtl"])
check(get(d, "wood.mtl.bak2") == edited and get(d, "wood.mtl.bak1") == b"older" and b"tile_factor 2" in get(d, "wood.mtl"),
      "named in backup: the edited file is renamed, older backups stay")
data = get(d, "wood_s.png")
put(d, "wood_s.png", data[:-30] + bytes([data[-30] ^ 1]) + data[-29:])
check(one(m, d).files[0].state == "FOREIGN", "changed map: FOREIGN")
os.remove(os.path.join(d, "wood_s.png"))
put(d, "WOOD_S.DDS")
p = made(d, [m.m])
f = p.textures[0].files[0]
check((f.state, f.old) == ("FOREIGN", ["WOOD_S.DDS"]) and "another extension" in f.why, "a .dds that would hide the map: FOREIGN")
mf.write(p)
check("WOOD_S.DDS" in os.listdir(d) and "wood_s.png" not in os.listdir(d), "it is kept")
mf.write(p, backup=["wood_s.png"])
check(get(d, "WOOD_S.DDS.bak1") == b"mine" and "WOOD_S.DDS" not in os.listdir(d) and get(d, "wood_s.png") == f.data,
      "named in backup: the .dds is renamed, so our map is the one the game finds")
d = folder()
put(d, "wood.mtl", b"uv_clamp\n")
check("does not use the new map wood_s" in mf.write(made(d, [m.m]))[-1], "kept .mtl without our map: warning")
d = folder()
put(d, "wood_s.png")
lines = mf.write(made(d, [m.m]))
check("now uses wood_s.png, which we did not make" in lines[-1] and get(d, "wood_s.png") == b"mine",
      f"new .mtl with somebody else's map: warning. {lines[-1]}")

# --- a file belongs to the texture, not to a material
d = folder()
mf.write(made(d, [m.m]))
m.m.name = "Renamed"
p = made(d, [m.m])
check([(f.state, f.why) for f in p.textures[0].files] == [("OURS", "last written for material Wall")] * 2,
      "material renamed: still ours, with a line about it")
lines = mf.write(p)
check(lines == ["wood_s.png: written (last written for material Wall)", "wood.mtl: written (last written for material Wall)"]
      and [f.state for f in one(m, d).files] == ["IDENTICAL"] * 2, f"replaced, and the report says so: {lines}")
m.m.name = "Wall"

# --- failed writes: whole files or none, and the report survives
d = folder()
put(d, "wood_s.png")
p = made(d, [m.m, n.m])
real = os.rename


def rename(a, b):
    if b.endswith("wood_s.png") and a.endswith(mf.TMP):
        raise OSError(28, "No space left on device")
    real(a, b)


os.rename = rename
lines = mf.write(p, backup=["wood_s.png"])
os.rename = real
check(lines[0] == "error: wood_s.png: not written: No space left on device" and get(d, "wood_s.png") == b"mine"
      and sorted(os.listdir(d)) == ["door.mtl", "door_s.png", "wood_s.png"],
      f"move fails: old file back in place, no .mtl without its map, other materials written. {lines}")


os.rename = lambda a, b: rename(a, b) if ".bak" in b else rename("", "wood_s.png" + mf.TMP) if ".bak" in a else rename(a, b)
lines = mf.write(p, backup=["wood_s.png"])
os.rename = real
check(any("wood_s.png is now called wood_s.png.bak1" in x for x in lines) and get(d, "wood_s.png.bak1") == b"mine",
      f"putting the old file back fails too: the report names it. {lines}")


class Full:
    def __init__(self, path, mode):
        self.f = open(path, mode)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.f.close()

    def write(self, data):
        self.f.write(data[:5])
        raise OSError(28, "No space left on device")


d = folder()
p = made(d, [m.m])
mf.open = lambda path, mode="r": Full(path, mode) if "w" in mode or "x" in mode else open(path, mode)
lines = mf.write(p)
del mf.open
check(os.listdir(d) == [] and lines[0].startswith("error: wood_s.png"), f"disk full: no half file. {lines}")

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
check(pixels(f["wood_s.png"])[2] == [[(255, 252, 255, 0), (255, 245, 255, 50)],
                                     [(255, 235, 255, 255), (255, 0, 255, 0)]],
      f"specular map: gloss = 255 - roughness, at most 252, alpha = glow, RGB kept at alpha 0: {pixels(f['wood_s.png'])[2]}")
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
check("whole material glow by 1 " in " ".join(t.notes), "glow map: note about the glow in the .bin")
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
check(tuple(bpy.data.images["r3"].size) == (3, 3) and not any("scale" in i.name for i in bpy.data.images),
      "scaled in an image of its own")
odd.bsdf.inputs["Roughness"].links[0].from_node.image.colorspace_settings.name = "sRGB"
check("Color Space" in one(odd, size=4).notes[0], "roughness image as sRGB: left out with a note")

# which input goes to which channel
chan = Mat("Channels", "chan.png")
for k, v in (("Specular IOR Level", 50), ("Roughness", 100), ("Metallic", 200), ("Emission Color", 70)):
    chan.image(k, image("c " + k, [[(v,) * 3] * 4] * 4, "sRGB" if k == "Emission Color" else "Non-Color"))
chan.set(Emission_Strength=1.0)
for k in ("IMAGES", "BAKE"):
    got = {x for r in pixels(files(one(chan, maps=k))["chan_s.png"])[2] for x in r}
    check(got == {(50, 155, 200, 70)}, f"{k}: R specular, G gloss, B metallic, A glow: {got}")

# scaling: pixels that exist only in memory, painted over a file, or saved; different sizes in one material
d = folder()
put(d, "f.png", mf.png(4, 4, [bytes([10]) * 16] * 3))
painted = bpy.data.images.load(os.path.join(d, "f.png"))
painted.colorspace_settings.name = "Non-Color"
painted.pixels.foreach_set([200 / 255, 200 / 255, 200 / 255, 1] * 16)
put(d, "g.png", mf.png(4, 4, [bytes([200]) * 16] * 3 + [bytes([0, 255] * 8)]))
saved = bpy.data.images.load(os.path.join(d, "g.png"))
saved.colorspace_settings.name = "Non-Color"
for name, img in (("unsaved", image("unsaved", [[(200,) * 3] * 4] * 4)), ("painted", painted), ("saved", saved)):
    sc = Mat(name, name + ".png")
    sc.image("Roughness", img)
    got = {x[1] for r in pixels(files(one(sc, size=8))[name + "_s.png"])[2] for x in r}
    check(got == {55}, f"{name} image scaled: gloss {got}")
    sc.image("Metallic", image(name + " 8", [[(77,) * 3] * 8] * 8))
    t = one(sc)
    got = {x for r in pixels(files(t)[name + "_s.png"])[2] for x in r}
    check(got == {(255, 55, 77, 255)} and "scaled from 4 x 4 to 8 x 8" in "".join(t.notes), f"{name}: two sizes: {got}")
half = Mat("Half", "half.png")
half.image("Roughness", image("steps", [[(0,) * 3] * 4] * 2 + [[(255,) * 3] * 4] * 2))
rows = pixels(files(one(half, size=8))["half_s.png"])[2]
check(rows[0][0][1] > 240 and rows[-1][0][1] < 10, "scaled: top stays top")

# more than 8 bits: Blender keeps sRGB images linear
def png16(path, value):
    raw = (b"\0" + struct.pack(">3H", *[value * 257] * 3) * 4) * 4
    out = b"\x89PNG\r\n\x1a\n"
    for tag, data in ((b"IHDR", struct.pack(">IIBBBBB", 4, 4, 16, 2, 0, 0, 0)), (b"IDAT", zlib.compress(raw)), (b"IEND", b"")):
        out += struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data))
    put(d, path, out)
    return bpy.data.images.load(os.path.join(d, path))


deep = Mat("Deep", "deep.png")
deep.image("Emission Color", png16("e16.png", 128))
rough16 = png16("r16.png", 100)
rough16.colorspace_settings.name = "Non-Color"
deep.image("Roughness", rough16)
deep.set(Emission_Strength=1.0)
for k in ("IMAGES", "BAKE"):
    got = {x[1::2] for r in pixels(files(one(deep, maps=k))["deep_s.png"])[2] for x in r}
    check(got == {(155, 128)}, f"{k}: 16 bit roughness 100, glow 128: {got}")

# what must not be copied
mute = Mat("Mute", "mute.png")
mute.image("Roughness", image("m", [[(9,) * 3] * 4] * 4))
mute.bsdf.inputs["Roughness"].links[0].is_muted = True
check("shader gloss 0.5 0" in body(one(mute)), "muted link: the number counts, as in Blender")
boxed = Mat("Box", "box.png")
boxed.image("Roughness", image("bx", [[(9,) * 3] * 4] * 4)).projection = "BOX"
t = one(boxed)
check([f.name for f in t.files] == ["box.mtl"] and "needs BAKE" in t.notes[0], f"box projection: left out. {t.notes}")

# the folder in the .mtl, from a relative path
d = folder("obj", "txt")
here = os.getcwd()
os.chdir(d)
check("shader map specular obj/txt/chan_s" in body(one(chan, ".")), "relative folder")
os.chdir(here)

t = one(chan, folder("obj", "t\u00fcr"))
check("cannot hold" in t.error, f"folder outside ASCII: {t.error}")

# --- a source image that lies where our map goes
def sources(mat, n_name="brick_n.png", s_name="brick_s.png", where=None):
    d = folder()
    for name, colour in ((n_name, (128, 200, 230)), (s_name, (60, 60, 60))):
        put(where or d, name, mf.png(4, 4, [bytes([c]) * 16 for c in colour]).replace(mf.MARK.encode(), b"x" * len(mf.MARK)))
    imgs = [bpy.data.images.load(os.path.join(where or d, x)) for x in (n_name, s_name)]
    for i in imgs:
        i.colorspace_settings.name = "Non-Color"
    return d, imgs


for case, linked, options, ok in (
        ("normal map, green the other way", "N", {"green": "DOWN"}, False), ("roughness", "R", {}, False),
        ("roughness, BAKE", "R", {"maps": "BAKE"}, False), ("normal map, BAKE", "N", {"maps": "BAKE"}, False),
        ("finished normal map", "N", {}, True)):
    brick = Mat("Brick", "brick.png")
    d, (img_n, img_s) = sources(brick)
    if "N" in linked:
        brick.normal_map(img_n)
    if "R" in linked:
        brick.image("Roughness", img_s)
    before = {x: get(d, x) for x in os.listdir(d)}
    for run in range(3):
        p = made(d, [brick.m], **options)
        mf.write(p, backup=["brick_n.png", "brick_s.png", "brick.mtl"])
        for i in (img_n, img_s):
            i.reload()
    after = {x: get(d, x) for x in os.listdir(d) if x != "brick.mtl"}
    t = p.textures[0]
    check(after == before and ((not t.error and "shader map normal obj/txt16/brick_n" in body(t) and "used as it is" in t.notes[0])
                               if ok else "is the file that" in t.error),
          f"source = output, {case}: sources untouched after 3 runs. {t.error or t.notes[0]}")
    bpy.data.materials.remove(brick.m)
brick = Mat("Brick", "brick.png")
d, (img_n, img_s) = sources(brick, where=folder("sources"))
brick.normal_map(img_n)
brick.image("Roughness", img_s)
results = []
for run in range(3):
    p = made(d, [brick.m], green="DOWN")
    mf.write(p)
    results.append([(f.name, f.data) for f in p.textures[0].files])
check(results[0] == results[1] == results[2] and [f.state for f in p.textures[0].files] == ["IDENTICAL"] * 3,
      "sources of the same name in another folder: fine, and the same result on every run")

# --- bake; the user's scene has a selection and is in Edit Mode
scene = bpy.context.scene
cube = bpy.context.object
cube.data.materials.append(m.m)
cube.data.polygons.foreach_set("material_index", [len(cube.data.materials) - 1] * 6)
bpy.ops.object.mode_set(mode='EDIT')


def snapshot_data():
    return {p.identifier: sorted((i.name, i.users) for i in getattr(bpy.data, p.identifier))
            for p in bpy.data.bl_rna.properties if p.type == 'COLLECTION'}


def snapshot():
    data = snapshot_data()
    trees = {x.name: ([(n.name, n.bl_idname) for n in x.node_tree.nodes], len(x.node_tree.links),
                      x.node_tree.nodes.active and x.node_tree.nodes.active.name)
             for x in bpy.data.materials if x.node_tree}
    return (data, trees, bpy.context.scene.name, scene.render.engine, scene.cycles.samples, scene.frame_current,
            [o.name for o in bpy.context.selected_objects], bpy.context.object.name, bpy.context.mode)


state = snapshot()
f = files(one(m, objs=[cube], maps="BAKE"))  # objs: their UVs must be readable in Edit Mode
got, want = pixels(f["wood_n.png"])[2], [top, bottom]
check(snapshot() == state, "bake with an object in Edit Mode: scene, mode, selection, node trees, bpy.data as before")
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
cube.data.uv_layers.active.data.foreach_set("uv", [c for p in cube.data.polygons for uv in (
    (0, 0), (1, 0), (1, 1), (0, 1)) for c in uv])
cube.scale = (1, 1, 1)
side = bpy.data.meshes.new("side")
side.from_pydata([(0, 0, 0), (6, 0, 0), (6, 2, 0), (0, 2, 0)], [], [(0, 1, 2, 3)])
side.uv_layers.new(name="UVMap").data.foreach_set("uv", (0, 0, 2, 0, 2, 1, 0, 1))
side.materials.append(m3.m)
wide = bpy.data.objects.new("wide", side)
bpy.context.scene.collection.objects.link(wide)
bpy.context.view_layer.update()
check([round(v, 4) for v in mf.uv_size(m3.m, [wide])] == [3, 2], f"texture 3 wide, 2 high: {mf.uv_size(m3.m, [wide])}")
side.uv_layers.active.data.foreach_set("uv", (0, 0, 0, 1, 1, 1, 1, 0))
check([round(v, 4) for v in mf.uv_size(m3.m, [wide])] == [2, 6], f"turned by 90 degrees: {mf.uv_size(m3.m, [wide])}")
moving = Mat("Moving", "moving.png")
value = moving.node("Value")
moving.links.new(value.outputs[0], moving.bsdf.inputs["Roughness"])
for frame, v in ((1, 0.0), (50, 1.0)):
    value.outputs[0].default_value = v
    value.outputs[0].keyframe_insert("default_value", frame=frame)
scene.frame_set(50)
got = pixels(files(one(moving, maps="BAKE"))["moving_s.png"])[2][0][0][1]
check(got == 0 and scene.frame_current == 50, f"animated value: baked at the current frame (gloss {got})")
addon_utils.disable("cycles")
state = snapshot_data()
p = made(folder(), [m3.m], maps="BAKE")
check("Cycles" in p.textures[0].error and snapshot_data() == state, f"Cycles switched off: {p.textures[0].error}")
addon_utils.enable("cycles")
noise = Mat("Noise", "noise.png")
noise.links.new(noise.node("TexNoise").outputs[0], noise.bsdf.inputs["Roughness"])
check("flat square" in one(noise, maps="BAKE").notes[0] and "needs BAKE" in one(noise).notes[0],
      "procedural texture: BAKE notes the flat square, IMAGES leaves it out")
glow = Mat("Imported", "glow.png").set(Emission_Strength=1.0)  # as the importer builds a plain glow
em, conv = glow.node("Emission", Strength=0.5), glow.node("ShaderToRGB")
glow.links.new(em.outputs[0], conv.inputs[0])
glow.links.new(conv.outputs[0], glow.bsdf.inputs["Emission Color"])
check([f.name for f in one(glow, maps="BAKE").files] == ["glow.mtl"], "the importer's plain glow needs no map")

print(f"{bpy.app.version_string}: {len(failures)} failure(s)")
sys.exit(1 if failures else 0)
