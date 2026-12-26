"""Import of material files (.mtl) and maps, addon/dark_bin/material_import.py (run inside Blender 4.5 / 5.3):

    blender -b --factory-startup --python-exit-code 1 --python tests/blender/test_material_import.py [-- cycle|files]

cycle: scene > .bin, .mtl, maps in folder A > import into an empty file > export to folder B > A and B are the
same, for every `shader` line, channel and mode, and for the chest of the user guide. files: values in Blender,
.mtl files of others, broken and huge content, paths that lead out of the folder, and that nothing is written.
"""

import itertools
import os
import shutil
import struct
import sys
import tempfile
import zlib

import bpy

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(REPO, "addon"))
import dark_bin  # noqa: E402
from dark_bin import binreader, export_bin, import_bin, material_files as mf, material_import as mi  # noqa: E402

dark_bin.register()
TMP = tempfile.mkdtemp()
COUNT = itertools.count()
failures = []


def check(cond, msg):
    print(("PASS " if cond else "FAIL ") + msg)
    if not cond:
        failures.append(msg)


def folder():
    """A model folder obj with an empty txt16."""
    path = os.path.join(TMP, str(next(COUNT)), "obj")
    os.makedirs(os.path.join(path, "txt16"))
    return path


def tree(path):
    found = {}
    for top, _, names in os.walk(path):
        for n in names:
            with open(os.path.join(top, n), "rb") as f:
                found[os.path.relpath(os.path.join(top, n), path)] = f.read()
    return found


def put(path, name, data):
    with open(os.path.join(path, "txt16", name), "wb") as f:
        f.write(data if isinstance(data, bytes) else data.encode("latin-1"))


def pixels(data):
    """(width, height, channels, bytes) of a PNG without filters, as we write it."""
    w, h, _, kind = struct.unpack(">IIBB", data[16:26])
    at, idat = 8, b""
    while at < len(data):
        size, tag = struct.unpack(">I4s", data[at:at + 8])
        idat += data[at + 8:at + 8 + size] if tag == b"IDAT" else b""
        at += 12 + size
    return w, h, {2: 3, 6: 4}[kind], zlib.decompress(idat)


def planes(n, size, seed=0):
    """Test planes: no channel like another, not symmetric, every byte value from 0 to 255 in a 16 x 16 map."""
    return [bytes((i * (2 * c + 1) * 7 + 31 * c + seed) % 256 for i in range(size * size)) for c in range(n)]


def normals(size):
    """RGB planes of unit normals, all different."""
    out = ([], [], [])
    for i in range(size * size):
        x, y = (i % size) / size - 0.4, (i // size) / size - 0.6
        for plane, v in zip(out, (x * 0.8, y * 0.8, (1 - 0.64 * (x * x + y * y)) ** 0.5)):
            plane.append(int((v + 1) * 127.5 + 0.5))
    return [bytes(p) for p in out]


def picture(name, channels, size, space="Non-Color"):
    path = os.path.join(TMP, "sources", f"{next(COUNT)}_{name}")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        f.write(mf.png(size, size, channels).replace(mf.MARK.encode(), b"x" * len(mf.MARK)))  # not one of ours
    img = bpy.data.images.load(path)
    img.name, img.colorspace_settings.name = name, space
    return img


def material(name, texture="", size=16, **values):
    m = bpy.data.materials.new(name)
    if not m.node_tree:
        m.use_nodes = True
    bsdf = m.node_tree.nodes["Principled BSDF"]
    for k, v in values.items():
        bsdf.inputs[k.replace("_", " ")].default_value = v
    if texture:
        link(m, "Base Color", picture(texture, planes(3, size), size, "sRGB"))
    return m


def link(m, name, img, strength=1.0):
    nodes, links = m.node_tree.nodes, m.node_tree.links
    socket = nodes["Principled BSDF"].inputs[name]
    if name == "Normal":
        nm = nodes.new("ShaderNodeNormalMap")
        nm.inputs["Strength"].default_value = strength
        links.new(nm.outputs[0], socket)
        socket = nm.inputs["Color"]
    n = nodes.new("ShaderNodeTexImage")
    n.image = img
    links.new(n.outputs["Color"], socket)


def strip(materials):
    """An object with one quad per material."""
    n = len(materials)
    me = bpy.data.meshes.new("strip")
    me.from_pydata([(x, y, 0) for x in range(n + 1) for y in (0, 1)], [],
                   [(2 * i, 2 * i + 2, 2 * i + 3, 2 * i + 1) for i in range(n)])
    me.uv_layers.new().data.foreach_set("uv", (0, 0, 1, 0, 1, 1, 0, 1) * n)
    for m in materials:
        me.materials.append(m)
    me.polygons.foreach_set("material_index", range(n))
    bpy.context.scene.collection.objects.link(bpy.data.objects.new("strip", me))
    bpy.context.view_layer.update()


def empty():
    bpy.ops.wm.read_homefile(use_empty=True)


def write_bin(path, **options):
    assert bpy.ops.export_scene.dark_bin(filepath=os.path.join(path, "m.bin"), sorting="none", **options) == {'FINISHED'}


def write_mtl(path, ops=False, backup=(), **options):
    """The .mtl export; ops: by the operator, as a user does. Returns the plan, or the report."""
    target = os.path.join(path, "txt16")
    if ops:
        assert bpy.ops.export_scene.dark_mtl(directory=target, **options) == {'FINISHED'}
        return "\n".join(dark_bin.material_ui.REPORT)
    objs = export_bin.get_objs_toexport("visible")
    materials = export_bin.gather_materials(objs)[0]
    options.setdefault("per_material", dark_bin.material_ui.per_material(materials))
    p = mf.plan(target, materials, objs, **options)
    list(mf.make(p))
    p.lines = mf.write(p, backup)
    return p


def textures(path):
    """The game needs the textures too: from Blender's images, as a user would copy them."""
    for m in bpy.data.materials:
        img = export_bin._base_image(m, {"node_texture": True})
        if img and img.filepath:
            shutil.copyfile(bpy.path.abspath(img.filepath), os.path.join(path, "txt16", export_bin.texture_name(img.name)))


def load(path, name="m.bin", clean=True, **options):
    if clean:
        empty()
    before = tree(path)
    lines, objs = import_bin.do_import(os.path.join(path, name), options)
    check(tree(path) == before, "the import wrote nothing") if tree(path) != before else None
    return lines, objs


def text(data):
    """The .mtl without its two header lines (checksum, material name)."""
    return data.decode("ascii").replace("\r", "").split("\n")[2:]


def differences(a, b):
    """What differs between the .mtl files and maps of two model folders, [] = nothing."""
    a, b = ({k: v for k, v in tree(os.path.join(x, "txt16")).items() if mf.owner(k, v)} for x in (a, b))
    out = [f"only in one: {k}" for k in sorted(a.keys() ^ b.keys())]
    for k in sorted(a.keys() & b.keys()):
        if k.endswith(".mtl") and text(a[k]) != text(b[k]):
            out.append(f"{k}: {text(a[k])} against {text(b[k])}")
        elif k.endswith(".png") and pixels(a[k]) != pixels(b[k]):
            p, q = pixels(a[k]), pixels(b[k])
            worst = max(map(lambda x, y: abs(x - y), p[3], q[3])) if p[:3] == q[:3] else None
            out.append(f"{k}: {p[:3]} against {q[:3]}, largest difference {worst}")
    return out


# --- the full cycle -------------------------------------------------------------------------------

def scene(maps):
    """One material per case. Returns the flags for each of them."""
    every = material("every", "every.png", Emission_Strength=1.0)
    grey = planes(4, 16)
    for name, plane in zip(("Specular IOR Level", "Roughness", "Metallic"), grey):
        link(every, name, picture(name + ".png", [plane] * 3, 16))
    link(every, "Emission Color", picture("glow.png", [grey[3]] * 3, 16, "sRGB"))
    link(every, "Normal", picture("normal.png", normals(16), 16), 0.5)
    mats = [every, material("numbers", "numbers.png", Specular_IOR_Level=0.3, Roughness=0.45, Metallic=0.8),
            material("default", "default.png"), material("no image", Roughness=0.9),
            material("sharp", "sharp.png", Roughness=0.0, Metallic=1.0)]
    for i, name in enumerate(("Specular IOR Level", "Roughness", "Metallic", "Emission Color")):  # one channel alone
        m = material(f"only{i}", f"only{i}.png", Emission_Strength=3.0 if i == 3 else 0.0, Metallic=0.25)
        link(m, name, picture(f"o{i}.png", [planes(1, 32, 90 + i)[0]] * 3, 32, "sRGB" if i == 3 else "Non-Color"))
        mats.append(m)
    wave = material("wave", "wave.png", size=8)
    link(wave, "Normal", picture("wave_n.png", normals(64), 64))  # maps larger than the texture
    mats.append(wave)
    if maps == "BAKE":
        bump = material("bump", "bump.png")
        nodes, links = bump.node_tree.nodes, bump.node_tree.links
        coord, noise, b = (nodes.new("ShaderNode" + k) for k in ("TexCoord", "TexNoise", "Bump"))
        b.inputs["Distance"].default_value = 0.2
        links.new(coord.outputs["UV"], noise.inputs["Vector"])
        links.new(noise.outputs[0], b.inputs["Height"])
        links.new(b.outputs[0], nodes["Principled BSDF"].inputs["Normal"])
        links.new(noise.outputs[0], nodes["Principled BSDF"].inputs["Roughness"])
        mats.append(bump)
    strip(mats)
    return {"numbers": {"alpha": "ALPHA_KEY"}, "default": {"alpha": "OPAQUE", "uv_clamp": True, "no_mipmap": True, "ani_rate": 125,
                                                         "ani_mode": "WRAP REVERSE", "tile_factor": -2},
            "wave": {"alpha": "FULL_ALPHA", "tile_factor": 4}}


def test_cycle():
    for maps, green, more in (("IMAGES", "UP", {}), ("BAKE", "DOWN", {}), ("IMAGES", "DOWN", {"specular_scale": 2.5}),
                              ("BAKE", "UP", {"size": 32}), ("FLAGS", "UP", {})):
        what = f"{maps}, green {green}{', ' + str(more) if more else ''}"
        empty()
        a, b, plain = folder(), folder(), folder()
        flags = scene(maps)
        write_bin(a)
        p = write_mtl(a, maps=maps, green=green, per_material=flags, **more)
        assert not [t.error for t in p.textures if t.error], [t.error for t in p.textures]
        textures(a)
        # all of what the exporter can write is in the files, so nothing goes unseen here
        lines = "\n".join(x for k, v in tree(a).items() if k.endswith(".mtl") for x in text(v))
        assert maps == "FLAGS" or all(f"shader {k} " in lines for k in (*mi.NUMBERS, "map normal", "map specular"))
        report, _ = load(a, material_files=False)
        write_bin(plain)
        check(not any("Material file" in x for x in report) and not any(m.get(mf.KEPT) for m in bpy.data.materials),
              f"{what}: option off, no material file is read")
        report, _ = load(a)
        assert not any("not used" in x or "cannot" in x or "no such" in x for x in report), report
        write_bin(b)
        check(tree(b)["m.bin"] == tree(plain)["m.bin"], f"{what}: the .bin is the same as without the material files")
        for again in ("IMAGES", "BAKE") if maps != "FLAGS" else ("FLAGS",):
            b = folder()
            write_mtl(b, maps=again, green=green)
            diff = differences(a, b)
            check(not diff and len(tree(b)) >= 3, f"{what}, exported again with {again}: same .mtl lines, same pixels. {diff}")
        if maps == "FLAGS":
            continue
        # into the folder the maps came from: they are their own source and stay, the .mtl keeps its lines
        before = tree(a)
        for again in ("IMAGES", "BAKE"):
            p = write_mtl(a, maps=again, green=green)
            now = tree(a)
            check(not any(t.error for t in p.textures) and all(now[k] == v for k, v in before.items() if k.endswith(".png"))
                  and now.keys() == before.keys() and all(text(now[k]) == text(before[k]) for k in now if k.endswith(".mtl")),
                  f"{what}, exported with {again} into its own folder: maps untouched, .mtl lines as before")
        turned = write_mtl(a, maps="IMAGES", green="UP" if green == "DOWN" else "DOWN")
        errors = [t.error for t in turned.textures if t.error]
        check(errors and all("is the file that the normal map would replace" in e for e in errors)
              and all(tree(a)[k] == v for k, v in before.items() if k.endswith(".png")),
              f"{what}, with the other green into its own folder: refused, not overwritten. {errors[:1]}")


def test_chest():
    """The example of the user guide, through the menu's operators."""
    source = os.path.join(REPO, "docs", "guide", "examples", "chest")
    for maps in ("BAKE", "IMAGES"):
        a, b = folder(), folder()
        bpy.ops.wm.open_mainfile(filepath=os.path.join(source, "chest.blend"))
        write_bin(a)
        for t in ("oak", "iron", "rune"):
            shutil.copyfile(os.path.join(source, "txt16", t + ".png"), os.path.join(a, "txt16", t + ".png"))
        write_mtl(a, ops=True, maps=maps)
        report, _ = load(a)
        mine = [x for x in report if x.startswith("Material file")]
        write_mtl(b, ops=True, maps=maps)
        diff = differences(a, b)
        check(not diff and len(tree(b)) >= 5, f"chest, {maps}: A and B are the same. {diff} {mine}")
    # the files of the guide themselves
    b = folder()
    shutil.copytree(os.path.join(source, "txt16"), os.path.join(folder(), "txt16"), dirs_exist_ok=True)
    empty()
    before = tree(source)
    import_bin.do_import(os.path.join(source, "chest.bin"), {})
    write_mtl(b, ops=True, maps="IMAGES")
    diff = [d for d in differences(source, b)]
    check(not diff and tree(source) == before, f"chest.bin of the guide, exported again: the same as its files. {diff}")


# --- values and files of others -------------------------------------------------------------------

def model(mtl=None, name="wood", maps=(), **ir):
    """A folder with a .bin that shows one texture, its picture and .mtl. maps: {file: channels}."""
    empty()
    path = folder()
    strip([material(name, name + ".png", **ir)])
    write_bin(path)
    textures(path)
    if mtl is not None:
        put(path, name + ".mtl", mtl)
    for file, channels in dict(maps).items():
        put(path, file, mf.png(16, 16, channels))
    return path


def loaded(path, **options):
    """(report about material files, material, Principled BSDF)"""
    lines, objs = load(path, **options)
    m = objs[0].data.materials[0]
    return "\n".join(x for x in lines if x.startswith("Material file")), m, import_bin._principled(m)


def again(path, **options):
    """The .mtl lines and maps that an export of the scene writes into another folder."""
    b = folder()
    write_mtl(b, **options)
    files = tree(os.path.join(b, "txt16"))
    return text(files["wood.mtl"]) if "wood.mtl" in files else [], files


FULL = """.ifdef HWTL
shader map normal "obj\\txt16\\wood_n.png"
shader normal 0.75
shader map specular OBJ/TXT16/WOOD_S
shader specular 0.8 0.5 0.6
shader gloss 0.9 1
shader environment 0.6 1 0 1
shader illumination 1.5 0.25
.endif
"""


def baked(m, size=16):
    """{input: plane} that Blender really shows, by a bake of the nodes as they are."""
    bsdf = import_bin._principled(m)
    return mf.baked_maps(m, {k: mf.source(bsdf.inputs[k]) for k in ("Specular IOR Level", "Roughness", "Metallic")}, (size, size), (1, 1))[0]


def test_values():
    spec, norm = planes(4, 16), [*normals(16), planes(1, 16, 5)[0]]
    path = model(FULL, maps={"wood_n.png": norm, "wood_s.png": spec})
    report, m, bsdf = loaded(path)
    check("normal map wood_n.png" in report and "specular map wood_s.png (specular, gloss, environment, illumination)" in report
          and "does not say which way green points" in report, f"upper case, quotes, backslashes: found. {report}")
    got, worst = baked(m), {}
    for name, want in (("Specular IOR Level", lambda v: 0.8 * (0.5 + 0.5 * v)), ("Roughness", lambda v: 1 - 0.9 * v), ("Metallic", lambda v: 0.6 * v)):
        plane = spec[[k for k, _ in mf.CHANNELS].index(name)]
        worst[name] = max(abs(255 * want(v / 255) - g) for v, g in zip(plane, got[name]))
    check(max(worst.values()) <= 1.01, f"what Blender shows is what the .mtl says: largest difference {worst} of 255")
    lines, files = again(path)
    check(lines[3:-2] == ["shader normal 0.75", "shader map specular obj/txt16/wood_s", "shader specular 0.8 0.5 0.6", "shader gloss 0.9 1",
                          "shader environment 0.6 1 0 1", "shader illumination 1.5 0.25"], f"scales and part factors come back: {lines}")
    source = tree(path)
    check(pixels(files["wood_s.png"]) == pixels(source[os.path.join("txt16", "wood_s.png")])
          and pixels(files["wood_n.png"]) == pixels(source[os.path.join("txt16", "wood_n.png")]), "gloss up to 255 and the height in the normal map's alpha: copied")

    path = model(FULL.replace("gloss 0.9 1", "gloss 0.9 0").replace("0.6 1 0 1", "0.6 0 0 1"), maps={"wood_n.png": norm, "wood_s.png": spec})
    report, m, bsdf = loaded(path)
    check(abs(bsdf.inputs["Roughness"].default_value - 0.1) < 1e-6 and not bsdf.inputs["Metallic"].is_linked, "factor 0: a plain number")
    lines, files = again(path)
    check(pixels(files["wood_s.png"]) == pixels(tree(path)[os.path.join("txt16", "wood_s.png")]), "channels that no line uses are copied too")

    # edited after the import: one input gets another picture or number, the others stay
    link(m, "Roughness", picture("mine.png", [bytes([40]) * 256] * 3, 16))
    bsdf.inputs["Metallic"].default_value = 0.0
    for maps in ("IMAGES", "BAKE"):
        lines, files = again(path, maps=maps)
        data = pixels(files["wood_s.png"])[3]
        rows = b"".join(data[y * 65 + 1:(y + 1) * 65] for y in reversed(range(16)))
        check(rows[0::4] == spec[0] and set(rows[1::4]) == {215} and rows[3::4] == spec[3] and "shader gloss 1 1" in lines
              and "shader specular 0.8 0.5 0" in lines, f"another roughness picture after the import, {maps}: the other channels stay. {lines}")
    m.node_tree.nodes["Principled BSDF"].inputs["Emission Strength"].default_value = 0.0
    check(not any("illumination" in x for x in again(path)[0]), "glow turned off after the import: no line")


def test_green():
    norm = normals(16)
    for word, down in (("top", False), ("bottom", True)):
        path = model(FULL.replace(".ifdef HWTL\n", f".ifdef HWTL\n# green 255 = towards the {word} of the image\n"), maps={"wood_n.png": norm})
        report, m, bsdf = loaded(path)
        p = mf.packed_normal(mf.source(bsdf.inputs["Normal"]), None)
        got = mf.baked_maps(m, {"Normal": mf.source(bsdf.inputs["Normal"])}, (16, 16), (1, 1))[1][1]
        flat = [128 + (g - 128) * (-1 if down else 1) for g in got]
        check(p.down == down and "which way green" not in report and all((a - 128) * (b - 128) >= -128 for a, b in zip(flat, norm[1]))
              and max(got) - min(got) > 40, f"green towards the {word}: read from the comment, shown that way")
        for green in ("UP", "DOWN"):
            lines, files = again(path, green=green)
            same = pixels(files["wood_n.png"])[3] == pixels(tree(path)[os.path.join("txt16", "wood_n.png")])[3]
            check(same == (down == (green == "DOWN")) and ("bottom" in lines[1]) == (green == "DOWN"), f"{word}, exported as {green}: turned only if asked for")


OTHERS = """\ufeff// my material ; made by hand
UV_CLAMP
force_opaque 0
force_alpha_key 1
terrain_scale 64 64
ani_mode WRAP REVERSE ; both
envmap_typo 1 2
include common.inc
include ../../secret.mtl
include loop.mtl
.ifdef HWTL
  shader specular 0.25
  shader height 0.1 0.5
  shader diffuse 0.9 1
  shader map environment tex\\cube
  shader water in 1 2 3
  shader gloss nan 1
  .ifdef 0
  shader normal 1
  .endif
.else
  env_map 0.3 1 textures\\environment
  render_pass
  {
    texture { "a" "b" }
    uv_clamp
    blend ONE ONE
  }
  force_full_alpha
.endif
.ifndef $some_var
illum_map 0.5 x
render_pass { uv_mod SCALE 2 2
 no_mipmap
}
.endif
.endif
.else
no_mipmap"""


def test_others():
    path = model(OTHERS.encode("utf-8"))
    put(path, "common.inc", "edge_padding 1\nshader gloss 0.5\n")
    put(path, "loop.mtl", "include loop.mtl\ninclude LOOP.mtl\n")
    with open(os.path.join(os.path.dirname(path), "secret.mtl"), "w") as f:
        f.write("no_mipmap")
    report, m, bsdf = loaded(path)
    print(report)
    check(m.dark_mtl_alpha == "ALPHA_KEY" and abs(bsdf.inputs["Specular IOR Level"].default_value - 0.25) < 1e-6
          and abs(bsdf.inputs["Roughness"].default_value - 0.5) < 1e-6, "flags, a missing number, an included file")
    kept = m[mf.KEPT].split("; ")
    check(kept == ["UV_CLAMP", "terrain_scale 64 64", "ani_mode WRAP REVERSE", "edge_padding 1", "shader height 0.1 0.5",
                   "shader diffuse 0.9 1", "no_mipmap"], f"kept: {kept}")
    names = dict.fromkeys(x.split(" (")[0] for x in m_unused(path))
    want = ["force_opaque 0", "envmap_typo 1 2", "include ../../secret.mtl", "shader map environment tex\\cube", "shader water in 1 2 3",
            "shader gloss nan 1", "env_map 0.3 1 textures\\environment", "render_pass", "illum_map 0.5 x"]
    check(all(x in names for x in want) and any("loop" in x.lower() for x in names) and "not used" in report and "more" in report,
          f"the rest is named: {list(names)}")
    lines, _ = again(path)
    check(lines[:6] == ["force_alpha_key", "UV_CLAMP", "terrain_scale 64 64", "ani_mode WRAP REVERSE", "edge_padding 1", "no_mipmap"]
          and "shader diffuse 0.9 1" in lines and not any("height" in x for x in lines), f"an export writes what was kept; no height without a normal map. {lines}")
    lines, _ = again(path, maps="FLAGS", per_material={m.name: {"uv_clamp": True}})
    check(lines[:2] == ["uv_clamp", "terrain_scale 64 64"] and not any("shader" in x for x in lines), f"an option wins over a kept line: {lines}")
    m[mf.KEPT] = "uv_clamp\n.endif ;; ; shader"
    check("uv_clamp .endif" in again(path)[0], "kept lines edited by the user: no line break gets in")


def m_unused(path):
    mtl = mi.Mtl(os.path.join(path, "txt16"), "wood.mtl")
    mi.parse(mtl, "wood.mtl")
    return mtl.unused


def test_hostile():
    spec = {"wood_s.png": planes(4, 16)}
    outside = "shader specular 1 1\nshader map specular "
    path = model(maps=spec)
    secret = os.path.join(os.path.dirname(path), "secret_s.png")
    shutil.copyfile(os.path.join(path, "txt16", "wood_s.png"), secret)
    shutil.copyfile(secret, os.path.join(path, "secret_s.png"))
    for where in ("../secret_s", "..\\..\\secret_s.png", "obj/txt16/../../../secret_s", "txt16/../secret_s", secret, "//server/share/secret_s", "secret_s",
                  "obj/txt16/..", "obj/txt16/", "obj/txt16/con", "obj/txt16/wood_s\0x", "fam/wood_s", "txt16/" + "a" * 5000, "obj/txt16/*", "\xff\xfe/txt16/?"):
        put(path, "wood.mtl", outside + where)
        report, m, bsdf = loaded(path)
        check(not bsdf.inputs["Specular IOR Level"].is_linked and len(bpy.data.images) == 1 and "Material file" in report and len(report) < 700 and report.isascii(),
              f"{shown(where)}: nothing loaded. {report.splitlines()[0]}")
    big = b"\x89PNG\r\n\x1a\n" + struct.pack(">I4sIIBBBBB", 13, b"IHDR", 60000, 60000, 8, 6, 0, 0, 0)
    for name, data, part in (("huge", big, "larger than 4096"), ("empty", b"", "cannot read"), ("garbage", b"\x89PNG" + bytes(range(256)), "cannot read"),
                             ("cut", mf.png(16, 16, planes(4, 16))[:60], "cannot read"), ("text", b"hello world, this is no picture", "cannot read"),
                             ("a huge .bmp called .png", b"BM" + bytes(16) + struct.pack("<ii", 50000, -50000) + bytes(40), "larger than 4096")):
        put(path, "wood.mtl", outside + "obj/txt16/wood_s")
        put(path, "wood_s.png", data)
        report, m, bsdf = loaded(path)
        check(part in report and not bsdf.inputs["Specular IOR Level"].is_linked, f"map, {name}: {report.splitlines()[0]}")
    os.remove(os.path.join(path, "txt16", "wood_s.png"))
    jpeg = b"\xff\xd8\xff\xe0\x00\x10JFIF\x00\x01\x01\x00\x00\x01\x00\x01\x00\x00\xff\xc0\x00\x11\x08\xea\x60\xea\x60\x03\x01"
    tiff, exr = b"II*\x00\x08\x00\x00\x00" + bytes(60), b"\x76\x2f\x31\x01\x02\x00\x00\x00channels\x00chlist\x00" + bytes(40)
    tga = struct.pack("<BBBHHBHHHHBB", 0, 0, 10, 0, 0, 0, 0, 0, 50000, 50000, 32, 8) + bytes(40)
    for name, data, part in (("a .jpg", jpeg, "cannot read"), ("a .tif", tiff, "cannot read"), ("an .exr", exr, "cannot read"), ("a huge .tga", tga, "larger than 4096")):
        put(path, "wood_s.tga", data)
        report, m, bsdf = loaded(path)
        check(part in report and not bsdf.inputs["Specular IOR Level"].is_linked, f"map, {name} called .tga: {report.splitlines()[0]}")
    os.remove(os.path.join(path, "txt16", "wood_s.tga"))
    put(path, "wood_s.png", mf.png(16, 16, planes(4, 16)))
    for name, data in (("binary", bytes(range(256)) * 50), ("large", b"uv_clamp\n" * 100000), ("many lines", b"\n" * 6000), ("utf-16", "uv_clamp".encode("utf-16")),
                       ("one long line", b"shader " + b"x" * 200000), ("open brackets", b"render_pass {" * 1000), ("conditions", b".ifdef HWTL\n" * 4900),
                       ("numbers", b"shader specular 1e999 1\nshader gloss 1_0 -5\nshader normal " + b"9" * 5000 + b"\nshader illumination -3 7\nshader environment 1e8 50 x"),
                       ("empty", b""), ("ends early", b"shader\nshader map\nshader map normal\ninclude\n.ifdef\n.else\nani_rate"),
                       ("zeros", b"shader specular 0 1 0\nshader gloss 0 1\nshader map specular obj/txt16/wood_s\nshader illumination 0 1")):
        put(path, "wood.mtl", data)
        report, m, bsdf = loaded(path)
        ok = "Material file wood.mtl" in report and len(report) < 1500 and report.isascii()
        write = write_mtl(folder())
        check(ok and not any(t.error for t in write.textures), f".mtl, {name}: no exception, and it can be exported. {report[:110]!r}")
    os.remove(os.path.join(path, "txt16", "wood.mtl"))
    os.mkdir(os.path.join(path, "txt16", "wood.mtl"))
    check(loaded(path)[0] == "", "a folder called wood.mtl: no material file")
    os.rmdir(os.path.join(path, "txt16", "wood.mtl"))
    real = os.path.realpath  # Windows makes links only for some accounts, so this says there is one
    os.path.realpath = lambda p, **k: secret if str(p).endswith("wood_s.png") else real(p, **k)
    found = mi.find(mi.folders(path), "wood_s", (".png",))
    os.path.realpath = real
    check(found is None and mi.find(mi.folders(path), "wood_s", (".png",)), "a map that is a link out of the folder (simulated): not followed")
    try:
        os.symlink(secret, os.path.join(path, "txt16", "link_s.png"))
        os.symlink(secret, os.path.join(path, "txt16", "wood.mtl"))
    except OSError:
        print("SKIP links: this account may not make them")
        return
    check(mi.find(mi.folders(path), "link_s", (".png",)) is None and loaded(path)[0] == "", "a link that leads out of the folder: not followed")


def shown(where):
    return mi.shown(repr(where), 40)


def test_reuse():
    path = model(FULL, maps={"wood_n.png": normals(16), "wood_s.png": planes(4, 16)})
    report, m, bsdf = loaded(path)
    counts = len(bpy.data.materials), len(bpy.data.images)
    _, m2, _ = loaded(path, clean=False)
    check(m2 == m and (len(bpy.data.materials), len(bpy.data.images)) == counts, "the same file again: material and images are reused")
    bsdf.inputs["Emission Strength"].default_value = 1.0
    _, m2, _ = loaded(path, clean=False)
    check(m2 != m and bsdf.inputs["Emission Strength"].default_value == 1.0, "changed by the user: kept, and a new one for the file")
    path = model()
    _, m, bsdf = loaded(path)
    bsdf.inputs["Roughness"].default_value = 0.123
    check(loaded(path, clean=False)[1] == m, "no .mtl: reused as before")
    put(path, "wood.mtl", "shader gloss 0.5")
    check(loaded(path, clean=False)[1] != m and loaded(path, clean=False, material_files=False)[1] == m, "an .mtl is there now: a new material")


def test_folders():
    path = model("uv_clamp")
    os.mkdir(os.path.join(path, "TXT"))
    for name in ("wood.mtl", "wood_s.png"):
        shutil.copyfile(os.path.join(path, "txt16", "wood.png"), os.path.join(path, "TXT", "wood_s.png"))
    with open(os.path.join(path, "TXT", "wood.mtl"), "w") as f:
        f.write("no_mipmap\nshader specular 1 1\nshader map specular obj/txt/wood_s")
    report, m, _ = loaded(path)
    check(m[mf.KEPT] == "uv_clamp", f"two .mtl: the one beside the texture. {m[mf.KEPT]}")
    os.remove(os.path.join(path, "txt16", "wood.mtl"))
    report, m, bsdf = loaded(path)
    check(m[mf.KEPT] == "no_mipmap" and bsdf.inputs["Specular IOR Level"].is_linked, f"one in txt only: found, and its map. {report}")
    for ext in (".tga", ".dds"):  # broken, but the game would take the .dds first
        put(path, "wood_s" + ext, b"x")
    check(mi.find(mi.folders(path), "wood_s", mf.IMAGE_EXTS).endswith("wood_s.dds"), "a map with several extensions: the one the game takes")


def test_formats():
    """Maps of others are often DDS or TGA: here without compression, 32 bit."""
    spec = planes(4, 16)
    bgra = bytes(spec[c][i] for i in range(256) for c in (2, 1, 0, 3))  # bottom row first
    rows = [bgra[y * 64:(y + 1) * 64] for y in range(16)]
    dds = b"DDS " + struct.pack("<7I44x8I5I", 124, 0x100F, 16, 16, 64, 0, 0, 32, 0x41, 0, 32, 0xFF0000, 0xFF00, 0xFF, 0xFF000000, 0x1000, 0, 0, 0, 0)
    for ext, data in ((".tga", struct.pack("<BBBHHBHHHHBB", 0, 0, 2, 0, 0, 0, 0, 0, 16, 16, 32, 8) + bgra), (".dds", dds + b"".join(reversed(rows)))):
        path = model("shader map specular obj/txt16/wood_s\nshader specular 1 1\nshader gloss 1 1")
        put(path, "wood_s" + ext, data)
        report, m, bsdf = loaded(path)
        _, files = again(path)
        same = "wood_s.png" in files and pixels(files["wood_s.png"]) == pixels(mf.png(16, 16, spec))
        check(same and f"wood_s{ext}" in report, f"{ext} map: read, and written as a PNG with the same pixels. {report}")


def test_glow():
    """The .bin glows otherwise than the .mtl says: the .bin keeps its value."""
    glow = "shader map specular obj/txt16/wood_s\nshader illumination 2 1"
    for strength, bright in ((0.0, True), (0.5, True), (1.0, True), (2.0, True), (2.0, False)):
        empty()
        path = folder()
        strip([material("wood", "wood.png", Emission_Color=(1, 1, 1, 1), Emission_Strength=strength)])
        write_bin(path, bright=bright)
        textures(path)
        put(path, "wood.mtl", glow)
        put(path, "wood_s.png", mf.png(16, 16, planes(4, 16)))
        load(path, material_files=False)
        b, c = folder(), folder()
        write_bin(b)
        report, m, bsdf = loaded(path)
        write_bin(c)
        aux = binreader.read_bin(tree(c)["m.bin"])["aux"]
        check(tree(b)["m.bin"] == tree(c)["m.bin"] and bsdf.inputs["Emission Strength"].default_value == 2.0
              and ("ILLUM" in m) == ("ILLUM" in report) and "shader illumination 2 1" in again(path)[0],
              f".bin glow {strength}, Use Emission {bright}, map glow 2: both stay. {aux} {m.get('ILLUM')}")


groups = {"cycle": (test_cycle, test_chest),
          "files": (test_values, test_green, test_others, test_hostile, test_reuse, test_folders, test_formats, test_glow)}
wanted = [g for g in groups if g in sys.argv] or list(groups)
for group in wanted:
    for test in groups[group]:
        test()
print(f"test_material_import {bpy.app.version_string} {wanted}: {len(failures)} failed")
for f in failures:
    print("  ", f)
assert not failures
