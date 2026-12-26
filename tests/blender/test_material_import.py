"""Import of material files (.mtl) and maps, addon/dark_bin/material_import.py (run inside Blender 4.5 / 5.3):

    blender -b --factory-startup --python-exit-code 1 --python tests/blender/test_material_import.py [-- cycle|changed|text|files]

cycle: scene > .bin, .mtl, maps in folder A > import into an empty file > export to folder B > A and B are the
same, for every `shader` line, channel and mode, and for the chest of the user guide. files: values in Blender,
.mtl files of others, broken and huge content, paths that lead out of the folder, and that nothing is written.
changed: exports of an imported material that was changed, whose files are gone, or into its own folder.
text: brackets, limits, report lines, which images are reused. The groups can run at the same time.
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
        turned = nodes_of(m, "CombineColor")
        for i in (0, 2) if turned else ():  # Blender 4.5 has nodes instead of Convention
            _, m, bsdf = loaded(path)
            socket = nodes_of(m, "CombineColor")[0].inputs[i]
            m.node_tree.links.remove(socket.links[0])
            check(any(n.startswith("Normal left out") for n in export("IMAGES")[0].notes), f"channel {i} of a turned normal map changed: noticed")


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
    path = full()
    _, m, _ = loaded(path)
    _, plain, bsdf = loaded(path, clean=False, material_files=False)
    check(plain != m and not bsdf.inputs["Roughness"].is_linked, "option off after an import with maps: a material without maps")
    check(loaded(path, clean=False, material_files=False)[1] == plain and loaded(path, clean=False)[1] == m, "and each is reused for its own option")
    for x in ("wood.mtl", "wood_n.png", "wood_s.png"):
        os.remove(os.path.join(path, "txt16", x))
    check(loaded(path, clean=False)[1] == plain, "no .mtl any more: the one without maps")


def test_folders():
    path = model("uv_clamp")
    os.mkdir(os.path.join(path, "TXT"))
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


def test_os2_bmp():
    path = model("shader map specular obj/txt16/wood_s\nshader specular 1 1")
    for w, h, part in ((16, 16, "specular map wood_s.bmp (specular)"), (8192, 16, "larger than 4096")):
        put(path, "wood_s.bmp", b"BM" + struct.pack("<IHHI", 26 + w * h * 3, 0, 0, 26) + struct.pack("<IHHHH", 12, w, h, 1, 24) + bytes(w * h * 3))
        report = loaded(path)[0]
        check(part in report, f"BMP with an OS/2 header, {w} wide: {report}")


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

    def bin_glow():
        d = folder()
        write_bin(d)
        return round(binreader.read_bin(tree(d)["m.bin"])["aux"][0][1], 4)
    _, m, bsdf = loaded(model(glow, maps={"wood_s.png": planes(4, 16)}, Emission_Color=(1, 1, 1, 1), Emission_Strength=0.0))
    bsdf.inputs["Emission Strength"].default_value = 0.7
    check(bin_glow() == 0.0 and m["ILLUM"] == 0.0, "the imported glow, another strength: ILLUM is the glow of the .bin")
    socket = bsdf.inputs["Emission Color"]
    inner = bpy.data.node_groups.new("glow", "ShaderNodeTree")
    inner.interface.new_socket("Out", in_out='OUTPUT', socket_type='NodeSocketColor')
    copy = inner.nodes.new("ShaderNodeMix")
    copy[mf.IMPORTED] = True
    inner.links.new(copy.outputs[2], inner.nodes.new("NodeGroupOutput").inputs[0])
    group = m.node_tree.nodes.new("ShaderNodeGroup")
    group.node_tree = inner
    m.node_tree.links.new(group.outputs[0], socket)
    check(bin_glow() == 0.0, "its Mix node in a node group: the same")
    link(m, "Emission Color", picture("mine.png", planes(3, 16), 16, "sRGB"))
    check(bin_glow() == 0.7, f"an own picture as glow, strength 0.7: the .bin glows by that, not by ILLUM. {bin_glow()}")
    check(any("glow by 0.7 as well" in n for n in export("IMAGES")[0].notes), "and the .mtl export says so")


# --- what an export does with an imported material that was changed, or whose files are gone -------

BOTH = ("IMAGES", "BAKE")
PLAIN = """.ifdef HWTL
# green 255 = towards the top of the image
shader map normal obj/txt16/wood_n
shader normal 0.5
shader map specular obj/txt16/wood_s
shader specular 1 1 1
shader gloss 1 1
shader environment 1 1 0 1
shader illumination 2 1
.endif
"""


def full(mtl=PLAIN, seed=0):
    return model(mtl, maps={"wood_n.png": normals(16), "wood_s.png": planes(4, 16, seed)})


def export(maps, path=None, **options):
    """(plan of the first texture, .mtl lines, {file: bytes}) of an export into a new folder or `path`."""
    b = path or folder()
    p = write_mtl(b, maps=maps, **options)
    files = tree(os.path.join(b, "txt16"))
    return p.textures[0], text(files["wood.mtl"]) if "wood.mtl" in files else [], files


def rows(png):
    """The planes of a PNG, bottom row first."""
    w, h, n, data = pixels(png)
    flat = b"".join(data[y * (n * w + 1) + 1:(y + 1) * (n * w + 1)] for y in reversed(range(h)))
    return [flat[c::n] for c in range(n)]


def nodes_of(m, kind):
    return [n for n in m.node_tree.nodes if n.bl_idname == "ShaderNode" + kind]


def between(m, socket, kind, **values):
    """Puts a node into the link that ends at this socket."""
    n = m.node_tree.nodes.new("ShaderNode" + kind)
    for k, v in values.items():
        n.inputs[k].default_value = v
    before = socket.links[0].from_socket
    m.node_tree.links.new(before, next(s for s in n.inputs if s.name in ("Color", "Vector")))
    m.node_tree.links.new(n.outputs[0], socket)


def test_glow_digits():
    """The .mtl has four digits, the .bin more: it keeps them."""
    for strength in (0.33333, 1 / 3, 0.12344, 0.99997, 0.00004, 0.33335, 0.7, 1.00004, 2.0):
        empty()
        a, off, on = folder(), folder(), folder()
        m = material("wood", "wood.png", Emission_Strength=strength)
        link(m, "Emission Color", picture("glow.png", [planes(1, 16)[0]] * 3, 16, "sRGB"))
        strip([m])
        write_bin(a)
        write_mtl(a)
        textures(a)
        load(a, material_files=False)
        write_bin(off)
        load(a)
        write_bin(on)
        lines = export("IMAGES")[1]
        want = text(tree(a)[os.path.join("txt16", "wood.mtl")])
        if strength == 0.00004:  # 0 in the .mtl, so no line uses the map, and the import says that
            want.remove("shader map specular obj/txt16/wood_s")
        check(tree(on)["m.bin"] == tree(off)["m.bin"] and lines == want,
              f"glow {strength:.6f}: the .bin does not depend on the option, the .mtl keeps its line {[x for x in lines if 'illum' in x]}")


def test_missing():
    path = full()
    loaded(path)
    blend = os.path.join(path, "scene.blend")
    bpy.ops.wm.save_as_mainfile(filepath=blend)
    here, gone = folder(), folder()
    write_bin(here)
    os.rename(os.path.join(path, "txt16"), os.path.join(path, "moved"))
    bpy.ops.wm.open_mainfile(filepath=blend)
    write_bin(gone)
    check(tree(here)["m.bin"] == tree(gone)["m.bin"], "the folder of the maps is gone: the .bin export writes the same file")
    for maps in BOTH:
        t, lines, files = export(maps)
        check(not files and "cannot be read" in t.error and ("wood_s.png" in t.error or "wood_n.png" in t.error) and "BAKE" not in t.error,
              f"{maps}, the folder of the maps is gone: refused, not baked. {t.error}")
    os.rename(os.path.join(path, "moved"), os.path.join(path, "txt16"))
    bpy.ops.wm.open_mainfile(filepath=blend)
    check(not export("BAKE")[0].error, "the folder is back: exported")
    empty()
    own = material("wood", "wood.png")
    link(own, "Roughness", picture("gone.png", planes(3, 16), 16))
    strip([own])
    img = bpy.data.images["gone.png"]
    img.filepath = os.path.join(TMP, "nowhere", "gone.png")
    img.reload()
    t = export("BAKE")[0]
    check("gone.png cannot be read" in t.error, f"a picture of the user is gone, BAKE: refused too. {t.error}")
    img.user_clear()
    own.node_tree.nodes[-1].image = None
    check("has no picture" in export("BAKE")[0].error, "an Image Texture node without a picture, BAKE: refused")

    for maps in BOTH:  # only the texture is gone. Nothing is baked, so it does not matter
        path = full()
        source = tree(path)
        loaded(path)
        bpy.ops.wm.save_as_mainfile(filepath=os.path.join(path, "scene.blend"))
        os.remove(os.path.join(path, "txt16", "wood.png"))
        bpy.ops.wm.open_mainfile(filepath=os.path.join(path, "scene.blend"))
        t, lines, files = export(maps)
        check(not t.error and "\n".join(lines) == PLAIN and all(pixels(files[x]) == pixels(source[os.path.join("txt16", x)]) for x in ("wood_n.png", "wood_s.png")),
              f"{maps}, only the texture is gone: the maps are copied. {t.error}")
        m = bpy.data.objects[0].material_slots[0].material
        between(m, m.node_tree.nodes["Principled BSDF"].inputs["Emission Color"], "Gamma", Gamma=1.5)
        t = export(maps)[0]
        check(("wood.png cannot be read" in t.error) == (maps == "BAKE"), f"{maps}, and its glow would have to be baked: {t.error or 'a note'}")

    # a picture that changes nothing may be missing
    def new(tree, kind):
        return tree.nodes.new("ShaderNode" + kind)
    for where in ("behind a muted link", "loose in a node group", "in a node group", "in a glow of strength 0"):
        empty()
        own = material("wood", "wood.png", Emission_Strength=0.0)
        tree_, bsdf = own.node_tree, own.node_tree.nodes["Principled BSDF"]
        if where == "behind a muted link":
            math = new(tree_, "Math")
            tree_.links.new(new(tree_, "TexNoise").outputs[0], math.inputs[0])
            tree_.links.new(new(tree_, "TexImage").outputs[0], math.inputs[1]).is_muted = True
            tree_.links.new(math.outputs[0], bsdf.inputs["Roughness"])
        elif where == "in a glow of strength 0":
            tree_.links.new(new(tree_, "TexImage").outputs[0], bsdf.inputs["Emission Color"])
        else:
            inner = bpy.data.node_groups.new("inner", "ShaderNodeTree")
            inner.interface.new_socket("Out", in_out='OUTPUT', socket_type='NodeSocketFloat')
            inner.links.new(new(inner, "TexNoise" if "loose" in where else "TexImage").outputs[0], inner.nodes.new("NodeGroupOutput").inputs[0])
            new(inner, "TexImage")
            group = new(tree_, "Group")
            group.node_tree = inner
            tree_.links.new(group.outputs[0], bsdf.inputs["Roughness"])
        strip([own])
        t = export("BAKE")[0]
        check(("has no picture" in t.error) == (where == "in a node group") and bool(t.files) != bool(t.error), f"no picture {where}, BAKE: {t.error or 'exported'}")


def test_changed_nodes():
    glow = "shader map specular obj/txt16/wood_s\nshader illumination 2 1"
    path = full()
    source = tree(os.path.join(path, "txt16"))
    _, m, bsdf = loaded(path)
    uv = m.node_tree.nodes.new("ShaderNodeUVMap")
    uv.uv_map = "UVMap"
    m.node_tree.links.new(uv.outputs[0], bsdf.inputs["Base Color"].links[0].from_node.inputs["Vector"])
    for maps in BOTH:
        t, lines, files = export(maps)
        check("\n".join(lines) == PLAIN and all(
            pixels(files[k]) == pixels(source[k]) for k in ("wood_n.png", "wood_s.png")), f"{maps}, a UV Map node on the texture: maps and lines as they were. {t.notes}")

    for on_base in (False, True):  # the same with a second UV map
        objs, m, bsdf = loaded(full())
        layers = next(o for o in bpy.data.objects if o.type == 'MESH' and m.name in o.data.materials).data.uv_layers
        layers.new(name="Second")
        for name, same in (("Second", False), (layers[0].name, True)):
            uv = m.node_tree.nodes.new("ShaderNodeUVMap")
            uv.uv_map = name
            for n in nodes_of(m, "TexImage"):
                if (n.image.name == "wood_s.png") != on_base and (not on_base or n.image.name == "wood.png"):
                    m.node_tree.links.new(uv.outputs[0], n.inputs["Vector"])
            notes = export("IMAGES")[0].notes
            check(any(n.startswith("Roughness left out") for n in notes) != same, f"UV map {name} on the {'texture' if on_base else 'map'} only: {'the same map' if same else 'noticed'}")
            notes = export("BAKE")[0].notes
            check(any("several UV maps" in n for n in notes) != same, f"and with BAKE. {notes}")

    # the .bin does not glow, the .mtl does; then somebody works on the glow
    for where in ("behind", "in front"):
        path = full(glow)
        _, m, bsdf = loaded(path)
        before = folder()
        write_bin(before)
        mix = nodes_of(m, "Mix")[0]
        between(m, bsdf.inputs["Emission Color"] if where == "behind" else mix.inputs[6], "Gamma", Gamma=1.5)
        after = folder()
        write_bin(after)
        t, lines, files = export("BAKE")
        check("shader illumination 2 1" in lines and tree(before)["m.bin"] == tree(after)["m.bin"], f"a Gamma node {where} the Mix node, BAKE: the glow stays, the .bin too. {lines}")
        t, lines, files = export("IMAGES")
        check(any("Emission Color left out" in n for n in t.notes), f"a Gamma node {where} the Mix node, IMAGES: a note. {t.notes}")
    _, m, bsdf = loaded(full(glow))
    bsdf.inputs["Emission Strength"].default_value = 0.0
    check(any("Emission Strength is 0" in n for n in export("BAKE")[0].notes), "Emission Strength 0: a note")

    def tint(m, mix):
        m.node_tree.links.remove(mix.inputs[6].links[0])
        mix.inputs[6].default_value = (1, 0, 0, 1)

    def add(m, mix):
        mix.blend_type, mix.inputs[0].default_value = 'ADD', 0.0

    def half(m, mix):
        mix.inputs[0].default_value = 0.5

    def power(m, mix):
        mix.inputs[7].links[0].from_node.inputs[1].default_value = 1.0

    def other(m, mix):
        n = m.node_tree.nodes.new("ShaderNodeTexImage")
        n.image = picture("another.png", planes(3, 16, 50), 16, "sRGB")
        m.node_tree.links.new(n.outputs[0], mix.inputs[6])
    for change in (tint, add, half, power, other):
        path = full(glow)
        _, m, bsdf = loaded(path)
        change(m, nodes_of(m, "Mix")[0])
        t, _, files = export("BAKE")
        note = export("IMAGES")[0].notes
        check(rows(files["wood_s.png"])[3] != planes(4, 16)[3] and any("Emission Color left out" in n for n in note), f"glow, {change.__name__}: baked as it is now, IMAGES says so")

    def srgb(m):
        bpy.data.images["wood_s.png"].colorspace_settings.name = "sRGB"

    def mapping(m):
        for n in nodes_of(m, "TexImage"):
            if n.image.name == "wood_s.png":
                new = m.node_tree.nodes.new("ShaderNodeMapping")
                m.node_tree.links.new(m.node_tree.nodes.new("ShaderNodeTexCoord").outputs["UV"], new.inputs[0])
                m.node_tree.links.new(new.outputs[0], n.inputs["Vector"])

    def mute(m):
        nodes_of(m, "SeparateColor")[0].mute = True

    def clamp(m):
        nodes_of(m, "Math")[0].use_clamp = True

    def box(m):
        next(n for n in nodes_of(m, "TexImage") if n.image.name == "wood_s.png").projection = 'BOX'

    def space(m):
        nodes_of(m, "NormalMap")[0].space = 'OBJECT'

    def linked(m):
        m.node_tree.links.new(m.node_tree.nodes.new("ShaderNodeValue").outputs[0], nodes_of(m, "NormalMap")[0].inputs["Strength"])
    for change, name in ((srgb, "Roughness"), (mapping, "Roughness"), (mute, "Metallic"), (clamp, "Specular IOR Level"), (box, "Roughness"), (space, "Normal"), (linked, "Normal")):
        path = full(PLAIN.replace("shader specular 1 1 1", "shader specular 0.5 0.5 1"))
        _, m, bsdf = loaded(path)
        change(m)
        t = export("IMAGES")[0]
        check(any(n.startswith(name + " left out") for n in t.notes), f"{change.__name__}: no longer taken for the imported map. {[n for n in t.notes if 'left out' in n]}")


def test_mixed():
    spec = planes(4, 16)
    _, m, bsdf = loaded(full())
    m.node_tree.links.new(nodes_of(m, "SeparateColor")[0].outputs[1], bsdf.inputs["Metallic"])
    for maps in BOTH:
        got = rows(export(maps)[2]["wood_s.png"])
        check(got == [spec[0], bytes(min(252, v) for v in spec[1]), spec[1], spec[3]], f"{maps}, Metallic from the green channel: that channel is written")
    flat = [bytes([v]) * 256 for v in (50, 100, 150, 200)]
    _, m, bsdf = loaded(model(PLAIN, maps={"wood_n.png": normals(16), "wood_s.png": flat}))
    link(m, "Roughness", picture("large.png", [bytes([40]) * 1024] * 3, 32))
    t, _, files = export("IMAGES")
    png = files["wood_s.png"]
    check(sum("wood_s.png was scaled" in n for n in t.notes) == 1, f"three channels of one map scaled: one note. {t.notes}")
    check(pixels(png)[:2] == (32, 32) and [set(p) for p in rows(png)] == [{50}, {215}, {150}, {200}], f"a larger picture on one input: the other channels are scaled {pixels(png)[:2]}")


def test_two_materials():
    a, b = full(), full(seed=3)
    _, first, _ = loaded(a)
    _, second, _ = loaded(b, clean=False)
    assert first != second
    p = write_mtl(folder(), maps="IMAGES")
    errors = [t.error for t in p.textures]
    check(not errors[0] and "needs: " in errors[1] and "wood_s.png" in errors[1], f"two models, one texture name, other maps: the second is refused. {errors[1]}")


def test_own_folder():
    """After an import the files in the folder may be the only copy."""
    for reopen in (False, True):
        for maps in BOTH:
            empty()
            a = folder()
            m = material("wood", "wood.png")
            link(m, "Normal", picture("n.png", normals(16), 16))
            link(m, "Roughness", picture("r.png", [planes(1, 16)[0]] * 3, 16))
            strip([m])
            write_bin(a)
            write_mtl(a)
            textures(a)
            before = tree(a)
            _, m, bsdf = loaded(a)
            for name in ("Normal", "Roughness"):
                link(m, name, picture("new.png", normals(16)[::-1], 16))
            for n in nodes_of(m, "TexImage"):
                if n.get(mf.IMPORTED):
                    m.node_tree.nodes.remove(n)
            if reopen:
                bpy.ops.wm.save_as_mainfile(filepath=os.path.join(TMP, "own.blend"))
                bpy.ops.wm.open_mainfile(filepath=os.path.join(TMP, "own.blend"))
            objs = export_bin.get_objs_toexport("visible")
            p = mf.plan(os.path.join(a, "txt16"), export_bin.gather_materials(objs)[0], objs, maps=maps)
            asked = [(f.name, f.state) for f in p.textures[0].files]
            check(asked[:2] == [("wood_n.png", "FOREIGN"), ("wood_s.png", "FOREIGN")], f"{maps}, other pictures on an imported material{', saved and opened' * reopen}: the window asks. {asked}")
            p = write_mtl(a, maps=maps)
            now = tree(a)
            check(all(now[x] == before[x] for x in MAPS) and sum("not written, kept" in x and "imported map" in x for x in p.lines) == 2, f"no answer: its maps stay. {p.lines}")
            check(export(maps)[2].keys() == {"wood.mtl", "wood_n.png", "wood_s.png"}, "and another folder gets the new maps")
            write_mtl(a, maps=maps, backup=["wood_n.png", "wood_s.png"])
            now = tree(a)
            check(all(now[x + ".bak1"] == before[x] and now[x] != before[x] for x in MAPS), "with backup: the old maps are .bak1")


MAPS = [os.path.join("txt16", x) for x in ("wood_n.png", "wood_s.png")]


def test_check_import():
    """An export is imported into the same .blend to look at it, and deleted again."""
    for maps in BOTH:
        for purge in (True, False):
            empty()
            a = folder()
            m = material("wood", "wood.png")
            link(m, "Normal", picture("n.png", normals(16), 16))
            link(m, "Roughness", picture("r.png", [planes(1, 16)[0]] * 3, 16))
            strip([m])
            write_bin(a)
            write_mtl(a, maps=maps)
            textures(a)
            before, mine = tree(a), set(bpy.data.objects)
            loaded(a, clean=False)
            for x in set(bpy.data.objects) - mine:
                bpy.data.objects.remove(x)
            if purge:
                bpy.data.orphans_purge(do_recursive=True)
            p = write_mtl(a, maps=maps)
            if not purge:  # Blender keeps the material of the deleted object until the file is saved and opened
                check(tree(a) == before and "source image of material wood.png" in p.textures[0].error, f"{maps}, the original again, not purged: refused, a material still shows the map")
                bpy.ops.wm.save_as_mainfile(filepath=os.path.join(TMP, "own.blend"))
                bpy.ops.wm.open_mainfile(filepath=os.path.join(TMP, "own.blend"))
                p = write_mtl(a, maps=maps)
                check(tree(a) == before and all("up to date" in x for x in p.lines), f"{maps}, saved and opened, as the guide says: nothing to do. {p.lines}")
                continue
            objs = export_bin.get_objs_toexport("visible")
            p = mf.plan(os.path.join(a, "txt16"), export_bin.gather_materials(objs)[0], objs, maps=maps)
            check([f.state for f in p.textures[0].files] == ["FOREIGN", "FOREIGN", "IDENTICAL"], f"{maps}, the original again: the window asks before the pixels are known. {[f.state for f in p.textures[0].files]}")
            for backup in ((), ["wood_n.png", "wood_s.png"]):
                p = write_mtl(a, maps=maps, backup=backup)
                check(tree(a) == before and not p.textures[0].error and all("up to date" in x for x in p.lines), f"whatever the answer: nothing to do. {p.lines}")
            m.name = "renamed"  # another label in the file, the same pixels
            p = write_mtl(a, maps=maps)
            check(not any("kept" in x for x in p.lines) and all(pixels(tree(a)[x]) == pixels(before[x]) for x in MAPS), f"with another name: no question for the same pixels. {p.lines}")
            before = tree(a)
            link(m, "Roughness", picture("r2.png", [planes(1, 16, 7)[0]] * 3, 16))
            p = write_mtl(a, maps=maps)
            now = tree(a)
            check(now[MAPS[1]] == before[MAPS[1]] and any("wood_s.png: not written, kept" in x for x in p.lines), f"changed, no answer: kept. {p.lines}")
            write_mtl(a, maps=maps, backup=["wood_n.png", "wood_s.png"])
            now = tree(a)
            check(now[MAPS[1] + ".bak1"] == before[MAPS[1]] and now[MAPS[1]] != before[MAPS[1]] and now[MAPS[0]] == before[MAPS[0]] and MAPS[0] + ".bak1" not in now,
                  "changed, backup for both: only the changed map is replaced")


def test_lost_lines():
    empty()
    a = folder()
    m = material("wood", "wood.png")
    link(m, "Roughness", picture("r.png", [planes(1, 16)[0]] * 3, 16))
    strip([m])
    write_bin(a)
    write_mtl(a, per_material={"wood": {"uv_clamp": True}})
    textures(a)
    before = tree(a)
    loaded(a)
    p = write_mtl(a, maps="FLAGS")
    check(tree(a) == before and p.textures[0].files[-1].state == "FOREIGN" and "shader map specular" in p.lines[0], f"No maps over our full .mtl: kept, and asked. {p.lines}")
    os.rename(os.path.join(a, "txt16", "wood_s.png"), os.path.join(a, "wood_s.png"))
    report, _, _ = loaded(a)
    p = write_mtl(a)
    now = tree(a)[os.path.join("txt16", "wood.mtl")]
    check("no such file" in report and now == before[os.path.join("txt16", "wood.mtl")] and "leave out its shader map specular" in p.lines[0], f"the map was not there at the import: our .mtl keeps its lines. {p.lines}")
    p = write_mtl(a, backup=["wood.mtl"])
    check(os.path.join("txt16", "wood.mtl.bak1") in tree(a), "named in backup: replaced")
    put(a, "wood.mtl", before[os.path.join("txt16", "wood.mtl")].split(b".ifdef")[0])
    empty()
    a = folder()
    strip([material("wood", "wood.png", Roughness=0.3)])
    write_bin(a)
    write_mtl(a, per_material={"wood": {"uv_clamp": True}})
    textures(a)
    loaded(a)
    p = write_mtl(a, maps="FLAGS")
    check("leave out its shader lines" in p.lines[0], f"the same with numbers only. {p.lines}")


def test_lines_not_invented():
    norm = {"wood_n.png": normals(16), "wood_s.png": planes(4, 16)}
    for name, mtl, change, after in (
            ("a flag only", "uv_clamp\n", ("Roughness", 0.2), ["uv_clamp", ".ifdef HWTL", "shader specular 0.5 0 0", "shader gloss 0.8 0", ".endif", ""]),
            ("an alpha flag only", "force_opaque\n", ("Metallic", 1.0), None),
            ("metal without reflection", ".ifdef HWTL\nshader specular 0.8 0 0.6\nshader gloss 0.3 0\n.endif\n", ("Metallic", 0.7), None),
            ("reflection only", ".ifdef HWTL\nshader environment 0.8 0 0 1\n.endif\n", ("Roughness", 0.5), None),
            ("a normal map without strength", ".ifdef HWTL\n# green 255 = towards the top of the image\nshader map normal obj/txt16/wood_n\n.endif\n", ("Roughness", 0.5), None)):
        path = model(mtl, maps=norm)
        report, m, bsdf = loaded(path)
        for maps in BOTH:
            t, lines, _ = export(maps)
            check("\n".join(lines) == mtl, f"{name}, {maps}: no line more than before. {lines}")
        if "strength" in name:
            check("no line shader normal" in report and nodes_of(m, "NormalMap")[0].inputs["Strength"].default_value == 0.0, "and the report says why it does not show")
        bsdf.inputs[change[0]].default_value = change[1]
        lines = export("IMAGES")[1]
        check(len(lines) > len(mtl.split("\n")) or "\n".join(lines) != mtl, f"{name}, then {change}: written. {lines}")
        assert after is None or lines == after, lines
    loaded(model("uv_clamp\n"))
    lines = export("IMAGES", specular_scale=2.0)[1]
    check(lines == ["uv_clamp", ""], f"a flag only, specular_scale 2: no line more than before. {lines}")
    loaded(model("shader gloss 0.5 0\nshader specular 0.4 0 0\n"))
    check("shader specular 0.8 0 0" in export("IMAGES", specular_scale=2.0)[1], "specular_scale 2 on a line that was there")
    _, m, bsdf = loaded(model(""))
    t = export("IMAGES")[0]
    check("not changed" in t.skipped, f"an empty .mtl: {t.skipped}")


# --- the text of others, exactly ----------------------------------------------------------------

def test_brackets():
    rest = "\nno_mipmap\nforce_opaque\nshader specular 0.7 0 0"
    for name, mtl, kept, unused in (
            ("in a comment", "uv_clamp ; use { here" + rest, "uv_clamp; no_mipmap", 0), ("in a comment line", "# {" + rest, "no_mipmap", 0),
            ("in a path", "shader map specular obj/txt16/wood_{s" + rest, "no_mipmap", 0), ("in another line", "nonsense {" + rest, "no_mipmap", 1),
            ("block in one line", "render_pass { a { b } c }" + rest, "no_mipmap", 1), ("block, then a line", "render_pass {\nuv_clamp\n} tile_factor 2" + rest, "tile_factor 2; no_mipmap", 1),
            ("bracket in the next line", "RENDER_PASS\n\n# {{\n{\nuv_clamp ; }\n}" + rest, "no_mipmap", 1), ("no bracket at all", "render_pass" + rest, "no_mipmap", 1),
            ("bracket without space", "render_pass{ x }render_pass{ y } ani_rate 5" + rest, "ani_rate 5; no_mipmap", 2), ("a closed one too many", "render_pass { } }" + rest, "no_mipmap", 2),
            ("a name before the bracket", "render_pass foo {\nuv_clamp\nshader gloss 0.1 0\n}" + rest, "no_mipmap", 1), ("a name, bracket below", "render_pass foo\n{\nuv_clamp\n}" + rest, "no_mipmap", 1),
            ("a name, no bracket", "render_pass foo" + rest, "no_mipmap", 1), ("a comment behind it", "render_pass // c {\n{\nuv_clamp\n}" + rest, "no_mipmap", 1),
            ("an .ifdef before the bracket", "render_pass\n.ifdef HWTL\n{\nuv_clamp\n}\n.endif" + rest, "no_mipmap", 1), ("a longer word", "render_passes {" + rest, "no_mipmap", 1)):
        report, m, bsdf = loaded(model(mtl))
        got = m.get(mf.KEPT), m.dark_mtl_alpha, round(bsdf.inputs["Specular IOR Level"].default_value, 4), len(m_unused_of(mtl))
        check(got == (kept, "OPAQUE", 0.7, unused), f"brackets, {name}: {got}")
    report, m, _ = loaded(model("uv_clamp\nrender_pass {" + rest))
    check(m[mf.KEPT] == "uv_clamp" and "everything after render_pass (wood.mtl line 2" in report, f"never closed: the report says what is lost. {report}")


def m_unused_of(mtl):
    path = folder()
    put(path, "wood.mtl", mtl)
    return m_unused(path)


def test_limits():
    big = "uv_clamp\n" + "#" * mi.MAX_BYTES
    for name, mtl, part in (("size", big, "is larger than 256 KB"), ("lines", "uv_clamp\n" * (mi.MAX_LINES + 1), "has more than 5000 lines")):
        report, m, _ = loaded(model(mtl))
        check(part in report and mf.KEPT not in m, f"limit, {name}: {report}")
    report, m, _ = loaded(model("uv_clamp\n" + "#" * (mi.MAX_BYTES - 9)))
    check(m.get(mf.KEPT) == "uv_clamp", "just below the size limit: read")
    path = folder()
    for i in range(8):
        put(path, f"d{i}.inc", f"ani_rate {i}\ninclude d{i + 1}.inc")
    put(path, "wood.mtl", "include d0.inc")
    mtl = mi.Mtl(os.path.join(path, "txt16"), "wood.mtl")
    mi.parse(mtl, "wood.mtl")
    check(mtl.includes == mi.MAX_DEPTH and mtl.kept["ani_rate"] == f"ani_rate {mi.MAX_DEPTH - 1}", f"includes in includes: {mtl.includes} deep")
    put(path, "e.inc", "uv_clamp")
    put(path, "wood.mtl", "include e.inc\n" * 100)
    mtl = mi.Mtl(os.path.join(path, "txt16"), "wood.mtl")
    mi.parse(mtl, "wood.mtl")
    put(path, "f.inc", "render_pass{}" * 9000)  # 117 KB
    put(path, "g.mtl", "include f.inc\n" * 32 + "uv_clamp")
    big = mi.Mtl(os.path.join(path, "txt16"), "g.mtl")
    mi.parse(big, "g.mtl")
    check(len(big.unused) == 2 * 9000 + 30 and sum("larger than 256 KB, alone or with" in x for x in big.unused) == 30 and big.kept["uv_clamp"], f"a large file included 32 times: read as far as 256 KB in all. {len(big.unused)}")
    check(mtl.includes == mi.MAX_INCLUDES and sum("too many" in x for x in mtl.unused) == 100 - mi.MAX_INCLUDES, f"many includes: {mtl.includes} read")


def test_reports():
    spec = {"wood_s.png": planes(4, 16)}
    named = "shader map specular obj/txt16/wood_s\n"
    for name, mtl, part in (
            ("metal and reflection", "shader specular 1 0 0.3\nshader environment 0.8 0 0 1", "metal 0.3 and reflection 0.8 differ"),
            ("incidence", "shader specular 1 0 0.8\nshader environment 0.8 0 0.5 1", "incidence 0.5 and blur 1 are not used"),
            ("blur", "shader specular 1 0 0.8\nshader environment 0.8 0 0 0.25", "incidence 0 and blur 0.25 are not used"),
            ("range", "shader gloss 1.5 0", "shader gloss 1.5 0 is outside the usual range"), ("negative", "shader specular -1 0 0", "outside the usual range"),
            ("unused map", named + "shader specular 1 0 0", "no line uses it"), ("no map", "shader gloss 0.5 1", "only the numbers are used"),
            ("repeated", "ani_rate 5\nani_rate 7", "ani_rate 5 (wood.mtl line 1, a later line counts)"),
            ("repeated number", "shader gloss 0.5 0\nshader gloss 0.6 0", "shader gloss 0.5 0 (wood.mtl line 1, a later line counts)"),
            ("two alpha flags", "force_opaque\nforce_alpha_key", "force_opaque (wood.mtl line 1, a later line counts)")):
        report, m, bsdf = loaded(model(mtl, maps=spec))
        check(part in report, f"report, {name}: {report.splitlines()[0]}")
    report, m, bsdf = loaded(model("shader specular 1 0 0.8\nshader environment 0.8 0 0 1\nshader gloss 0.5 0"))
    check(report.count("\n") == 0 and "not used" not in report and "differ" not in report, f"nothing to say: one line. {report}")
    path, here = full(), os.getcwd()
    want = [x for x in loaded(path)[0].splitlines() if x.startswith("Material file")]
    empty()
    os.chdir(path)
    try:
        got = [x for x in import_bin.do_import("m.bin", {})[0] if x.startswith("Material file")]
    finally:
        os.chdir(here)
    check(got == want and want, f"a relative path finds the .mtl too, with the same report. {got}")
    both = {"wood_n.png": normals(16), "wood_s.png": planes(4, 16)}
    where = "into a folder txt16 or txt beside the .bin and import again."
    for names, mtl, part in (
            (both, PLAIN, ""), (("wood_n.png",), PLAIN, f" 1 map not found (wood_s). Put it {where}"), ((), PLAIN, f" 2 maps not found (wood_s, wood_n). Put them {where}"),
            ((), "shader map specular ../x\nshader gloss 1 1", " Not everything of wood.mtl was loaded. The report says why."), ((), "\0", " Not everything of wood.mtl was loaded. The report says why."),
            (("bad",), PLAIN.replace("wood_n", "bad"), f" 1 map not found (wood_s). Put it {where} Not everything of wood.mtl was loaded. The report says why."),
            (both, "nonsense\nuv_clamp\nshader map specular obj/txt16/wood_s\nshader gloss 0.5 0", "")):
        path = model(mtl, maps={x: both[x] for x in names if x in both})
        if "bad" in names:
            put(path, "bad.png", b"no picture")
        level, sentence = import_bin.result("m.bin", *load(path))
        check((level, sentence) == ("WARNING" if part else "INFO", "Imported m.bin: 1 face." + part), f"the sentence in the status bar: {level} {sentence}")
    report = loaded(model("env_map a\n" * 9 + "render_pass {\nuv_clamp"))[0]
    check("write it: everything after render_pass (wood.mtl line 10" in report and "and 3 more" in report, f"many unused lines: the lost rest comes first. {report}")


def test_glow_colour():
    """What glows in Blender: the texture times the map, both as pictures hold them."""
    alpha = planes(4, 16)[3]
    _, m, bsdf = loaded(full())
    got = mf.baked_maps(m, {"Emission Color": mf.source(bsdf.inputs["Emission Color"])}, (16, 16), (1, 1))[0]["Emission Color"]
    base = planes(3, 16)

    def linear(v):
        return v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4
    want = [255 * mf.to_srgb(max(linear(p[i] / 255) for p in base) * (alpha[i] / 255) ** 2.2) for i in range(256)]
    worst = max(abs(a - b) for a, b in zip(got, want))
    check(worst <= 1.5, f"glow = texture * map ^ 2.2: largest difference {worst:.2f} of 255")


def test_images():
    """Which image of Blender a map gets."""
    path = full()
    _, m, bsdf = loaded(path)
    new = planes(4, 16, 9)
    put(path, "wood_s.png", mf.png(16, 16, new))
    count = len(bpy.data.images)
    _, m2, _ = loaded(path, clean=False)
    check(m2 == m and len(bpy.data.images) == count and rows(export("IMAGES")[2]["wood_s.png"]) == new, "the file was replaced, imported again: the new pixels")
    put(path, "wood_s.png", b"\x89PNG\r\n\x1a\n" + struct.pack(">I4sIIBBBBB", 13, b"IHDR", 60000, 60000, 8, 6, 0, 0, 0))
    check("larger than 4096" in loaded(path, clean=False)[0], "replaced by a huge one: not loaded")

    path = full()
    _, m, bsdf = loaded(path)
    img = bpy.data.images["wood_s.png"]
    img.pixels.foreach_set([0.25] * 1024)
    _, m2, _ = loaded(path, clean=False)
    check(m2 != m and img.is_dirty and abs(img.pixels[0] - 0.25) < 0.01, "painted, not saved: the user's pixels stay, the file gets an image of its own")

    path = full()
    blend = os.path.join(path, "scene.blend")
    loaded(path)
    bpy.ops.wm.save_as_mainfile(filepath=blend)
    bpy.ops.wm.open_mainfile(filepath=blend)
    names = {i.name for i in bpy.data.images}
    loaded(path, clean=False)
    check({i.name for i in bpy.data.images} == names, "imported again after saving and opening the .blend: no map twice")

    for what, space, mode in (("colour space", "sRGB", 'CHANNEL_PACKED'), ("alpha mode", "Non-Color", 'STRAIGHT')):
        path = full()
        empty()
        mine = bpy.data.images.load(os.path.join(path, "txt16", "wood_s.png"))
        mine.colorspace_settings.name, mine.alpha_mode, mine.use_fake_user = space, mode, True
        _, m, _ = loaded(path, clean=False)
        used = next(n.image for n in nodes_of(m, "TexImage") if n.image.name.startswith("wood_s"))
        check(used != mine and (mine.colorspace_settings.name, mine.alpha_mode) == (space, mode) and used.colorspace_settings.name == "Non-Color"
              and used.alpha_mode == 'CHANNEL_PACKED', f"the user has the picture with another {what}: that one is left alone")

    empty()  # a map that is also a texture of the model
    path = folder()
    strip([material("wood", "wood.png"), material("wood_s", "wood_s.png")])
    write_bin(path)
    textures(path)
    put(path, "wood.mtl", PLAIN)
    put(path, "wood_n.png", mf.png(16, 16, normals(16)))
    objs = load(path)[1]
    base = [export_bin._base_image(x, {"node_texture": True}) for x in objs[0].data.materials]
    b = folder()
    write_bin(b)
    names = [r[0].rstrip(b"\0") for r in binreader.read_bin(tree(b)["m.bin"])["materials"]]
    check([i.colorspace_settings.name for i in base] == ["sRGB"] * 2 and names == [b"wood.png", b"wood_s.png"], f"a map that is also a texture: the texture is a colour. {names}")


def test_reuse_details():
    path = model(PLAIN, maps={"wood_n.png": normals(16), "wood_s.png": planes(4, 16)}, Emission_Color=(1, 1, 1, 1), Emission_Strength=2.0)
    _, m, bsdf = loaded(path)
    check(loaded(path, clean=False)[1] == m and "ILLUM" not in m, "glow 2 in the .mtl, 1 in the .bin: reused")
    nodes_of(m, "NormalMap")[0].inputs["Strength"].default_value = 0.9
    check(loaded(path, clean=False)[1] != m, "only the strength of the normal map was changed: a new material")


groups = {"cycle": (test_cycle, test_chest, test_glow_digits),
          "changed": (test_missing, test_changed_nodes, test_mixed, test_two_materials, test_own_folder, test_check_import, test_lost_lines, test_lines_not_invented),
          "text": (test_brackets, test_limits, test_reports, test_glow_colour, test_images, test_reuse_details),
          "files": (test_values, test_green, test_others, test_hostile, test_reuse, test_folders, test_formats, test_os2_bmp, test_glow)}
wanted = [g for g in groups if g in sys.argv] or list(groups)
for group in wanted:
    for test in groups[group]:
        test()
print(f"test_material_import {bpy.app.version_string} {wanted}: {len(failures)} failed")
for f in failures:
    print("  ", f)
assert not failures
