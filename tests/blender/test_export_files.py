"""Texture copy and batch export: blender -b --factory-startup --python-exit-code 1 --python THIS"""

import os
import shutil
import struct
import sys
import tempfile
import threading

import bpy

REPO = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
sys.path.insert(0, os.path.join(REPO, "addon"))
sys.path.insert(0, os.path.join(REPO, "core", "python"))  # darkbsp, as test_operator: native if built, else the stub
import dark_bin  # noqa: E402
from dark_bin import binreader, bsp_adapter, export_bin, material_files  # noqa: E402

dark_bin.register()
TMP = tempfile.mkdtemp(prefix="dark_bin_files_")
FAILS = []


def check(ok, what):
    print(("PASS " if ok else "FAIL ") + what)
    if not ok:
        FAILS.append(what)


def clear():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def picture(folder, name, fmt="PNG"):
    os.makedirs(folder, exist_ok=True)
    img = bpy.data.images.new(name, 4, 4)
    img.filepath_raw, img.file_format = os.path.join(folder, name), fmt
    img.save()
    return bpy.data.images.load(os.path.join(folder, name)) if img.users == 0 else img


def material(name, img=None):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    if img:
        tex = m.node_tree.nodes.new('ShaderNodeTexImage')
        tex.image = img
        bsdf = next(n for n in m.node_tree.nodes if n.bl_idname == 'ShaderNodeBsdfPrincipled')
        m.node_tree.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
    return m


def cube(name, mats, parent=None, at=(0, 0, 0)):
    bpy.ops.mesh.primitive_cube_add(size=1)
    o = bpy.context.object
    o.name = name
    for m in mats:
        o.data.materials.append(m)
    for i, f in enumerate(o.data.polygons):
        f.material_index = i % len(mats)
    o.parent = parent
    o.location = at
    bpy.context.view_layer.update()
    return o


def export(path, **options):
    try:
        bpy.ops.export_scene.dark_bin(filepath=path, **{"sorting": "none", **options})
    except RuntimeError as e:
        return str(e)
    return ""


def read(path):
    with open(path, "rb") as f:
        return f.read()


def messages():
    return [(m["level"], m["text"]) for m in export_bin.LAST_REPORT["messages"]]


def test_copy():
    clear()
    src, out = os.path.join(TMP, "src"), os.path.join(TMP, "out")
    os.makedirs(out)
    wood = picture(src, "wood.png")
    jpg = picture(src, "photo.jpg", 'JPEG')
    lost = picture(src, "lost.png")
    os.remove(os.path.join(src, "lost.png"))
    long = picture(src, "averyveryverylongname.png")
    cube("box", [material("a", wood), material("b", jpg), material("hand.gif"), material("c", lost),
                 material("d", long)])
    export(os.path.join(out, "box.bin"))
    txt = os.path.join(out, "txt16")
    names = [t[0] for t in binreader.read_bin(read(os.path.join(out, "box.bin")))["materials"]]
    cut = next(n for n in names if n.startswith(b"avery" if isinstance(n, bytes) else "avery"))
    cut = os.path.splitext(cut.decode() if isinstance(cut, bytes) else cut)[0].rstrip("\0")
    check(sorted(os.listdir(txt)) == sorted(["wood.png", cut + ".png"]), f"copied, named as in the .bin {os.listdir(txt)}")
    check(read(os.path.join(txt, "wood.png")) == read(os.path.join(src, "wood.png")), "the bytes of the source")
    got = messages()
    check(("WARNING", "Texture photo.jpg not copied: the game cannot read .jpg files, save it as PNG") in got,
          f"jpg said {got}")
    check(any(level == "WARNING" and t.startswith("No texture file for hand.gif, lost.png:") for level, t in got),
          f"no file said {got}")
    check(export_bin.LAST_REPORT["result"][0] == "WARNING", "a picture the game cannot read is a warning")

    with open(os.path.join(txt, "wood.png"), "wb") as f:
        f.write(b"mine")
    export(os.path.join(out, "box.bin"))
    check(read(os.path.join(txt, "wood.png")) == b"mine", "a file is never replaced")
    check(any("already there, not replaced: " in t and "wood.png" in t for _, t in messages()), f"said {messages()}")

    other = os.path.join(TMP, "other")
    os.makedirs(os.path.join(other, "txt"))
    with open(os.path.join(other, "txt", "WOOD.pcx"), "wb") as f:
        f.write(b"mine")
    export(os.path.join(other, "box.bin"))
    check(os.listdir(os.path.join(other, "txt16")) == [cut + ".png"], "in txt, other extension: not copied again")

    off = os.path.join(TMP, "off")
    os.makedirs(off)
    export(os.path.join(off, "box.bin"), copy_textures=False)
    check(os.listdir(off) == ["box.bin"], f"off: only the .bin {os.listdir(off)}")

    os.makedirs(os.path.join(TMP, "blocked"))
    with open(os.path.join(TMP, "blocked", "txt16"), "w") as f:  # no folder can be made
        f.write("x")
    export(os.path.join(TMP, "blocked", "box.bin"))
    check(os.path.isfile(os.path.join(TMP, "blocked", "box.bin")) and export_bin.LAST_REPORT["result"][0] == "WARNING"
          and any(t.startswith("Texture wood.png not copied: ") for _, t in messages()),
          f"txt16 cannot be made: the .bin is written, said {messages()}")

    # beside the material export: neither replaces the other's files
    both = os.path.join(TMP, "both", "txt16")
    os.makedirs(both)
    export(os.path.join(TMP, "both", "box.bin"))
    before = read(os.path.join(both, "wood.png"))
    plan = material_files.plan(both, [bpy.data.materials["a"]])
    material_files.write(plan)
    check(read(os.path.join(both, "wood.png")) == before, f"material export keeps the copy {os.listdir(both)}")
    export(os.path.join(TMP, "both", "box.bin"))
    check(read(os.path.join(both, "wood.png")) == before, "and the next .bin export keeps it")


def test_batch():
    clear()
    out = os.path.join(TMP, "batch")
    os.makedirs(out)
    wood = picture(os.path.join(TMP, "bsrc"), "wood.png")
    iron = picture(os.path.join(TMP, "bsrc"), "iron.png")
    a, b = material("a", wood), material("b", iron)
    door = cube("door", [a])
    cube("@s01handle", [b], parent=door, at=(1, 0, 0))
    chair = cube("chair.001", [b], at=(5, 0, 0))
    cube("averyveryverylongname_one", [a], at=(9, 0, 0))
    cube("AveryveryverylongName_two", [a], at=(12, 0, 0))
    cube("CON", [a], at=(15, 0, 0))
    holder = bpy.data.objects.new("holder", None)  # not a mesh: its children are models
    bpy.context.collection.objects.link(holder)
    cube("lamp", [a], parent=holder)
    bpy.ops.mesh.primitive_cube_add(size=9)
    bpy.context.object.name = "bbox"  # no parent: belongs to no model
    bpy.context.view_layer.update()
    with open(os.path.join(out, "door.bin"), "wb") as f:
        f.write(b"old")
    for sorting in ("tree", "none"):
        export(os.path.join(out, "ignored.bin"), batch=True, sorting=sorting)
        got = sorted(f for f in os.listdir(out) if f.endswith(".bin"))
        check(got == sorted(["door.bin", "chair_001.bin", "AveryveryveryLo.bin", "averyveryveryl2.bin", "_CON.bin",
                             "lamp.bin"]) or sorted(n.lower() for n in got) == sorted(
            ["door.bin", "chair_001.bin", "averyveryverylo.bin", "averyveryveryl2.bin", "_con.bin", "lamp.bin"]),
            f"{sorting}: one file per model, names cut and unique {got}")
        check(all(len(os.path.splitext(n)[0]) <= export_bin.MAX_NAME_LEN for n in got), "names fit DromEd")
    # each file is what an export of that model alone writes: nothing of another model in it
    for name, objs in (("door.bin", ("door", "@s01handle")), ("chair_001.bin", ("chair.001",))):
        batch = read(os.path.join(out, name))
        for o in bpy.data.objects:
            o.select_set(o.name in objs)
        alone = os.path.join(TMP, "alone")
        os.makedirs(alone, exist_ok=True)
        export(os.path.join(alone, name), export_filter="selected")
        check(batch == read(os.path.join(alone, name)), f"{name}: the same bytes as alone")
    level, text = export_bin.LAST_REPORT["result"]
    for o in bpy.data.objects:
        o.select_set(False)

    chair.data.materials.clear()  # this one fails now
    os.remove(os.path.join(out, "chair_001.bin"))
    error = export(os.path.join(out, "x.bin"), batch=True)
    level, text = export_bin.LAST_REPORT["result"]
    check(not error and level == "WARNING" and "5 of 6 models written" in text and "Failed: chair_001.bin." in text
          and "replaced" in text and "Left out, as they belong to no model: bbox." in text,
          f"one model fails, the others are written: {level} {text} {error}")
    check(os.path.isfile(os.path.join(out, "lamp.bin")) and not os.path.exists(os.path.join(out, "chair_001.bin")),
          "the files of the others, none for the failed one")
    got = messages()
    check(any(lv == "ERROR" and t.startswith("chair_001.bin (object chair.001) failed: Faces of chair.001 have no")
              for lv, t in got), f"the report names it {got}")
    check(sorted(os.listdir(os.path.join(out, "txt16"))) == ["iron.png", "wood.png"], "textures copied once")

    # the Select buttons of a later model point at its faces
    bpy.ops.mesh.primitive_cube_add(size=1, location=(20, 0, 0))
    warped = bpy.context.object
    warped.name = "warped"
    warped.data.materials.append(a)
    warped.data.vertices[0].co.z += 0.4
    export(os.path.join(out, "x.bin"), batch=True, sorting="tree")
    ids = [i for m in export_bin.LAST_REPORT["messages"] for i in m["polys"]]
    named = {export_bin.LAST_REPORT["face_ids"][i][0] for i in ids}
    check(ids and named == {"warped"}, f"Select picks the faces of the right model {named}")


def dds(path, fourcc, levels, size=8):
    """A .dds header with blocks of zeros behind it."""
    head = struct.pack("<7I44x", 124, 0x1007 | (0x20000 if levels > 1 else 0), size, size, 0, 0, levels)
    head += struct.pack("<2I4s5I5I", 32, 4, fourcc, 0, 0, 0, 0, 0, 0x1000, 0, 0, 0, 0)
    with open(path, "wb") as f:
        f.write(b"DDS " + head + bytes(512))


def about(word):
    return [t for level, t in messages() if level == "WARNING" and word in t]


def test_dxt_without_mip_levels():
    clear()
    src, out = os.path.join(TMP, "mip_src"), os.path.join(TMP, "mip_out")
    os.makedirs(src), os.makedirs(out)
    for name, fourcc, levels in (("bare.dds", b"DXT5", 1), ("own.dds", b"DXT1", 4)):
        dds(os.path.join(src, name), fourcc, levels)
    mats = [material(n, bpy.data.images.load(os.path.join(src, n))) for n in ("bare.dds", "own.dds")]
    cube("box", mats + [material("c", picture(src, "wood.png"))])
    for copy in (True, False):  # with and without the copy: the linked picture is what the user will give the game
        export(os.path.join(out, "box.bin"), copy_textures=copy)
        got = about("mip")
        check(len(got) == 1 and "bare.dds" in got[0] and export_bin.LAST_REPORT["result"][0] == "WARNING",
              f"copy {copy}: a DXT .dds without mip levels is named: {got}")
    # the file in txt16 is what the game reads, not the linked one
    dds(os.path.join(out, "txt16", "bare.dds"), b"DXT5", 4)
    export(os.path.join(out, "box.bin"))
    check(not about("mip"), f"the file in txt16 has them: {about('mip')}")
    dds(os.path.join(out, "txt16", "own.dds"), b"DXT1", 1)
    export(os.path.join(out, "box.bin"))
    check(len(about("mip")) == 1 and "own.dds" in about("mip")[0], f"the file in txt16 has none: {about('mip')}")


def test_missing_textures():
    """A material named after a texture of the game is fine. Only a name with no file and no picture is not."""
    clear()
    src, out = os.path.join(TMP, "miss_src"), os.path.join(TMP, "miss_out")
    os.makedirs(os.path.join(out, "txt16"))
    with open(os.path.join(out, "txt16", "stonewall.png"), "wb") as f:
        f.write(b"there")
    cube("box", [material("stonewall.png"), material("Material"), material("c", picture(src, "wood.png"))])
    for copy in (False, True):  # without the copy a linked picture is the user's business
        export(os.path.join(out, "box.bin"), copy_textures=copy)
        got = about("No texture file")
        check(len(got) == 1 and got[0].startswith("No texture file for Material:") and "Base Color" not in got[0]
              and export_bin.LAST_REPORT["result"][0] == "WARNING", f"copy {copy}: only the name without a file: {got}")
    # a picture that is there but not plugged straight in: say so
    m = material("leaf", picture(src, "leaf.png"))
    tree = m.node_tree
    tex = next(n for n in tree.nodes if n.bl_idname == 'ShaderNodeTexImage')
    hue = tree.nodes.new('ShaderNodeHueSaturation')
    tree.links.new(tex.outputs["Color"], hue.inputs["Color"])
    tree.links.new(hue.outputs["Color"], next(n for n in tree.nodes if n.bl_idname == 'ShaderNodeBsdfPrincipled').inputs["Base Color"])
    cube("bush", [m])
    export(os.path.join(out, "box.bin"))
    got = about("No texture file")
    check(len(got) == 1 and "leaf" in got[0] and "Base Color" in got[0], f"an image behind a node: {got}")


def test_objects_left_out():
    clear()
    out = os.path.join(TMP, "left")
    os.makedirs(out)
    cube("box", [material("a")])
    scene = bpy.context.scene.collection.objects
    text = bpy.data.objects.new("sign", bpy.data.curves.new("sign", 'FONT'))
    rope = bpy.data.objects.new("rope", bpy.data.curves.new("rope", 'CURVE'))
    rope.data.bevel_depth = 0.1
    guide = bpy.data.objects.new("guide", bpy.data.curves.new("guide", 'CURVE'))  # no thickness: not a part
    vhot = bpy.data.objects.new("vhot1", None)
    for o in (text, rope, guide, vhot):
        scene.link(o)
    cube("lid", [material("b")], parent=bpy.data.objects["box"]).hide_set(True)
    export(os.path.join(out, "box.bin"), copy_textures=False, export_filter="visible")
    got = about("Not exported")
    check(len(got) == 1 and "sign (text)" in got[0] and "rope (curve)" in got[0] and "guide" not in got[0]
          and "lid (hidden or not selected)" in got[0],
          f"non-mesh parts are named: {got}")
    check(any("vhot1" in t for t in about("belongs to no object")), f"a loose vhot: {about('vhot')}")


def test_more_than_64_materials():
    clear()
    out = os.path.join(TMP, "many")
    os.makedirs(out)
    for n, warned in ((64, False), (65, True)):
        clear()
        mesh = bpy.data.meshes.new("strip")
        mesh.from_pydata([(x, y, 0) for x in range(n + 1) for y in (0, 1)], [],
                         [(2 * i, 2 * i + 2, 2 * i + 3, 2 * i + 1) for i in range(n)])
        for i, face in enumerate(mesh.polygons):
            mesh.materials.append(material(f"m{i}"))
            face.material_index = i
        bpy.context.scene.collection.objects.link(bpy.data.objects.new("strip", mesh))
        export(os.path.join(out, "strip.bin"), copy_textures=False)
        got = about("64 textures")
        check(bool(got) == warned and (not got or f"{n} materials" in got[0]), f"{n} materials: {got}")


def test_device_names():
    tops = [type("Top", (), {"name": n})() for n in ("com", "Com", "nul")]
    got = export_bin.model_file_names(tops)
    check(got[0] == "com.bin" and got[2] == "_nul.bin" and not export_bin.DEVICES.fullmatch(got[1][:-4]),
          f"no device names, also after numbering: {got}")
    clear()
    out = os.path.join(TMP, "device")
    os.makedirs(out)
    nul = picture(os.path.join(TMP, "dsrc"), "wood.png")
    nul.name = "nul.png"
    cube("box", [material("a", nul)])
    export(os.path.join(out, "box.bin"))
    check(("WARNING", "Texture nul.png not copied: its name cannot be a file name") in messages(), f"{messages()}")


def test_batch_core_error():
    """A model whose tree the core cannot build does not stop the others."""
    clear()
    out = os.path.join(TMP, "broken")
    os.makedirs(out)
    m = material("plain")
    for name, at in (("a", 0), ("b", 5), ("c", 10)):
        cube(name, [m], at=(at, 0, 0))
    bsp = bsp_adapter.load()
    real, calls = bsp.build, []

    def build(*args):
        calls.append(1)
        if len(calls) == 2:
            raise ValueError("on purpose")
        return real(*args)

    bsp.build = build
    try:
        error = export(os.path.join(out, "x.bin"), batch=True, sorting="tree", copy_textures=False)
    finally:
        bsp.build = real
    got = sorted(os.listdir(out))
    check(not error and got == ["a.bin", "c.bin"] and "Failed: b.bin." in export_bin.LAST_REPORT["result"][1],
          f"core error in one model: {got} {export_bin.LAST_REPORT['result']} {error}")


def test_part_named_before_its_parent():
    clear()
    out = os.path.join(TMP, "chain")
    os.makedirs(out)
    m = material("plain")
    part = cube("root", [m])
    for name in ("middle", "z_arm", "a_hand"):  # the hand sorts before its parent, the arm
        part = cube(name, [m], parent=part, at=(1, 0, 0))
    error = export(os.path.join(out, "chain.bin"), copy_textures=False)
    check(not error and os.path.isfile(os.path.join(out, "chain.bin")), f"child named before its parent {error}")


def test_no_faces():
    clear()
    mesh = bpy.data.meshes.new("wire")
    mesh.from_pydata([(0, 0, 0), (1, 0, 0)], [(0, 1)], [])
    bpy.context.collection.objects.link(bpy.data.objects.new("wire", mesh))
    error = export(os.path.join(TMP, "wire.bin"))
    check("have no faces" in error, f"only a mesh without faces: {error.strip()}")


def test_failed_write():
    """A .bin that cannot be written completely leaves the old file as it was, and nothing beside it."""
    clear()
    out = os.path.join(TMP, "full_disk")
    os.makedirs(out)
    cube("box", [material("plain")])
    path = os.path.join(out, "box.bin")
    with open(path, "wb") as f:
        f.write(b"old model")

    def full_disk(name, mode="r", *args, **kw):
        f = open(name, mode, *args, **kw)
        if "w" in mode:
            def write(data):
                type(f).write(f, data[:10])
                raise OSError(28, "No space left on device")
            f.write = write
        return f

    for sorting in ("none", "tree"):
        export_bin.open = full_disk
        try:
            error = export(path, sorting=sorting, copy_textures=False)
        finally:
            del export_bin.open
        check("Nothing written" in error and read(path) == b"old model" and os.listdir(out) == ["box.bin"],
              f"{sorting}: disk full: {error.strip()} {os.listdir(out)}")
    error = export(path, copy_textures=False)
    check(not error and read(path)[:4] == b"LGMD" and os.listdir(out) == ["box.bin"],
          f"and the next export replaces it {error} {os.listdir(out)}")


def test_locked_for_a_moment():
    """A scanner that holds the old file open for a moment: the export waits and replaces it. Python's open()
    does not share deletion on Windows, so an open handle here blocks the replace like the scanner does."""
    clear()
    out = os.path.join(TMP, "locked")
    os.makedirs(out)
    cube("box", [material("plain")])
    path = os.path.join(out, "box.bin")
    with open(path, "wb") as f:
        f.write(b"old model")
    held = open(path, "rb")
    threading.Timer(0.3, held.close).start()
    error = export(path, sorting="none", copy_textures=False)
    held.close()
    check(not error and read(path)[:4] == b"LGMD" and os.listdir(out) == ["box.bin"],
          f"locked for 0.3 s: replaced {error} {os.listdir(out)}")
    with open(path, "rb"):
        error = export(path, sorting="none", copy_textures=False)
    check("Cannot write" in error and os.listdir(out) == ["box.bin"],
          f"locked for good: refused, nothing left beside it: {error.strip()} {os.listdir(out)}")


def test_gif_map_protected():
    """An imported GIF map is left alone by a material export into its folder, as a PNG map is."""
    gif = bytes.fromhex("474946383961 0200 0200 80 00 00 8080ff 00ff00 2c 0000 0000 0200 0200 00 02 03 04 00 05 00 3b")
    for how in ("untouched", "unused", "pack", "save"):
        clear()
        model = os.path.join(TMP, "gifmap_" + how)
        txt = os.path.join(model, "txt16")
        picture(txt, "wood.png")
        with open(os.path.join(txt, "wood_n.gif"), "wb") as f:
            f.write(gif)
        with open(os.path.join(txt, "wood.mtl"), "w") as f:
            f.write("shader normal 1\nshader map normal obj/txt16/wood_n\n")
        clear()
        cube("box", [material("wood.png", bpy.data.images.load(os.path.join(txt, "wood.png")))])
        export(os.path.join(model, "wood.bin"))
        clear()
        bpy.ops.import_scene.dark_bin(filepath=os.path.join(model, "wood.bin"))
        mat = next(m for m in bpy.data.materials)
        img = bpy.data.images["wood_n.gif"]
        if how == "unused":
            for n in [n for n in mat.node_tree.nodes if n.bl_idname == "ShaderNodeNormalMap"]:
                mat.node_tree.nodes.remove(n)
        elif how in ("pack", "save"):
            img.pixels.foreach_set([1.0, 0.0, 0.0, 1.0] * 4)
            img.update()
            getattr(img, how)()
        why = {os.path.basename(k): v for k, v in material_files.used_files().items()}.get("wood_n", "")
        plan = material_files.plan(txt, [mat])
        files = {f.name: f.state for t in plan.textures for f in t.files}
        if how == "untouched":
            check("wood_n.png" not in files and any("is already the map wood_n" in n for t in plan.textures for n in t.notes),
                  f"GIF map: used as it is {files}")
        elif how == "unused":
            check(why == material_files.ONLY_COPY, f"GIF map no material shows: still the only copy ({why!r})")
        else:
            check(files.get("wood_n.png") == material_files.FOREIGN, f"{how}: painted GIF map: the window asks {files}")
            material_files.write(plan)
        check(read(os.path.join(txt, "wood_n.gif")) == gif and not os.path.exists(os.path.join(txt, "wood_n.png")),
              f"{how}: the GIF is as it was")


for test in [v for k, v in sorted(globals().items()) if k.startswith("test_")]:
    test()
shutil.rmtree(TMP, ignore_errors=True)
print(f"test_export_files: {len(FAILS)} failed")
sys.exit(1 if FAILS else 0)
