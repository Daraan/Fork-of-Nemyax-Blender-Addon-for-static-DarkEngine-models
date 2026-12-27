"""Texture copy and batch export: blender -b --factory-startup --python-exit-code 1 --python THIS"""

import os
import shutil
import sys
import tempfile

import bpy

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "addon"))
import dark_bin  # noqa: E402
from dark_bin import binreader, export_bin, material_files  # noqa: E402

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
    check(any(level == "INFO" and "no picture file in Blender: hand.gif, lost.png." in t for level, t in got),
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


for test in [v for k, v in sorted(globals().items()) if k.startswith("test_")]:
    test()
shutil.rmtree(TMP, ignore_errors=True)
print(f"test_export_files: {len(FAILS)} failed")
sys.exit(1 if FAILS else 0)
