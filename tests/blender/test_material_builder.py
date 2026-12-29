"""The .mtl builder: text, controls, files, exports and preview (run inside Blender 4.5 / 5.3):

    blender -b --factory-startup --python-exit-code 1 --python tests/blender/test_material_builder.py

Needs the native core (core/build_wheel.sh). The panel itself needs a window: tests/blender/gui_material_builder.py.
"""

import contextlib
import io
import os
import shutil
import sys
import tempfile
import time

import bpy

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "..", "addon"), os.path.join(HERE, "..", "..", "core", "python")]
import dark_bin  # noqa: E402

dark_bin.register()
from dark_bin import export_bin, material_builder as mb, material_files as mf, material_import as mi  # noqa: E402
from dark_bin import material_preview as mp, material_text as mt, material_ui  # noqa: E402

failures = []


def check(cond, msg):
    print(("PASS " if cond else "FAIL ") + msg)
    if not cond:
        failures.append(msg)


def picture(path, value=(128, 128, 255, 255), size=4):
    with open(path, "wb") as f:
        f.write(mf.png(size, size, [bytes([v]) * (size * size) for v in value]))
    return path


def read(path):
    with open(path, "rb") as f:
        return f.read()


def write(path, data):
    with open(path, "wb") as f:
        f.write(data)


def fresh(textured=True, name="Oak"):
    """(object, material, txt16 folder) in an empty file, with a texture oak.png there."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    d = os.path.join(tempfile.mkdtemp(), "obj", "txt16")
    os.makedirs(d)
    bpy.ops.mesh.primitive_cube_add()
    ob = bpy.context.active_object
    m = bpy.data.materials.new(name)
    if textured:
        m.use_nodes = True
        node = m.node_tree.nodes.new("ShaderNodeTexImage")
        node.image = bpy.data.images.load(picture(os.path.join(d, "oak.png"), (150, 100, 50, 255)))
        m.node_tree.links.new(node.outputs["Color"], m.node_tree.nodes["Principled BSDF"].inputs["Base Color"])
    ob.data.materials.append(m)
    return ob, m, d


def op(name, **kw):
    """An operator; an error report counts as cancelled here."""
    try:
        return getattr(bpy.ops.dark_bin, name)(**kw)
    except RuntimeError as e:
        return str(e)


def row(text, start):
    """The controls of the line that starts so."""
    i = next(i for i, x in enumerate(text.as_string().split("\n")) if x.strip().startswith(start))
    p = mt.lines(text)[i]["param"]
    return i, p, getattr(text.dark_mtl, f"l{i}")


def export_mtl(d, **kw):
    with contextlib.redirect_stdout(io.StringIO()):
        bpy.ops.export_scene.dark_mtl(directory=d, export_filter="all", **kw)
    return list(material_ui.REPORT)


def export_bin_to(path, **kw):
    with contextlib.redirect_stdout(io.StringIO()):
        bpy.ops.export_scene.dark_bin(filepath=path, sorting="none", export_filter="all", **kw)
    return [x["text"] for x in export_bin.LAST_REPORT["messages"]]


def header_free(data):
    return mt.HEADER.sub("", data.decode().replace("\r\n", "\n"), count=1)


# --- starting, controls -----------------------------------------------------------------------
ob, m, d = fresh()
check(mt.rules() is not None, "native core with the rules")
check(op("mtl_start", kind="0") == {'FINISHED'}, "a set starts a text")
text = mt.of(m)
check(text.as_string().startswith(".ifdef HWTL\nshader map normal obj/txt16/oak_n\n"), f"names from the texture: {text.as_string()!r}")
check(text.dark_mtl.part == "HWTL", "the tab with lines is open")
i, p, c = row(text, "shader gloss")
setattr(c, f"p{p}_0", 0.7)
check("shader gloss 0.7 0" in text.as_string(), "a slider writes its word, without float noise")
check(abs(getattr(c, f"p{p}_0") - 0.7) < 1e-6, "and reads it back")
text.from_string(text.as_string().replace("gloss 0.7", "gloss 0.25"))
check(abs(getattr(c, f"p{p}_0") - 0.25) < 1e-6, "typing in the text moves the slider")
before = text.as_string()
for k in range(2):
    setattr(c, f"p{p}_{k}", getattr(c, f"p{p}_{k}"))
check(text.as_string() == before, "the same value changes no byte")

adds = mt.rules().TABLE["params"]
wrong = []
for n, param in enumerate(adds):  # every control: draw values can be read, and set to what they show
    text.from_string("")
    if param["group"] == "pass":
        s, at = mt.rules().add("render_pass\n{\n}\n", n, "ALL", 0, "obj/txt16/oak")
    else:
        s, at = mt.rules().add("", n, "ALL", None, "obj/txt16/oak")
    text.from_string(s)
    ctl = getattr(text.dark_mtl, f"l{at}")
    for k, arg in enumerate(param["args"]):
        was, attr = text.as_string(), f"p{n}_{k}"
        value = getattr(ctl, attr)
        if mb.word(mt.lines(text)[at], n, k) is not None or arg["kind"] in ("words", "pictures"):
            setattr(ctl, attr, value)
            if text.as_string().lower() != was.lower():
                wrong.append((param["key"], arg["name"], was, text.as_string()))
check(not wrong, f"every control of the table reads and writes its word {wrong[:2]}")

text.from_string("ani_mode WRAP\nforce_opaque\nrender_pass\n{\n    rgb 1 0.5 0\n    blend ONE ONE\n    texture { a b }\n}\nshadr x\nani_rate fast\n")
i, p, c = row(text, "ani_mode")
setattr(c, f"p{p}_0", {"WRAP", "REVERSE"})
i, p, c = row(text, "force_opaque")
setattr(c, f"p{p}_0", False)
i, p, c = row(text, "rgb")
check([round(v, 3) for v in getattr(c, f"c{p}")] == [1.0, 0.5, 0.0], "a colour field for r g b")
setattr(c, f"c{p}", (1.0, 0.5, 0.25))
i, p, c = row(text, "blend")
setattr(c, f"p{p}_1", "INV_SRC_ALPHA")
i, p, c = row(text, "texture")
setattr(c, f"p{p}_0", "a b c;")
i, p, c = row(text, "shadr")
c.raw = "shader gloss 1 0"
check(text.as_string() == "ani_mode WRAP REVERSE\nforce_opaque 0\nrender_pass\n{\n    rgb 1 0.5 0.25\n    blend ONE INV_SRC_ALPHA\n"
      "    texture { a b c_ }\n}\nshader gloss 1 0\nani_rate fast\n", f"modes, switch, colour, word, frames, raw line: {text.as_string()!r}")

text.from_string("env_map 0.3 1 *\n")
check(op("mtl_add", part="HWTL", what=next(n for n, x in enumerate(adds) if x["key"] == "shader map normal")) == {'FINISHED'}
      and "shader normal 1" in text.as_string(), "a first normal map brings its strength")
check(op("mtl_edit", action="SPLIT") == {'FINISHED'} and mt.read(m, text)["mixed"] is False, "split by renderer")
text.from_string("render_pass\n{\n    alpha 1\n}\nshader gloss 1 0\n")


def offers(*args):
    return {adds[p]["key"] for _, params in mb.addable(text, *args) for p in params}


check({"texture", "blend"} <= offers("ALL", 0) and not {"alpha", "shader normal", "ani_frames"} & offers("ALL", 0), "in a layer: only what a layer can have, and lacks")
check("env_map" not in offers("HWTL", -1) and "shader gloss" not in offers("HWTL", -1) and "shader normal" in offers("HWTL", -1), "HWTL: no layers")
check("env_map" in offers("OTHER", -1) and not any(k.startswith("shader") for k in offers("OTHER", -1)), "Without HWTL: no shader lines")
text.from_string("illum_map 1 a\nillum_map 0.5 b\n")
op("mtl_edit", action="DOWN", line=0)
op("mtl_edit", action="REMOVE", line=0)
check(text.as_string() == "illum_map 1 a\n", "move and remove a layer")
text.from_string("tile_factor 2\n")
op("mtl_edit", action="SET", line=0, argument=1)
check(len(text.as_string().split()) == 3, "an optional value is added")
op("mtl_edit", action="UNSET", line=0, argument=1)
check(text.as_string() == "tile_factor 2\n", "and removed")

# --- undo ---------------------------------------------------------------------------------------
bpy.ops.ed.undo_push(message="a")
i, p, c = row(bpy.data.texts["oak.mtl"], "tile_factor")
setattr(c, f"p{p}_0", 5)
bpy.ops.ed.undo_push(message="b")
bpy.ops.ed.undo()
check(bpy.data.texts["oak.mtl"].as_string() == "tile_factor 2\n", "undo gives the text back")

# Save as, a change, undo: Save must still mean the second file; and if Save as itself is undone, the first gets a backup
ob, m, d = fresh()
a, b = os.path.join(d, "oak.mtl"), os.path.join(tempfile.mkdtemp(), "oak.mtl")
write(a, mt.with_header("force_opaque\n", m, "oak").encode())
op("mtl_open", filepath=a)
bpy.ops.ed.undo_push(message="open")
bpy.ops.dark_bin.mtl_save('EXEC_DEFAULT', True, filepath=b)
mt.of(m).from_string("no_mipmap\n")
bpy.ops.ed.undo_push(message="edit")
bpy.ops.ed.undo()
m = bpy.data.materials["Oak"]
check(mb.saved_as(m, mt.of(m)) == b, "an undo after Save as leaves the text with its new file")
bpy.ops.ed.undo()
m = bpy.data.materials["Oak"]
check(mb.saved_as(m, mt.of(m)) == a, "undo of Save as: the first file again")
mt.of(m).from_string("no_mipmap\n")
op("mtl_save", filepath=a)
check(b"force_opaque" in read(a + ".bak1"), "which is kept as a backup")

# --- files ----------------------------------------------------------------------------------------
ob, m, d = fresh()
path = os.path.join(d, "oak.mtl")
foreign = b"# mine\r\nshader gloss 0.5 0\r\n// \xc3\xa9\r\n"
write(path, foreign)
check(op("mtl_open", filepath=path) == {'FINISHED'} and mt.of(m).as_string() == "# mine\nshader gloss 0.5 0\n// é\n", "open: LF inside")
text = mt.of(m)
check(mt.home(m, text) == d and not mt.file_changed(text), "the text knows its file")
i, p, c = row(text, "shader gloss")
setattr(c, f"p{p}_0", 0.75)
check(op("mtl_save", filepath=path) == {'FINISHED'}, "save")
check("UNDO" in mb.DARKBIN_OT_mtl_save.bl_options, "saving is a step of undo")
now = read(path)
check(b"\r\n" in now and b"\n" not in now.replace(b"\r\n", b"") and header_free(now) == text.as_string(), "CRLF and é stay")
check(read(path + ".bak1") == foreign and mf.BUILT.encode() in now, "somebody else's file is .bak1, ours is marked as built")
setattr(c, f"p{p}_0", 0.5)
op("mtl_save", filepath=path)
check(not os.path.exists(path + ".bak2") and b"gloss 0.5" in read(path), "our own file is replaced without another backup")
check(mt.open_file(path).as_string() == text.as_string(), "opened again: no header in the text")
write(path, b"changed outside\n")
check(mt.file_changed(text), "a change outside is seen")
op("mtl_save", filepath=path)
check(read(path + ".bak2") == b"changed outside\n", "and kept as a backup")
for name, data in (("latin", b"# \xe9\n"), ("nul", b"a\0b"), ("long", b"\n" * 2001), ("big", b"#" * 300_000)):
    bad = os.path.join(d, name + ".mtl")
    write(bad, data)
    check("Error" in str(op("mtl_open", filepath=bad)) and mt.of(m) == text, f"refused: {name}")
    os.remove(bad)
write(os.path.join(d, "bom.mtl"), b"\xef\xbb\xbfforce_opaque\n")
check(mt.open_file(os.path.join(d, "bom.mtl")).as_string() == "force_opaque\n", "byte order mark taken off")

# --- a built file is safe -----------------------------------------------------------------------
built = read(path)
for what in ("unlinked", "deleted", "another .blend", "second material"):
    if what == "unlinked":
        m.dark_mtl_text = None
    elif what == "deleted":
        m.dark_mtl_text = text
        bpy.data.texts.remove(text)
    elif what == "another .blend":
        folder = d
        ob, m, d2 = fresh()
        next(n for n in m.node_tree.nodes if n.bl_idname == "ShaderNodeTexImage").image.filepath = os.path.join(folder, "oak.png")
        d = folder
    else:
        m.name = "Second"
    check(mt.of(m) is None, f"{what}: no text")
    p = mf.plan(d, [m], [ob])
    check([f.state for f in p.textures[0].files if f.name == "oak.mtl"] == ["FOREIGN"], f"{what}: the export asks")
    said = export_mtl(d)
    check(read(path) == built and any("not written, kept oak.mtl (built by hand" in x for x in said), f"{what}: kept")


def states(d, m, text):
    m.dark_mtl_text = text
    return mf.plan(d, [m], [ob]).textures[0].files[-1].state


m.dark_mtl_text = None
first = mt.new("oak.mtl", "force_opaque\n")
check(states(d, m, first) == "FOREIGN", "a new text of the same name asks: it is not the one that wrote the file")
one = mt.open_file(path)
one.from_string("force_opaque\n")
check(states(d, m, one) == "OPENED", "somebody's built file that was opened: with a backup")
op("mtl_save", filepath=path)
check(read(path + ".bak3") == built, "it is .bak3")
one.from_string("no_mipmap\n")
one.name = "renamed"
check(states(d, m, one) == "OURS", "after a rename the text still knows its file")
copy = one.copy()
check(states(d, m, copy) == "FOREIGN", "Blender's copy of a text asks")
op("mtl_start")
check(mt.of(m) != copy and mt.of(m).as_string() == "no_mipmap\n" and states(d, m, mt.of(m)) == "FOREIGN", "ours too")
bpy.data.texts.remove(copy)
bpy.data.texts.remove(mt.of(m))
m.dark_mtl_text = one
blend = os.path.join(d, "next.blend")
bpy.ops.wm.save_as_mainfile(filepath=blend)
one.from_string("force_opaque\nno_mipmap\n")
export_mtl(d)
bpy.ops.wm.open_mainfile(filepath=blend)
m, ob = bpy.data.materials["Second"], bpy.data.objects["Cube"]
check(not mt.WROTE and states(d, m, mt.of(m)) == "FOREIGN", "an older .blend asks before it replaces later work")
mt.save(m, mt.of(m), path)
bpy.ops.wm.save_mainfile()
bpy.ops.wm.open_mainfile(filepath=blend)
m, ob = bpy.data.materials["Second"], bpy.data.objects["Cube"]
mt.of(m).from_string("uv_clamp\n")
check(states(d, m, mt.of(m)) == "OURS", "the next day the text still knows its file")

# --- exports with a text ------------------------------------------------------------------------
ob, m, d = fresh()
bsdf = m.node_tree.nodes["Principled BSDF"]
nm, nt = m.node_tree.nodes.new("ShaderNodeNormalMap"), m.node_tree.nodes.new("ShaderNodeTexImage")
src = tempfile.mkdtemp()
nt.image = bpy.data.images.load(picture(os.path.join(src, "bumps.png")))
nt.image.colorspace_settings.name = "Non-Color"
m.node_tree.links.new(nt.outputs[0], nm.inputs["Color"])
m.node_tree.links.new(nm.outputs[0], bsdf.inputs["Normal"])
rough = m.node_tree.nodes.new("ShaderNodeTexNoise")
m.node_tree.links.new(rough.outputs[0], bsdf.inputs["Roughness"])
glow = picture(os.path.join(src, "shine.png"), (9, 9, 9, 255))
op("mtl_start", kind="EMPTY")
text = mt.of(m)
text.from_string(".ifdef HWTL\n# green 255 = towards the bottom of the image\nshader map normal obj/txt16/oak_n\nshader normal 0.5\n.else\nillum_map 1 obj/txt16/x\n.endif\n")
i, p, c = row(text, "illum_map")
setattr(c, f"p{p}_1", bpy.data.images.load(glow).name)
check("illum_map 1 obj/txt16/shine" in text.as_string(), f"an image from the list becomes a name {mb.SAID}")
model = os.path.join(os.path.dirname(d), "box.bin")
said = export_bin_to(model, mtl_files=False)
check(not os.path.exists(os.path.join(d, "oak.mtl")), "option off: nothing written")
bin_before = read(model)
said = export_bin_to(model)
check(sorted(os.listdir(d)) == ["oak.mtl", "oak.png", "oak_n.png", "shine.png"], f".bin export: .mtl, map and picture {os.listdir(d)} {said}")
check(read(model) == bin_before and "towards the top" in read(os.path.join(d, "oak.mtl")).decode(), "same .bin; the comment fits the new map")
check(not any("rror" in x or "not written" in x for x in said), f"no warning: {said}")
write(os.path.join(d, "oak_n.png"), b"my map")
said = export_bin_to(model)
check(read(os.path.join(d, "oak_n.png")) == b"my map", "a map that is there stays")
write(os.path.join(d, "oak.mtl"), b"other\n")
said = export_bin_to(model)
check(read(os.path.join(d, "oak.mtl")) == b"other\n" and any("oak.mtl: not written, kept" in x and "To replace it" in x for x in said), f"a foreign .mtl stays {said}")
os.remove(os.path.join(d, "oak.mtl"))
text.from_string("shader map specular obj/txt16/oak_s\nshader gloss 1 1\nshader specular 0.5 0 0\n")
real, made = mf.map_files, []
mf.map_files = lambda m, base, r, *a: made.append(r.maps) or real(m, base, r, *a)
for _ in range(2):
    said = export_bin_to(model)
    check(not os.path.exists(os.path.join(d, "oak_s.png")) and any("oak_s" in x and "Bake" in x for x in said), f"no half map, said each time {said}")
check(not any(made), f"and none is computed for nothing {made}")
mf.map_files = real
s_png = os.path.join(d, "oak_s.png")
picture(s_png)
text.from_string("# green 255 = towards the bottom of the image\nshader map normal obj/txt16/oak_n\nshader normal 1\n")
export_bin_to(model)
check("towards the bottom" in read(os.path.join(d, "oak.mtl")).decode(), "the comment on green stays with a map that stays")
text[mt.PICTURES] = {"oak_n": glow}
said = export_bin_to(model)
check(any("oak_n.png is there already and stays" in x for x in said), f"a picked picture that is not used is named {said}")
os.remove(os.path.join(d, "oak_n.png"))
export_bin_to(model)
check(read(os.path.join(d, "oak_n.png")) == read(glow), "a picked picture wins over the nodes")
del text[mt.PICTURES]
os.remove(s_png)
text.from_string("shader map specular obj/txt16/oak_s\nshader gloss 1 1\nshader specular 0.5 0 0\n")
said = export_mtl(d, maps="BAKE")
check(os.path.isfile(os.path.join(d, "oak_s.png")) and header_free(read(os.path.join(d, "oak.mtl"))) == text.as_string(), f"material files with Bake {said[0]}")
check(not export_bin_to(model) or not any("oak_s" in x for x in export_bin_to(model)), "then the .bin export is content")
second = bpy.data.materials.new("Copy")
second.use_nodes = True
n = second.node_tree.nodes.new("ShaderNodeTexImage")
n.image = bpy.data.images["oak.png"]
second.node_tree.links.new(n.outputs[0], second.node_tree.nodes["Principled BSDF"].inputs["Base Color"])
ob.data.materials.append(second)
p = mf.plan(d, [second, m], [ob])
check([t.material for t in p.textures if t.files] == ["Oak"] and not any(t.error for t in p.textures), "of two materials with one texture, the text counts")
m.dark_mtl_text = None
check(mf.plan(d, [m], [ob]).textures[0].files[-1].state == "FOREIGN", "without the text the export asks again")

m.dark_mtl_text = mt.new("other.mtl", "force_opaque\n")
check(mf.plan(d, [m], [ob]).textures[0].files[-1].state == "FOREIGN", "another text asks too")
m.dark_mtl_text = text
os.remove(os.path.join(d, "oak_s.png"))
m.name = "Planks"
said = export_mtl(d, node_texture=False)
check(any('only with "Texture name from image" on' in x for x in said), f"texture name from the material: says why a map is missing {said}")
m.dark_mtl_text = None

# --- from nodes and back ------------------------------------------------------------------------
bsdf.inputs["Specular IOR Level"].default_value = 0.25
check(op("mtl_start", kind="NODES") == {'FINISHED'} and "shader specular 0.25 0 0" in mt.of(m).as_string(), "a text from the nodes")
text = mt.of(m)
text.from_string("ani_rate 100\n" + text.as_string())
bsdf.inputs["Specular IOR Level"].default_value = 0.75
op("mtl_edit", action="NODES")
check("shader specular 0.75 0 0" in text.as_string() and text.as_string().startswith("ani_rate 100\n"), "values from the nodes, other lines stay")

# --- preview --------------------------------------------------------------------------------------


def same_exports(make, what):
    """.bin and .mtl plan are the same with the preview on, and the nodes are as before after it."""
    ob, m, d = make()

    def out():
        path = os.path.join(d, "x.bin")
        export_bin_to(path, mtl_files=False)
        kept, m.dark_mtl_text = m.dark_mtl_text, None  # what the nodes give
        p = mf.plan(d, [m], [ob], maps="BAKE")
        with contextlib.redirect_stdout(io.StringIO()):
            made = mt.from_nodes(m) if not p.textures[0].error else p.textures[0].error
        return read(path), [(t.needs, t.error, t.notes, [f.name for f in t.files]) for t in p.textures], made, kept
    text = mt.new("t.mtl", "shader map normal obj/txt16/oak_n\nshader normal 1\nshader specular 0.5 0 0\nshader gloss 0.5 0\nshader illumination 1 0\n")
    picture(os.path.join(d, "oak_n.png"))
    before = out()[:3]
    shot = [(n.name, tuple(n.location)) for n in m.node_tree.nodes] if m.node_tree else []
    active = m.node_tree.get_output_node("ALL") if m.node_tree else None
    name, nodes_on = active.name if active else "", m.use_nodes
    m.dark_mtl_text = text
    m.dark_mtl_preview = True
    check(m.node_tree.get_output_node("ALL") == mp.output(m), f"{what}: the preview is what Blender shows")
    m.dark_mtl_text = None  # out() unlinks it, which ends the preview: the test keeps it by hand
    m[mp.ON] = True
    m.dark_mtl_text = text
    real, mp.sync = mp.sync, lambda m: None
    try:
        after = out()[:3]
        check(mp.output(m) is not None, f"{what}: the preview was on")
    finally:
        mp.sync = real
        m.dark_mtl_text = text
    check(before == after, f"{what}: .bin, .mtl plan and values are equal with the preview on" + ("" if before == after else f"\n{before[1:]}\n{after[1:]}"))
    m.dark_mtl_preview = False
    left = [(n.name, tuple(n.location)) for n in m.node_tree.nodes] if m.node_tree else []
    active = m.node_tree.get_output_node("ALL") if m.node_tree else None
    check(left == shot and (active.name if active else "") == name and m.use_nodes == nodes_on, f"{what}: off leaves the nodes as they were")
    check(not [g for g in bpy.data.node_groups if g.get(mp.MARK)], f"{what}: and no group behind")


def renamed():
    ob, m, d = fresh()
    b = m.node_tree.nodes["Principled BSDF"]
    b.name = "My shader"
    b.inputs["Alpha"].default_value = 0.5
    return ob, m, d


def no_nodes():
    ob, m, d = fresh(False)
    m["TRANSP"], m["ILLUM"] = 0.5, 0.25
    if m.node_tree and not bpy.app.version < (5, 0):
        m.node_tree.nodes.clear()
    return ob, m, d


def came_in():
    ob, m, d = fresh()
    picture(os.path.join(d, "oak_s.png"), (10, 20, 30, 40))
    write(os.path.join(d, "oak.mtl"), b".ifdef HWTL\nshader map specular obj/txt16/oak_s\nshader specular 1 1 0\nshader illumination 0.5 1\n.endif\n")
    model = os.path.join(os.path.dirname(d), "y.bin")
    export_bin_to(model, mtl_files=False)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    with contextlib.redirect_stdout(io.StringIO()):
        bpy.ops.import_scene.dark_bin(filepath=model)
    m = bpy.data.materials[0]
    ob = next(o for o in bpy.data.objects if o.type == "MESH")
    bpy.context.view_layer.objects.active = ob
    return ob, m, d


for make in (fresh, renamed, no_nodes, came_in):
    same_exports(make, make.__name__)

ob, m, d = came_in()
check(op("mtl_start", kind="FILE") == {'FINISHED'} and "shader illumination 0.5 1" in mt.of(m).as_string(), "an imported material offers its own .mtl")
m.dark_mtl_preview = True
group = m.node_tree.nodes[f"{mp.MARK} group"]
check(abs(group.inputs["Glow"].default_value - 0.5) < 1e-6 and group.inputs["Specular map alpha"].is_linked, "values and maps reach the nodes")
nodes = [n.name for n in m.node_tree.nodes]
i, p, c = row(mt.of(m), "shader illumination")
setattr(c, f"p{p}_0", 0.75)
check(abs(m.node_tree.nodes[f"{mp.MARK} group"].inputs["Glow"].default_value - 0.75) < 1e-6 and nodes == [n.name for n in m.node_tree.nodes], "a number only sets a socket")
mt.of(m).from_string(mt.of(m).as_string().replace("illumination 0.75", "illumination 0.1"))
mp.tick()
check(abs(m.node_tree.nodes[f"{mp.MARK} group"].inputs["Glow"].default_value - 0.1) < 1e-6, "typing is followed by the timer")
kept = mt.of(m).as_string()
for line, tiles in (("tile_factor 4", 0.25), ("tile_factor -4", 4.0)):  # as seen in DromEd: 4 magnifies, -4 repeats
    mt.of(m).from_string(f"{line}\n{kept}")
    mp.tick()
    check(tuple(m.node_tree.nodes[f"{mp.MARK} place"].inputs["Scale"].default_value) == (tiles, tiles, 1.0), f"{line} in the preview")
mt.of(m).from_string(kept)
mp.tick()
updates = []
bpy.app.handlers.depsgraph_update_post.append(lambda *a: updates.append(1))
bpy.context.view_layer.update()
updates.clear()
mp.tick()
bpy.context.view_layer.update()
check(not updates, "a tick without a change makes Blender evaluate nothing")
picture(os.path.join(d, "oak_n.png"))
mt.of(m).from_string(mt.of(m).as_string() + "shader map normal obj/txt16/oak_n\nshader normal 1\n")
mp.tick()
stamp = mp.output(m)[mp.BUILT]
os.utime(os.path.join(d, "oak_n.png"), (1, 1))
mp.tick()
check(mp.output(m)[mp.BUILT] != stamp, "a map that was written again is loaded again")
bpy.app.handlers.depsgraph_update_post.clear()
mt.of(m).dark_mtl.part = "OTHER"
check(m.node_tree.nodes[f"{mp.MARK} group"].node_tree.name.startswith(mp.LAYERS), "the tab Without HWTL shows the layers")
check(not any(v.startswith(mf.IN_USE) and "oak_s" in k and "preview" in v for k, v in mf.used_files().items()), "a map in the preview is not a user of the file")
copy = m.copy()
copy.dark_mtl_preview = False
check(mp.output(m) is not None and mp.output(copy) is None, "a copied material switches off alone")
bpy.data.texts.remove(mt.of(m))
mp.tick()
check(mp.output(m) is None, "without its text the preview ends")

# a picture that goes, two outputs, a see-through material
ob, m, d = fresh()
envs = os.path.join(os.path.dirname(os.path.dirname(d)), "tex", "envmaps")
os.makedirs(envs)
sky = picture(os.path.join(envs, "sky.png"))
m.dark_mtl_text = mt.new("oak.mtl", "env_map 0.5 1 tex/envmaps/sky\n")
m.dark_mtl_preview = True
shown = f"{mp.MARK} Reflection picture"
check(shown in m.node_tree.nodes, "a picture from tex/envmaps")
os.remove(sky)
mp.tick()
check(shown not in m.node_tree.nodes and any("no file" in x for _, x in mt.read(m, mt.of(m))["problems"]), "it is gone: seen, no error")
time.sleep(0.05)  # the folder's time has steps
picture(sky)
mp.tick()
check(shown in m.node_tree.nodes, "it is back: seen")
b = m.node_tree.nodes["Principled BSDF"]
b.name = "Mine"
b.inputs["Alpha"].default_value = 0.25
mp.tick()
check(abs(m.node_tree.nodes[f"{mp.MARK} group"].inputs["Alpha"].default_value - 0.25) < 1e-6, "the material's alpha is shown")
m.dark_mtl_preview = False
second = m.node_tree.nodes.new("ShaderNodeOutputMaterial")
other = m.node_tree.nodes.new("ShaderNodeBsdfPrincipled")
other.name = "Other"
m.node_tree.links.new(other.outputs[0], second.inputs[0])
for n in m.node_tree.nodes:
    if n.bl_idname == second.bl_idname:
        n.is_active_output = n == second
m.dark_mtl_preview = True
second = m.node_tree.nodes[second.name]
second.name = "Renamed"
check(export_bin._surface_shader(m).name == "Other", "an output renamed under the preview still counts")
m.dark_mtl_preview = False
check(m.node_tree.get_output_node("ALL").name == "Renamed" and not any(mp.BEFORE in n for n in m.node_tree.nodes), "and is active again")
m.dark_mtl_preview = True
first = next(n for n in m.node_tree.nodes if n.name == "Material Output")
for n in m.node_tree.nodes:
    if n.bl_idname == first.bl_idname:
        n.is_active_output = n == first
mt.of(m).from_string("shader gloss 1 0\n")
mp.tick()
m.dark_mtl_preview = False
check(m.node_tree.get_output_node("ALL").name == "Material Output", "an output chosen meanwhile stays active")
long = picture(os.path.join(d, "\u00e4" * 40 + ".png"))
try:
    mt.pick(m, mt.of(m), long)
    check(False, "a name too long is refused")
except mt.Refused:
    check(True, "a name too long is refused")

dark_bin.unregister()
dark_bin.register()
check(hasattr(bpy.types.Material, "dark_mtl_text"), "register, unregister, register")
shutil.rmtree(src, ignore_errors=True)
print("FAILED: " + "; ".join(failures) if failures else "all checks passed")
sys.exit(1 if failures else 0)
