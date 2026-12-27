"""Importer test (run inside Blender 4.5 / 5.3), one check per problem of the old importer
(docs/plans/bin-import.md, section 2) and per option:

    blender -b --factory-startup --python-exit-code 1 --python tests/blender/test_import.py

Uses addon/dark_bin from the repo and the fixtures. With the native darkbsp (core/build_wheel.sh)
it also imports real BSP trees.
"""

import glob
import json
import math
import os
import stat
import sys
import tempfile

import bpy
import mathutils as mu

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path[:0] = [HERE, os.path.join(REPO, "addon"), os.path.join(REPO, "core", "python")]
import cases  # noqa: E402
import dark_bin  # noqa: E402
import darkbsp  # noqa: E402
from dark_bin import bin_to_ir, binreader, bsp_adapter, bsp_encode, import_bin, testmodel, writer  # noqa: E402

dark_bin.register()
TMP = tempfile.mkdtemp()
failures = []


def check(cond, msg):
    print(("PASS " if cond else "FAIL ") + msg)
    if not cond:
        failures.append(msg)


def reset():
    for coll in (bpy.data.objects, bpy.data.meshes, bpy.data.materials, bpy.data.images,
                 bpy.data.collections, bpy.data.textures):
        for item in list(coll):
            coll.remove(item)


def fixture(name):
    return os.path.join(cases.FIXTURES_DIR, name + ".bin")


def save(ir, name, folder=TMP):
    path = os.path.join(folder, name + ".bin")
    with open(path, "wb") as f:
        f.write(writer.build_bin(ir))
    return path


def model_ir(name):
    path = os.path.join(REPO, "bench", "models", name + ".json")
    if not os.path.exists(path):
        path = os.path.join(cases.MODELS_DIR, name + ".json")
    with open(path, encoding="utf-8") as f:
        return testmodel.to_ir(json.load(f))


def quad_ir(quads, uvs, normals=None, name="flat"):
    """One flat object in the plane z = 0. quads: lists of (x, y)."""
    points = sorted({p for q in quads for p in q})
    ln = normals or [[[0.0, 0.0, 1.0]] * len(q) for q in quads]
    return {"schema": "dark-bin-ir/1", "use_trans": True, "use_illum": True,
            "bbox": {"min": [0.0, 0.0, 0.0], "max": [2.0, 2.0, 0.0]},
            "materials": [{"name": name, "alpha": 1.0, "emission": 0.0, "transparent": False}],
            "subobjects": [{"name": "root", "parent": None, "matrix": [[0.0] * 4] * 4, "joint": -1,
                            "motion": {"type": "none", "min": 0.0, "max": 0.0}, "vhots": [],
                            "vertices": [[*map(float, p), 0.0] for p in points],
                            "normals": [[0.0, 0.0, 1.0]] * len(points),
                            "polygons": [{"v": [points.index(p) for p in q], "uv": u, "mat": 0, "ln": n,
                                          "normal": [0.0, 0.0, 1.0]} for q, u, n in zip(quads, uvs, ln)]}]}


def load(path, clear=True, **options):
    if clear:
        reset()
    before = set(bpy.data.objects)
    assert bpy.ops.import_scene.dark_bin(filepath=path, **options) == {'FINISHED'}
    bpy.context.view_layer.update()
    return [o for o in bpy.data.objects if o not in before]


def meshes(objs):
    return [o for o in objs if o.type == 'MESH' and not o.name.startswith("bbox")]


def cycle(corners):
    k = min(range(len(corners)), key=lambda i: corners[i:] + corners[:i])
    return tuple(corners[k:] + corners[:k])


def rounded(v, digits=4):
    return tuple(round(c, digits) + 0.0 for c in v)


def outlines(objs):
    """Faces in world space: cycles of (position, UV)."""
    out = []
    for o in objs:
        uv = o.data.uv_layers.active.data
        for p in o.data.polygons:
            out.append(cycle([(rounded(o.matrix_world @ o.data.vertices[o.data.loops[i].vertex_index].co, 3),
                               rounded(uv[i].uv, 3)) for i in p.loop_indices]))
    return sorted(out)


def ir_outlines(ir):
    world, out = [], []
    for s in ir["subobjects"]:
        root = s["parent"] is None
        world.append(mu.Matrix.Identity(4) if root else world[s["parent"]] @ mu.Matrix(s["matrix"]))
        for p in s["polygons"]:
            out.append(cycle([(rounded(world[-1] @ mu.Vector(s["vertices"][v]), 3), rounded((u, 1 - w), 3))
                              for v, (u, w) in zip(p["v"], p["uv"])]))
    return sorted(out)


def test_all_fixtures():
    """Shape, UVs and placement of every fixture, against the plain-Python conversion."""
    for path in sorted(glob.glob(os.path.join(cases.FIXTURES_DIR, "*.bin"))):
        name = os.path.basename(path)[:-4]
        if name.startswith("big_") and not name.endswith("none"):
            continue  # the same 1700 faces three times
        with open(path, "rb") as f:
            m = binreader.read_bin(f.read())
        objs = meshes(load(path))
        ok = outlines(objs) == ir_outlines(bin_to_ir.to_ir(m)) and len(objs) == len(m["subobjects"])
        if not ok:
            check(False, f"{name}: faces, UVs or placement")
        if any(o.data.validate() for o in objs):
            check(False, f"{name}: Blender had to repair a mesh")
    check(not failures, "fixtures: faces, UVs, placement")


def test_scene_state():
    o = load(fixture("cube_opaque.none"))[0]
    check(o.mode == 'OBJECT' and o.select_get() and bpy.context.view_layer.objects.active == o,
          "Object Mode, imported object active")
    check(len(o.data.uv_layers) == 1, "one UV layer")
    check('UNDO' in dark_bin.ImportDarkBin.bl_options, "undo step")
    check(not any(x.name.startswith("bbox") for x in bpy.data.objects), "no box object if the box is the mesh's")
    ir = model_ir("cube_opaque")
    ir["bbox"]["max"][2] += 1.0
    objs = load(save(ir, "box"))
    check(any(x.name == "bbox" for x in objs), "box object if the file has another box")


def light_errors(objs, ir):
    """(corners with the wrong light normal, corners)"""
    want = {}
    for s in ir["subobjects"]:
        for p in s["polygons"]:
            key = tuple(sorted(rounded(s["vertices"][v]) for v in p["v"])), rounded(p["normal"], 2)
            for v, n in zip(p["v"], p["ln"]):
                want[s["name"], key, rounded(s["vertices"][v])] = mu.Vector(n).normalized()
    bad = total = 0
    for o in objs:
        me = o.data
        for p in me.polygons:
            co = [rounded(me.vertices[me.loops[i].vertex_index].co) for i in p.loop_indices]
            key = tuple(sorted(co)), rounded(p.normal, 2)
            for i, c in zip(p.loop_indices, co):
                n = want.get((o.name, key, c))
                total += 1
                bad += n is None or (me.corner_normals[i].vector - n).length > 0.02
    return bad, total


def test_normals():
    for name in ("cube_opaque", "mixed", "foliage_cluster", "features"):
        with open(fixture(name + ".none"), "rb") as f:
            data = binreader.read_bin(f.read())
        # normals that no smooth-shading rule would give
        for i, r in enumerate(data["lights"]):
            z = 1 - 2 * (i * 7 % 101) / 101
            x = math.sqrt(1 - z * z)
            n = (x * math.cos(i * 2.4), x * math.sin(i * 2.4), z)
            r[2] = int.from_bytes(writer.pack_light(n), "little")
        path = os.path.join(TMP, "lights.bin")
        with open(path, "wb") as f:
            f.write(binreader.write_bin(data))
        bad, total = light_errors(meshes(load(path)), bin_to_ir.to_ir(data))
        check(bad == 0 and total, f"{name}: custom normals, {bad} of {total} corners wrong")
        objs = meshes(load(path, custom_normals=False))
        check(all(not o.data.has_custom_normals and not any(p.use_smooth for p in o.data.polygons)
                  for o in objs), f"{name}: option off gives flat shading")


def value(mat, socket):
    return next(n for n in mat.node_tree.nodes if n.bl_idname == 'ShaderNodeBsdfPrincipled').inputs[socket].default_value


def test_materials():
    path = fixture("nested_glass_boxes.none")
    load(path)
    glass = next(m for m in bpy.data.materials if value(m, "Alpha") < 1)
    want, name = value(glass, "Alpha"), glass.name
    count = len(bpy.data.materials)
    load(path, clear=False)
    check(len(bpy.data.materials) == count, "same file again: materials are reused")
    glass.node_tree.nodes["Principled BSDF"].inputs["Alpha"].default_value = 0.25
    new = meshes(load(path, clear=False))
    used = [m for o in new for m in o.data.materials]
    check(abs(value(glass, "Alpha") - 0.25) < 1e-6 and glass not in used, "a user's material keeps its values")
    check(any(m.name.startswith(name) and abs(value(m, "Alpha") - want) < 1e-6 for m in used),
          "the file's values are in a new material")
    reset()
    bare = bpy.data.materials.new(name)
    if bare.node_tree is None:
        bare.use_nodes = True
    bare.node_tree.nodes.clear()
    load(path, clear=False)
    check(len(bare.node_tree.nodes) == 0, "existing material without a Principled BSDF: no error, unchanged")

    ir = model_ir("nested_glass_boxes")
    ir["use_trans"] = False
    load(save(ir, "opaque"))
    check(all(value(m, "Alpha") == 1.0 for m in bpy.data.materials), "transparency switch off: opaque")

    ir = quad_ir([[(0, 0), (1, 0), (1, 1), (0, 1)]], [[[0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0]]])
    m = binreader.read_bin(writer.build_bin(ir))
    m["materials"][0][1], m["materials"][0][3] = 1, 0x0000FF80
    path = os.path.join(TMP, "colour.bin")
    with open(path, "wb") as f:
        f.write(binreader.write_bin(m))
    load(path)
    c = value(bpy.data.materials[0], "Base Color")
    check(rounded(c, 2) == (0.5, 1.0, 0.0, 1.0), f"colour material keeps its colour: {rounded(c, 2)}")
    load(path, clear=False)
    check(len(bpy.data.materials) == 1, "colour material is reused")


def export(name, **options):
    path = os.path.join(TMP, name + ".bin")
    bpy.ops.export_scene.dark_bin(filepath=path, **{**cases.OPTIONS, "sorting": "none", **options})
    with open(path, "rb") as f:
        return binreader.read_bin(f.read())


def test_textures():
    folder = os.path.join(TMP, "tex")
    os.makedirs(os.path.join(folder, "txt16"))
    img = bpy.data.images.new("x", 4, 4)
    img.filepath_raw, img.file_format = os.path.join(folder, "txt16", "wood.png"), 'PNG'
    img.save()
    with open(os.path.join(folder, "txt16", "wood.gif"), "wb") as f:
        f.write(b"GIF89a")
    ir = quad_ir([[(0, 0), (1, 0), (1, 1), (0, 1)]],
                 [[[0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0]]], name="wood.gif")
    path = save(ir, "wood", folder)
    load(path)
    img = bpy.data.images.get("wood.gif")
    check(img is not None and img.filepath.endswith("wood.png") and tuple(img.size) == (4, 4),
          "wood.gif in the file, wood.png beside it: the PNG is loaded")
    check(import_bin.LAST["result"] == ("INFO", "Imported wood.bin: 1 face."), f"result: {import_bin.LAST['result']}")
    os.rename(os.path.join(folder, "txt16"), os.path.join(folder, "gone"))
    load(path)
    check(import_bin.LAST["result"] == ("WARNING", "Imported wood.bin: 1 face. 1 texture not found (wood.gif). Put it"
                                         " into a folder txt16 or txt beside the .bin and import again."),
          f"no texture folder: said where to put it {import_bin.LAST['result']}")
    os.rename(os.path.join(folder, "gone"), os.path.join(folder, "txt16"))
    load(path)
    check(bin_to_ir.text(export("wood2")["materials"][0][0]) == "wood.gif", "and an export writes wood.gif again")
    load(path, clear=False)
    check(len([i for i in bpy.data.images if "wood" in i.name]) == 1, "image is reused")
    os.remove(os.path.join(folder, "txt16", "wood.png"))
    load(path)
    check(bpy.data.images["wood.gif"].source == 'GENERATED', "only a GIF: placeholder")
    check(import_bin.LAST["result"] == ("WARNING", "Imported wood.bin: 1 face. 1 texture Blender cannot read"
                                         " (wood.gif): a placeholder is shown. Save a PNG copy beside it and"
                                         " import again."), f"only a GIF: said so {import_bin.LAST['result']}")
    # a good GIF, 2 x 1: red, then the transparent colour
    with open(os.path.join(folder, "txt16", "wood.gif"), "wb") as f:
        f.write(bytes.fromhex("474946383961 0200 0100 80 00 00 ff0000 00ff00 21f904 01 0000 01 00"
                              "2c 0000 0000 0200 0100 00 02 02 44 0a 00 3b"))
    load(path)
    img = bpy.data.images["wood.gif"]
    px = [round(v, 2) for v in img.pixels]
    check(tuple(img.size) == (2, 1) and img.packed_file is not None and not img.is_dirty
          and px[:4] == [1, 0, 0, 1] and px[7] == 0, f"only a GIF: read {tuple(img.size)} {px}")
    check(import_bin.LAST["result"] == ("WARNING", "Imported wood.bin: 1 face. Read from GIF: wood.gif. Blender saves"
                                        " it as .gif.png, the GIF stays as it is."), f"GIF: {import_bin.LAST['result']}")
    check(img.filepath.endswith("wood.gif.png"), f"the image's file is not the GIF: {img.filepath}")
    load(path, clear=False)
    check(len([i for i in bpy.data.images if "wood" in i.name]) == 1, "GIF imported again: image is reused")
    blend = os.path.join(TMP, "gif.blend")
    bpy.ops.wm.save_as_mainfile(filepath=blend)
    bpy.ops.wm.open_mainfile(filepath=blend)
    img = bpy.data.images["wood.gif"]
    check([round(v, 2) for v in img.pixels] == px and bpy.path.abspath(img.filepath).endswith("wood.gif.png"),
          f"GIF after save and reopen: pixels and path kept {img.filepath}")
    check(bin_to_ir.text(export("wood4")["materials"][0][0]) == "wood.gif", "and an export writes wood.gif")
    # saving never touches the GIF, and paint is neither lost by a new import nor by the texture copy
    gif = os.path.join(folder, "txt16", "wood.gif")
    with open(gif, "rb") as f:
        original = f.read()

    def copied(name):
        os.makedirs(os.path.join(TMP, name))
        export(os.path.join(name, "w"), copy_textures=True)
        out = os.path.join(TMP, name, "txt16")
        with open(os.path.join(out, os.listdir(out)[0]), "rb") as f:
            return os.listdir(out), f.read(4)

    check(copied("untouched") == (["wood.gif"], b"GIF8"), "not painted on: the GIF is copied")
    for how in ("pack", "save"):  # what Image > Save does, and what a script does
        bpy.ops.wm.read_factory_settings(use_empty=True)
        load(path)
        img = bpy.data.images["wood.gif"]
        img.pixels.foreach_set([0.0, 0.0, 1.0, 1.0] * 2)
        img.update()
        getattr(img, how)()
        for m in list(bpy.data.materials):  # an import would take this material and not read the file
            m.name = "old"
        load(path, clear=False)
        check(len([i for i in bpy.data.images if "wood" in i.name]) == 1
              and [round(v, 2) for v in img.pixels][:4] == [0, 0, 1, 1], f"{how}: a new import keeps the paint")
        check(copied("painted_" + how) == (["wood.png"], b"\x89PNG"), f"{how}: the painted picture is copied")
        with open(gif, "rb") as f:
            check(f.read() == original, f"{how}: the GIF is as it was")
    bpy.ops.wm.read_factory_settings(use_empty=True)
    load(path)
    check(any("is there already" in line for line in import_bin.LAST["lines"]),
          f"a .gif.png beside the GIF is named {import_bin.LAST['lines']}")
    os.remove(gif + ".png")
    bpy.ops.wm.read_factory_settings(use_empty=True)
    with open(os.path.join(folder, "txt16", "wood_n.gif"), "wb") as f:  # a map as GIF
        with open(os.path.join(folder, "txt16", "wood.gif"), "rb") as g:
            f.write(g.read())
    with open(os.path.join(folder, "txt16", "wood.mtl"), "w") as f:
        f.write("shader normal 1\nshader map normal obj/txt16/wood_n\n")
    load(path)
    img = bpy.data.images.get("wood_n.gif")
    check(img is not None and img.colorspace_settings.name == "Non-Color" and img.packed_file is not None
          and bpy.data.images["wood.gif"] != img, f"GIF normal map loaded {import_bin.LAST['lines']}")
    load(path, clear=False)
    check(len([i for i in bpy.data.images if i.name.startswith("wood_n")]) == 1, "GIF map imported again: reused")
    os.remove(os.path.join(folder, "txt16", "wood.mtl"))
    os.remove(os.path.join(folder, "txt16", "wood_n.gif"))
    bpy.ops.wm.read_factory_settings(use_empty=True)
    with open(os.path.join(folder, "txt16", "wood.gif"), "wb") as f:
        f.write(b"GIF89a")
    load(path)
    img = bpy.data.images.new("x", 4, 4)
    img.filepath_raw, img.file_format = os.path.join(folder, "txt16", "wood.png"), 'PNG'
    img.save()
    load(path, clear=False)
    img = bpy.data.images["wood.gif"]
    check(img.source == 'FILE' and tuple(img.size) == (4, 4) and "wood.gif.001" not in bpy.data.images
          and all(n.image == img and not n.label for m in bpy.data.materials for n in m.node_tree.nodes
                  if n.bl_idname == 'ShaderNodeTexImage'),
          "texture added later, imported again: it replaces the placeholder")
    # files that Blender cannot read; it loads them without an error, with size 0 x 0
    for ext in ("bin", "mtl", "pcx"):
        with open(os.path.join(folder, "txt16", "wood." + ext), "wb") as f:
            f.write(b"no picture")
    load(path)
    check(tuple(bpy.data.images["wood.gif"].size) == (4, 4), "wood.mtl and wood.pcx beside wood.png: the PNG is loaded")
    os.rename(os.path.join(folder, "txt16", "wood.png"), os.path.join(folder, "txt16", "wood.keep"))
    reset()
    lines, _ = dark_bin.import_bin.do_import(path, {})
    check([i.source for i in bpy.data.images] == ['GENERATED'] and any("cannot read" in ln for ln in lines),
          f"only unreadable files: placeholder, reported {lines}")
    os.rename(os.path.join(folder, "txt16", "wood.keep"), os.path.join(folder, "txt16", "wood.png"))
    # the placeholder's name is taken by an image from a file
    reset()
    img = bpy.data.images.load(os.path.join(folder, "txt16", "wood.png"))
    img.name = "wood.gif"
    os.remove(os.path.join(folder, "txt16", "wood.png"))
    lines, _ = dark_bin.import_bin.do_import(path, {})
    check(not any("name is taken" in ln for ln in lines)
          and bin_to_ir.text(export("wood3")["materials"][0][0]) == "wood.gif",
          f"placeholder under another name: an export writes wood.gif {lines}")
    # without an extension the number stays in the exported name
    reset()
    bpy.data.images.new("wood", 4, 4).source = 'FILE'
    plain = {**ir, "materials": [{**ir["materials"][0], "name": "wood"}]}
    lines, _ = dark_bin.import_bin.do_import(save(plain, "plain", folder), {})
    check(any("name is taken" in ln and "wood.001" in ln for ln in lines), f"name without extension: reported {lines}")


def test_subobjects():
    ir = model_ir("subobjects")
    kids = [s for s in ir["subobjects"] if s["parent"] is not None]
    for k, s in enumerate(kids):
        s["name"], s["joint"] = f"@s{k + 1:02d}arm", 20 + k
        s["vhots"] = [{"id": 40 + k, "pos": [0.1, 0.2, 0.3]}]
    for s in kids:
        if s["motion"]["type"] == "none":
            s["motion"]["type"] = "rotate"
    objs = load(save(ir, "joints"))
    arms = {o.name: o for o in meshes(objs)}
    check(all(arms[s["name"]].get("dark_joint") == s["joint"] for s in kids), "joint number kept as a property")
    ids = sorted(v[0] for v in export("vhots")["vhots"])
    check(ids == sorted(v["id"] for s in ir["subobjects"] for v in s["vhots"]), f"vhot IDs survive an export: {ids}")
    for s in kids:
        c = arms[s["name"]].constraints[0]
        if (c.type != ('LIMIT_LOCATION' if s["motion"]["type"] == "slide" else 'LIMIT_ROTATION')
                or abs(c.min_x - s["motion"]["min"]) + abs(c.max_x - s["motion"]["max"]) > 1e-5):
            check(False, f"{s['name']}: joint limits")
    load(save(ir, "joints"), support_3ds_export=True)
    check(any(o.name.startswith("@h40") for o in bpy.data.objects), "old-school vhots")


def test_flags():
    """`features` has materials with DBL, bright, both, and TRANSP / ILLUM."""
    path = fixture("features.none")
    objs = meshes(load(path))
    faces = sum(len(o.data.polygons) for o in objs)
    check(any(m.get("bright") for m in bpy.data.materials), "unlit faces give a material with `bright`")
    check(not any(m.get("DBL") for m in bpy.data.materials), "no DBL without the option")
    with open(path, "rb") as f:
        original = binreader.read_bin(f.read())
    objs = meshes(load(path, dbl_pairs=True))
    fewer = sum(len(o.data.polygons) for o in objs)
    check(fewer < faces and any(m.get("DBL") for m in bpy.data.materials), "option: pairs give DBL")
    again = export("features2")
    check(len(again["polygons"]) == faces
          and sorted(p["type"] for p in again["polygons"]) == sorted(
              p["type"] for p in original["polygons"]),
          "and an export writes both sides and the unlit types again")


def test_settings():
    """One texture with different settings: one Blender material each, and an export keeps the
    texture name, the values and the face types."""
    ir = quad_ir([[(x, 0), (x + 1, 0), (x + 1, 1), (x, 1)] for x in range(5)],
                 [[[0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0]]] * 5, name="wood.gif")
    ir["bbox"]["max"] = [5.0, 1.0, 0.0]
    base = ir["materials"][0]
    ir["materials"] = [base, {**base, "bright": True}, {**base, "alpha": 0.5, "transparent": True},
                       {**base, "emission": 1.0}, {**base, "alpha": 0.5, "transparent": True, "bright": True}]
    for i, p in enumerate(ir["subobjects"][0]["polygons"]):
        p["mat"] = i

    def faces(m):
        """Per face, from left to right: type, texture, alpha and emission."""
        slots = {r[2]: (bin_to_ir.text(r[0]), *(round(x, 4) for x in a[:2])) for r, a in zip(m["materials"], m["aux"])}
        left = sorted(m["polygons"], key=lambda p: min(m["vertices"][v][0] for v in p["verts"]))
        return [(p["type"], *slots[p["data"]]) for p in left]

    path = save(ir, "settings")
    with open(path, "rb") as f:
        original = faces(binreader.read_bin(f.read()))
    want = [(0x1B, "wood.gif", 1.0, 0.0), (0x03, "wood.gif", 1.0, 0.0), (0x1B, "wood.gif", 0.5, 0.0),
            (0x1B, "wood.gif", 1.0, 1.0), (0x03, "wood.gif", 0.5, 0.0)]
    check(original == want, f"one texture, five settings: written with one name {original}")
    load(path)
    images = {n.image.name for m in bpy.data.materials for n in m.node_tree.nodes if n.bl_idname == 'ShaderNodeTexImage'}
    check(len(bpy.data.materials) == 5 and images == {"wood.gif"}, f"five materials, one image {images}")
    again = faces(export("settings2"))
    check(again == want, f"and an export keeps them {again}")


def test_examples():
    """The .bin files of the user guide: textures found, the faces of the .blend are back."""
    folder = os.path.join(REPO, "docs", "guide", "examples")
    for name, faces, pieces, textures in (("lantern", 48, 50, 3), ("doors", 74, 78, 2), ("vase", 114, 182, 1)):
        path = os.path.join(folder, name, name + ".bin")
        for undo, want in ((True, faces), (False, pieces)):
            reset()
            lines, objs = dark_bin.import_bin.do_import(path, {"undo_cuts": undo})
            got = sum(len(o.data.polygons) for o in meshes(objs))
            found = sum(i.source == 'FILE' and i.size[0] > 0 for i in bpy.data.images)
            check(got == want and found == len(bpy.data.images) == textures,
                  f"example {name}, undo cuts {undo}: {got} faces ({want}), {found} textures ({textures}) {lines}")


def refused(path, part, msg):
    reset()
    keep = bpy.data.objects.new("keep", None)
    bpy.context.scene.collection.objects.link(keep)
    before = [len(c) for c in (bpy.data.objects, bpy.data.meshes, bpy.data.materials, bpy.data.collections)]
    text = ""
    try:
        bpy.ops.import_scene.dark_bin(filepath=path)
    except RuntimeError as e:  # an ERROR report
        text = str(e)
    after = [len(c) for c in (bpy.data.objects, bpy.data.meshes, bpy.data.materials, bpy.data.collections)]
    check(part in text and "Traceback" not in text and before == after, f"{msg}: {text.strip()[:90]}")


def test_files():
    path = save(model_ir("cube_opaque"), "readonly")
    os.chmod(path, stat.S_IREAD)
    check(len(load(path)) == 1, "read-only file")
    os.chmod(path, stat.S_IWRITE)
    with open(path, "rb") as f:
        data = f.read()
    for name, content, part in (("cut", data[:300], "damaged"), ("empty", b"", "not a Dark Engine"),
                                ("ai", b"LGMM" + data[4:], "AI mesh")):
        bad = os.path.join(TMP, name + ".bin")
        with open(bad, "wb") as f:
            f.write(content)
        refused(bad, part, name)
    refused(os.path.join(TMP, "missing.bin"), "Cannot read", "missing file")


def test_undo_cuts():
    if darkbsp.BACKEND != "native":
        check(False, "needs the native darkbsp: bash core/build_wheel.sh")
        return
    for name in ("foliage_cluster", "lantern", "twin_doors", "shrub"):
        ir = model_ir(name)
        ir, _ = writer.double_sided(ir)
        result, report = bsp_adapter.build(ir, strategy="greedy")
        assert report["ok"]
        path = os.path.join(TMP, name + ".bin")
        with open(path, "wb") as f:
            f.write(bsp_encode.encode(ir, result))
        cut = sum(len(o.data.polygons) for o in meshes(load(path, undo_cuts=False)))
        objs = meshes(load(path))
        check(outlines(objs) == ir_outlines(ir) and cut == len(result["poly_source"]) > len(outlines(objs)),
              f"{name}: {cut} pieces, {len(outlines(objs))} faces after undoing the cuts, all as before")
        plain = bin_to_ir.to_ir(binreader.read_bin(writer.build_bin(ir)))
        bad, total = light_errors(objs, plain)
        check(bad == 0 and total, f"{name}: light normals after undoing the cuts, {bad} of {total} wrong")


def cylinder(sides=16):
    ring = [(math.cos(2 * math.pi * k / sides), math.sin(2 * math.pi * k / sides)) for k in range(sides)]
    V = [[x, y, z] for z in (0.0, 1.0) for x, y in ring]
    polys = []

    def add(v, uv):
        for k in range(1, len(v) - 1):
            polys.append({"v": [v[0], v[k], v[k + 1]], "uv": [uv[0], uv[k], uv[k + 1]], "mat": 0})
    add(list(range(sides))[::-1], [[x, y] for x, y in ring][::-1])
    add(list(range(sides, 2 * sides)), [[x, y] for x, y in ring])
    for k in range(sides):
        n = (k + 1) % sides
        add([k, n, sides + n, sides + k], [[k / sides, 1.0], [(k + 1) / sides, 1.0], [(k + 1) / sides, 0.0], [k / sides, 0.0]])
    ir = quad_ir([[(0, 0), (1, 0), (1, 1)]], [[[0.0, 0.0]] * 3])
    for p in polys:
        p["normal"] = testmodel.face_normal([V[v] for v in p["v"]])
        p["ln"] = [p["normal"]] * 3 if abs(p["normal"][2]) > 0.5 else [[V[v][0], V[v][1], 0.0] for v in p["v"]]
    ir["subobjects"][0].update(vertices=V, normals=[[0.0, 0.0, 1.0]] * len(V), polygons=polys)
    return ir


def test_merge_flat():
    def sizes(ir, **options):
        return sorted(len(p.vertices) for o in meshes(load(save(ir, "merge"), merge_flat=True, **options))
                      for p in o.data.polygons)
    left, right = [(0, 0), (1, 0), (1, 1), (0, 1)], [(1, 0), (2, 0), (2, 1), (1, 1)]
    run_on = [[[0.0, 1.0], [0.5, 1.0], [0.5, 0.0], [0.0, 0.0]], [[0.5, 1.0], [1.0, 1.0], [1.0, 0.0], [0.5, 0.0]]]
    mirrored = [[[0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0]], [[1.0, 1.0], [0.0, 1.0], [0.0, 0.0], [1.0, 0.0]]]
    check(sizes(quad_ir([left, right], run_on)) == [4], "two flat quads become one")
    check(sizes(quad_ir([left, right], mirrored)) == [4, 4], "mirrored UVs: stay apart")
    tilted = [[[0.0, 0.0, 1.0]] * 4, [[0.6, 0.0, 0.8]] * 4]
    check(sizes(quad_ir([left, right], run_on, tilted)) == [4, 4], "different light: stay apart")
    check(sizes(quad_ir([left, right], run_on, tilted), custom_normals=False) == [4],
          "different light, but custom normals off: one face")
    ell = [left, right, [(0, 1), (1, 1), (1, 2), (0, 2)]]
    objs = meshes(load(save(quad_ir(ell, [[[x / 2, 1 - y / 2] for x, y in q] for q in ell]), "ell"), merge_flat=True))
    check(sorted(len(p.vertices) for p in objs[0].data.polygons) == [4, 4] or
          len(objs[0].data.polygons) == 2, f"L shape: {[len(p.vertices) for p in objs[0].data.polygons]}, convex parts")
    n = sizes(cylinder())
    check(len(n) == 18, f"triangulated cylinder: {len(n)} faces (18)")
    for name, faces in (("foliage_cluster", 50), ("nested_glass_boxes", 12), ("cyclic_quads", 3), ("mixed", 17)):
        path = fixture(name + ".bsp")  # the old exporter's cuts, without a tree
        cut = sum(len(o.data.polygons) for o in meshes(load(path)))
        got = sum(len(o.data.polygons) for o in meshes(load(path, merge_flat=True, custom_normals=False)))
        lit = sum(len(o.data.polygons) for o in meshes(load(path, merge_flat=True)))
        check(got == faces, f"{name}, old BSP sort: {cut} pieces, {got} faces ({faces}); with custom normals {lit}")
    for o in meshes(load(fixture("foliage_cluster.bsp"), merge_flat=True)):
        check(not any(e.use_seam for e in o.data.edges), "no seam is left behind")


print("[import] blender", bpy.app.version_string, "darkbsp", darkbsp.BACKEND)
for test in (test_all_fixtures, test_scene_state, test_normals, test_materials, test_textures,
             test_subobjects, test_flags, test_settings, test_examples, test_files, test_undo_cuts, test_merge_flat):
    test()
print(f"test_import: {len(failures)} failed")
for f in failures:
    print("  ", f)
assert not failures
