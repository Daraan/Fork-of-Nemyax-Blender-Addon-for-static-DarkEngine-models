"""Example set: what Blender's normals can do in View.exe.

    python tools/viewer/normals_demo.py --blender PATH/blender.exe --viewer PATH/View.exe --out FOLDER

Writes FOLDER/normals_demo (five .bin, textures, .blend, README.md), FOLDER/normals_demo.zip and
FOLDER/comparison.png. The same four shapes are exported five times; only the light normals differ.
Blender runs this file a second time to build the models. It needs the native core
(core/build_wheel.sh). A .blend stores the path it was saved to: choose a FOLDER without private names.

View.exe is not in the zip, and it is not NewDark: see docs/dev/viewer.md.
"""

import argparse
import itertools
import math
import os
import shutil
import subprocess
import sys
import tempfile
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
# name of the .bin and of its collection: export option "Shading", label in the picture
VARIANTS = {
    "flat": ("FLAT", "flat"),
    "smooth": ("SMOOTH", "all smooth"),
    "sharp": ("SMOOTH", "smooth + sharp edges"),
    "custom": ("BLENDER", "custom normals"),
    "mixed": ("SMOOTH", "per material"),
}
# texture: colour (exact colours of View.exe's palette, with many shades below them)
TEXTURES = {"grey": (239, 239, 239), "gold": (255, 195, 0), "blue": (143, 123, 255)}

README = """# Blender normals in View.exe

Five files with the same four shapes. As a file opens: cylinder top left, sphere top right, bevelled box
bottom left, flat slab bottom right.
Only the light normals differ. The shape is the same in all of them.

## Open

1. Unpack the whole zip. The textures must stay beside the `.bin` files.
2. Run `View.exe full\\path\\flat.bin` (dragging the file onto `View.exe` should do the same; not tried).
   View.exe is not included.
3. To switch between all five in one window, run in this folder:
   `PATH\\View.exe flat.bin smooth.bin sharp.bin custom.bin mixed.bin` and press `h`.

## Keys

| Key | Does |
|---|---|
| `1` / `2` | harder / softer light. Press `1` three times: the differences are much clearer |
| `3` `4`, `5` `6` | move the light around / up and down |
| arrows, or `i` `k` `j` `l` | turn the model |
| `r` | higher resolution |
| `7` | light off and on (it is on when the file opens; off = no differences left) |
| `h` | next file |

## What to look for

| File | Export settings | Look at |
|---|---|---|
| `flat.bin` | Shading: Flat | every face has one brightness: wide facets, all edges visible |
| `smooth.bin` | Shading: Smooth, no sharp edges | round shapes look round: thin bands run across the faces. Box and slab look puffy, their flat sides are shaded |
| `sharp.bin` | Shading: Smooth, edges over 40 degrees marked sharp, one ring on the sphere | cylinder side round (thin bands) with crisp rims; crease on the sphere; flat large faces on box and slab, soft chamfers at the box corners |
| `custom.bin` | Shading: From Blender | Weighted Normal modifier: box with flat faces and rounded-looking edges, cylinder with a soft rim. Slab: looks domed, but is flat. Sphere: lit like a box, but is round |
| `mixed.bin` | Shading: Smooth; per material: gold = Flat, grey = follow, blue = From Blender | flat gold half beside smooth grey half on cylinder and sphere; blue box and slab keep their custom normals |

## What View.exe shows, and what it does not

- It lights each corner from the file's normal and blends across the face (Gouraud). Seen, and read in its code.
- No Phong (no light computed per pixel) and no highlights. In the material setting, *Gouraud* and *Phong* are
  two names for the same file: they export identical bytes. *Flat* does change the file.
- One directional light and 16 brightness steps in 256 colours, so gentle gradients show bands. The bands are
  the viewer's, not the file's.
- The silhouette never changes: normals only change light.
- **View.exe is not NewDark.** How the game lights these files is not checked here.

## The .blend (Blender 4.5 or newer)

One collection per file. To export one yourself: click its collection, then File > Export > Dark Engine Static
Model (.bin), set **Draw order** to *Automatic (BSP tree)*, **Shading** as in the table, **Objects** to *Active Collection*.
The material setting is in Material Properties > Dark BIN.

Textures: View.exe loads `.pcx` and **uncompressed** `.tga` (Blender: file format *Targa Raw*). Blender's
compressed *Targa* shows as coloured noise, without a message. The DromEd folder for them is `obj/txt16`.
"""


def build(out):
    """Inside Blender: materials, five collections of shapes, the textures, the .blend and the .bin files."""
    import bmesh
    import bpy
    from mathutils import Matrix, Vector

    sys.path[:0] = [os.path.join(REPO, p) for p in ("addon", "core/python")]
    import dark_bin
    import darkbsp
    from dark_bin import bin_to_ir, binreader

    assert darkbsp.BACKEND == "native", "build the core first: core/build_wheel.sh"
    dark_bin.register()
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.view_settings.view_transform = "Standard"

    materials = {}
    settings = scene.render.image_settings
    settings.file_format, settings.color_mode = "TARGA_RAW", "RGB"  # View.exe cannot read the compressed one
    for name, colour in TEXTURES.items():
        path = os.path.join(out, name + ".tga")
        made = bpy.data.images.new(name, 64, 64)
        made.pixels = [c / 255 for c in colour + (255,)] * (64 * 64)
        made.save_render(path)
        bpy.data.images.remove(made)
        image = bpy.data.images.load(path)  # its name, grey.tga, is the texture name in the .bin
        material = bpy.data.materials.new(name)
        material.use_nodes = True
        node = material.node_tree.nodes.new("ShaderNodeTexImage")
        node.image, node.location = image, (-350, 300)
        material.node_tree.links.new(node.outputs["Color"],
                                     material.node_tree.nodes["Principled BSDF"].inputs["Base Color"])
        materials[name] = material

    def variant_material(name, shader):
        material = materials[name].copy()
        material.name, material.dark_shader = f"{name}_{shader.lower()}", shader
        return material

    def mesh_of(name, fill):
        bm = bmesh.new()
        fill(bm)
        mesh = bpy.data.meshes.new(name)
        bm.to_mesh(mesh)
        bm.free()
        return mesh

    def cylinder(bm):
        sides = 10  # few sides: with 16 light steps a finer cylinder looks alike flat and smooth
        outline = [(0.62, -0.9), (0.8, -0.72), (0.8, 0.72), (0.62, 0.9)]  # with a 45 degree chamfer
        rings = [[bm.verts.new((r * math.cos(math.tau * i / sides), r * math.sin(math.tau * i / sides), z))
                  for i in range(sides)] for r, z in outline]
        bm.faces.new(rings[0][::-1])
        bm.faces.new(rings[-1])
        for low, high in itertools.pairwise(rings):
            for i in range(sides):
                j = (i + 1) % sides
                bm.faces.new((low[i], low[j], high[j], high[i]))

    def sphere(bm):
        bmesh.ops.create_uvsphere(bm, u_segments=16, v_segments=10, radius=0.9)

    def box(bm):
        bmesh.ops.create_cube(bm, size=1.35)
        bmesh.ops.bevel(bm, geom=list(bm.edges), offset=0.22, segments=1, affect="EDGES", profile=0.5)

    def slab(bm):
        bmesh.ops.create_cube(bm, size=1.0)
        bmesh.ops.scale(bm, vec=(1.7, 0.35, 1.7), verts=bm.verts)
        bmesh.ops.subdivide_edges(bm, edges=list(bm.edges), cuts=7, use_grid_fill=True)

    # position in the 2 x 2 grid and a turn, so that the default view of View.exe (from +y) shows tops and edges
    shapes = {
        "cylinder": (cylinder, (1.15, 0, 1.15), Matrix.Rotation(math.radians(-30), 4, "X")),
        "sphere": (sphere, (-1.15, 0, 1.15), Matrix.Rotation(math.radians(-20), 4, "X")),
        "box": (box, (1.15, 0, -1.15), Matrix.Rotation(math.radians(-25), 4, "X") @ Matrix.Rotation(math.radians(30), 4, "Z")),
        "slab": (slab, (-1.15, 0, -1.15), Matrix.Identity(4)),
    }

    def box_uvs(mesh):
        uv = mesh.uv_layers.new(name="UVMap").data
        for p in mesh.polygons:
            k = max(range(3), key=lambda i: abs(p.normal[i]))
            u, v = [i for i in range(3) if i != k]
            for li in p.loop_indices:
                co = mesh.vertices[mesh.loops[li].vertex_index].co
                uv[li].uv = (co[u] / 2 + 0.5, co[v] / 2 + 0.5)

    def mark_sharp(mesh, shape):
        bm = bmesh.new()
        bm.from_mesh(mesh)
        for e in bm.edges:
            ring = shape == "sphere" and all(abs(v.co.z) < 1e-4 for v in e.verts)
            e.smooth = not (ring or e.calc_face_angle(0) > math.radians(40))
        bm.to_mesh(mesh)
        bm.free()

    def custom_normals(mesh, shape):
        """Normals set per corner, in the object's own coordinates."""
        normals = []
        for p in mesh.polygons:
            for li in p.loop_indices:
                co = mesh.vertices[mesh.loops[li].vertex_index].co
                if shape == "sphere":  # lit like a box: the normal of the nearest side
                    k = max(range(3), key=lambda i: abs(p.center[i]))
                    n = Vector((0, 0, 0))
                    n[k] = math.copysign(1, p.center[k])
                    n = (n * 3 + co.normalized()).normalized()
                else:  # slab: a dome on the two large sides
                    n = p.normal.copy()
                    r = math.hypot(co.x, co.z) / 0.8
                    if abs(n.y) > 0.9 and r < 1:  # slope of the bump 0.5 * (1 - r^2)^2
                        slope = 2.0 * (1 - r * r) / 0.8 ** 2
                        n = Vector((co.x * slope, n.y, co.z * slope)).normalized()
                normals.append(n)
        mesh.normals_split_custom_set(normals)

    collections = {}
    for number, variant in enumerate(VARIANTS):
        collection = bpy.data.collections.new(variant)
        scene.collection.children.link(collection)
        collections[variant] = collection
        for shape, (fill, at, turn) in shapes.items():
            mesh = mesh_of(f"{variant}_{shape}", fill)
            mesh.update()
            box_uvs(mesh)
            for p in mesh.polygons:
                p.use_smooth = variant != "flat"
            obj = bpy.data.objects.new(mesh.name, mesh)
            collection.objects.link(obj)
            obj.matrix_world = Matrix.Translation(Vector(at) + Vector((number * 6.0, 0, 0))) @ turn
            if variant != "mixed":
                mesh.materials.append(materials["grey"])
            elif shape in ("cylinder", "sphere"):
                mesh.materials.append(variant_material("grey", "FOLLOW"))
                mesh.materials.append(variant_material("gold", "FLAT"))
                for p in mesh.polygons:
                    side = p.center.x * 0.92 + p.center.y * 0.38  # left of the middle in the default view
                    p.material_index = int(side > 0 if shape == "cylinder" else p.center.z > 0)
            else:
                mesh.materials.append(variant_material("blue", "BLENDER"))
            custom = variant == "custom" or variant == "mixed" and shape in ("box", "slab")
            if variant == "sharp":
                mark_sharp(mesh, shape)
            if custom and shape in ("sphere", "slab"):
                custom_normals(mesh, shape)
            elif custom:  # box and cylinder: the large faces decide the normals at their edges
                modifier = obj.modifiers.new("Weighted Normal", "WEIGHTED_NORMAL")
                modifier.mode, modifier.weight = "FACE_AREA", 100

    for screen in bpy.data.screens:  # a file browser stores the user's Documents folder
        for space in (a for area in screen.areas for a in area.spaces if a.type == "FILE_BROWSER"):
            if space.params:
                space.params.directory = b"_" * 1000  # or the rest of the longer old path would stay in the file
                space.params.directory = b"//"
    blend = os.path.join(out, "normals.blend")
    bpy.context.preferences.filepaths.save_version = 0
    bpy.ops.wm.save_as_mainfile(filepath=blend, compress=False)
    for image in bpy.data.images:
        if image.filepath:
            image.filepath = bpy.path.relpath(image.filepath)
    bpy.ops.wm.save_as_mainfile(filepath=blend, compress=False)

    def export(variant, path, shading):
        layer = bpy.context.view_layer
        layer.active_layer_collection = layer.layer_collection.children[variant]
        result = bpy.ops.export_scene.dark_bin(filepath=path, sorting="tree", shading=shading,
                                               export_filter="collection")
        assert result == {"FINISHED"}, variant
        with open(path, "rb") as f:
            return f.read()

    def measure(data):
        """(worst distance of a light normal from its face normal per texture, corner positions with
        more than one light normal, all corners as sorted (position, light normal))."""
        ir = bin_to_ir.to_ir(binreader.read_bin(data))
        off, at, corners = {}, {}, []
        for sub in ir["subobjects"]:
            for p in sub["polygons"]:
                texture = ir["materials"][p["mat"]]["name"]
                for v, n in zip(p["v"], p["ln"]):
                    position = tuple(round(c, 3) for c in sub["vertices"][v])
                    off[texture] = max(off.get(texture, 0), (Vector(n) - Vector(p["normal"])).length)
                    at.setdefault(position, set()).add(tuple(round(c, 1) for c in n))
                    corners.append((position, tuple(round(c, 2) for c in n)))
        return off, sum(len(n) > 1 for n in at.values()), sorted(corners)

    found = {}
    for variant, (shading, _) in VARIANTS.items():
        data = export(variant, os.path.join(out, variant + ".bin"), shading)
        found[variant] = measure(data)
        off, split, corners = found[variant]
        print("[normals]", variant, len(data), "bytes,", len(corners), "corners, split positions", split,
              "off face normal", {t: round(d, 3) for t, d in off.items()},
              *dark_bin.export_bin.LAST_REPORT["lines"], sep=" ")
    # each file says what its name says
    assert max(found["flat"][0].values()) < 0.01, "flat: light normals differ from face normals"
    assert found["smooth"][1] < found["sharp"][1] < found["flat"][1], "sharp edges: wrong number of splits"
    assert max(found["mixed"][0]["gold.tga"], 0) < 0.01 < found["mixed"][0]["grey.tga"], "mixed: per material"
    for a, b in (("custom", "smooth"), ("custom", "sharp"), ("custom", "flat")):
        assert found[a][2] != found[b][2], f"{a} exports like {b}"

    with tempfile.TemporaryDirectory() as tmp:  # does the .bin tell Gouraud from Phong?
        both = []
        for shader in ("GOURAUD", "PHONG"):
            materials["grey"].dark_shader = shader
            both.append(export("smooth", os.path.join(tmp, "s.bin"), "FLAT"))
        materials["grey"].dark_shader = "FOLLOW"
        with open(os.path.join(out, "smooth.bin"), "rb") as f:
            assert both[0] == both[1] == f.read(), "Gouraud / Phong / Smooth are no longer the same bytes"
    print("[normals] Gouraud, Phong and Shading Smooth give identical bytes")


def label(api, text, width, height):
    """Rows of RGB bytes with the text, drawn by Windows."""
    import ctypes
    import ctypes.wintypes as wt
    _, gdi, _ = api
    gdi.CreateDIBSection.restype, gdi.CreateFontW.restype = wt.HBITMAP, wt.HGDIOBJ
    gdi.CreateDIBSection.argtypes = [wt.HDC, ctypes.c_void_p, wt.UINT, ctypes.c_void_p, wt.HANDLE, wt.DWORD]
    gdi.TextOutW.argtypes = [wt.HDC, ctypes.c_int, ctypes.c_int, wt.LPCWSTR, ctypes.c_int]
    info = ctypes.create_string_buffer(
        b"".join(v.to_bytes(n, "little", signed=True) for v, n in
                 ((40, 4), (width, 4), (-height, 4), (1, 2), (32, 2))), 64)
    bits = ctypes.c_void_p()
    memory = gdi.CreateCompatibleDC(None)
    bitmap = gdi.CreateDIBSection(memory, info, 0, ctypes.byref(bits), None, 0)
    font = gdi.CreateFontW(-22, 0, 0, 0, 600, 0, 0, 0, 1, 0, 0, 4, 0, "Segoe UI")
    old = gdi.SelectObject(memory, bitmap), gdi.SelectObject(memory, font)
    ctypes.memset(bits, 255, width * height * 4)
    gdi.TextOutW(memory, 8, (height - 26) // 2, text, len(text))
    gdi.GdiFlush()
    pixels = ctypes.string_at(bits, width * height * 4)
    for item in old:
        gdi.SelectObject(memory, item)
    gdi.DeleteObject(bitmap)
    gdi.DeleteObject(font)
    gdi.DeleteDC(memory)
    rgb = bytearray(width * height * 3)
    rgb[0::3], rgb[1::3], rgb[2::3] = pixels[2::4], pixels[1::4], pixels[0::4]
    return [bytes(rgb[y * width * 3:(y + 1) * width * 3]) for y in range(height)]


def press(viewer, key, times=1):
    """Press a digit or letter key in the viewer window, as the user would."""
    import time
    code = ord(key.upper())
    scan = viewer.user.MapVirtualKeyW(code, 0)
    for _ in range(times):
        viewer.user.PostMessageW(viewer.window, 0x100, code, 1 | scan << 16)
        viewer.user.PostMessageW(viewer.window, 0x101, code, 1 | scan << 16 | 0xC0000000)
        time.sleep(0.3)


def pictures(viewer_exe, folder, work):
    """{variant: (picture as opened, picture after key 1 three times)} of the files in `folder`.
    Started like a user would: View.exe elsewhere, another current folder, full path of the .bin."""
    sys.path.insert(0, HERE)
    import shots

    exe_folder, elsewhere = os.path.join(work, "program"), os.path.join(work, "elsewhere")
    os.makedirs(exe_folder)
    os.makedirs(elsewhere)
    shutil.copyfile(viewer_exe, os.path.join(exe_folder, "View.exe"))
    api = shots.windows_api()
    found, unlit = {}, {}
    for variant in VARIANTS:
        viewer = shots.Viewer(api, exe_folder, os.path.join(folder, variant + ".bin"), cwd=elsewhere)
        try:
            viewer.wait()  # raises if the viewer asks for a texture
            opened = viewer.picture()
            press(viewer, "1", 3)
            hard = viewer.picture()
            press(viewer, "7")
            unlit[variant] = viewer.picture()
        finally:
            viewer.close()
        colours = {row[i:i + 3] for row in opened for i in range(0, len(row), 3)}
        assert len(colours) < 80, f"{variant}: {len(colours)} colours, a texture was not read"
        assert hard != opened, "key 1 did not change the light"
        found[variant] = opened, hard
    for variant in ("smooth", "sharp", "custom"):  # light off: only the normals differed
        assert shots.changed(unlit[variant], unlit["flat"]) < 20, f"key 7: {variant} still differs from flat"
    # one window, all five files, key h: started in the folder with bare names, as the README says
    names = [v + ".bin" for v in VARIANTS]
    viewer = shots.Viewer(api, exe_folder, names[0], cwd=folder, more=names[1:])
    try:
        viewer.wait()
        for number, variant in enumerate(VARIANTS):
            if number:
                press(viewer, "h")
            unlike = shots.changed(viewer.picture(), found[variant][0])  # seen: 1 pixel
            assert unlike < 20, f"key h: {variant} differs in {unlike} pixels"
    finally:
        viewer.close()
    return api, found


def comparison(api, found, path):
    """One sheet: a column per file, a row per light."""
    sys.path.insert(0, HERE)
    from shots import write_png

    size, gap = 400, b"\x60\x60\x60" * 4
    left, top = 40, 39  # the middle of the 480 x 478 picture
    total = (size + 4) * len(VARIANTS)

    def row(cells):
        return b"".join(cell + gap for cell in cells)

    rows = []
    for number, title in enumerate(("as the file opens", "harder light: key 1 three times")):
        rows += label(api, f"View.exe (1998, not NewDark) - {title}", total, 36)
        names = [label(api, f"{name}.bin - {text}", size, 34) for name, (_, text) in VARIANTS.items()]
        rows += [row(cells) for cells in zip(*names)]
        crops = [[line[left * 3:(left + size) * 3] for line in found[v][number][top:top + size]] for v in VARIANTS]
        rows += [row(cells) for cells in zip(*crops)]
        rows += [b"\x60\x60\x60" * total] * 4
    write_png(path, total, len(rows), rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--blender", required=True, help="blender.exe 4.5 or newer; 4.5 keeps the .blend open to all")
    ap.add_argument("--viewer", required=True, help="path of View.exe")
    ap.add_argument("--out", required=True, help="folder for the result")
    args = ap.parse_args()
    out = os.path.abspath(args.out)
    folder = os.path.join(out, "normals_demo")
    os.makedirs(folder, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="normals_demo_") as work:
        env = dict(os.environ, BLENDER_USER_RESOURCES=os.path.join(work, "blender"))
        subprocess.run([args.blender, "-b", "--factory-startup", "--python-exit-code", "1",
                        "--python", os.path.abspath(__file__), "--", folder], env=env, check=True)
        with open(os.path.join(folder, "README.md"), "w", encoding="utf-8", newline="\r\n") as f:
            f.write(README)
        packed = os.path.join(out, "normals_demo.zip")
        with zipfile.ZipFile(packed, "w", zipfile.ZIP_DEFLATED) as z:
            for name in sorted(os.listdir(folder)):
                z.write(os.path.join(folder, name), "normals_demo/" + name)
        with zipfile.ZipFile(packed) as z:  # the pictures show what the zip holds
            z.extractall(os.path.join(work, "unpacked"))
        api, found = pictures(args.viewer, os.path.join(work, "unpacked", "normals_demo"), work)
        comparison(api, found, os.path.join(out, "comparison.png"))
    print(f"{packed}\n{os.path.join(out, 'comparison.png')}")


if __name__ == "__main__":
    if "--" in sys.argv and "bpy" in sys.modules:
        build(sys.argv[sys.argv.index("--") + 1])
    else:
        main()
