"""Effects on low-poly models that only use light normals (and one unlit material), shown in View.exe.

    python tools/viewer/showcase.py --blender PATH/blender.exe --viewer PATH/View.exe --out FOLDER

Writes FOLDER/showcase (.bin, textures, .blend, README.md), FOLDER/showcase.zip and the sheets
FOLDER/showcase_1.png and showcase_2.png. Blender runs this file a second time to build the models.
It needs the native core (core/build_wheel.sh). A .blend stores the path it was saved to: choose a
FOLDER without private names.

View.exe is not in the zip, and it is not NewDark: see docs/dev/viewer.md.
"""

import argparse
import math
import os
import random
import shutil
import subprocess
import sys
import tempfile
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
sys.dont_write_bytecode = True  # no __pycache__ in the repository

# One row of a sheet: title, then cells (file, label, light moved, wireframe).
ROWS = [
    ("Round column from 6 sides", [
        ("col_plain", "the mesh", False, True), ("col_plain", "Shade Flat", False, False),
        ("col_round", "round normals", False, False), ("col_round", "round normals", True, False)]),
    ("Bush crown from loose leaves", [
        ("bush_plain", "the mesh", False, True), ("bush_plain", "Shade Flat", False, False),
        ("bush_round", "normals from the centre", False, False),
        ("bush_round", "normals from the centre", True, False)]),
    ("Stone blocks: painted on 1 face, or normals on a flat grid", [
        ("wall_paint", "painted texture", False, False), ("wall_paint", "painted texture", True, False),
        ("wall_fake", "bent normals", False, False), ("wall_fake", "bent normals", True, False)]),
    ("Emblem on a flat plate: normals taken from a detailed model", [
        ("emb_8", "8 x 8 grid", False, False), ("emb_16", "16 x 16 grid", False, False),
        ("emb_32", "32 x 32 grid", False, False), ("emb_32", "32 x 32 grid", True, False)]),
    ("Crazy: the same ball, other normals", [
        ("ball_plain", "Shade Flat", False, False), ("ball_gem", "random per face", False, False),
        ("ball_below", "mirrored: lit from below", False, False), ("ball_rings", "waves", False, False)]),
    ("Glow: material property bright", [
        ("lamp", "lit like the rest", False, False), ("lamp", "lit like the rest", True, False),
        ("lamp_glow", "bright panes", False, False), ("lamp_glow", "bright panes", True, False)]),
]
# the colours are entries of View.exe's palette with many shades of the same hue below them
COLOURS = {"grey": (239, 239, 239), "gold": (255, 195, 0), "blue": (143, 123, 255),
           "leaf": (123, 187, 47), "wood": (191, 135, 0)}

README = """# What light normals can do on low-poly models

The effects come from light normals (the lamp: one material property). `col_*` and `bush_*` have the
same model in both files. The wall, emblem and balls differ in face count too. See the two sheets.

## Open

Unpack the whole zip. Run `View.exe full\\path\\col_round.bin`, or in this folder
`PATH\\View.exe col_plain.bin col_round.bin` and press `h` to switch. View.exe is not included.

In the sheets the light is harder: press `1` three times. "Light moved": then press `3` four times.
Compare the wall before and after: painted edges stay bright on the same side, bent normals change sides.

## Files and how to make them in Blender

Export: **Shading** = *From Blender*, **Export only** = *Active Collection* (one collection per file).

| Files | In Blender |
|---|---|
| `col_*` | custom normals pointing straight away from the axis |
| `bush_*` | custom normals pointing away from the middle of the crown (also: *Normal Edit* modifier, Radial) |
| `wall_fake` | flat grid; each face of a block has its own tilted normal |
| `wall_paint` | one face; the light is painted into the texture |
| `emb_*` | flat grid with a *Data Transfer* modifier (custom normals) from `detail_source`, with *Object Transform* off |
| `ball_*` | custom normals: random, mirrored upside down, or with a wave added |
| `lamp_glow` | pane material with the custom property `bright` = 1 |

## Limits

- The outline never changes. Seen from the side, a flat plate is flat and a 6-sided column is a hexagon.
- One direction per face corner: detail is only as fine as the grid. There is no normal *texture*.
- View.exe has 16 light steps, so gradients show bands. It blends the light across a face (Gouraud).
- **View.exe is not NewDark.** How the game lights these files is not checked.
"""


def build(out):
    """Inside Blender: textures, one collection per model, the .blend and the .bin files."""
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
    settings = scene.render.image_settings
    settings.file_format, settings.color_mode = "TARGA_RAW", "RGB"  # View.exe cannot read the compressed one
    rng = random.Random(7)

    def material(name, size, colour_at, label=None):
        path = os.path.join(out, name + ".tga")
        made = bpy.data.images.new(name, size, size)
        made.pixels = [c / 255 for y in range(size) for x in range(size) for c in (*colour_at(x, y), 255)]
        made.save_render(path)
        bpy.data.images.remove(made)
        image = bpy.data.images.load(path)
        result = bpy.data.materials.new(label or name)
        result.use_nodes = True
        node = result.node_tree.nodes.new("ShaderNodeTexImage")
        node.image, node.location = image, (-350, 300)
        result.node_tree.links.new(node.outputs["Color"], result.node_tree.nodes["Principled BSDF"].inputs["Base Color"])
        return result

    plain = {name: material(name, 64, lambda x, y, c=colour: c) for name, colour in COLOURS.items()}

    # ---- wall layout, shared by the painted and the normals version ------------------------------
    wide, high, edge = 1.05, 0.95, 0.09
    courses, across = 4, 3

    def blocks():
        """(left, right, bottom, top) of every stone, rows shifted by half a stone."""
        step_x, step_z = 2 * wide / across, 2 * high / courses
        for row in range(courses):
            start = -wide - (step_x / 2 if row % 2 else 0)
            for i in range(across + 1):
                left, right = max(-wide, start + i * step_x), min(wide, start + (i + 1) * step_x)
                if right - left > 2.5 * edge:
                    yield left, right, -high + row * step_z, -high + (row + 1) * step_z

    def painted(x, y, size=128):
        """Grey level with light from the upper left painted in, as the viewer sees it (+x is on the left)."""
        px, pz = wide - (x + 0.5) / size * 2 * wide, -high + (y + 0.5) / size * 2 * high
        for left, right, bottom, top in blocks():
            if left <= px <= right and bottom <= pz <= top:
                if pz > top - edge:
                    return (255,) * 3
                if pz < bottom + edge:
                    return (111,) * 3
                return (231,) * 3 if px > right - edge else (143,) * 3 if px < left + edge else (199,) * 3
        return (199,) * 3

    painted_material = material("stones", 128, painted)

    # ---- mesh building ---------------------------------------------------------------------------
    def new_object(collection, name, bm, materials, normals=None, turn=None, smooth=True):
        """normals(position, face) -> light normal of that corner, in the coordinates of the bmesh."""
        bm.normal_update()
        mesh = bpy.data.meshes.new(name)
        bm.to_mesh(mesh)
        bm.free()
        for m in materials:
            mesh.materials.append(m)
        turn = turn or Matrix.Identity(3)
        wanted = None
        if normals:
            wanted = [turn @ normals(mesh.vertices[mesh.loops[li].vertex_index].co.copy(), p).normalized()
                      for p in mesh.polygons for li in p.loop_indices]
        mesh.transform(turn.to_4x4())
        mesh.update()
        uv = mesh.uv_layers.new(name="UVMap").data
        for p in mesh.polygons:
            p.use_smooth = smooth
            k = max(range(3), key=lambda i: abs(p.normal[i]))
            u, v = [i for i in range(3) if i != k]
            for li in p.loop_indices:
                co = mesh.vertices[mesh.loops[li].vertex_index].co
                uv[li].uv = (0.5 - co[u] / (2 * wide), co[v] / (2 * high) + 0.5) if name == "wall_paint" else \
                    (co[u] / 2 + 0.5, co[v] / 2 + 0.5)
        if wanted:
            mesh.normals_split_custom_set(wanted)
        obj = bpy.data.objects.new(name, mesh)
        collection.objects.link(obj)
        return obj

    def rings(bm, sides, outline, caps=True, phase=0.0):
        made = [[bm.verts.new((r * math.cos(math.tau * i / sides + phase), r * math.sin(math.tau * i / sides + phase), z))
                 for i in range(sides)] for r, z in outline]
        side_faces = []
        for low, top in zip(made, made[1:]):  # noqa: RUF007
            side_faces += [bm.faces.new((low[i], low[(i + 1) % sides], top[(i + 1) % sides], top[i]))
                           for i in range(sides)]
        if caps:
            bm.faces.new(made[0][::-1])
            bm.faces.new(made[-1])
        return side_faces

    collections = {}

    def collection(name):
        collections[name] = made = bpy.data.collections.new(name)
        scene.collection.children.link(made)
        return made

    # 1. column
    tilt = Matrix.Rotation(math.radians(-40), 3, "X")
    for name, round_it in (("col_plain", False), ("col_round", True)):
        bm = bmesh.new()
        rings(bm, 6, [(0.7, -1.0), (0.7, 1.0)])
        away = (lambda co, p: Vector((co.x, co.y, 0)) if abs(p.normal.z) < 0.5 else p.normal.copy()) if round_it else None
        new_object(collection(name), name, bm, [plain["grey"]], away, tilt, smooth=round_it)

    # 2. bush: leaves on a sphere, each with a back face, and a trunk
    leaves = []
    for i in range(70):
        z = 1 - 2 * (i + 0.5) / 70
        angle = i * math.pi * (3 - math.sqrt(5))
        out_dir = Vector((math.cos(angle) * math.sqrt(1 - z * z), math.sin(angle) * math.sqrt(1 - z * z), z))
        centre = out_dir * rng.uniform(0.72, 1.0)
        lean = (out_dir + Vector([rng.uniform(-0.9, 0.9) for _ in range(3)])).normalized()
        along = lean.orthogonal().normalized()
        along.rotate(Matrix.Rotation(rng.uniform(0, math.tau), 3, lean))
        side = lean.cross(along)
        leaves.append([centre + along * 0.26, centre + side * 0.15, centre - along * 0.26, centre - side * 0.15])
    for name, round_it in (("bush_plain", False), ("bush_round", True)):
        made = collection(name)
        bm = bmesh.new()
        for corners in leaves:
            for order in (corners, corners[::-1]):
                bm.faces.new([bm.verts.new(c) for c in order])
        centre_normals = (lambda co, p: co.copy()) if round_it else None
        new_object(made, name, bm, [plain["leaf"]], centre_normals, smooth=round_it)
        bm = bmesh.new()
        rings(bm, 5, [(0.16, -1.75), (0.09, -0.7)])
        new_object(made, name + "_trunk", bm, [plain["wood"]], smooth=False)

    # 3. wall
    bm = bmesh.new()
    bm.faces.new([bm.verts.new((x, 0, z)) for x, z in ((-wide, -high), (-wide, high), (wide, high), (wide, -high))])
    new_object(collection("wall_paint"), "wall_paint", bm, [painted_material], smooth=False)
    bm = bmesh.new()
    tilts = []  # per face: its normal
    for left, right, bottom, top in blocks():
        xs, zs = [left, left + edge, right - edge, right], [bottom, bottom + edge, top - edge, top]
        for i in range(3):
            for j in range(3):
                bm.faces.new([bm.verts.new((xs[a], 0, zs[b])) for a, b in ((i, j), (i, j + 1), (i + 1, j + 1), (i + 1, j))])
                tilts.append(Vector((i - 1, 1, j - 1)))
    new_object(collection("wall_fake"), "wall_fake", bm, [plain["grey"]], lambda co, p: tilts[p.index])

    # 4. emblem: a detailed source and flat grids that borrow its normals
    def height(x, z):
        r = math.hypot(x, z)
        ring = 0.07 * max(0.0, 1 - ((r - 0.8) / 0.13) ** 2) ** 2
        turn = (math.atan2(x, z) / math.tau * 5) % 1  # 0 at a tip of the five-pointed star
        reach = 0.27 + 0.36 * abs(2 * turn - 1) ** 1.6
        inside = min(1.0, max(0.0, (reach - r) / 0.16))
        return ring + 0.13 * inside * inside * (3 - 2 * inside)

    def grid(n, depth=None):
        bm = bmesh.new()
        at = [-1 + 2 * i / n for i in range(n + 1)]
        v = [[bm.verts.new((x, depth(x, z) if depth else 0.0, z)) for z in at] for x in at]
        for i in range(n):
            for j in range(n):
                a, b, c, d = v[i][j], v[i][j + 1], v[i + 1][j + 1], v[i + 1][j]
                bm.faces.new((a, b, c))
                bm.faces.new((a, c, d))
        return bm

    source = new_object(collection("detail_source"), "detail_source", grid(160, height), [plain["gold"]])
    for n in (8, 16, 32):
        name = f"emb_{n}"
        obj = new_object(collection(name), name, grid(n), [plain["gold"]])
        transfer = obj.modifiers.new("Data Transfer", "DATA_TRANSFER")
        transfer.object, transfer.use_loop_data = source, True
        transfer.use_object_transform = False  # compare the two meshes, wherever the objects stand
        transfer.data_types_loops = {"CUSTOM_NORMAL"}
        transfer.loop_mapping = "POLYINTERP_NEAREST"

    # 5. balls
    def ball(name, subdivisions, normals, colour, smooth=True):
        bm = bmesh.new()
        bmesh.ops.create_icosphere(bm, subdivisions=subdivisions, radius=1.0)
        new_object(collection(name), name, bm, [plain[colour]], normals, smooth=smooth)

    ball("ball_plain", 2, None, "blue", smooth=False)
    glints = [Vector([rng.uniform(-1, 1) for _ in range(3)]) for _ in range(80)]
    ball("ball_gem", 2, lambda co, p: p.normal + glints[p.index] * 0.8, "blue")
    ball("ball_below", 3, lambda co, p: Vector((co.x, co.y, -co.z)), "grey")
    ball("ball_rings", 4, lambda co, p: co.normalized() + Vector((0, 0, 0.9 * math.sin(11 * co.z))), "gold")

    # 6. lamp
    for name, bright in (("lamp", False), ("lamp_glow", True)):
        pane = plain["gold"].copy()
        pane.name = name + "_pane"
        if bright:
            pane["bright"] = 1
        bm = bmesh.new()
        sides = rings(bm, 6, [(0.45, -1.0), (0.68, -0.72), (0.68, 0.62), (0.2, 1.05)])
        bm.normal_update()  # the inset needs them
        bmesh.ops.inset_individual(bm, faces=sides[6:12], thickness=0.11, use_even_offset=True)
        for f in sides[6:12]:  # inset keeps the face as the inner part
            f.material_index = 1
        new_object(collection(name), name, bm, [plain["wood"], pane], turn=Matrix.Rotation(math.radians(-12), 3, "X"),
                   smooth=False)

    # side by side in the .blend; the export centres each model
    for number, made in enumerate(collections.values()):
        for obj in made.objects:
            obj.location.x = number * 3.5
    for screen in bpy.data.screens:  # a file browser stores the user's Documents folder
        for space in (a for area in screen.areas for a in area.spaces if a.type == "FILE_BROWSER"):
            if space.params:
                space.params.directory = b"_" * 1000
                space.params.directory = b"//"
    blend = os.path.join(out, "showcase.blend")
    bpy.context.preferences.filepaths.save_version = 0
    bpy.ops.wm.save_as_mainfile(filepath=blend, compress=False)
    for image in bpy.data.images:
        if image.filepath:
            image.filepath = bpy.path.relpath(image.filepath)
    bpy.ops.wm.save_as_mainfile(filepath=blend, compress=False)

    def arrived(name, data):
        """Every corner in the .bin has a light normal Blender shows at that place (0.03 = 10 bit storage)."""
        ir = bin_to_ir.to_ir(binreader.read_bin(data))
        depsgraph = bpy.context.evaluated_depsgraph_get()
        shown, points = [], []
        for obj in collections[name].objects:
            ev = obj.evaluated_get(depsgraph)
            mesh = ev.to_mesh()
            normals = [Vector(n.vector) for n in mesh.corner_normals]
            points += [obj.matrix_world @ v.co for v in mesh.vertices]
            shown += [(obj.matrix_world @ mesh.vertices[mesh.loops[li].vertex_index].co, normals[li],
                       Vector(face.normal)) for face in mesh.polygons for li in face.loop_indices]
            ev.to_mesh_clear()
        middle = Vector([(min(c[i] for c in points) + max(c[i] for c in points)) / 2 for i in range(3)])
        near = {}
        for co, n, face in shown:
            near.setdefault(tuple(round(c, 2) for c in co - middle), []).append((n, face))
        worst, matched, total = 0.0, 0, 0
        for sub in ir["subobjects"]:
            for p in sub["polygons"]:
                for v, ln in zip(p["v"], p["ln"]):
                    key = [round(c, 2) for c in sub["vertices"][v]]
                    found = [n for dx in (-0.01, 0, 0.01) for dy in (-0.01, 0, 0.01) for dz in (-0.01, 0, 0.01)
                             for n, face in near.get((round(key[0] + dx, 2), round(key[1] + dy, 2), round(key[2] + dz, 2)), ())
                             if (face - Vector(p["normal"])).length < 0.02]  # the same face, not a neighbour
                    total += 1
                    if found:  # corners made by a cut of the tree have no Blender corner
                        matched += 1
                        worst = max(worst, min((Vector(ln) - n).length for n in found))
        assert worst < 0.03, f"{name}: a light normal in the .bin differs by {worst:.3f}"
        assert matched == total or name.startswith("bush") and matched > total / 4, f"{name}: only {matched} of {total} corners found in Blender"
        print("[showcase]", name, "normals checked on", matched, "of", total, "corners, worst", round(worst, 3))
        polygons = [p for s in ir["subobjects"] for p in s["polygons"]]
        tilt = max((Vector(ln) - Vector(p["normal"])).length for p in polygons for ln in p["ln"])
        assert name not in bent or tilt > 0.3, f"{name}: the trick did not reach the file ({tilt:.3f})"
        return len(polygons)

    bent = {"col_round", "bush_round", "wall_fake", "emb_8", "emb_16", "emb_32", "ball_gem", "ball_below", "ball_rings"}
    faces = {}
    for name in collections:
        if name == "detail_source":
            continue
        layer = bpy.context.view_layer
        layer.active_layer_collection = layer.layer_collection.children[name]
        path = os.path.join(out, name + ".bin")
        result = bpy.ops.export_scene.dark_bin(filepath=path, sorting="tree" if name.startswith("bush") else "none",
                                               shading="BLENDER", export_filter="collection")
        assert result == {"FINISHED"}, name
        with open(path, "rb") as f:
            faces[name] = arrived(name, f.read())
    mesh = source.data
    faces["detail_source"] = len(mesh.polygons)
    with open(os.path.join(out, "faces.txt"), "w", encoding="ascii") as f:
        f.writelines(f"{name} {count}\n" for name, count in faces.items())
    print("[showcase]", faces)


def pictures(viewer_exe, folder, work):
    """{(file, moved, wire): picture}, started like a user would: View.exe elsewhere, full path of the .bin."""
    import shots
    from normals_demo import press

    exe_folder = os.path.join(work, "program")
    os.makedirs(exe_folder)
    shutil.copyfile(viewer_exe, os.path.join(exe_folder, "View.exe"))
    api = shots.windows_api()
    wanted = {}
    for _, cells in ROWS:
        for file, _, moved, wire in cells:
            wanted.setdefault(file, []).append((moved, wire))
    found = {}
    for file, cells in wanted.items():
        viewer = shots.Viewer(api, exe_folder, os.path.join(folder, file + ".bin"), cwd=work)
        try:
            viewer.wait()  # raises if the viewer asks for a texture
            press(viewer, "1", 3)
            for moved, wire in sorted(cells):  # light moves only forward
                if moved:
                    press(viewer, "3", 4)
                viewer.put(shots.DRAW_MODE, "<i", shots.MODES["wire" if wire else "textured"])
                picture = viewer.picture()
                colours = {row[i:i + 3] for row in picture for i in range(0, len(row), 3)}
                assert wire or len(colours) < 80, f"{file}: {len(colours)} colours, a texture was not read"
                found[file, moved, wire] = picture
        finally:
            viewer.close()
        print(file, "pictured", flush=True)
    return api, found


def sheet(api, found, faces, rows, path):
    from normals_demo import label
    from shots import write_png

    size, gap = 400, b"\x60\x60\x60" * 4
    left, top = 40, 39  # the middle of the 480 x 478 picture
    total = (size + 4) * 4
    out = []
    for title, cells in rows:
        out += label(api, title, total, 38)
        names = []
        for file, text, moved, wire in cells:
            note = "same, light moved" if moved else text
            count = f"{faces[file]} face{'s' if faces[file] > 1 else ''}"
            names.append(label(api, f"{note} - {count}", size, 34))
        out += [b"".join(part + gap for part in line) for line in zip(*names)]
        crops = [[line[left * 3:(left + size) * 3] for line in found[file, moved, wire][top:top + size]]
                 for file, _, moved, wire in cells]
        out += [b"".join(part + gap for part in line) for line in zip(*crops)]
        out += [b"\x60\x60\x60" * total] * 6
    out += label(api, "View.exe (1998), not NewDark. Harder light: key 1 three times; light moved: key 3 four times.",
                 total, 36)
    write_png(path, total, len(out), out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--blender", required=True, help="blender.exe 4.5 or newer; 4.5 keeps the .blend open to all")
    ap.add_argument("--viewer", required=True, help="path of View.exe")
    ap.add_argument("--out", required=True, help="folder for the result")
    args = ap.parse_args()
    out = os.path.abspath(args.out)
    folder = os.path.join(out, "showcase")
    os.makedirs(folder, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="showcase_") as work:
        env = dict(os.environ, BLENDER_USER_RESOURCES=os.path.join(work, "blender"))
        subprocess.run([args.blender, "-b", "--factory-startup", "--python-exit-code", "1",
                        "--python", os.path.abspath(__file__), "--", folder], env=env, check=True)
        counts = os.path.join(folder, "faces.txt")
        with open(counts, encoding="ascii") as f:
            faces = {name: int(count) for name, count in (line.split() for line in f)}
        os.remove(counts)
        with open(os.path.join(folder, "README.md"), "w", encoding="utf-8", newline="\r\n") as f:
            f.write(README)
        packed = os.path.join(out, "showcase.zip")
        with zipfile.ZipFile(packed, "w", zipfile.ZIP_DEFLATED) as z:
            for name in sorted(os.listdir(folder)):
                z.write(os.path.join(folder, name), "showcase/" + name)
        with zipfile.ZipFile(packed) as z:  # the pictures show what the zip holds
            z.extractall(os.path.join(work, "unpacked"))
        api, found = pictures(args.viewer, os.path.join(work, "unpacked", "showcase"), work)
        for number, rows in enumerate((ROWS[:3], ROWS[3:]), 1):
            sheet(api, found, faces, rows, os.path.join(out, f"showcase_{number}.png"))
    print(packed)


if __name__ == "__main__":
    if "--" in sys.argv and "bpy" in sys.modules:
        build(sys.argv[sys.argv.index("--") + 1])
    else:
        main()
