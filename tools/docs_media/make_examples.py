"""The example models of the user guide (docs/guide/examples): .blend, .bin and painted textures.

    blender -b --factory-startup --python-exit-code 1 --python tools/docs_media/make_examples.py -- OUTDIR

Run it with Blender 4.5, so that every supported version opens the .blend files, and with a neutral
OUTDIR: a .blend stores the path it was saved to. Needs the native core (core/build_wheel.sh).

lantern  glass and flames that cut each other, a vhot, an unlit material
doors    two moving parts with joint numbers and limits
vase     smooth shading with sharp edges
chest    material files (.mtl) and maps: a baked bump, a normal map, a glow map
"""
import json
import math
import os
import sys

import bpy
import numpy as np
from mathutils import Matrix, Vector

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path[:0] = [os.path.join(REPO, p) for p in ("addon", "core/python", "tests/blender")]
import dark_bin  # noqa: E402
import darkbsp  # noqa: E402
import load_model  # noqa: E402
from dark_bin import material_files  # noqa: E402

OUT = os.path.abspath(sys.argv[sys.argv.index("--") + 1])
SIZE = 64
rng = np.random.default_rng(1)


def noise(cells, size=SIZE):
    """Smooth, tileable noise, 0 to 1."""
    grid = rng.random((cells, cells))
    at = np.arange(size) * cells / size
    i, t = at.astype(int), at % 1
    t = t * t * (3 - 2 * t)
    a, b = grid[i], grid[(i + 1) % cells]
    rows = a + (b - a) * t[:, None]
    return rows[:, i] + (rows[:, (i + 1) % cells] - rows[:, i]) * t


def between(dark, light, value):
    return np.array(dark) + (np.array(light) - np.array(dark)) * value[..., None]


def paint(name):
    y, x = np.mgrid[:SIZE, :SIZE] / SIZE
    value = 0.5 * noise(4) + 0.3 * noise(8) + 0.2 * noise(32)
    if name == "iron":
        dark, light = (0.16, 0.17, 0.20), (0.42, 0.42, 0.44)
    elif name == "wood":  # four boards, grain along y
        value = 0.6 * noise(16)[:1] + 0.4 * value
        value = np.where((x * 4) % 1 < 0.06, 0.0, value * 0.8 + 0.2)
        dark, light = (0.16, 0.08, 0.04), (0.62, 0.40, 0.22)
    elif name == "glass":
        value = np.where(np.abs((x + y) % 1 - 0.5) < 0.06, 1.0, value * 0.5)
        dark, light = (0.35, 0.60, 0.70), (0.85, 0.95, 1.0)
    elif name == "flame":
        value = np.clip(1.25 - 2.2 * np.hypot(x - 0.5, (y - 0.4) * 0.7), 0, 1)
        dark, light = (0.75, 0.12, 0.02), (1.0, 0.95, 0.45)
    else:  # clay, with two painted bands
        value = value * 0.5 + 0.5
        value = np.where((np.abs(y - 0.3) < 0.03) | (np.abs(y - 0.7) < 0.03), 0.0, value)
        dark, light = (0.12, 0.16, 0.35), (0.80, 0.45, 0.28)
    return between(dark, light, value)


def image_node(mat, path, rgb, at, space="sRGB"):
    """Saves a square picture (rows bottom first) and adds it to the material as an Image Texture node."""
    size = len(rgb)
    img = bpy.data.images.new(os.path.basename(path), size, size)
    img.colorspace_settings.name = space
    img.pixels.foreach_set(np.concatenate([rgb, np.ones((size, size, 1))], axis=2).astype(np.float32).ravel())
    img.filepath_raw, img.file_format = path, "PNG"
    img.save()
    img.source = "FILE"
    tex = mat.node_tree.nodes.new("ShaderNodeTexImage")
    tex.image, tex.location = img, at
    return tex


def texture(folder, mat, name, rgb=None):
    tex = image_node(mat, os.path.join(folder, "txt16", name + ".png"), paint(name) if rgb is None else rgb, (-350, 300))
    mat.node_tree.links.new(tex.outputs["Color"], mat.node_tree.nodes["Principled BSDF"].inputs["Base Color"])
    mat.name = name
    return tex


def box_uvs(obj):
    """The texture once per metre, from the side each face looks to."""
    uv = obj.data.uv_layers.active.data
    for p in obj.data.polygons:
        k = max(range(3), key=lambda i: abs(p.normal[i]))
        u, v = [i for i in range(3) if i != k]
        for li in p.loop_indices:
            co = obj.data.vertices[obj.data.loops[li].vertex_index].co
            uv[li].uv = (co[u] + 0.5, co[v] + 0.5)


def lathe(outline, sides):
    """(vertices, faces, uvs) of a closed shape turned about z. outline: (radius, z), bottom to top."""
    ring = [(math.cos(2 * math.pi * i / sides), math.sin(2 * math.pi * i / sides)) for i in range(sides)]
    verts = [(r * c, r * s, z) for r, z in outline for c, s in ring]
    faces, uvs = [tuple(range(sides))[::-1]], [[(0.5 + c / 2, 0.5 + s / 2) for c, s in ring][::-1]]
    n = len(outline) - 1
    for k in range(n):
        for i in range(sides):
            j = (i + 1) % sides
            faces.append((k * sides + i, k * sides + j, (k + 1) * sides + j, (k + 1) * sides + i))
            uvs.append([(i * 2 / sides, k / n), ((i + 1) * 2 / sides, k / n), ((i + 1) * 2 / sides, (k + 1) / n),
                        (i * 2 / sides, (k + 1) / n)])
    faces.append(tuple(range(n * sides, (n + 1) * sides)))
    uvs.append([(0.5 + c / 2, 0.5 + s / 2) for c, s in ring])
    return verts, faces, uvs


def lantern(folder):
    obj, = load_model.build_scene(os.path.join(REPO, "bench", "models", "lantern.json"))
    box_uvs(obj)
    iron, glass, flame = obj.data.materials
    texture(folder, iron, "iron")
    texture(folder, glass, "glass")
    texture(folder, flame, "flame")
    flame["bright"] = 1
    uv = obj.data.uv_layers.active.data
    for p in obj.data.polygons:  # the whole flame on each card
        if p.material_index == 2:
            for axis in (0, 1):
                values = [uv[li].uv[axis] for li in p.loop_indices]
                lo, hi = min(values), max(values)
                for li, value in zip(p.loop_indices, values):
                    uv[li].uv[axis] = (value - lo) / (hi - lo)
    vhot = bpy.data.objects.new("vhot1", None)
    vhot.empty_display_type, vhot.empty_display_size = "CUBE", 0.075
    cards = [p.center for p in obj.data.polygons if p.material_index == 2]
    vhot.parent, vhot.location = obj, sum(cards, Vector()) / len(cards)
    bpy.context.scene.collection.objects.link(vhot)


def doors(folder):
    frame, *leaves = load_model.build_scene(os.path.join(REPO, "bench", "models", "twin_doors.json"))
    for obj in (frame, *leaves):
        box_uvs(obj)
    texture(folder, frame.data.materials[0], "wood")
    texture(folder, frame.data.materials[1], "glass")
    for i, leaf in enumerate(leaves, 1):
        leaf.name = f"@s{i:02d}door"
        # A part turns around its own x axis: put it upright into the outer edge. Mirrored for the
        # right leaf, so that the same angle opens both to the back. The leaves sit on the back of
        # the frame with a small gap between them, so nothing touches at any angle. In the frame
        # the exporter could order them for the closed doors only (SUBOBJECT_MOTION).
        world = leaf.matrix_world.copy()
        side = -1 if i == 1 else 1
        edge = side * max(side * (world @ v.co).x for v in leaf.data.vertices)
        front, back = min((world @ v.co).y for v in leaf.data.vertices), max(v.co.y for v in frame.data.vertices)
        hinge = Matrix.Translation((edge, back, 0.0))
        gap = Matrix.Diagonal((0.95, 1.0, 1.0, 1.0)) @ Matrix.Translation((-edge, -front, 0.0))
        leaf.matrix_basis = hinge @ Matrix.Rotation(side * math.pi / 2, 4, "Y")
        leaf.data.transform(leaf.matrix_basis.inverted() @ hinge @ gap @ world)
        leaf.constraints[0].use_limit_x = True


def vase(folder):
    load_model.clear_scene()
    outline = [(0.30, 0.0), (0.42, 0.12), (0.50, 0.35), (0.46, 0.60), (0.30, 0.85), (0.22, 1.0), (0.24, 1.1), (0.32, 1.18)]
    verts, faces, uvs = lathe(outline, 16)
    mesh = bpy.data.meshes.new("vase")
    mesh.from_pydata(verts, [], faces)
    layer = mesh.uv_layers.new(name="UVMap").data
    for p, corners in zip(mesh.polygons, uvs):
        p.use_smooth = True
        for li, uv in zip(p.loop_indices, corners):
            layer[li].uv = uv
    ends = {frozenset(k) for f in (faces[0], faces[-1]) for k in zip(f, f[1:] + f[:1])}
    for e in mesh.edges:
        e.use_edge_sharp = frozenset(e.vertices) in ends
    mat = load_model.make_material({"name": "clay", "alpha": 1.0, "transparent": False})
    mesh.materials.append(mat)
    texture(folder, mat, "clay")
    bpy.context.scene.collection.objects.link(bpy.data.objects.new("vase", mesh))


def chest(folder):
    """One material for each way to a map: oak a Bump node (needs a bake), iron a finished normal map
    and plain numbers, rune a glow map. The sources lie in a folder of their own: in txt16 our maps
    would replace them."""
    load_model.clear_scene()
    os.makedirs(os.path.join(folder, "source"), exist_ok=True)
    side = [(0.0, -0.35), (0.42, -0.35)]  # (z, y): front, arched lid, back, bottom
    arch = [(0.42 + 0.28 * math.sin(a), -0.35 * math.cos(a)) for a in (math.pi * i / 8 for i in range(1, 8))]
    profile = side + arch + [(0.42, 0.35), (0.0, 0.35)]
    verts, faces, uvs, mats = [], [], [], []

    def part(x0, x1, grow, mat, scale):
        """A slice of the chest from x0 to x1; the texture runs around it."""
        first, n = len(verts), len(profile)
        ring = [(z + grow * (1 if z > 0.2 else 0), y + math.copysign(grow, y) * (abs(y) > 0.01)) for z, y in profile]
        verts.extend((x, y, z) for x in (x0, x1) for z, y in ring)
        around = [0.0]
        for a, b in zip(ring, ring[1:] + ring[:1]):
            around.append(around[-1] + math.dist(a, b))
        across = (0.0, 1.0) if mat else (x0 / scale, x1 / scale)
        for i in range(n):
            j = (i + 1) % n
            faces.append((first + i, first + n + i, first + n + j, first + j))
            uvs.append([(around[i] / scale, across[0]), (around[i] / scale, across[1]),
                        (around[i + 1] / scale, across[1]), (around[i + 1] / scale, across[0])])
        flat = [(y / scale, z / scale) for z, y in ring]
        faces.append(tuple(first + i for i in range(n)))
        faces.append(tuple(first + n + i for i in reversed(range(n))))
        uvs.extend([flat, flat[::-1]])
        mats.extend([mat] * (n + 2))
    for x0, x1, mat in ((-0.6, -0.4, 0), (-0.4, -0.28, 1), (-0.28, 0.28, 0), (0.28, 0.4, 1), (0.4, 0.6, 0)):
        part(x0, x1, 0.02 * mat, mat, 0.24 if mat else 0.48)
    first = len(verts)  # the plate on the front
    verts += [(x, y, z) for y in (-0.38, -0.35) for x, z in ((-0.13, 0.1), (0.13, 0.1), (0.13, 0.36), (-0.13, 0.36))]
    faces.append(tuple(first + i for i in range(4)))
    uvs.append([(0, 0), (1, 0), (1, 1), (0, 1)])
    for i in range(4):
        j = (i + 1) % 4
        faces.append((first + j, first + i, first + 4 + i, first + 4 + j))
        uvs.append([(0.02, 0.02), (0.98, 0.02), (0.98, 0.06), (0.02, 0.06)])
    mats += [2] * 5

    mesh = bpy.data.meshes.new("chest")
    mesh.from_pydata(verts, [], faces)
    layer = mesh.uv_layers.new(name="UVMap").data
    for p, corners, mat in zip(mesh.polygons, uvs, mats):
        p.use_smooth, p.material_index = True, mat
        for li, uv in zip(p.loop_indices, corners):
            layer[li].uv = uv
    mesh.set_sharp_from_angle(angle=math.radians(30))
    oak, iron, rune = [load_model.make_material({"name": n, "alpha": 1.0, "transparent": False})
                       for n in ("oak", "iron", "rune")]
    for m in (oak, iron, rune):
        mesh.materials.append(m)
    bpy.context.scene.collection.objects.link(bpy.data.objects.new("chest", mesh))

    size = 256  # oak: the picture itself is the height and the roughness
    y, x = np.mgrid[:size, :size] / size
    grain = 0.6 * noise(64, size)[:1] + 0.25 * noise(16, size)[:1] + 0.15 * noise(32, size)
    board = np.array([0.0, 0.18, 0.07, 0.25])[(x * 4).astype(int)]
    wood = np.where(np.abs((x * 4) % 1 - 0.5) > 0.47, 0.0, 0.25 + 0.6 * grain + board * 0.5).clip(0, 1)
    tex = texture(folder, oak, "oak", between((0.10, 0.05, 0.025), (0.66, 0.43, 0.23), wood))
    nodes, links, bsdf = oak.node_tree.nodes, oak.node_tree.links, oak.node_tree.nodes["Principled BSDF"]
    bump, rough = nodes.new("ShaderNodeBump"), nodes.new("ShaderNodeMapRange")
    bump.location, rough.location = (-250, -300), (-250, 0)
    bump.inputs["Distance"].default_value = 0.035
    for name, value in (("From Max", 0.35), ("To Min", 0.95), ("To Max", 0.5)):
        rough.inputs[name].default_value = value
    links.new(tex.outputs["Color"], bump.inputs["Height"])
    links.new(tex.outputs["Color"], rough.inputs["Value"])
    links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    links.new(rough.outputs["Result"], bsdf.inputs["Roughness"])

    size = 128  # iron: hammered, two rivets. The normal map is a finished picture, the rest are numbers
    y, x = np.mgrid[:size, :size] / size
    dents = 0.6 * noise(12, size) + 0.4 * noise(24, size)
    rivet = np.clip(1 - ((x * 2 % 1 - 0.5) ** 2 / 4 + (y - 0.5) ** 2) / 0.012, 0, 1) ** 0.5
    texture(folder, iron, "iron", between((0.20, 0.20, 0.22), (0.52, 0.51, 0.50), (0.5 * dents + 0.5 * rivet)))
    height = 1.2 * dents + 5.0 * rivet
    slope = [np.roll(height, 1, a) - np.roll(height, -1, a) for a in (1, 0)]  # green to the top of the picture
    normal = np.dstack([*slope, np.ones((size, size))])
    normal /= np.linalg.norm(normal, axis=2, keepdims=True)
    nodes, links, bsdf = iron.node_tree.nodes, iron.node_tree.links, iron.node_tree.nodes["Principled BSDF"]
    tex = image_node(iron, os.path.join(folder, "source", "iron_normal.png"), normal / 2 + 0.5, (-600, -300), "Non-Color")
    node = nodes.new("ShaderNodeNormalMap")
    node.location = (-250, -300)
    links.new(tex.outputs["Color"], node.inputs["Color"])
    links.new(node.outputs["Normal"], bsdf.inputs["Normal"])
    bsdf.inputs["Metallic"].default_value, bsdf.inputs["Roughness"].default_value = 0.8, 0.4

    u, v = x - 0.5, y - 0.5  # rune: a dark plate, the sign glows
    sign = np.minimum.reduce([np.abs(np.hypot(u, v) - 0.33), np.abs(np.abs(u) + np.abs(v) - 0.2),
                              np.where(np.abs(v) < 0.33, np.abs(u), 1)])
    sign = np.clip(1.5 - sign / 0.018, 0, 1)
    stone = 0.6 * noise(16, size) + 0.4 * noise(32, size)
    texture(folder, rune, "rune", between((0.10, 0.10, 0.12), (0.24, 0.24, 0.27), stone) * (1 - sign[..., None])
            + sign[..., None] * np.array((0.25, 0.75, 0.95)))
    tex = image_node(rune, os.path.join(folder, "source", "rune_glow.png"),
                     sign[..., None] * np.array((0.25, 0.75, 0.95)), (-350, -200))
    bsdf = rune.node_tree.nodes["Principled BSDF"]
    rune.node_tree.links.new(tex.outputs["Color"], bsdf.inputs["Emission Color"])
    bsdf.inputs["Emission Strength"].default_value, bsdf.inputs["Roughness"].default_value = 1.0, 0.7


assert darkbsp.BACKEND == "native", "build the core first: core/build_wheel.sh"
dark_bin.register()
for make in (lantern, doors, vase, chest):
    name = make.__name__
    folder = os.path.join(OUT, name)
    os.makedirs(os.path.join(folder, "txt16"), exist_ok=True)
    for coll in (bpy.data.images, bpy.data.collections, bpy.data.textures):
        for item in list(coll):
            coll.remove(item)
    make(folder)
    bpy.data.orphans_purge(do_recursive=True)
    bpy.context.preferences.filepaths.save_version = 0
    for screen in bpy.data.screens:  # a file browser stores the user's Documents folder
        for space in (s for a in screen.areas for s in a.spaces if s.type == "FILE_BROWSER"):
            if space.params:
                space.params.directory = b"_" * 1000  # the rest of a longer old path would stay in the file
                space.params.directory = b"//"
    blend = os.path.join(folder, name + ".blend")
    bpy.ops.wm.save_as_mainfile(filepath=blend, compress=True, relative_remap=True)
    for img in bpy.data.images:
        img.filepath = bpy.path.relpath(img.filepath)
    bpy.ops.wm.save_as_mainfile(filepath=blend, compress=True)
    shading = "BLENDER" if name in ("vase", "chest") else "FLAT"
    result = bpy.ops.export_scene.dark_bin(filepath=os.path.join(folder, name + ".bin"), sorting="tree", shading=shading)
    assert result == {"FINISHED"}, name
    print("[examples]", name, *dark_bin.export_bin.LAST_REPORT["lines"], sep="\n   ")
    if name == "chest":
        objs = dark_bin.export_bin.get_objs_toexport("all")
        plan = material_files.plan(os.path.join(folder, "txt16"), dark_bin.export_bin.gather_materials(objs)[0], objs, maps="BAKE")
        for _ in material_files.make(plan):
            pass
        lines = material_files.write(plan)
        assert not any(line.startswith(("error", "warning")) for line in lines), lines
        print("[examples] chest", *lines, *(f"{t.material}: {n}" for t in plan.textures for n in t.notes), sep="\n   ")
