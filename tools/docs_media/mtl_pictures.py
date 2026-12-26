"""Pictures of the written .mtl files and maps, for docs/guide/materials.md.

    blender -b --factory-startup FOLDER/chest.blend --python-exit-code 1 \
        --python tools/docs_media/mtl_pictures.py -- OUTDIR

chest_look.png  the model with its textures only, and with the maps read back from FOLDER/txt16
chest_maps.png  the textures and maps themselves
Rendered with Cycles: Blender's light, not the game's. The label in the picture says so. The materials
are built again from the .mtl files, so a wrong channel or a green the wrong way round would show here.
"""
import os
import sys

import bpy
import numpy as np
from mathutils import Vector

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import simulate  # noqa: E402

OUT = sys.argv[sys.argv.index("--") + 1]
TXT = os.path.join(os.path.dirname(bpy.data.filepath), "txt16")
NAMES, SIZE = ("oak", "iron", "rune"), 460
LABEL = "Rendered in Blender from the written files. The game's light is different"


def shader_values(name):
    """{parameter: words} of the `shader` lines; "map normal" and "map specular" are parameters too."""
    values = {}
    with open(os.path.join(TXT, name + ".mtl"), encoding="ascii") as f:
        for words in (line.split() for line in f if line.startswith("shader ")):
            n = 3 if words[1] == "map" else 2
            values[" ".join(words[1:n])] = words[n:]
    return values


def rebuild(m, maps):
    """The material from its texture, and from its .mtl if `maps`."""
    nodes, links = m.node_tree.nodes, m.node_tree.links
    nodes.clear()
    bsdf, out = nodes.new("ShaderNodeBsdfPrincipled"), nodes.new("ShaderNodeOutputMaterial")
    links.new(bsdf.outputs[0], out.inputs["Surface"])

    def image(name, space):
        node = nodes.new("ShaderNodeTexImage")
        node.image = bpy.data.images.load(os.path.join(TXT, name + ".png"), check_existing=False)
        node.image.colorspace_settings.name = space
        node.image.alpha_mode = "CHANNEL_PACKED"
        return node
    base = image(m.name, "sRGB")
    links.new(base.outputs["Color"], bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = 1.0
    bsdf.inputs["Specular IOR Level"].default_value = 0.0
    if not maps:
        return
    values = shader_values(m.name)
    if "map normal" in values:
        node = nodes.new("ShaderNodeNormalMap")
        node.inputs["Strength"].default_value = float(values["normal"][0])
        links.new(image(values["map normal"][0].rpartition("/")[2], "Non-Color").outputs["Color"], node.inputs["Color"])
        links.new(node.outputs["Normal"], bsdf.inputs["Normal"])
    scale, _, metal = map(float, values["specular"])
    bsdf.inputs["Specular IOR Level"].default_value, bsdf.inputs["Metallic"].default_value = scale, metal
    gloss, from_map = map(float, values["gloss"])
    bsdf.inputs["Roughness"].default_value = 1.0 - gloss
    if "map specular" not in values:
        return
    node, split = image(values["map specular"][0].rpartition("/")[2], "Non-Color"), nodes.new("ShaderNodeSeparateColor")
    links.new(node.outputs["Color"], split.inputs[0])
    if from_map:
        rough = nodes.new("ShaderNodeInvert")
        links.new(split.outputs[1], rough.inputs["Color"])
        links.new(rough.outputs[0], bsdf.inputs["Roughness"])
    if "illumination" in values:
        links.new(base.outputs["Color"], bsdf.inputs["Emission Color"])
        links.new(node.outputs["Alpha"], bsdf.inputs["Emission Strength"])


def look(scene, maps):
    for name in NAMES:
        rebuild(bpy.data.materials[name], maps)
    scene.render.filepath = os.path.join(OUT, "chest_render.png")
    bpy.ops.render.render(write_still=True)
    picture = simulate.pixels(scene.render.filepath)
    os.remove(scene.render.filepath)
    return picture


def tile(name, channel=None):
    """A picture of txt16 in the size of a panel, one channel of it as grey; None: an empty panel."""
    size = 230
    if name is None:
        return np.full((size, size, 3), 236.0)
    img = bpy.data.images.load(os.path.join(TXT, name + ".png"), check_existing=False)
    img.alpha_mode = "CHANNEL_PACKED"
    img.scale(size, size)
    px = np.empty(size * size * 4, dtype=np.float32)
    img.pixels.foreach_get(px)
    px = px.reshape(size, size, 4)[::-1] * 255
    px = np.repeat(px[:, :, channel:channel + 1], 3, axis=2) if channel is not None else px[:, :, :3].copy()
    px[-24:] = 255.0  # white under the caption
    return px


os.makedirs(OUT, exist_ok=True)
scene = bpy.context.scene
scene.render.engine, scene.cycles.device, scene.cycles.samples = "CYCLES", "CPU", 48
scene.render.resolution_x = scene.render.resolution_y = SIZE
scene.render.resolution_percentage = 100
scene.view_settings.view_transform = "Standard"
scene.world = scene.world or bpy.data.worlds.new("World")
scene.world.use_nodes = True
scene.world.node_tree.nodes["Background"].inputs[0].default_value = (0.05, 0.06, 0.08, 1)
for kind, energy, at, extent in (("AREA", 45, (-1.6, -1.6, 1.7), 0.5), ("AREA", 10, (1.8, -1.2, 0.6), 0.5)):
    light = bpy.data.lights.new("light", kind)
    light.energy, light.size = energy, extent
    ob = bpy.data.objects.new("light", light)
    ob.location, ob.rotation_euler = at, (Vector((0, 0, 0.3)) - Vector(at)).to_track_quat("-Z", "Y").to_euler()
    scene.collection.objects.link(ob)
camera = bpy.data.objects.new("camera", bpy.data.cameras.new("camera"))
eye = Vector((-0.85, -1.7, 1.0))
camera.location, camera.rotation_euler = eye, (Vector((0, 0, 0.32)) - eye).to_track_quat("-Z", "Y").to_euler()
scene.collection.objects.link(camera)
scene.camera = camera

simulate.sheet(os.path.join(OUT, "chest_look.png"), [[look(scene, False), look(scene, True)]],
               ("Textures only", "With the files from txt16"), SIZE, LABEL)
simulate.sheet(
    os.path.join(OUT, "chest_maps.png"),
    [[tile("oak"), tile("oak_n"), tile("oak_s", 1)], [tile("iron"), tile("iron_n"), tile(None)],
     [tile("rune"), tile(None), tile("rune_s", 3)]],
    ("Texture", "Normal map", "Specular map, one channel"), 230, "The files of the example chest",
    [(0, 0, 6, 222, "oak.png"), (0, 1, 6, 222, "oak_n.png"), (0, 2, 6, 222, "oak_s.png, green: gloss"),
     (1, 0, 6, 222, "iron.png"), (1, 1, 6, 222, "iron_n.png"), (1, 2, 6, 222, "no map: numbers in iron.mtl"),
     (2, 0, 6, 222, "rune.png"), (2, 1, 6, 222, "no map"), (2, 2, 6, 222, "rune_s.png, alpha: glow")])
