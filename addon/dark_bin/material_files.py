"""EXPERIMENTAL: NewDark material files (.mtl) and their maps from Blender materials.

Three steps, all without a .bin export. plan() lists the files with their state: no pixels, no bake,
quick enough for a popup. make() fills in the maps, one material per step, and can be stopped. write()
writes, and keeps every file that is not ours unless the caller names it. What a user can get wrong
comes back as text, not as an exception. The export dialog is material_ui.py, the script
tools/materials/write_mtl.py. Reference: docs/dev/material-files.md. Nothing here was tried in the game.
"""

import hashlib
import os
import re
import struct
import zlib
from array import array
from dataclasses import dataclass, field

import bpy

from . import export_bin, writer

IMAGE_EXTS = (".dds", ".png", ".tga", ".bmp", ".pcx", ".gif", ".cel")  # what the game looks for
MAX_SIZE = 4096
DEFAULT_SIZE = 512  # maps of a material without a Base Color image
DEFAULT_FOLDER = "obj/txt16"
# Specular map: R, G, B, A = Principled input, `shader` parameter
CHANNELS = (("Specular IOR Level", "specular"), ("Roughness", "gloss"),
            ("Metallic", "environment"), ("Emission Color", "illumination"))
# 1 - roughness. Below 1, because NewDark's exponent 2 / (1 - gloss)^4 - 2 divides by zero there
MAX_GLOSS = 0.99
INVERT = bytes(min(int(MAX_GLOSS * 255), 255 - i) for i in range(256))
FLIP = bytes([255] + list(range(255, 0, -1)))  # green the other way round; flat stays 128


TMP = ".dark_bin_tmp"

# option: default, allowed values (a type: any value of it)
OPTIONS = {
    "maps": ("IMAGES", ("FLAGS", "IMAGES", "BAKE")),  # no maps / copy linked images / bake with Cycles
    "green": ("UP", ("UP", "DOWN")),  # green over 128 leans to the image's top (OpenGL style) / bottom
    "size": (0, int),  # of the maps, a power of two; 0: like the images, BAKE: like the base image
    "specular_scale": (1.0, float),  # times Specular IOR Level
    # texture name from the Base Color image, False: from the material. Must be what the .bin export got
    "node_texture": (True, bool),
    # flags that work without HWTL; per_material can set them for one material (FLAGS)
    "alpha": ("AUTO", ("AUTO", "OPAQUE", "ALPHA_KEY", "FULL_ALPHA")),
    "uv_clamp": (False, bool),
    "no_mipmap": (False, bool),
    "ani_rate": (0, int),  # ms per frame, 0: not written
    "ani_mode": ("AUTO", ("AUTO", "WRAP", "PINGPONG", "WRAP REVERSE")),
    "tile_factor": (1, int),  # 1: not written
}
FLAGS = ("alpha", "uv_clamp", "no_mipmap", "ani_rate", "ani_mode", "tile_factor")
# State of a planned file. write() writes NEW and OURS; FOREIGN only if named, with a backup
NEW, IDENTICAL, OURS, FOREIGN = "NEW", "IDENTICAL", "OURS", "FOREIGN"
MARK = "dark_bin sha256 "  # + checksum of the rest of the file (PNG: of the pixels, then the material)


class Unusable(Exception):
    """This material gives no file; the text says why."""


# --- names ------------------------------------------------------------------------------------

def label(material_name):
    return ascii(material_name)[1:-1]


def key(item):
    """Finds a material or object again after an undo, where a reference would be dead."""
    return item.name, item.library.filepath if item.library else None


def texture_name(m, options):
    """The texture name the .bin export writes for a material (material_ir prints a line per call)."""
    image = export_bin._base_image(m, options)
    return export_bin.texture_name(image.name if image else m.name)


def base_names(names):
    """{texture name: file name without extension} as in a .bin with these textures, in this order: cut
    to 16 characters, numbered if two are equal then (writer._encode_materials)."""
    names = list(dict.fromkeys(names))
    return {n: os.path.splitext(e.rstrip(b"\0").decode("ascii"))[0]
            for n, e in zip(names, writer.encode_names(names, 16))}


def resource_folder(directory):
    """The game's path of the output folder: from `obj` on, else obj/txt16 (obj/txt for a txt)."""
    parts = [p for p in re.split(r"[\\/]+", directory.lower()) if p]
    if "obj" in parts:
        return "/".join(parts[len(parts) - 1 - parts[::-1].index("obj"):])
    return "obj/txt" if parts and parts[-1] == "txt" else DEFAULT_FOLDER


def checksum(data):
    return hashlib.sha256(data).hexdigest()[:16]


def owner(name, data):
    """The material we wrote this file for (label(), only information: a file belongs to the texture),
    None: not ours, or changed since. Line ends do not count in a .mtl."""
    if name.lower().endswith(".mtl"):
        head, _, body = data.replace(b"\r\n", b"\n").partition(b"\n")
        if head != f"# {MARK}{checksum(body)}".encode():
            return None
        return body[2:].partition(b": written by")[0].decode("ascii", "replace")
    at = data.find(b"IDAT") - 4  # png() puts the mark right before the pixels
    head, _, name = data[:max(0, at - 4)].rpartition(MARK.encode())[2].partition(b" ")
    return name.decode("ascii", "replace") if at > 0 and head == checksum(data[at:]).encode() else None


def state(directory, name, material, data=None):
    """(state, why it is FOREIGN or who had an OURS file written, existing files that write() has to
    replace or rename for this one). material: label() of the material that wants the file now. Without
    data IDENTICAL counts as OURS."""
    base, ext = os.path.splitext(name.lower())
    # the game takes the first extension it finds: a wood_n.dds would hide our wood_n.png
    same = {base + e for e in (IMAGE_EXTS if ext != ".mtl" else (ext,))}
    old = sorted(f for f in os.listdir(directory) if f.lower() in same)
    if not old:
        return NEW, "", old
    if [f.lower() for f in old] != [name.lower()]:
        return FOREIGN, "the same map with another extension", old
    with open(os.path.join(directory, old[0]), "rb") as f:
        there = f.read()
    who = owner(name, there)
    if there == data:
        return IDENTICAL, "", old
    if who is None:
        return FOREIGN, "edited, or not ours", old
    return OURS, "" if who == material else f"last written for material {who}", old


def back_up(path):
    n = 1
    while os.path.exists(f"{path}.bak{n}"):
        n += 1
    os.rename(path, f"{path}.bak{n}")
    return f"{os.path.basename(path)}.bak{n}"


# --- pixels -----------------------------------------------------------------------------------

def to_srgb(v):
    return v * 12.92 if v <= 0.0031308 else 1.055 * v ** (1 / 2.4) - 0.055


def planes(image):
    """The R, G, B, A bytes of an image as its file has them, bottom row first."""
    px = array("f", bytes(4 * len(image.pixels)))
    image.pixels.foreach_get(px)
    n = image.channels
    if image.is_float and image.colorspace_settings.name == "sRGB":
        # Blender keeps images of more than 8 bits linear; back to the file's values. Not the alpha
        table = bytes(int(to_srgb(i / 65535) * 255.0 + 0.5) for i in range(65536))
    else:
        table = None
    out = []
    for c in range(n):
        if table and c < 3:
            out.append(bytes([table[0 if v <= 0.0 else 65535 if v >= 1.0 else int(v * 65535.0 + 0.5)]
                              for v in px[c::n]]))
        else:
            out.append(bytes([0 if v <= 0.0 else 255 if v >= 1.0 else int(v * 255.0 + 0.5)
                              for v in px[c::n]]))
    return out if n >= 3 else [out[0]] * 3 + out[1:]


def scaled(rgb, old, new):
    """Three planes in another size. In an image of its own: a copy of the user's image would lose
    what was painted or generated and not saved."""
    image = bpy.data.images.new("dark_bin scale", *old, alpha=True)  # opaque: alpha must not weigh in
    try:
        image.colorspace_settings.name = "Non-Color"
        px = array("f", b"\0\0\x80\x3f") * (4 * old[0] * old[1])
        for c, plane in enumerate(rgb):
            px[c::4] = array("f", [v / 255.0 for v in plane])
        image.pixels.foreach_set(px)
        image.scale(*new)
        return planes(image)[:3]
    finally:
        bpy.data.images.remove(image)


def grey(rgb):
    """Colour to value as Blender's sockets do (Rec.709 luminance)."""
    r, g, b = rgb[:3]
    if r == g == b:
        return r
    return bytes([int(0.2126 * x + 0.7152 * y + 0.0722 * z + 0.5) for x, y, z in zip(r, g, b)])


def png(width, height, channels, material=""):
    """PNG bytes of 3 or 4 planes (bottom row first). Not Image.save(): the bytes must arrive as they
    are, also the RGB where alpha is 0. A text chunk holds the mark for owner()."""
    n = len(channels)
    px = bytearray(n * width * height)
    for c, plane in enumerate(channels):
        px[c::n] = plane
    stride = n * width
    raw = b"".join(b"\0" + px[y * stride:(y + 1) * stride] for y in reversed(range(height)))

    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
    head = struct.pack(">IIBBBBB", width, height, 8, {3: 2, 4: 6}[n], 0, 0, 0)
    pixels = chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b"")
    mark = chunk(b"tEXt", b"Comment\0" + f"{MARK}{checksum(pixels)} {material}".encode())
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", head) + mark + pixels


# --- reading a node tree ----------------------------------------------------------------------

def source(socket):
    """The output socket behind an input, None: a plain value (also behind a muted link). Looks through reroutes and the
    Emission > Shader to RGB pair that the importer builds (Cycles cannot evaluate it)."""
    while socket.is_linked:
        link = socket.links[0]
        if link.is_muted:
            return None
        node = link.from_node
        if node.bl_idname == "NodeReroute":
            socket = node.inputs[0]
        elif (node.bl_idname == "ShaderNodeShaderToRGB" and node.inputs[0].is_linked
              and node.inputs[0].links[0].from_node.bl_idname == "ShaderNodeEmission"):
            socket = node.inputs[0].links[0].from_node.inputs["Color"]
        else:
            return link.from_socket
    return None


def uv_key(node):
    """Which coordinates an Image Texture node uses, to compare two of them."""
    out = source(node.inputs["Vector"])
    if out is None or (out.node.bl_idname == "ShaderNodeTexCoord" and out.name == "UV"):
        return "uv", ""
    if out.node.bl_idname == "ShaderNodeUVMap":
        return "uv", out.node.uv_map
    return out.node.name, out.name


def image_node(out, space, base):
    """The Image Texture node behind `out` if its pixels can be copied. Raises Unusable."""
    node = out.node
    if node.bl_idname != "ShaderNodeTexImage" or out.name != "Color" or node.mute:
        raise Unusable("not linked straight to an image; needs BAKE")
    image = node.image
    if image is None or not image.size[0]:
        raise Unusable("its Image Texture node has no readable image")
    if node.projection != "FLAT" or image.source not in ("FILE", "GENERATED"):
        raise Unusable("not a single image on the UV map; needs BAKE")
    if (image.colorspace_settings.name == "sRGB") != (space == "sRGB"):
        raise Unusable(f"its image {image.name} should have Color Space {space}, it has"
                       f" {image.colorspace_settings.name}")
    if uv_key(node) != (uv_key(base) if base else ("uv", "")):
        raise Unusable("other texture coordinates than the Base Color image; needs BAKE")
    return node


def upstream(outs):
    """All nodes behind these output sockets, whole node groups included."""
    todo, seen = [o.node for o in outs], []
    while todo:
        node = todo.pop()
        if node in seen:
            continue
        seen.append(node)
        todo += [link.from_node for s in node.inputs for link in s.links]
        if getattr(node, "node_tree", None):
            todo += list(node.node_tree.nodes)
    return seen


def bake_notes(nodes):
    """Why a bake on a flat square can differ from the material on the object."""
    notes = []
    own = {"ShaderNodeNewGeometry", "ShaderNodeAttribute", "ShaderNodeVertexColor",
           "ShaderNodeObjectInfo", "ShaderNodeAmbientOcclusion", "ShaderNodeBevel",
           "ShaderNodeWireframe"}
    bad = sorted({n.name for n in nodes if n.bl_idname in own
                  or n.bl_idname == "ShaderNodeTexCoord" and any(
                      o.is_linked and o.name != "UV" for o in n.outputs)
                  or n.bl_idname.startswith("ShaderNodeTex") and "Vector" in n.inputs
                  and (n.bl_idname != "ShaderNodeTexImage" or n.projection != "FLAT")
                  and not n.inputs["Vector"].is_linked})
    if bad:
        notes.append(f"{', '.join(bad)} depend on the object, not only on the UV map. They were"
                     " baked on a flat square and can look different on the model")
    if len(uv_layers(nodes)) > 1:
        notes.append(f"several UV maps are used ({', '.join(uv_layers(nodes))}). The .bin has one,"
                     " and the bake treats them as the same")
    return notes


def uv_layers(nodes):
    return sorted({n.uv_map for n in nodes if getattr(n, "uv_map", "")})


# --- where the maps come from -----------------------------------------------------------------

def lies_at(image, directory, stem):
    """Is this image's file <directory>/<stem> with any extension? Then our map would replace it, and
    the next run would read our map as its source."""
    if not image or image.source == "GENERATED" or image.packed_file or not image.filepath:
        return False
    path = os.path.realpath(bpy.path.abspath(image.filepath, library=image.library))
    name, ext = os.path.splitext(os.path.basename(path).lower())
    return (name == stem.lower() and ext in IMAGE_EXTS and os.path.normcase(os.path.dirname(path))
            == os.path.normcase(os.path.realpath(directory)))


def in_the_way(image, what):
    return Unusable(f"its source image {image.name} is the file that the {what} map would replace."
                    " Save it under another name or in another folder, and link that file")


def linked_images(linked, normal, base, notes):
    """({input: Image Texture node}, strength of the normal map). An input whose image cannot be
    copied is left out, with a note."""
    found, strength = {}, 1.0
    for name, out in (*linked.items(), *([("Normal", normal)] if normal else [])):
        try:
            if name == "Normal":
                nm = out.node
                out = source(nm.inputs["Color"]) if nm.bl_idname == "ShaderNodeNormalMap" else None
                if out is None or nm.mute or nm.space != "TANGENT" or source(nm.inputs["Strength"]):
                    raise Unusable("not a tangent space Normal Map node with an image and a fixed"
                                   " strength; needs BAKE")
                strength = nm.inputs["Strength"].default_value
            found[name] = image_node(out, "sRGB" if name == "Emission Color" else "Non-Color", base)
        except Unusable as e:
            notes.append(f"{name} left out: {e}")
    return found, strength


def points_down(normal):
    """Blender 5.x: the Normal Map node says which way its image's green points."""
    return getattr(normal.node, "convention", "OPENGL") == "DIRECTX"


def copied_maps(inputs, normal, size, notes):
    """({input: plane}, normal planes or None) from the images themselves."""
    got = {}
    for name, node in inputs.items():
        image = node.image
        old, rgb = tuple(image.size), planes(image)[:3]
        if old != size:
            notes.append(f"{image.name} was scaled from {old[0]} x {old[1]} to {size[0]} x {size[1]}")
            rgb = scaled(rgb, old, size)
        got[name] = (rgb if name == "Normal" else bytes(map(max, *rgb)) if name == "Emission Color"
                     else grey(rgb))
    n = got.pop("Normal", None)
    if n and points_down(normal):
        n[1] = n[1].translate(FLIP)
    return got, n


def uv_size(m, objs):
    """World length of one texture width and height on the faces with material m (area weighted):
    the slope of a Bump node depends on it. 1 x 1 without such faces."""
    total, lengths = 0.0, [0.0, 0.0]
    depsgraph = bpy.context.evaluated_depsgraph_get()
    for o in objs:
        ev = o.evaluated_get(depsgraph)
        slots = [s.material and s.material.original for s in ev.material_slots]
        me = ev.to_mesh()  # also right in Edit Mode, where the object's own mesh has no UVs to read
        if m not in slots or not me.uv_layers.active:
            ev.to_mesh_clear()
            continue
        uv, world = me.uv_layers.active.data, o.matrix_world
        me.calc_loop_triangles()
        for t in me.loop_triangles:
            if t.material_index >= len(slots) or slots[t.material_index] != m:
                continue
            p = [world @ me.vertices[v].co for v in t.vertices]
            q = [uv[i].uv for i in t.loops]
            e1, e2, d1, d2 = p[1] - p[0], p[2] - p[0], q[1] - q[0], q[2] - q[0]
            det = d1.x * d2.y - d2.x * d1.y
            area = e1.cross(e2).length
            if abs(det) > 1e-12 and area:
                total += area
                lengths[0] += area * ((e1 * d2.y - e2 * d1.y) / det).length
                lengths[1] += area * ((e2 * d1.x - e1 * d2.x) / det).length
        ev.to_mesh_clear()
    return [v / total for v in lengths] if total else [1.0, 1.0]


def baked_maps(m, sockets, size, plane_size):
    """({input: plane}, normal planes or None) by Cycles, on a flat square whose UV map is 0..1: a
    map belongs to the texture, which may tile or overlap on the object. Everything happens in a
    scene of its own with a copy of the material; the user's scene is not touched."""
    made = []  # (collection, item), removed in reverse

    def keep(coll, item):
        made.append((coll, item))
        return item
    try:
        scene = keep(bpy.data.scenes, bpy.data.scenes.new("dark_bin bake"))
        scene.render.engine = "CYCLES"
        scene.cycles.device = "CPU"
        # shortcut: one sample at the pixel centre copies an image 1:1; finer detail than a pixel
        # aliases. More samples if maps smaller than their sources matter.
        scene.cycles.samples = 1
        w, h = plane_size
        me = keep(bpy.data.meshes, bpy.data.meshes.new("dark_bin bake"))
        me.from_pydata([(0, 0, 0), (w, 0, 0), (w, h, 0), (0, h, 0)], [], [(0, 1, 2, 3)])
        for name in uv_layers(upstream(sockets.values())) or ["UVMap"]:
            me.uv_layers.new(name=name).data.foreach_set("uv", (0, 0, 1, 0, 1, 1, 0, 1))
        ob = keep(bpy.data.objects, bpy.data.objects.new("dark_bin bake", me))
        scene.collection.objects.link(ob)
        mat = keep(bpy.data.materials, m.copy())
        me.materials.append(mat)
        nodes, links = mat.node_tree.nodes, mat.node_tree.links
        outs = {k: nodes[o.node.name].outputs[list(o.node.outputs).index(o)]
                for k, o in sockets.items()}
        for n in [n for n in nodes if n.bl_idname == "ShaderNodeOutputMaterial"]:
            nodes.remove(n)
        surface = nodes.new("ShaderNodeOutputMaterial").inputs["Surface"]
        target = nodes.new("ShaderNodeTexImage")
        nodes.active = target
        layer = scene.view_layers[0]
        layer.objects.active = ob
        ob.select_set(True, view_layer=layer)

        def bake(kind, space, shader):
            image = keep(bpy.data.images, bpy.data.images.new("dark_bin bake", *size, alpha=True))
            image.colorspace_settings.name = space
            target.image = image
            links.new(shader.outputs[0], surface)
            layer.update()
            with bpy.context.temp_override(
                    scene=scene, view_layer=layer, object=ob, active_object=ob,
                    selected_objects=[ob], selected_editable_objects=[ob]):
                bpy.ops.object.bake(type=kind, margin=0, use_clear=True, target="IMAGE_TEXTURES",
                                    save_mode="INTERNAL", use_selected_to_active=False,
                                    normal_space="TANGENT", normal_r="POS_X", normal_g="POS_Y",
                                    normal_b="POS_Z")
            return planes(image)[:3]
        got = {}
        emit = nodes.new("ShaderNodeEmission")
        values = [k for k, _ in CHANNELS[:3] if k in outs]
        if values:  # up to three values in one bake, whatever the inputs are linked to
            combine = nodes.new("ShaderNodeCombineColor")
            links.new(combine.outputs[0], emit.inputs["Color"])
            for k, socket in zip(values, combine.inputs):
                links.new(outs[k], socket)
            got.update(zip(values, bake("EMIT", "Non-Color", emit)))
        if "Emission Color" in outs:  # sRGB like a glow image, so both sources give the same bytes
            links.new(outs["Emission Color"], emit.inputs["Color"])
            got["Emission Color"] = bytes(map(max, *bake("EMIT", "sRGB", emit)))
        n = None
        if "Normal" in outs:
            diffuse = nodes.new("ShaderNodeBsdfDiffuse")
            links.new(outs["Normal"], diffuse.inputs["Normal"])
            n = bake("NORMAL", "Non-Color", diffuse)
        return got, n
    except (RuntimeError, TypeError) as e:  # the bake operator's own errors, a missing engine
        raise Unusable(f"Blender's bake failed: {str(e).strip()}") from e
    finally:
        for coll, item in reversed(made):
            coll.remove(item)


def check_size(size):
    if any(s & (s - 1) or not 0 < s <= MAX_SIZE for s in size):
        raise Unusable(f"maps of {size[0]} x {size[1]}: the game needs powers of two up to"
                       f" {MAX_SIZE}. Set the option size")


# --- the .mtl text ----------------------------------------------------------------------------

def flag_lines(o):
    """Parameters that also work without HWTL."""
    out = [] if o["alpha"] == "AUTO" else ["force_" + o["alpha"].lower()]
    out += [k for k in ("uv_clamp", "no_mipmap") if o[k]]
    if o["ani_rate"]:
        out.append(f"ani_rate {o['ani_rate']}")
    if o["ani_mode"] != "AUTO":
        out.append("ani_mode " + o["ani_mode"])
    if o["tile_factor"] not in (-1, 0, 1):
        out.append(f"tile_factor {o['tile_factor']}")
    return out


def shader_lines(base, folder, values, mapped, has_normal, strength, glow, o):
    """The HWTL block. mapped: inputs with a channel in the specular map, written as <scale> 1.
    values: {input: number} of the inputs that are not linked, written with tex_factor 0."""
    def num(v):
        return f"{round(v, 4):g}"
    out = []
    if has_normal:
        out += ["# green 255 = towards the " + ("top" if o["green"] == "UP" else "bottom") + " of the image",
                f"shader map normal {folder}/{base}_n", f"shader normal {num(strength)}"]
    if mapped:
        out.append(f"shader map specular {folder}/{base}_s")
    mapped = {k: k in mapped for k, _ in CHANNELS}
    known = {k: mapped[k] or k in values for k, _ in CHANNELS}
    metal = 1.0 if mapped["Metallic"] else values.get("Metallic", 0.0)
    if known["Specular IOR Level"]:
        scale = o["specular_scale"] * (1.0 if mapped["Specular IOR Level"] else values["Specular IOR Level"])
        out.append(f"shader specular {num(scale)} {mapped['Specular IOR Level']:d} {num(metal)}")
    if known["Roughness"]:
        out.append("shader gloss 1 1" if mapped["Roughness"] else
                   f"shader gloss {num(min(MAX_GLOSS, 1.0 - values['Roughness']))} 0")
    if metal:
        out.append(f"shader environment {num(metal)} {mapped['Metallic']:d} 0 1")
    if mapped["Emission Color"]:  # a plain glow is already in the .bin
        out.append(f"shader illumination {num(glow)} 1")
    return out


def mtl_text(m, flags, shader):
    lines = [f"# {label(m.name)}: written by the Blender add-on dark_bin (experimental)", *flags]
    if shader:
        lines += [".ifdef HWTL", *shader, ".endif"]
    body = "\n".join(lines) + "\n"
    return f"# {MARK}{checksum(body.encode())}\n{body}"


# --- plan, make, write ------------------------------------------------------------------------

@dataclass
class File:
    name: str
    state: str  # NEW, IDENTICAL (only after make() for a map), OURS, FOREIGN
    why: str  # for the user: why it is FOREIGN, or that another material had an OURS file written
    old: list  # existing files in its way (itself, or the same map with another extension)
    data: bytes = None  # None: a map that make() has not filled in yet


@dataclass
class Texture:
    """The files of one texture name, the .mtl last. error: why there are none."""
    material: str
    base: str
    files: list = field(default_factory=list)
    notes: list = field(default_factory=list)
    error: str = ""
    key: tuple = ()
    texture: str = ""  # the name in the .bin before it is cut to 16 characters


@dataclass
class Plan:
    """error: why nothing can be planned at all."""
    directory: str
    textures: list = field(default_factory=list)
    error: str = ""
    options: dict = field(default_factory=dict)  # material key: its options
    objs: list = field(default_factory=list)  # object keys


@dataclass
class Recipe:
    """What a material needs, found out without reading pixels."""
    text: str = ""
    maps: list = field(default_factory=list)  # file names
    inputs: dict = field(default_factory=dict)  # input: Image Texture node (IMAGES) or socket (BAKE)
    normal: object = None  # the socket behind Normal
    size: tuple = ()


def recipe(m, base, directory, o, notes):
    """The Recipe of a material. Raises Unusable."""
    r, flags, shader = Recipe(), flag_lines(o), []
    bsdf = export_bin._surface_shader(m) if o["maps"] != "FLAGS" else None
    if o["maps"] != "FLAGS" and (bsdf is None or bsdf.bl_idname != "ShaderNodeBsdfPrincipled"):
        if not flags:
            raise Unusable("no Principled BSDF")
        notes.append("no Principled BSDF: only the flags are written")
        bsdf = None
    if bsdf:
        linked = {k: s for k, s in ((k, source(bsdf.inputs[k])) for k, _ in CHANNELS) if s}
        values = {k: bsdf.inputs[k].default_value for k, _ in CHANNELS[:3] if k not in linked}
        ir = export_bin.material_ir(m, o)
        glow = ir["emission"]
        if glow <= 0.0:
            linked.pop("Emission Color", None)
        r.normal = source(bsdf.inputs["Normal"])
        out = source(bsdf.inputs["Base Color"])
        tex = out.node if out and out.node.bl_idname == "ShaderNodeTexImage" and out.node.image else None
        strength, own = 1.0, False
        if o["maps"] == "IMAGES":
            r.inputs, strength = linked_images(linked, r.normal, tex, notes)
            image = r.inputs["Normal"].image if "Normal" in r.inputs else None
            if lies_at(image, directory, base + "_n"):  # the user's own finished map
                if points_down(r.normal) != (o["green"] == "DOWN"):
                    raise in_the_way(image, "normal")
                check_size(image.size)
                own = bool(r.inputs.pop("Normal"))
                notes.append(f"{image.name} is already the map {base}_n: used as it is")
        else:
            r.inputs = dict(linked, **({"Normal": r.normal} if r.normal else {}))
            if r.inputs and not hasattr(bpy.types.Scene, "cycles"):
                raise Unusable("BAKE needs Cycles. Switch on the add-on Cycles Render Engine in the Preferences")
            notes += bake_notes(upstream(r.inputs.values()))
        nodes = r.inputs.values() if o["maps"] == "IMAGES" else upstream(r.inputs.values())
        for image in (getattr(n, "image", None) for n in nodes):
            for what, end in (("normal", "_n"), ("specular", "_s")):
                if lies_at(image, directory, base + end):
                    raise in_the_way(image, what)
        if r.inputs:
            if o["size"]:
                r.size = (o["size"],) * 2
            elif o["maps"] == "IMAGES":  # both maps get the size of the largest image
                r.size = max((tuple(n.image.size) for n in r.inputs.values()), key=lambda s: s[0] * s[1])
            else:
                r.size = tuple(tex.image.size) if tex and tex.image.size[0] else (DEFAULT_SIZE,) * 2
            check_size(r.size)
        mapped = [k for k, _ in CHANNELS if k in r.inputs]
        r.maps = [base + end for end, need in (("_n.png", "Normal" in r.inputs), ("_s.png", mapped)) if need]
        if "Normal" in r.inputs or own:
            notes.append(f"green points {o['green'].lower()}. Which way the game needs is not tested")
            if ir.get("bright"):
                notes.append("the material property bright writes its faces unlit: a normal map will"
                             " probably not show on them (not tested)")
        if "Emission Color" in mapped:
            notes.append(f"the .bin makes the whole material glow by {min(glow, 1.0):g} as well. For a glow"
                         " only where the map has it, export the .bin without \"Use Emission\" (not tested)")
        shader = shader_lines(base, resource_folder(directory), values, mapped, "Normal" in r.inputs or own,
                              strength, glow, o)
    if not flags and not shader:
        raise Unusable("nothing to write: no flag is set and maps is FLAGS")
    r.text = mtl_text(m, flags, shader)
    if not r.text.isascii():
        raise Unusable(f"the folder name {resource_folder(directory)} has letters that a .mtl cannot hold")
    return r


def map_files(m, base, r, objs, o, notes):
    """{file name: bytes} of the maps in a Recipe. The slow part."""
    if not r.maps:
        return {}
    if o["maps"] == "IMAGES":
        got, n = copied_maps(r.inputs, r.normal, r.size, notes)
    else:
        got, n = baked_maps(m, r.inputs, r.size, uv_size(m, objs))
    files = {}
    if n:
        if o["green"] == "DOWN":
            n[1] = n[1].translate(FLIP)
        if all(c.count(128) == len(c) for c in n[:2]):
            notes.append("the normal map is flat everywhere. A Bump node's Distance of 0.001"
                         " (Blender's default) is often too small to show")
        files[base + "_n.png"] = png(*r.size, n, label(m.name))
    if got:
        if "Roughness" in got:
            got["Roughness"] = got["Roughness"].translate(INVERT)
        white = b"\xff" * (r.size[0] * r.size[1])
        files[base + "_s.png"] = png(*r.size, [got.get(k, white) for k, _ in CHANNELS], label(m.name))
    return files


def needs(m, r):
    """What decides a texture's files: the .mtl lines and what is behind each map."""
    behind = {}
    for k, x in r.inputs.items():
        image = getattr(getattr(x, "node", x), "image", None)
        behind[k] = f"{k} from {image.name}" if image else f"{k} from the nodes of {m.name}"
        if k == "Normal" and points_down(r.normal):
            behind[k] += " (DirectX)"
    return r.text.split("\n")[2:-1], list(behind.values())


def difference(a, b):
    """What b needs that a does not give, as text; "": nothing."""
    return "; ".join([x for part_a, part_b in zip(a, b) for x in part_b if x not in part_a]
                     or [f"without {x}" for part_a, part_b in zip(a, b) for x in part_a if x not in part_b])


def bad_option(options, names):
    """Text about the first option that is unknown or has a wrong value, else None."""
    for k, v in options.items():
        if k not in names:
            return f"unknown option {k}"
        kind = OPTIONS[k][1]
        if not (v in kind if isinstance(kind, tuple) else
                isinstance(v, (int, float) if kind is float else kind) and (kind is bool or not isinstance(v, bool))):
            return f"option {k} cannot be {v!r}"
    return None


def os_error(e):
    return e.strerror or str(e)


def plan(directory, materials, objs=(), per_material=None, **options):
    """A Plan: every file for these materials with its state in `directory`. Reads no pixels, bakes
    nothing, writes nothing, does not raise for what a user can get wrong (Plan.error, Texture.error).
    objs: the objects that show the materials; BAKE takes the strength of bumps from their size.
    options: see OPTIONS. per_material: {material name: {flag: value}}, FLAGS for one material."""
    p = Plan(os.path.abspath(bpy.path.abspath(directory)) if directory else "", objs=[key(o) for o in objs])
    per_material = per_material or {}
    if not os.path.isdir(p.directory):
        p.error = f"the folder does not exist: {p.directory or '(none)'}"
        return p
    for names, given in ((OPTIONS, options), *((FLAGS, flags) for flags in per_material.values())):
        p.error = p.error or bad_option(given, names) or ""
    if p.error:
        return p
    common = {**{k: default for k, (default, _) in OPTIONS.items()}, **options}
    raw = {m: texture_name(m, common) for m in bpy.data.materials if m in materials or m.users}
    bases = base_names(raw[m] for m in materials)  # as one .bin with these materials has them
    names = {m: bases.get(n) or base_names([n])[n] for m, n in raw.items()}
    there = {os.path.splitext(f.lower())[0] for f in os.listdir(p.directory) if f.lower().endswith(IMAGE_EXTS)}
    done = {}  # base name: (Texture, needs())
    for m in materials:
        base, o = names[m], {**common, **per_material.get(m.name, {})}
        t = Texture(m.name, base, key=key(m), texture=raw[m])
        p.textures.append(t)
        p.options[t.key] = o
        try:
            if not base or re.search(r'[\\/:*?"<>|]', base):
                raise Unusable("its texture name cannot be a file name. Use plain letters and digits")
            maps = {base.lower() + "_n", base.lower() + "_s"} if o["maps"] != "FLAGS" else set()
            taken = sorted(names[x] for x in names if names[x].lower() in maps)
            if taken:
                raise Unusable(f"its map would be named like the texture {', '.join(taken)} of another"
                               " material. Rename one of them")
            r = recipe(m, base, p.directory, o, t.notes)
            mine = needs(m, r)
            if base.lower() in done:  # one .mtl per texture: the first material makes it
                first, given = done[base.lower()]
                other = difference(given, mine)
                if other:
                    first.notes.insert(0, f"warning: material {m.name} has the same texture and needs"
                                          f" another .mtl. This one follows {first.material}")
                    raise Unusable(f"texture {base} gets the .mtl of material {first.material}, but this"
                                   f" material needs: {other}. Give one of them another texture name")
                t.notes = [f"the same files as for material {first.material}"]
                continue
            done[base.lower()] = t, mine
            for x in names:
                if x not in materials and names[x].lower() == base.lower():
                    try:
                        other = difference(mine, needs(x, recipe(x, base, p.directory, common, [])))
                    except Unusable:
                        other = ""
                    if other:
                        t.notes.insert(0, f"warning: material {x.name} has the same texture and needs"
                                          f" another .mtl: {other}. This one follows {m.name}")
            if re.search(r"[^\w\-.]", base):
                t.notes.append("a space or special character in the texture name: not known whether a"
                               " .mtl can hold it")
            if base.lower() not in there:
                t.notes.append(f"no texture {base} with an image extension in this folder. The .bin and"
                               " the .mtl both need it, in the same path of the game or a mod")
            ending = os.path.splitext(t.texture)[1]
            if ending and ending.lower() not in IMAGE_EXTS + (".jpg",):
                t.notes.append(f"the .bin says {t.texture}. The game ignores an extension, so {ending} probably"
                               f" does not count and the texture is {base} (not tested)")
            text = r.text.encode("ascii")
            t.files = [File(n, *state(p.directory, n, label(m.name), data), data)
                       for n, data in (*((n, None) for n in r.maps), (base + ".mtl", text))]
        except Unusable as e:
            t.error = str(e)
        except OSError as e:
            t.error = os_error(e)
    return p


def make(p):
    """Fills in the maps of a Plan: a generator that yields (number done, number of materials, name of
    the next material) before each one. To cancel, stop asking: nothing was written, and Blender's data
    is as before. A material that changed or fails gets Texture.error."""
    todo = [t for t in p.textures if t.files]
    for i, t in enumerate(todo):
        yield i, len(todo), t.material
        m, o, notes = bpy.data.materials.get(t.key), p.options[t.key], []
        try:
            if m is None or texture_name(m, o) != t.texture:
                raise Unusable("the material or its texture was renamed or removed since the list was made")
            r = recipe(m, t.base, p.directory, o, [])
            if [f.name for f in t.files] != [*r.maps, t.base + ".mtl"]:
                raise Unusable("the material was changed since the list was made")
            objs = [x for x in map(bpy.data.objects.get, p.objs) if x]
            data = map_files(m, t.base, r, objs, o, notes)
            data[t.base + ".mtl"] = r.text.encode("ascii")
            t.files = [File(n, *state(p.directory, n, label(m.name), d), d) for n, d in data.items()]
            t.notes += notes
        except Unusable as e:
            t.files, t.error = [], str(e)
        except OSError as e:
            t.files, t.error = [], os_error(e)
        except MemoryError:
            t.files, t.error = [], "not enough memory. Use a smaller size"


def put(directory, name, data, now, old, lines):
    """Writes one file: complete, or not at all. Backs up `old` first if the state `now` is FOREIGN."""
    path, moved = os.path.join(directory, name), []
    try:
        with open(path + TMP, "wb") as f:
            f.write(data)
        if now == FOREIGN:
            for n in old:
                moved.append((os.path.join(directory, n), os.path.join(directory, back_up(os.path.join(directory, n)))))
        if now == OURS:
            os.replace(path + TMP, path)
        elif os.path.exists(path):
            raise FileExistsError(0, "a file with this name has just appeared")
        else:
            os.rename(path + TMP, path)
    except OSError:
        for before, after in reversed(moved):
            try:
                os.rename(after, before)
            except OSError:  # the user must know where the old file is
                lines.append(f"error: {os.path.basename(before)} is now called {os.path.basename(after)}")
        if os.path.exists(path + TMP):
            os.remove(path + TMP)
        raise
    lines += [f"{os.path.basename(a)}: renamed to {os.path.basename(b)}" for a, b in moved]


def write(p, backup=()):
    """Writes a Plan after make(), file by file: NEW and OURS always. A FOREIGN file is kept, unless
    its name is in `backup`: then the old file is renamed to .bak1, .bak2 ... and the new one written.
    Looks at the folder again first, so a file edited since plan() is safe. Returns report lines;
    problems start with "error: " or "warning: "."""
    if p.error:
        return [f"error: {p.error}"]
    lines, backup = [], {n.lower() for n in backup}
    for t in p.textures:
        if t.error:
            lines.append(f"error: {t.material}: {t.error}")
            continue
        if any(f.data is None for f in t.files):
            lines.append(f"error: {t.material}: its maps are not made yet, nothing written")
            continue
        wrote, kept = [], []
        for f in t.files:
            stem, is_mtl = os.path.splitext(f.name)[0], f.name.endswith(".mtl")
            try:
                now, why, old = state(p.directory, f.name, label(t.material), f.data)
                if now == IDENTICAL:
                    lines.append(f"{f.name}: already up to date")
                elif now == FOREIGN and f.name.lower() not in backup:
                    lines.append(f"warning: {f.name}: not written, kept {', '.join(old)} ({why})")
                    if not is_mtl:
                        kept.append((stem, old))
                        continue
                    with open(os.path.join(p.directory, old[0]), "rb") as h:
                        text = h.read().decode("latin-1").lower()
                    lines += [f"warning: {f.name}: the kept file does not use the new map {n}"
                              for n in wrote if n.lower() not in text]
                else:
                    put(p.directory, f.name, f.data, now, old, lines)
                    lines.append(f"{f.name}: written" + (f" ({why})" if now == OURS and why else ""))
                    wrote.append(stem)
                    if is_mtl:
                        lines += [f"warning: {f.name} now uses {', '.join(o)}, which we did not make. Its"
                                  f" channels or its green may not be what the .mtl expects" for _, o in kept]
            except OSError as e:
                lines.append(f"error: {f.name}: not written: {os_error(e)}")
                break  # the .mtl comes last: it never names a map that is missing
    return lines
