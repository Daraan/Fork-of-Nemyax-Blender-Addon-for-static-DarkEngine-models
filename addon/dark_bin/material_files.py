"""EXPERIMENTAL: NewDark material files (.mtl) and their maps from Blender materials.

Three steps, all without a .bin export. plan() lists the files with their state: no pixels, no bake,
quick enough for a popup. make() fills in the maps, one material per step, and can be stopped. write()
writes, and keeps every file that is not ours unless the caller names it. What a user can get wrong
comes back as text, not as an exception. The dialog is material_ui.py (File > Export > Dark
Engine material files), the script tools/materials/write_mtl.py. Reference: docs/dev/material-files.md. Nothing here was tried in the game.
"""

import hashlib
import math
import os
import re
import struct
import zlib
from array import array
from dataclasses import dataclass, field

import bpy

from . import export_bin, writer
from .export_bin import upstream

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
# State of a planned file. write() writes NEW and OURS; OPENED (the file that a material's text was opened from) with a
# backup; FOREIGN only if named, with a backup
NEW, IDENTICAL, OURS, OPENED, FOREIGN = "NEW", "IDENTICAL", "OURS", "OPENED", "FOREIGN"
CHANGED = "the material was changed since the list was made"
MARK = "dark_bin sha256 "  # + checksum of the rest of the file (PNG: of the pixels, then material and texture)
IMPORTED = export_bin.IMPORTED
GIF = "dark_gif"  # image property of an imported GIF: its file (material_import.gif_image)
GAMMA = 2.2  # an imported glow map in Blender: texture * map ^ 2.2, because the map holds what a picture holds, not light
KEPT = "dark_mtl_lines"  # material property: lines of an imported .mtl without a place in Blender, "; " between them
# material property: `shader` lines that we would write for the imported .mtl although it had none, "; " between
# them. They stay out while they are the same. First entry "all": it had no `shader` line, so all of them or none
ABSENT = "dark_mtl_absent"
WRITTEN, FOR = ": written by the Blender add-on dark_bin (experimental)", " for texture "
BUILT = ": built by hand in the Blender add-on dark_bin (experimental)"  # instead of WRITTEN: from a material's text


IN_USE, ONLY_COPY = "used by material ", "imported map, maybe the only copy"
CHANGED_BY_HAND = "changed by hand, or not made by this add-on"
BUILT_BY_HAND = "built by hand from another .mtl text"
BAKE_IT = ". Set Maps to Bake to include it"  # for inputs that Copy images cannot take


class Unusable(Exception):
    """This material gives no file; the text says why."""


class Nothing(Unusable):
    """No file, and nothing is wrong: none was asked for."""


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


def pixels_at(data):
    """Where the pixels of a PNG start (its first IDAT chunk), -1: not a PNG."""
    at = 8
    while at + 8 <= len(data):
        size, kind = struct.unpack(">I4s", data[at:at + 8])
        if kind == b"IDAT":
            return at
        at += 12 + size
    return -1


def owner(name, data):
    """(material, texture) we wrote this file for, None: not ours, or changed since. The material is only
    information (label()): a file belongs to the texture. Files from before the texture was noted have
    "" there. Line ends do not count in a .mtl."""
    if name.lower().endswith(".mtl"):
        head, _, body = data.replace(b"\r\n", b"\n").partition(b"\n")
        if head != f"# {MARK}{checksum(body)}".encode():
            return None
        line = body[2:].partition(b"\n")[0].decode("ascii", "replace")
        who, _, rest = line.rpartition(BUILT if BUILT in line else WRITTEN)
        return who, rest.removeprefix(FOR)
    at = pixels_at(data)  # png() puts the mark right before the pixels
    if at < 0:
        return None
    head, _, rest = data[:at - 4].rpartition(MARK.encode())[2].decode("ascii", "replace").partition(" ")
    who, _, texture = rest.partition("\n")
    return (who, texture) if head == checksum(data[at:]) else None


def left_out(old, new):
    """What an .mtl has and its successor lacks, of what cannot be made again from numbers; "": nothing."""
    old, new = ([" ".join(x.lower().split()[:3]) for x in t.decode("latin-1").splitlines()] for t in (old, new))
    lost = [x for x in old if x.startswith("shader map ") and x not in new]
    return ", ".join(lost) or ("shader lines" if ".ifdef hwtl" in old and ".ifdef hwtl" not in new else "")


def state(directory, name, base, material, data=None, came_in=False, used={}, known=()):
    """(state, why it is FOREIGN or who had an OURS file written, existing files that write() has to
    replace or rename for this one). base: the texture, material: label() of the material that wants the
    file now. Without data IDENTICAL counts as OURS. came_in: the material was imported from an .mtl, which may
    be the only place where the lines are that it lost. used: used_files(). Without data one of these is
    FOREIGN, because only its pixels tell whether it would change. known: {checksum: OPENED or OURS} of .mtl files that the
    material's text was opened from or has written."""
    stem, ext = os.path.splitext(name.lower())
    # the game takes the first extension it finds: a wood_n.dds would hide our wood_n.png
    same = {stem + e for e in (IMAGE_EXTS if ext != ".mtl" else (ext,))}
    old = sorted(f for f in os.listdir(directory) if f.lower() in same)
    if not old:
        return NEW, "", old
    why = used.get(place(directory, name)) if ext != ".mtl" else None
    if why:
        why += ". No change if the pixels are equal. Keep also keeps the .mtl"
    if [f.lower() for f in old] != [name.lower()]:
        return FOREIGN, why or "the same map with another extension", old
    with open(os.path.join(directory, old[0]), "rb") as f:
        there = f.read()
    if there == data:
        return IDENTICAL, "", old
    if why and (data is None or pixels_at(there) < 0 or there[pixels_at(there):] != data[pixels_at(data):]):
        return FOREIGN, why, old
    ours = owner(name, there)
    how = dict(known).get(checksum(there)) if ext == ".mtl" else None
    if ours is None and how:
        return OPENED, "", old
    if ours is None:
        return FOREIGN, CHANGED_BY_HAND, old
    who, texture = ours
    if texture and texture.lower() != base.lower():  # somebody copied and renamed it
        return FOREIGN, f"written for texture {texture}", old
    if ext == ".mtl" and BUILT.encode() in there.split(b"\n")[1] and how != OURS:  # somebody's work, not this text's
        return (OPENED, "", old) if how else (FOREIGN, BUILT_BY_HAND, old)
    lost = left_out(there, data) if came_in and data and ext == ".mtl" else ""
    if lost:
        return FOREIGN, f"this export would leave out its {lost}", old
    return OURS, "" if who == material else f"last written for material {who}", old


def back_up(path):
    n = 1
    while os.path.exists(f"{path}.bak{n}"):
        n += 1
    export_bin.retry(os.rename, path, f"{path}.bak{n}")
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
        if n == 4 and image.alpha_mode == "STRAIGHT":  # and multiplied by alpha. At alpha 0 the colour is lost
            for c in range(3):
                px[c::4] = array("f", [v / a if a > 0.0 else v for v, a in zip(px[c::4], px[3::4])])
    else:
        table = None
    out = []
    for c in range(n):
        if table and c < 3:
            out.append(bytes([table[0 if not v > 0.0 else 65535 if v >= 1.0 else int(v * 65535.0 + 0.5)]
                              for v in px[c::n]]))
        else:
            out.append(bytes([0 if not v > 0.0 else 255 if v >= 1.0 else int(v * 255.0 + 0.5)  # NaN: 0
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


def png(width, height, channels, material="", texture=""):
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
    mark = chunk(b"tEXt", b"Comment\0" + f"{MARK}{checksum(pixels)} {material}\n{texture}".encode())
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
        raise Unusable("not linked straight to an image" + BAKE_IT)
    image = node.image
    if image is None or not image.size[0]:
        raise Unusable("its Image Texture node has no readable image")
    if node.projection != "FLAT" or image.source not in ("FILE", "GENERATED"):
        raise Unusable("not a single image on the UV map" + BAKE_IT)
    if (image.colorspace_settings.name == "sRGB") != (space == "sRGB"):
        raise Unusable(f"its image {image.name} should have Color Space {space}, it has"
                       f" {image.colorspace_settings.name}")
    if uv_key(node) != (uv_key(base) if base else ("uv", "")):
        raise Unusable("other texture coordinates than the Base Color image" + BAKE_IT)
    return node


@dataclass
class Packed:
    """A map that came with an .mtl, as material_import.py links it. It is copied in both modes, never
    baked: a channel stands for scale * lerp(1, channel, factor), as in the .mtl."""
    node: object  # Image Texture
    channel: int = 0
    scale: float = 1.0  # normal map: its strength
    factor: float = 1.0
    down: bool = False  # normal map: green points down


def imported(out, kind):
    """The node of an output socket if the importer made it, else None."""
    node = out.node if out else None
    return node if node and node.bl_idname == "ShaderNode" + kind and node.get(IMPORTED) and not node.mute else None


def on_uv(node, base):
    """An imported map lies on the same UV map as the texture. One node may name it, the other use the default."""
    keys = {uv_key(node), uv_key(base) if base else ("uv", "")}
    if len(keys) == 1 or {k for k, _ in keys} != {"uv"} or ("uv", "") not in keys:
        return len(keys) == 1
    name = max(keys)[1]
    return all(x.name == name for o in bpy.data.objects if o.type == "MESH"
               and any(s.material and s.material.node_tree == node.id_data for s in o.material_slots)
               for x in o.data.uv_layers if x.active_render)


def map_node(out, base):
    """The Image Texture node of an imported map, None if it was changed so that its pixels do not count as they are."""
    node = imported(out, "TexImage")
    image = node.image if node else None
    return node if (image and image.size[0] and image.source in ("FILE", "GENERATED") and node.projection == "FLAT"
                    and image.colorspace_settings.name != "sRGB" and on_uv(node, base)) else None


def multiply_add(out):
    """(factor, summand, socket behind) of an imported Multiply Add node, (1, 0, out) without one."""
    node = imported(out, "Math")
    if not node or node.operation != "MULTIPLY_ADD" or node.use_clamp or source(node.inputs[1]) or source(node.inputs[2]):
        return 1.0, 0.0, out
    return node.inputs[1].default_value, node.inputs[2].default_value, source(node.inputs[0])


def packed(name, out, base):
    """Packed if this Principled input shows a channel of an imported specular map, else None."""
    if name == "Emission Color":  # texture * channel ^ 2.2
        mix = imported(out, "Mix")
        colour = source(mix.inputs[6]) if mix else None
        if (not colour or not base or getattr(colour.node, "image", None) != base.image or colour.name != "Color"
                or (mix.data_type, mix.blend_type) != ("RGBA", "MULTIPLY") or source(mix.inputs[0])
                or mix.inputs[0].default_value != 1.0):
            return None
        power = imported(source(mix.inputs[7]), "Math")
        if not power or power.operation != "POWER" or source(power.inputs[1]) or abs(power.inputs[1].default_value - GAMMA) > 1e-4:
            return None
        out = source(power.inputs[0])
    slope, start, out = multiply_add(out)
    if name == "Roughness":
        slope, start = -slope, 1.0 - start
    split, channel = imported(out, "SeparateColor"), 3
    if split and split.mode == "RGB":
        channel, out = list(split.outputs).index(out), source(split.inputs[0])
    node = map_node(out, base)
    if not node or out.name != ("Alpha" if channel == 3 else "Color") or min(slope, start) < -1e-6:
        return None
    scale = slope + start
    return Packed(node, channel, scale, slope / scale if scale > 1e-9 else 1.0)


def packed_normal(out, base):
    """Packed if the Normal input shows an imported normal map, else None."""
    nm = imported(out, "NormalMap")
    if not nm or nm.space != "TANGENT" or source(nm.inputs["Strength"]):
        return None
    down, out = points_down(out), source(nm.inputs["Color"])
    turned = imported(out, "CombineColor")  # Blender 4.5 has no Convention
    if turned:
        slope, start, green = multiply_add(source(turned.inputs[1]))
        split = imported(green, "SeparateColor")
        if not split or (slope, start) != (-1.0, 1.0) or any(source(turned.inputs[c]) != split.outputs[c] for c in (0, 2)):
            return None
        down, out = not down, source(split.inputs[0])
    node = map_node(out, base)
    return Packed(node, scale=nm.inputs["Strength"].default_value, down=down) if node and out.name == "Color" else None


def check_readable(outs, bake):
    """Raises Unusable if a picture behind these sockets is gone: a bake would take Blender's pink for it, a copy
    would leave out an imported map."""
    for n in upstream(outs, used=True):
        if n.bl_idname == "ShaderNodeTexImage" and not n.mute and (bake or n.get(IMPORTED)):
            if n.image is None:
                raise Unusable(f"the node {n.name} has no picture. Choose one, or remove the node")
            if n.image.source in ("FILE", "GENERATED", "TILED") and not n.image.size[0]:
                raise Unusable(f"its picture {n.image.name} cannot be read: {n.image.filepath or 'no file'}."
                               " Put the file back, or choose another one in the Image Texture node")


def bake_notes(nodes, base):
    """Why a bake on a flat square can differ from the material on the object. base: the texture's node."""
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
    names = uv_layers(nodes)
    if len(names) > 1 or (not base or uv_key(base)[0] == "uv") and any(
            n.bl_idname == "ShaderNodeTexImage" and uv_key(n)[0] == "uv" and not on_uv(n, base) for n in nodes):
        notes.append("several UV maps are used" + f" ({', '.join(names)})" * (len(names) > 1) + ". The .bin has one,"
                     " and the bake treats them as the same")
    return notes


def uv_layers(nodes):
    return sorted({n.uv_map for n in nodes if getattr(n, "uv_map", "")})


# --- where the maps come from -----------------------------------------------------------------

def place(directory, name):
    """A file name in a folder, to compare: real path, no extension."""
    return os.path.join(os.path.normcase(os.path.realpath(directory)), os.path.splitext(name)[0].lower())


def file_of(image):
    """The real path of an image's file, to compare."""
    return os.path.normcase(os.path.realpath(bpy.path.abspath(image.filepath, library=image.library)))


def gif_of(image):
    """The GIF behind an imported GIF's image (packed, its path is <file>.gif.png), None: not such an image."""
    if image and image.packed_file and image.get(GIF) and file_of(image) == os.path.normcase(image[GIF] + ".png"):
        return file_of(image)[:-len(".png")]
    return None


def place_of(image):
    """place() of the file that an image shows, None: it has no file, or not one that the game reads."""
    gif = gif_of(image)
    if gif:
        return place(*os.path.split(gif))
    if not image or image.source == "GENERATED" or image.packed_file or not image.filepath:
        return None
    folder, name = os.path.split(file_of(image))
    return place(folder, name) if name.lower().endswith(IMAGE_EXTS) else None


def used_files():
    """{place(): why our map should not just replace this file}: the pictures that the materials of the .blend show,
    because the next run would read our map as the source, and all imported maps."""
    users, used = {}, {place_of(i): ONLY_COPY for i in bpy.data.images if i.get(IMPORTED)}
    for m in bpy.data.materials:
        outputs = [n for n in m.node_tree.nodes if n.bl_idname == "ShaderNodeOutputMaterial"
                   and export_bin.PREVIEW not in n] if m.node_tree else []
        for at in {place_of(getattr(n, "image", None)) for n in upstream(
                [s for o in outputs for s in map(source, o.inputs) if s])} if m.users else ():
            users.setdefault(at, []).append(m.name)
    for at, names in users.items():
        more = f" and {len(names) - 2} more" if len(names) > 2 else ""
        used[at] = f"{IN_USE}{', '.join(names[:2])}{more}, which would then show the new map"
    used.pop(None, None)
    return used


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
                                   " strength" + BAKE_IT)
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
        px = planes(image)
        rgb = resized(px[:3], image, size, notes)
        if name == "Emission Color" and len(px) == 4 and min(px[3]) < 255:
            notes.append(f"{image.name} has alpha. The glow ignores it. Blender shows less glow there; Bake does too")
        got[name] = (rgb if name == "Normal" else bytes(map(max, *rgb)) if name == "Emission Color"
                     else grey(rgb))
    n = got.pop("Normal", None)
    if n and points_down(normal):
        n[1] = n[1].translate(FLIP)
    return got, n


def resized(px, image, size, notes):
    """The 3 or 4 planes of an image in this size."""
    old = tuple(image.size)
    if old == size:
        return px
    notes.append(f"{image.name} was scaled from {old[0]} x {old[1]} to {size[0]} x {size[1]}")
    return scaled(px[:3], old, size) + [scaled([a] * 3, old, size)[0] for a in px[3:]]


def whole_size(p, o):
    return (o["size"],) * 2 if o["size"] else tuple(p.node.image.size)


def whole_map(kind, p, o, notes):
    """All planes of an imported map, also channels that no input uses and the height in a normal map."""
    px = resized(planes(p.node.image), p.node.image, whole_size(p, o), notes)
    if kind == "specular":
        return px if len(px) == 4 else px + [b"\xff" * len(px[0])]
    if p.down != (o["green"] == "DOWN"):
        px[1] = px[1].translate(FLIP)
    return px if len(px) == 4 and min(px[3]) < 255 else px[:3]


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
        if "Emission Color" in outs:  # sRGB like a glow image: the same bytes as a copy, if the image is opaque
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


def check_size(size, advice="Set Map size (option size)"):
    if any(s & (s - 1) or not 0 < s <= MAX_SIZE for s in size):
        raise Unusable(f"maps of {size[0]} x {size[1]}: the game needs powers of two up to"
                       f" {MAX_SIZE}. {advice}")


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


def kept_lines(m, lines, height):
    """(flags, shader lines) that the importer kept in the material and that are not in `lines`.
    height: the normal map may hold a height, so `shader height` makes sense."""
    def word(line):
        words = line.lower().split()
        return words[:2] if words[0] == "shader" else words[:1]
    have = [word(x) for x in lines] + ([] if height else [["shader", "height"]])
    kept = [" ".join(x.split()) for x in str(m.get(KEPT, "")).split(";") if x.strip()]
    kept = [x for x in kept if word(x) not in have]
    return [x for x in kept if word(x)[0] != "shader"], [x for x in kept if word(x)[0] == "shader"]


def shader_lines(stems, folder, values, mapped, strength, glow, o):
    """The HWTL block. stems: {normal, specular: file name of the map without extension}. mapped: {input
    with a channel in the specular map: (scale, tex_factor)}, 1 and 1 unless it was imported.
    values: {input: number} of the inputs that are not linked, written with tex_factor 0."""
    def num(v):
        return f"{v:.4f}".rstrip("0").rstrip(".")  # not :g, which writes 2e+06
    out = []
    if "normal" in stems:
        out += ["# green 255 = towards the " + ("top" if o["green"] == "UP" else "bottom") + " of the image",
                f"shader map normal {folder}/{stems['normal']}", f"shader normal {num(strength)}"]
    if mapped:
        out.append(f"shader map specular {folder}/{stems['specular']}")
    known = {**{k: (v, 0.0) for k, v in values.items()}, **mapped}
    metal, metal_factor = known.get("Metallic", (0.0, 0.0))
    if "Specular IOR Level" in known:
        scale, factor = known["Specular IOR Level"]
        out.append(f"shader specular {num(o['specular_scale'] * scale)} {num(factor)} {num(metal)}")
    if "Roughness" in mapped:
        out.append("shader gloss {} {}".format(*map(num, mapped["Roughness"])))
    elif "Roughness" in values:
        out.append(f"shader gloss {num(min(MAX_GLOSS, 1.0 - values['Roughness']))} 0")
    if metal:
        out.append(f"shader environment {num(metal)} {num(metal_factor)} 0 1")
    if "Emission Color" in mapped:  # a plain glow is already in the .bin
        scale, factor = mapped["Emission Color"]
        out.append(f"shader illumination {num(glow * scale)} {num(factor)}")
    return out


def mtl_text(m, base, flags, shader):
    lines = [f"# {label(m.name)}{WRITTEN}{FOR}{base}", *flags]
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
    """The files of one texture name, the .mtl last. If there are none: error says what is wrong, skipped
    that none was asked for, else another material makes them (notes)."""
    material: str
    base: str
    files: list = field(default_factory=list)
    notes: list = field(default_factory=list)
    error: str = ""
    skipped: str = ""
    key: tuple = ()
    texture: str = ""  # the name in the .bin before it is cut to 16 characters
    needs: dict = None  # needs() when the list was made
    came_in: bool = False  # the material was imported from an .mtl
    known: dict = field(default_factory=dict)  # with a text: files it may replace, see state()
    source: tuple = ()  # key() of that text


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
    packed: dict = field(default_factory=dict)  # input: Packed, for a specular map with other sources too
    whole: dict = field(default_factory=dict)  # normal, specular: Packed, an imported map copied as it is
    # only of a material with a text: files to copy {name: path}, its line ends, see Texture for the others
    bring: dict = field(default_factory=dict)
    crlf: bool = False
    known: dict = field(default_factory=dict)
    source: tuple = ()

    def data(self):
        """The bytes of the .mtl."""
        return (self.text.replace("\n", "\r\n") if self.crlf else self.text).encode()


def as_it_is(kind, image, stem, notes):
    """A finished map in the output folder: the game reads the file, not what Blender holds. Raises Unusable."""
    if image.is_dirty or not os.path.isfile(gif_of(image) or file_of(image)):
        raise Unusable(f"its {kind} map {image.name} is used as it is, but the file is missing or"
                       " older than the image in Blender. Save the image")
    check_size(image.size, "Resize the picture")
    notes.append(f"{image.name} is already the map {stem}: used as it is")


def stem_in(directory, image):
    """File name without extension if the game finds this image in the output folder, else None."""
    where = place_of(image)
    path = image.filepath.replace("\\", "/")
    if gif_of(image):
        from .material_import import gif_edit  # it imports this module
        if image.is_dirty or gif_edit(image):
            return None  # painted on: the GIF no longer is this picture
        path = path[:-len(".png")]
    stem = os.path.splitext(os.path.basename(path))[0]
    return stem if where and where == place(directory, stem + ".x") and re.fullmatch(r"[\w\-.]+", stem, re.ASCII) else None


def recipe(m, base, directory, o, notes):
    """The Recipe of a material, from its text if it has one. Raises Unusable."""
    from . import material_text  # it needs this module
    text = material_text.of(m)
    return material_text.recipe(m, text, base, directory, o, notes) if text else node_recipe(m, base, directory, o, notes)


def node_recipe(m, base, directory, o, notes):
    """The Recipe of a material from its nodes. Raises Unusable."""
    r, flags, shader = Recipe(), flag_lines(o), []
    flags += kept_lines(m, flags, False)[0]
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
        r.normal = source(bsdf.inputs["Normal"])
        out = source(bsdf.inputs["Base Color"])
        tex = out.node if out and out.node.bl_idname == "ShaderNodeTexImage" and out.node.image else None
        r.packed = {k: p for k, p in ((k, packed(k, s, tex)) for k, s in linked.items()) if p}
        glow = export_bin.material_ir(m, {**o, "mtl_glow": True})["emission"]
        if glow <= 0.0 and linked.pop("Emission Color", None):
            r.packed.pop("Emission Color", None)
            notes.append("Emission Color left out: Emission Strength is 0")
        check_readable([*linked.values(), *([r.normal] if r.normal else [])], False)
        mapped = {k: (p.scale, p.factor) for k, p in r.packed.items()}
        if r.packed.keys() == linked.keys() and len({p.node.image for p in r.packed.values()}) == 1 and all(
                p.channel == [k for k, _ in CHANNELS].index(k) for k, p in r.packed.items()):
            r.whole["specular"] = next(iter(r.packed.values()))
            r.packed = {}
        linked = {k: s for k, s in linked.items() if k not in mapped}
        done = packed_normal(r.normal, tex)
        if done:
            r.whole["normal"] = done
        strength, stems = done.scale if done else 1.0, {}
        for kind, p in list(r.whole.items()):
            stem = stem_in(directory, p.node.image)
            if stem and (kind == "specular" or p.down == (o["green"] == "DOWN")):
                as_it_is(kind, p.node.image, stem, notes)
                stems[kind] = stem
                del r.whole[kind]
            else:
                check_size(whole_size(p, o))
        if o["maps"] == "IMAGES":
            r.inputs, own_strength = linked_images(linked, None if done else r.normal, tex, notes)
            strength = strength if done else own_strength
            image = r.inputs["Normal"].image if "Normal" in r.inputs else None
            if image and (stem_in(directory, image) or "").lower() == (base + "_n").lower() and points_down(r.normal) == (o["green"] == "DOWN"):
                as_it_is("normal", image, base + "_n", notes)  # the user's own finished map
                stems["normal"] = base + "_n"
                del r.inputs["Normal"]
        else:
            r.inputs = dict(linked, **({"Normal": r.normal} if r.normal and not done else {}))
            check_readable(r.inputs.values(), True)
            if r.inputs and not hasattr(bpy.types.Scene, "cycles"):
                raise Unusable("Maps: Bake needs Cycles. Switch on the add-on Cycles Render Engine in the Preferences")
            notes += bake_notes(upstream(r.inputs.values()), tex)
        if r.inputs or r.packed:
            if o["size"]:
                r.size = (o["size"],) * 2
            elif o["maps"] == "IMAGES":  # both maps get the size of the largest image
                r.size = max((tuple(n.image.size) for n in (
                    *r.inputs.values(), *(p.node for p in r.packed.values()))), key=lambda s: s[0] * s[1])
            else:
                r.size = tuple(tex.image.size) if tex and tex.image.size[0] else (DEFAULT_SIZE,) * 2
            check_size(r.size)
        mapped.update({k: (1.0, 1.0) for k, _ in CHANNELS if k in r.inputs})
        kinds = [k for k, need in (("normal", "Normal" in r.inputs or "normal" in r.whole),
                                   ("specular", mapped and "specular" not in stems)) if need]
        r.maps = [f"{base}_{k[0]}.png" for k in kinds]
        stems.update({k: f"{base}_{k[0]}" for k in kinds})
        if "normal" in stems:
            notes.append(f"Bump direction {'As in Blender' if o['green'] == 'UP' else 'Inverted'} (green points"
                         f" {o['green'].lower()}). Which way the game needs is not tested")
            if ir.get("bright"):
                notes.append("the material property bright writes its faces unlit: a normal map will"
                             " probably not show on them (not tested)")
        if "Emission Color" in mapped and ir["emission"] > 0.0:
            notes.append(f"the .bin makes the whole material glow by {min(ir['emission'], 1.0):g} as well. For a glow"
                         " only where the map has it, export the .bin without \"Use Emission\" (not tested)")
        shader, unscaled = (shader_lines(stems, resource_folder(directory), values, mapped, strength, glow, x)
                            for x in (o, {**o, "specular_scale": 1.0}))
        absent = str(m.get(ABSENT, "")).split("; ")
        written = [x for x, y in zip(shader, unscaled) if y not in absent]  # the option does not change the material
        shader = written if absent[0] != "all" or not written else shader
        shader += kept_lines(m, shader, bool(done))[1]
    if not flags and not shader:
        raise Nothing("no .mtl: Alpha in .mtl is Auto, and Maps: No maps writes only that setting" if o["maps"] == "FLAGS"
                      else "no .mtl: the imported one said nothing about these inputs, and they were not changed")
    r.text = mtl_text(m, base, flags, shader)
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
        got, n = baked_maps(m, r.inputs, r.size, uv_size(m, objs)) if r.inputs else ({}, None)
    whole = {i: resized(planes(i), i, r.size, notes) for i in {p.node.image for p in r.packed.values()}}
    for k, p in r.packed.items():
        plane = whole[p.node.image][p.channel]
        got[k] = bytes(255 - v for v in plane) if k == "Roughness" else plane
    files = {f"{base}_{k[0]}.png": png(*whole_size(p, o), whole_map(k, p, o, notes), label(m.name), base)
             for k, p in r.whole.items()}
    if n:
        if o["green"] == "DOWN":
            n[1] = n[1].translate(FLIP)
        if all(c.count(128) == len(c) for c in n[:2]):
            notes.append("the normal map is flat everywhere. A Bump node's Distance of 0.001"
                         " (Blender's default) is often too small to show")
        files[base + "_n.png"] = png(*r.size, n, label(m.name), base)
    if got:
        if "Roughness" in got:
            got["Roughness"] = got["Roughness"].translate(INVERT)
        white = b"\xff" * (r.size[0] * r.size[1])
        files[base + "_s.png"] = png(*r.size, [got.get(k, white) for k, _ in CHANNELS], label(m.name), base)
    return files


def image_key(image):
    """The same for two images that show the same file, as an appended wood.png.001 does."""
    if image.source != "FILE" or image.packed_file or image.is_dirty or not image.filepath:
        return "image", *key(image)
    return "file", file_of(image), image.colorspace_settings.name, image.alpha_mode


def plain(value):
    """A property value as text to compare: also color ramps, curves and other structs inside a node."""
    if isinstance(value, bpy.types.Image):
        return repr(image_key(value))
    if isinstance(value, bpy.types.ID):
        return repr((type(value).__name__, key(value)))
    if isinstance(value, bpy.types.bpy_struct):
        return repr([(p.identifier, plain(getattr(value, p.identifier))) for p in value.bl_rna.properties
                     if p.identifier != "rna_type"])
    if isinstance(value, (str, bytes)) or not hasattr(value, "__iter__"):
        return repr(value)
    return repr([plain(v) for v in value])


def signature(out, seen):
    """Text that is the same for two sockets with the same nodes, values and links behind them, wherever
    the nodes lie and whatever they are called. seen: {socket: its text}, for one node tree."""
    node, at = out.node, (out.node.name, list(out.node.outputs).index(out))
    if at not in seen:
        seen[at] = ""  # a loop of links ends here
        own = [p.identifier for p in node.bl_rna.properties if p.identifier not in bpy.types.Node.bl_rna.properties]
        parts = [node.bl_idname, at[1], node.mute, *((k, plain(getattr(node, k))) for k in own)]
        for s in node.inputs:
            behind = source(s)
            parts.append(signature(behind, seen) if behind else plain(getattr(s, "default_value", None)))
        seen[at] = checksum(repr(parts).encode())  # not the text itself: it would double with every fork
    return seen[at]


def needs(m, r, o):
    """What decides a texture's files, {what to compare: how to call it}: the .mtl lines, the size of the
    maps and what is behind each. No Blender data, it stays valid after an undo."""
    found, seen = {x.lower(): x for x in r.text.split("\n")[2:-1]}, {}
    if r.size:
        found[r.size] = f"maps of {r.size[0]} x {r.size[1]}"
    found.update({("copy", n): f"{n} from {path}" for n, path in r.bring.items()})
    for k, x in r.inputs.items():
        if o["maps"] == "BAKE":
            found[k, signature(x, seen)] = f"{k} from the nodes of {m.name}"
        else:
            down = k == "Normal" and points_down(r.normal)
            found[k, image_key(x.image), down] = f"{k} from {x.image.name}" + " (DirectX)" * down
    for k, p in (*r.packed.items(), *r.whole.items()):
        found[k, image_key(p.node.image), p.channel if k in r.packed else whole_size(p, o), p.down] = (
            f"{k} from {p.node.image.name}")
    return found


def difference(a, b):
    """What b needs that a does not give, as text; "": nothing."""
    return "; ".join([b[x] for x in b if x not in a] or [f"without {a[x]}" for x in a if x not in b])


def bad_option(options, names):
    """Text about the first option that is unknown or has a wrong value, else None."""
    for k, v in options.items():
        if k not in names:
            return f"unknown option {k}"
        kind = OPTIONS[k][1]
        if not (v in kind if isinstance(kind, tuple) else
                isinstance(v, (int, float) if kind is float else kind) and math.isfinite(v) and (kind is bool or not isinstance(v, bool))):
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
    done, used = {}, used_files()  # done: {base name: (Texture, needs())}
    texts = {m for m in names if getattr(m, "dark_mtl_text", None)}  # of materials with one texture, theirs counts
    for m in sorted(materials, key=lambda m: m not in texts):
        base, o = names[m], {**common, **per_material.get(m.name, {})}
        t = Texture(m.name, base, key=key(m), texture=raw[m], came_in=bool(m.get(IMPORTED)) and m not in texts)
        p.textures.append(t)
        p.options[t.key] = o
        try:
            if not base or re.search(r'[\\/:*?"<>|]', base):
                raise Unusable("its texture name cannot be a file name. Use plain letters and digits")
            if m not in texts and base.lower() in done and bpy.data.materials.get(done[base.lower()][0].key) in texts:
                t.notes = [f"the .mtl text of material {done[base.lower()][0].material} counts, both have the same texture"]
                continue
            r = recipe(m, base, p.directory, o, t.notes)
            t.known, t.source = r.known, r.source
            maps = {os.path.splitext(f)[0].lower() for f in r.maps}
            taken = sorted(names[x] for x in names if names[x].lower() in maps)
            if taken:
                raise Unusable(f"its map would be named like the texture {', '.join(taken)} of another"
                               " material. Rename one of them")
            mine = t.needs = needs(m, r, o)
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
            t.files = [File(n, *state(p.directory, n, base, label(m.name), data, t.came_in, used, t.known), data)
                       for n, data in (*((n, None) for n in (*r.maps, *r.bring)), (base + ".mtl", r.data()))]
            done[base.lower()] = t, mine  # not before state(): an unreadable file is an error for each material
            for x in names:
                if x not in materials and names[x].lower() == base.lower() and (x in texts or m not in texts):
                    try:
                        other = difference(mine, needs(x, recipe(x, base, p.directory, common, []), common))
                        other = other and f"needs another .mtl: {other}"
                    except Nothing:
                        other = "gets this .mtl too"
                    except Unusable as e:
                        other = f"gets this .mtl too. It cannot have its own: {e}"
                    if other:
                        t.notes.insert(0, f"warning: material {x.name} has the same texture and {other}."
                                          f" This one follows {m.name}")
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
        except Nothing as e:
            t.skipped = str(e)
        except Unusable as e:
            t.error = str(e)
        except OSError as e:
            t.error = os_error(e)
    for t in p.textures:
        if t.skipped and t.base.lower() in done:
            first = done[t.base.lower()][0]
            first.notes.insert(0, f"warning: material {t.material} has the same texture and gets this .mtl too."
                                  f" This one follows {first.material}")
    return p


def make(p):
    """Fills in the maps of a Plan: a generator that yields (number done, number of materials, name of
    the next material) before each one. To cancel, stop asking: nothing was written, and Blender's data
    is as before. A material that changed or fails gets Texture.error."""
    todo, used = [t for t in p.textures if t.files], used_files()
    for i, t in enumerate(todo):
        yield i, len(todo), t.material
        m, o, notes = bpy.data.materials.get(t.key), p.options[t.key], []
        try:
            if m is None or texture_name(m, o) != t.texture:
                raise Unusable("the material or its texture was renamed or removed since the list was made")
            r = recipe(m, t.base, p.directory, o, [])
            if needs(m, r, o) != t.needs:
                raise Unusable(CHANGED)
            objs = [x for x in map(bpy.data.objects.get, p.objs) if x]
            data = map_files(m, t.base, r, objs, o, notes)
            for n, path in r.bring.items():
                with open(path, "rb") as f:
                    data[n] = f.read()
            data[t.base + ".mtl"], t.known = r.data(), r.known
            t.files = [File(n, *state(p.directory, n, t.base, label(m.name), d, t.came_in, used, t.known), d) for n, d in data.items()]
            t.notes += notes
        except Unusable as e:
            t.files, t.error = [], str(e)
        except OSError as e:
            t.files, t.error = [], os_error(e)
        except MemoryError:
            t.files, t.error = [], "not enough memory. Use a smaller Map size (option size)"
    for t in p.textures:  # those that share the files of another material, which was right for the list
        if t.needs is not None and not t.files and not t.error:
            m, o = bpy.data.materials.get(t.key), p.options[t.key]
            t.error = next((x.error for x in todo if x.base.lower() == t.base.lower()), "")  # no files to share then
            try:
                if m is None or texture_name(m, o) != t.texture or needs(m, recipe(m, t.base, p.directory, o, []), o) != t.needs:
                    raise Unusable(CHANGED)
            except Unusable as e:
                t.error = str(e)


def put(directory, name, data, now, old, lines):
    """Writes one file: complete, or not at all. Backs up `old` first if the state `now` is FOREIGN."""
    path, moved = os.path.join(directory, name), []
    try:
        with open(path + TMP, "wb") as f:
            f.write(data)
        if now in (FOREIGN, OPENED):
            for n in old:
                moved.append((os.path.join(directory, n), os.path.join(directory, back_up(os.path.join(directory, n)))))
        if now == OURS:
            export_bin.retry(os.replace, path + TMP, path)
        elif os.path.exists(path):
            raise FileExistsError(0, "a file with this name has just appeared")
        else:
            export_bin.retry(os.rename, path + TMP, path)
    except OSError:
        for before, after in reversed(moved):
            try:
                export_bin.retry(os.rename, after, before)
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
    lines, backup, used = [], {n.lower() for n in backup}, used_files()
    for t in p.textures:
        if t.error:
            lines.append(f"error: {t.material}: {t.error}")
            continue
        if t.skipped:
            lines.append(f"{t.material}: {t.skipped}")
            continue
        if any(f.data is None for f in t.files):
            lines.append(f"error: {t.material}: its maps are not made yet, nothing written")
            continue
        try:  # a map in use that is kept: the new .mtl would not fit it, so all files of the material stay
            held = [(f.name, why, old) for f in t.files if place(p.directory, f.name) in used and not f.name.endswith(".mtl")
                    and f.name.lower() not in backup
                    for now, why, old in [state(p.directory, f.name, t.base, label(t.material), f.data, t.came_in, used, t.known)] if now == FOREIGN]
        except OSError as e:
            lines.append(f"error: {t.material}: nothing written: {os_error(e)}")
            continue
        if held:
            lines += [f"warning: {name}: not written, kept {', '.join(old)} ({why})" for name, why, old in held]
            lines.append(f"warning: {t.material}: nothing written, because {', '.join(name for name, *_ in held)} was kept")
            continue
        wrote, kept = [], []
        for f in t.files:
            stem, is_mtl = os.path.splitext(f.name)[0], f.name.endswith(".mtl")
            try:
                now, why, old = state(p.directory, f.name, t.base, label(t.material), f.data, t.came_in, used, t.known)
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
                    if is_mtl and t.source:
                        from . import material_text
                        material_text.written(t.source, f.data)
                    lines.append(f"{f.name}: written" + (f" ({why})" if now == OURS and why else ""))
                    wrote.append(stem)
                    if is_mtl:
                        lines += [f"warning: {f.name} now uses {', '.join(o)}, which this export did not make. Its"
                                  f" channels or its green may not be what the .mtl expects" for _, o in kept]
            except OSError as e:
                lines.append(f"error: {f.name}: not written: {os_error(e)}")
                break  # the .mtl comes last: it never names a map that is missing
    return lines
