"""EXPERIMENTAL: NewDark material files (.mtl) and their maps from Blender materials.

Two steps, both without a .bin export: plan() returns the files with their state and writes nothing,
write() writes them and keeps every file that is not ours unless the caller names it. No operator and
no dialog yet; the script is tools/materials/write_mtl.py. Reference: docs/dev/material-files.md. Nothing here was tried in the game.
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
INVERT = bytes(range(255, -1, -1))
FLIP = bytes([255] + list(range(255, 0, -1)))  # green the other way round; flat stays 128


# option: default, allowed values (a type: any value of it)
OPTIONS = {
    "maps": ("IMAGES", ("FLAGS", "IMAGES", "BAKE")),  # no maps / copy linked images / bake with Cycles
    "green": ("UP", ("UP", "DOWN")),  # green over 128 leans to the image's top (OpenGL style) / bottom
    "size": (0, int),  # of the maps, a power of two; 0: like the images, BAKE: like the base image
    "specular_scale": (1.0, float),  # times Specular IOR Level
    "node_texture": (True, bool),  # texture name from the image, as the .bin export's option
    # flags that work without HWTL, written for every material of the call
    "alpha": ("AUTO", ("AUTO", "OPAQUE", "ALPHA_KEY", "FULL_ALPHA")),
    "uv_clamp": (False, bool),
    "no_mipmap": (False, bool),
    "ani_rate": (0, int),  # ms per frame, 0: not written
    "ani_mode": ("AUTO", ("AUTO", "WRAP", "PINGPONG", "WRAP REVERSE")),
    "tile_factor": (1, int),  # 1: not written
}
# State of a planned file. write() writes NEW and OURS; FOREIGN only if named, with a backup
NEW, IDENTICAL, OURS, FOREIGN = "NEW", "IDENTICAL", "OURS", "FOREIGN"
MARK = "dark_bin sha256 "  # + checksum of the rest of the file


class Unusable(Exception):
    """This material gives no file; the text says why."""


# --- names ------------------------------------------------------------------------------------

def base_name(m, options):
    """The texture's base name as the .bin holds it (cut to its 16 bytes), without extension."""
    name = export_bin.material_ir(m, options)["name"]
    return os.path.splitext(writer.encode_names([name], 16)[0].rstrip(b"\0").decode("ascii"))[0]


def resource_folder(directory):
    """The game's path of the output folder: from `obj` on, else obj/txt16 (obj/txt for a txt)."""
    parts = [p for p in re.split(r"[\\/]+", directory.lower()) if p]
    if "obj" in parts:
        return "/".join(parts[len(parts) - 1 - parts[::-1].index("obj"):])
    return "obj/txt" if parts and parts[-1] == "txt" else DEFAULT_FOLDER


def checksum(data):
    return hashlib.sha256(data).hexdigest()[:16]


def is_ours(name, data):
    """Did we write this file, and is it unchanged since? Line ends do not count in a .mtl."""
    if name.lower().endswith(".mtl"):
        head, _, body = data.replace(b"\r\n", b"\n").partition(b"\n")
        return head == f"# {MARK}{checksum(body)}".encode()
    at = data.find(b"IDAT") - 4  # png() puts the mark right before the pixels
    return at > 0 and data[:at - 4].endswith((MARK + checksum(data[at:])).encode())


def state(directory, name, data):
    """(state, existing files that write() has to replace or rename for this one)."""
    base, ext = os.path.splitext(name.lower())
    # the game takes the first extension it finds: a wood_n.dds would hide our wood_n.png
    same = {base + e for e in (IMAGE_EXTS if ext != ".mtl" else (ext,))}
    old = sorted(f for f in os.listdir(directory) if f.lower() in same)
    if not old:
        return NEW, old
    if [f.lower() for f in old] != [name.lower()]:
        return FOREIGN, old
    with open(os.path.join(directory, old[0]), "rb") as f:
        there = f.read()
    return (IDENTICAL if there == data else OURS if is_ours(name, there) else FOREIGN), old


def back_up(path):
    n = 1
    while os.path.exists(f"{path}.bak{n}"):
        n += 1
    os.rename(path, f"{path}.bak{n}")
    return f"{os.path.basename(path)}.bak{n}"


# --- pixels -----------------------------------------------------------------------------------

def planes(image):
    """The R, G, B, A bytes of an image as stored in it (no colour conversion), bottom row first."""
    px = array("f", bytes(4 * len(image.pixels)))
    image.pixels.foreach_get(px)
    n = image.channels
    out = [bytes([0 if v <= 0.0 else 255 if v >= 1.0 else int(v * 255.0 + 0.5) for v in px[c::n]])
           for c in range(n)]
    return out if n >= 3 else [out[0]] * 3 + out[1:]


def grey(rgb):
    """Colour to value as Blender's sockets do (Rec.709 luminance)."""
    r, g, b = rgb[:3]
    if r == g == b:
        return r
    return bytes([int(0.2126 * x + 0.7152 * y + 0.0722 * z + 0.5) for x, y, z in zip(r, g, b)])


def png(width, height, channels):
    """PNG bytes of 3 or 4 planes (bottom row first). Not Image.save(): the bytes must arrive as they
    are, also the RGB where alpha is 0. A text chunk holds the mark for is_ours()."""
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
    mark = chunk(b"tEXt", b"Comment\0" + (MARK + checksum(pixels)).encode())
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", head) + mark + pixels


# --- reading a node tree ----------------------------------------------------------------------

def source(socket):
    """The output socket behind an input, None: a plain value. Looks through reroutes and the
    Emission > Shader to RGB pair that the importer builds (Cycles cannot evaluate it)."""
    while socket.is_linked:
        link = socket.links[0]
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

def copied_maps(linked, normal, base, size):
    """Maps from the images in the tree: ({input: plane}, normal planes or None, normal strength,
    size, notes). An input that cannot be copied is left out, with a note."""
    found, notes, strength = {}, [], 1.0
    todo = dict(linked, **({"Normal": normal} if normal else {}))
    for name, out in todo.items():
        try:
            if name != "Normal":
                found[name] = image_node(out, "sRGB" if name == "Emission Color" else "Non-Color", base)
                continue
            nm = out.node
            colour = source(nm.inputs["Color"]) if nm.bl_idname == "ShaderNodeNormalMap" else None
            if (colour is None or nm.mute or nm.space != "TANGENT" or nm.inputs["Strength"].is_linked):
                raise Unusable("not a tangent space Normal Map node with an image and a fixed"
                               " strength; needs BAKE")
            found[name] = image_node(colour, "Non-Color", base)
            strength = nm.inputs["Strength"].default_value
        except Unusable as e:
            notes.append(f"{name} left out: {e}")
    if not found:
        return {}, None, strength, size, notes
    if not size:  # both maps get the size of the largest image
        size = max((tuple(n.image.size) for n in found.values()), key=lambda s: s[0] * s[1])
    check_size(size)
    got = {}
    for name, node in found.items():
        image = node.image
        if tuple(image.size) == tuple(size):
            got[name] = planes(image)
        else:  # on a copy; the user's image keeps its size
            notes.append(f"{image.name} was scaled from {image.size[0]} x {image.size[1]}"
                         f" to {size[0]} x {size[1]}")
            copy = image.copy()
            try:
                copy.scale(*size)
                got[name] = planes(copy)
            finally:
                bpy.data.images.remove(copy)
    n = got.pop("Normal", None)
    if n and getattr(normal.node, "convention", "OPENGL") == "DIRECTX":  # Blender 5.x: per node
        n[1] = n[1].translate(FLIP)
    return ({k: bytes(map(max, *p[:3])) if k == "Emission Color" else grey(p) for k, p in got.items()},
            n and n[:3], strength, size, notes)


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


def baked_maps(m, linked, normal, size, plane_size):
    """({input: plane}, normal planes or None) by Cycles, on a flat square whose UV map is 0..1: a
    map belongs to the texture, which may tile or overlap on the object. Everything happens in a
    scene of its own with a copy of the material; the user's scene is not touched."""
    outs = list(linked.values()) + ([normal] if normal else [])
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
        for name in uv_layers(upstream(outs)) or ["UVMap"]:
            me.uv_layers.new(name=name).data.foreach_set("uv", (0, 0, 1, 0, 1, 1, 0, 1))
        ob = keep(bpy.data.objects, bpy.data.objects.new("dark_bin bake", me))
        scene.collection.objects.link(ob)
        mat = keep(bpy.data.materials, m.copy())
        me.materials.append(mat)
        nodes, links = mat.node_tree.nodes, mat.node_tree.links
        outs = {k: nodes[o.node.name].outputs[list(o.node.outputs).index(o)]
                for k, o in dict(linked, **({"Normal": normal} if normal else {})).items()}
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
        if normal:
            diffuse = nodes.new("ShaderNodeBsdfDiffuse")
            links.new(outs["Normal"], diffuse.inputs["Normal"])
            n = bake("NORMAL", "Non-Color", diffuse)
        return got, n
    except RuntimeError as e:  # the bake operator's own errors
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


def shader_lines(base, folder, values, got, has_normal, strength, glow, o):
    """The HWTL block. values: {input: number} of the inputs that are not linked. Such a number goes
    into the text with tex_factor 0; a mapped input is <scale> 1."""
    def num(v):
        return f"{round(v, 4):g}"
    out = []
    if has_normal:
        out += ["# green 255 = towards the " + ("top" if o["green"] == "UP" else "bottom") + " of the image",
                f"shader map normal {folder}/{base}_n", f"shader normal {num(strength)}"]
    if got:
        out.append(f"shader map specular {folder}/{base}_s")
    mapped = {k: k in got for k, _ in CHANNELS}
    known = {k: mapped[k] or k in values for k, _ in CHANNELS}
    metal = 1.0 if mapped["Metallic"] else values.get("Metallic", 0.0)
    if known["Specular IOR Level"]:
        scale = o["specular_scale"] * (1.0 if mapped["Specular IOR Level"] else values["Specular IOR Level"])
        out.append(f"shader specular {num(scale)} {mapped['Specular IOR Level']:d} {num(metal)}")
    if known["Roughness"]:
        out.append("shader gloss 1 1" if mapped["Roughness"] else
                   f"shader gloss {num(1.0 - values['Roughness'])} 0")
    if metal:
        out.append(f"shader environment {num(metal)} {mapped['Metallic']:d} 0 1")
    if mapped["Emission Color"]:  # a plain glow is already in the .bin
        out.append(f"shader illumination {num(glow)} 1")
    return out


def mtl_text(m, flags, shader):
    lines = [f"# {ascii(m.name)[1:-1]}: written by the Blender add-on dark_bin (experimental)", *flags]
    if shader:
        lines += [".ifdef HWTL", *shader, ".endif"]
    body = "\n".join(lines) + "\n"
    return f"# {MARK}{checksum(body.encode())}\n{body}"


# --- plan and write ---------------------------------------------------------------------------

@dataclass
class File:
    name: str
    data: bytes
    state: str  # NEW, IDENTICAL, OURS, FOREIGN
    old: list  # existing files in its way (itself, or the same texture with another extension)


@dataclass
class Texture:
    """The files of one texture name, the .mtl last. error: why there are none."""
    material: str
    base: str
    files: list = field(default_factory=list)
    notes: list = field(default_factory=list)
    error: str = ""


def make_files(m, base, folder, objs, o, notes):
    """{file name: bytes} of a material. Raises Unusable."""
    flags, shader, files = flag_lines(o), [], {}
    if o["maps"] != "FLAGS":
        bsdf = export_bin._surface_shader(m)
        if bsdf is None or bsdf.bl_idname != "ShaderNodeBsdfPrincipled":
            raise Unusable("no Principled BSDF")
        linked = {k: s for k, s in ((k, source(bsdf.inputs[k])) for k, _ in CHANNELS) if s}
        values = {k: bsdf.inputs[k].default_value for k, _ in CHANNELS[:3] if k not in linked}
        ir = export_bin.material_ir(m, o)
        glow = ir["emission"]
        if glow <= 0.0:
            linked.pop("Emission Color", None)
        normal = source(bsdf.inputs["Normal"])
        out = source(bsdf.inputs["Base Color"])
        tex = out.node if out and out.node.bl_idname == "ShaderNodeTexImage" and out.node.image else None
        size = (o["size"],) * 2 if o["size"] else None
        got, n, strength = {}, None, 1.0
        if o["maps"] == "IMAGES":
            got, n, strength, size, more = copied_maps(linked, normal, tex, size)
            notes += more
        elif linked or normal:
            size = size or (tuple(tex.image.size) if tex and tex.image.size[0] else (DEFAULT_SIZE,) * 2)
            check_size(size)
            got, n = baked_maps(m, linked, normal, size, uv_size(m, objs))
            notes += bake_notes(upstream([*linked.values(), *([normal] if normal else [])]))
        if n:
            if o["green"] == "DOWN":
                n[1] = n[1].translate(FLIP)
            files[base + "_n.png"] = png(*size, n)
            notes.append(f"green points {o['green'].lower()}. Which way the game needs is not tested")
            if all(c.count(128) == len(c) for c in n[:2]):
                notes.append("the normal map is flat everywhere. A Bump node's Distance of 0.001"
                             " (Blender's default) is often too small to show")
            if ir.get("bright"):
                notes.append("the material property bright writes its faces unlit: a normal map can"
                             " hardly show on them")
        if "Emission Color" in got:
            notes.append(f"the .bin makes the whole material glow by {min(glow, 1.0):g} as well. For a glow"
                         " only where the map has it, export the .bin without \"Use Emission\" (not tested)")
        if got:
            if "Roughness" in got:
                got["Roughness"] = got["Roughness"].translate(INVERT)
            white = b"\xff" * (size[0] * size[1])
            files[base + "_s.png"] = png(*size, [got.get(k, white) for k, _ in CHANNELS])
        shader = shader_lines(base, folder, values, got, bool(n), strength, glow, o)
    if not flags and not shader:
        raise Unusable("nothing to write: no flag is set and maps is FLAGS")
    files[base + ".mtl"] = mtl_text(m, flags, shader).encode("ascii")
    return files


def plan(directory, materials, objs=(), **options):
    """[Texture] for these materials: every file with its bytes and its state in `directory`. Writes
    nothing. objs: the objects that show the materials (BAKE takes the strength of bumps from their
    size). options: see OPTIONS. BAKE and large images take seconds: not for a dialog's draw()."""
    for k, v in options.items():
        allowed = OPTIONS[k][1] if k in OPTIONS else None
        if allowed is None or not (isinstance(v, allowed) if isinstance(allowed, type) else v in allowed):
            raise ValueError(f"option {k} = {v!r}")
    o = {**{k: default for k, (default, _) in OPTIONS.items()}, **options}
    names = {m: base_name(m, o) for m in bpy.data.materials if m in materials or m.users}
    out, done = [], {}
    for m in materials:
        base = names[m]
        t = Texture(m.name, base)
        out.append(t)
        try:
            if not base or re.search(r'[\\/:*?"<>|]', base):
                raise Unusable("its texture name cannot be a file name. Use plain letters and digits")
            if base.lower() in done:
                raise Unusable(f"material {done[base.lower()]} has the same texture name, and there is"
                               " one .mtl per texture")
            maps = {base.lower() + "_n", base.lower() + "_s"} if o["maps"] != "FLAGS" else set()
            taken = sorted(names[x] for x in names if names[x].lower() in maps)
            if taken:
                raise Unusable(f"its map would be named like the texture {', '.join(taken)} of another"
                               " material. Rename one of them")
            done[base.lower()] = m.name
            others = [x.name for x in names if x not in materials and names[x].lower() == base.lower()]
            if others:
                t.notes.append(f"the .mtl also applies to material {', '.join(others)} (same texture name)")
            if re.search(r"[^\w\-.]", base):
                t.notes.append("a space or special character in the texture name: not known whether a"
                               " .mtl can hold it")
            files = make_files(m, base, resource_folder(directory), objs, o, t.notes)
            t.files = [File(n, data, *state(directory, n, data)) for n, data in files.items()]
        except Unusable as e:
            t.error = str(e)
    return out


def write(directory, textures, backup=()):
    """Writes planned textures, file by file: NEW and OURS always. A FOREIGN file is kept, unless its
    name is in `backup`: then the old file is renamed to .bak1, .bak2 ... and the new one written.
    Looks at the folder again first, so a file edited since plan() is safe. Returns report lines."""
    lines = []
    for t in textures:
        if t.error:
            lines.append(f"warning: {t.material}: {t.error}")
        wrote, text = [], None
        for f in t.files:
            path = os.path.join(directory, f.name)
            now, old = state(directory, f.name, f.data)
            if now == IDENTICAL:
                lines.append(f"{f.name}: already up to date")
                continue
            if now == FOREIGN and f.name not in backup:
                lines.append(f"warning: {f.name}: not written, kept {', '.join(old)} (not ours, or edited)")
                if f.name.endswith(".mtl"):
                    with open(os.path.join(directory, old[0]), "rb") as h:
                        text = h.read().decode("latin-1").lower()
                continue
            if now == FOREIGN:
                lines += [f"{n}: renamed to {back_up(os.path.join(directory, n))}" for n in old]
            if now == OURS:
                with open(path + ".dark_bin_tmp", "wb") as h:
                    h.write(f.data)
                os.replace(path + ".dark_bin_tmp", path)
            else:
                with open(path, "xb") as h:  # x: never over a file
                    h.write(f.data)
            lines.append(f"{f.name}: written")
            wrote.append(f.name[:-4])
        lines += [f"warning: {t.base}.mtl: the kept file does not use the new map {n}"
                  for n in wrote if text is not None and n.lower() not in text]
    return lines
