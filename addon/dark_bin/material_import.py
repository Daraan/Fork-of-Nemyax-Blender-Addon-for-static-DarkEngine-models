"""EXPERIMENTAL: reads NewDark material files (.mtl) and their maps into Blender materials.

import_bin.py calls load() and apply() for each texture of a .bin. The files may come from anybody, so
load() never raises for their content and only looks at files directly in the model's txt16 and txt folders.
Nothing is written. What Blender has no place for is kept in the material (KEPT, the exporter writes it
again) or named in the report. The nodes carry a mark (IMPORTED): material_files.packed() reads them back
and copies such maps instead of baking them. Reference: docs/dev/material-files.md.
"""

import math
import os
import re
import struct
from dataclasses import dataclass, field

import bpy
import numpy as np

from . import gifread
from . import material_files as mf

MAX_BYTES, MAX_LINES, MAX_INCLUDES, MAX_DEPTH = 256 * 1024, 5000, 32, 4
NUMBERS = {"normal": 1, "specular": 3, "gloss": 2, "environment": 4, "illumination": 2}  # `shader` lines we show
ALPHA = {"force_" + a.lower(): a for a in mf.OPTIONS["alpha"][1] if a != "AUTO"}
KEEP = {"uv_clamp", "no_mipmap", "ani_rate", "ani_mode", "tile_factor", "ani_frames", "force_ani_settings",
        "terrain_scale", "edge_padding", "force_local_pal", "legacy_chroma_key", "chroma_key_to_alpha",
        "shader height", "shader diffuse", "shader use_location_envtex"}
CONDITIONS = {"hwtl": True, "1": True, "0": False, "dx6": False}
GREEN = re.compile(r"# green 255 = towards the (top|bottom) of the image")  # material_files.shader_lines() writes it


class Unreadable(Exception):
    """The text says why."""


@dataclass
class Mtl:
    folder: str
    name: str
    shader: dict = field(default_factory=dict)  # parameter: numbers
    maps: dict = field(default_factory=dict)  # normal, specular: path as written
    kept: dict = field(default_factory=dict)  # parameter: line
    alpha: str = ""
    down: bool = None  # green of the normal map points down, None: the file does not say
    unused: list = field(default_factory=list)
    seen: dict = field(default_factory=dict)  # parameter: where it stands
    includes: int = 0
    room: int = MAX_BYTES  # left for this file and all that it includes


# --- files --------------------------------------------------------------------------------------

def folders(model_dir):
    """The txt16 and txt folders beside the model."""
    try:
        found = [f for f in os.listdir(model_dir) if f.lower() in ("txt16", "txt")]
    except OSError:
        return []
    return [os.path.join(model_dir, f) for f in sorted(found, key=str.lower, reverse=True)]


def find(where, stem, exts):
    """The first file in these folders with this name and one of these extensions. The name is only
    compared with the folder's list, never opened, so it cannot lead out of it; nor can a link."""
    for folder in where:
        try:
            names = {f.lower(): f for f in os.listdir(folder)}
        except OSError:
            continue
        for ext in exts:
            path = os.path.join(folder, names.get(stem.lower() + ext, "\0"))
            if "\0" not in path and os.path.isfile(path) and (
                    os.path.dirname(os.path.realpath(path)) == os.path.realpath(folder)):
                return path
    return None


def read_lines(mtl, name):
    try:
        with open(os.path.join(mtl.folder, name), "rb") as f:
            data = f.read(mtl.room + 1)
    except OSError as e:
        raise Unreadable(f"cannot be read: {mf.os_error(e)}") from e
    if len(data) > mtl.room:
        raise Unreadable(f"is larger than {MAX_BYTES // 1024} KB, alone or with the files before it")
    mtl.room -= len(data)
    if b"\0" in data:
        raise Unreadable("is not a text file")
    lines = re.split(r"\r\n|\r|\n", data.removeprefix(b"\xef\xbb\xbf").decode("latin-1"))
    if len(lines) > MAX_LINES:
        raise Unreadable(f"has more than {MAX_LINES} lines, so it is no material file")
    return lines


def side_lengths(path):
    """(width, height) from the header of a PNG, DDS, BMP or TGA, before Blender makes room for the pixels.
    Goes by the content, as Blender does. struct.error: none of these."""
    with open(path, "rb") as f:
        head = f.read(26)
    for magic, kind, at in ((b"\x89PNG\r\n\x1a\n", ">II", 16), (b"DDS ", "<II", 12), (b"BM", "<ii", 18)):
        if head.startswith(magic):
            if magic == b"BM" and head[14:18] == b"\x0c\0\0\0":
                kind = "<HH"  # the old OS/2 header has short numbers
            break
    else:
        # a TGA has no magic. Colour map, image type and depth must fit, so nothing else passes for one
        if not (path.lower().endswith(".tga") and len(head) >= 18 and head[1] in (0, 1)
                and head[2] in (1, 2, 3, 9, 10, 11) and head[16] in (8, 15, 16, 24, 32)):
            raise struct.error
        kind, at = "<HH", 12
    return tuple(map(abs, struct.unpack_from(kind, head, at)))


# --- the text -----------------------------------------------------------------------------------

def shown(text, size=60):
    """Foreign text for the report: printable ASCII, not long."""
    text = re.sub(r"[^ -~]", "?", text)
    return text if len(text) <= size else text[:size] + "..."


def number(word):
    ok = len(word) < 40 and re.fullmatch(r"[+-]?(\d+\.?\d*|\.\d+)(e[+-]?\d+)?", word, re.IGNORECASE | re.ASCII)
    value = float(word) if ok else math.nan
    return value if abs(value) <= 1e9 else None


def after_block(text, depth):
    """(what follows a render_pass { ... } in this line, open brackets)"""
    for i, c in enumerate(text):
        depth += (c == "{") - (c == "}")
        if c == "}" and depth <= 0:
            return text[i + 1:].strip(), 0
    return "", depth


def parse(mtl, name, depth=0):
    """Reads one file into `mtl`. `include` reads a file of the same folder at that place."""
    branches = []  # open .ifdef: is its branch used?
    block, start = 0, 0  # open brackets of a render_pass, None: its first one is still to come; its line
    for at, line in enumerate(read_lines(mtl, name), 1):
        line = line.strip()
        if line.startswith(("#", "//")):
            green = GREEN.match(line)
            if green and all(branches):
                mtl.down = green[1] == "bottom"
            continue
        text = line.split(";")[0].strip()
        if block or (block is None and text.startswith("{")):
            text, block = after_block(text, block or 0)
        elif text and not text.startswith("."):  # an .ifdef may stand between render_pass and its bracket
            block = 0
        while re.match(r"render_pass\b", text, re.IGNORECASE):
            mtl.unused.append(f"render_pass ({name} line {at})")
            start, bracket = at, text.split("//")[0].find("{")
            text, block = after_block(text[bracket:], 0) if bracket >= 0 else ("", None)
        words = text.split()
        if not words:
            continue

        def skip(why="", words=words, at=at):
            mtl.unused.append(f"{shown(' '.join(words))} ({name} line {at}{why})")
        key, rest = words[0].lower(), words[1:]
        if key in (".ifdef", ".ifndef"):
            value = CONDITIONS.get(rest[0].lower() if rest else "")
            if value is None:
                skip(", taken as not set")
            branches.append(bool(value) != (key == ".ifndef"))
        elif key == ".else":
            branches[-1:] = [not x for x in branches[-1:]]
        elif key == ".endif":
            branches[-1:] = []
        elif not all(branches):
            skip()
        elif key == "include":
            other = find([mtl.folder], rest[0].strip('"'), ("",)) if len(rest) == 1 else None
            if other is None or depth >= MAX_DEPTH or mtl.includes >= MAX_INCLUDES:
                skip(", no such file in its folder" if other is None else ", too many")
                continue
            mtl.includes += 1
            try:
                parse(mtl, os.path.basename(other), depth + 1)
            except Unreadable as e:
                skip(f", {e}")
        else:
            parameter(mtl, key, rest, words, skip)
    if block:
        mtl.unused.insert(0, f"everything after render_pass ({name} line {start}, its bracket is never closed)")


def parameter(mtl, key, rest, words, skip):
    def last(name):  # of two lines for the same thing the last one counts
        if name in mtl.seen:
            mtl.seen[name](", a later line counts")
        mtl.seen[name] = skip
    if key in ALPHA:
        if rest and number(rest[0]) == 0:
            skip()
        else:
            last("alpha")
            mtl.alpha = ALPHA[key]
        return
    if key == "shader" and rest:
        key, rest = f"shader {rest[0].lower()}", rest[1:]
        what = key[7:]
        if what == "map" and len(rest) > 1 and rest[0].lower() in ("normal", "specular"):
            last(f"map {rest[0].lower()}")
            mtl.maps[rest[0].lower()] = " ".join(rest[1:]).strip('"')
            return
        if what in NUMBERS:
            values = [number(x) for x in rest]
            if None in values or len(values) > NUMBERS[what]:
                skip()
            else:
                last(key)
                mtl.shader[what] = values + [0.0] * (NUMBERS[what] - len(values))  # 0: NewDark's default
            return
    if key in KEEP and len(rest) <= 4 and all(re.fullmatch(r"[\w.+\-]{1,20}", x, re.ASCII) for x in rest):
        last(key)
        mtl.kept[key] = " ".join(words)
    else:
        skip()


# --- Blender ------------------------------------------------------------------------------------

def load(model_dir, texture, image_path, lines):
    """The Mtl of a texture name, None: there is none, or it cannot be read (then `lines` says why).
    image_path: the texture's file; an .mtl in its folder comes first."""
    where = folders(model_dir)
    here = os.path.normcase(os.path.dirname(image_path)) if image_path else ""
    where.sort(key=lambda f: os.path.normcase(f) != here)
    path = find(where, os.path.splitext(texture)[0], (".mtl",))
    if path is None:
        return None
    mtl = Mtl(*os.path.split(path))
    try:
        parse(mtl, mtl.name)
    except Unreadable as e:
        report(lines, mtl, str(e) + ". Not used")
        return None
    return mtl


def report(lines, mtl, text):
    line = f"Material file {mtl.name}: {text}"
    if line not in lines:  # two materials with one texture
        lines.append(line)


# image properties of an imported GIF: its file; the packed pixels as read; the time of a .gif.png that was there
GIF, GIF_PACKED, GIF_PNG = mf.GIF, "dark_gif_packed", "dark_gif_png"


def _png_time(path):
    return os.path.getmtime(path) if os.path.isfile(path) else 0.0


def gif_edit(img):
    """Where newer pixels than the GIF's are: "packed" (Image > Save packs them), "file" (the .gif.png was
    written, which leaves the packed pixels as they were), "": nowhere."""
    if img.packed_file and mf.checksum(bytes(img.packed_file.data)) != img[GIF_PACKED]:
        return "packed"
    png = bpy.path.abspath(img.filepath, library=img.library)
    return "file" if os.path.isfile(png) and _png_time(png) != img[GIF_PNG] else ""


def gif_note(path):
    """The report line of a GIF that was read."""
    name = os.path.basename(path)
    there = (f". A {name}.png is there already: it was not loaded, and saving the picture replaces it"
             if os.path.isfile(path + ".png") else "")
    return f"GIF {name}: Blender saves this picture as {name}.png, the GIF stays as it is{there}"


def gif_image(path, space="sRGB"):
    """An image of a GIF file, which Blender cannot read itself: the pixels are packed into the .blend. Its
    path is the GIF's with .png added, so that no save writes PNG data over the GIF. Raises gifread.Broken
    and OSError."""
    width, height, rgba = gifread.load(path)
    here = os.path.normcase(os.path.realpath(path))
    img = next((i for i in bpy.data.images if i.get(GIF) == here and i.packed_file and not i.library
                and i.colorspace_settings.name == space), None)
    if img and (img.is_dirty or gif_edit(img)):
        return img  # painted on since the import: the work stays
    if img is None or tuple(img.size) != (width, height):
        img = bpy.data.images.new(os.path.basename(path), width, height, alpha=True)
        img.colorspace_settings.name = space
    img.pixels.foreach_set(np.frombuffer(rgba, np.uint8).astype(np.float32) / 255)
    img.pack()
    img.filepath_raw = path + ".png"
    img[GIF], img[GIF_PACKED], img[GIF_PNG] = here, mf.checksum(bytes(img.packed_file.data)), _png_time(path + ".png")
    return img


def load_map(mtl, kind, lines):
    """The image of a map, None with a line in the report."""
    path = mtl.maps[kind].replace("\\", "/")
    folder, _, name = path.rpartition("/")
    stem, ext = os.path.splitext(name)
    stem = stem if ext.lower() in mf.IMAGE_EXTS else name
    folder = folder.rpartition("/")[2].lower()
    if folder not in ("txt16", "txt"):
        report(lines, mtl, f"{kind} map {shown(path)} is not in txt16 or txt. Not loaded")
        return None
    where = sorted(folders(os.path.dirname(mtl.folder)), key=lambda f: os.path.basename(f).lower() != folder)
    file = find(where, stem, mf.IMAGE_EXTS)
    if file is None:
        report(lines, mtl, f"{kind} map {shown(path)}: no such file")
        return None
    here = os.path.normcase(os.path.realpath(file))
    img = next((i for i in bpy.data.images if i.source == 'FILE' and i.colorspace_settings.name == "Non-Color"
                and i.alpha_mode == 'CHANNEL_PACKED' and not i.is_dirty and not i.packed_file and not i.library
                and mf.file_of(i) == here), None)
    try:
        if file.lower().endswith(".gif"):
            img = gif_image(file, "Non-Color")  # it checks the size itself
            lines.append(gif_note(file))
        elif max(side_lengths(file)) > mf.MAX_SIZE:
            report(lines, mtl, f"{kind} map {os.path.basename(file)} is larger than {mf.MAX_SIZE} pixels. Not loaded")
            return None
        elif img:
            img.reload()  # the file may be another one than at the last import
        else:
            img = bpy.data.images.load(file)
    except (OSError, struct.error, RuntimeError, gifread.Broken):
        img = None
    if img:
        img.colorspace_settings.name = "Non-Color"
        img.alpha_mode = 'CHANNEL_PACKED'  # alpha is a value of its own, it must not darken the others
        img[mf.IMPORTED] = True
        img.use_fake_user = True  # used_files() protects its file from our export, also if no node shows it any more
        if img.size[0]:
            return img
        if img.users <= 1:  # only the fake one
            bpy.data.images.remove(img)
    report(lines, mtl, f"Blender cannot read the {kind} map {os.path.basename(file)}")
    return None


def apply(mat, mtl, texture, bin_glow, lines):
    """Sets a new material of the importer to what the .mtl says. texture: its Base Color node."""
    nodes, links = mat.node_tree.nodes, mat.node_tree.links
    bsdf = next(n for n in nodes if n.bl_idname == 'ShaderNodeBsdfPrincipled')
    say = lambda text: report(lines, mtl, text)  # noqa: E731
    mat[mf.IMPORTED] = True
    mat["dark_mtl_file"] = os.path.join(mtl.folder, mtl.name)  # material_builder.py offers to open it

    def node(kind, x, y, **values):
        n = nodes.new("ShaderNode" + kind)
        n.location, n[mf.IMPORTED] = (x, y), True
        for k, v in values.items():
            setattr(n, k, v)
        return n

    def math_node(operation, x, y, out, b, c=0.0):
        n = node("Math", x, y, operation=operation)
        links.new(out, n.inputs[0])
        n.inputs[1].default_value, n.inputs[2].default_value = b, c
        return n.outputs[0]

    if mtl.alpha:
        mat.dark_mtl_alpha = mtl.alpha
    loaded, mapped, stems, strength = [], {}, {}, 1.0
    if mtl.shader or mtl.maps:  # without a `shader` line the .mtl says nothing about these inputs
        lit = {k: mtl.shader.get(k, [0.0] * n) for k, n in NUMBERS.items()}
        metal, env = lit["specular"][2], lit["environment"]
        if "environment" not in mtl.shader:
            lit["environment"] = [metal, 0.0]
        elif abs(metal - env[0]) > 1e-4:
            say(f"metal {metal:g} and reflection {env[0]:g} differ. Blender has one value, Metallic: {env[0]:g} is used")
        if env[0] and tuple(env[2:]) != (0.0, 1.0):
            say(f"shader environment: incidence {env[2]:g} and blur {env[3]:g} are not used. An export writes 0 and 1")
        for k in ("specular", "gloss", "environment", "illumination"):
            most = 1.0 if k == "gloss" else math.inf
            if not 0.0 <= lit[k][1] <= 1.0 or not 0.0 <= lit[k][0] <= most:
                say(f"shader {k} {lit[k][0]:g} {lit[k][1]:g} is outside the usual range. The nearest usual value is used")
                lit[k][:2] = min(most, max(0.0, lit[k][0])), min(1.0, max(0.0, lit[k][1]))
        used = [k for _, k in mf.CHANNELS if lit[k][1] > 0.0 and (k != "illumination" or lit[k][0] > 0.0)]
        image = load_map(mtl, "specular", lines) if used and "specular" in mtl.maps else None
        if used and image is None:
            say(f"{', '.join(used)}: only the numbers are used, there is no specular map")
        elif not used and "specular" in mtl.maps:
            say(f"specular map {shown(mtl.maps['specular'])}: no line uses it. Not loaded")
        used = used if image else []
        if used:
            loaded.append(f"specular map {image.name} ({', '.join(used)})")
            tex = node("TexImage", -1150, -250, image=image)
            if used != ["illumination"]:
                split = node("SeparateColor", -850, -250)
                links.new(tex.outputs["Color"], split.inputs[0])
        for i, (name, k) in enumerate(mf.CHANNELS):
            scale, factor = lit[k][:2]
            if k not in used:
                if k == "gloss":
                    scale = 1.0 - scale
                if k != "illumination":
                    bsdf.inputs[name].default_value = scale
                elif k in mtl.shader:
                    mtl.kept["shader illumination"] = "shader illumination " + " ".join(f"{x:g}" for x in lit[k])
                continue
            mapped[name] = scale if k != "illumination" else 1.0, factor
            out = split.outputs[i] if i < 3 else tex.outputs["Alpha"]
            slope, start = (factor, 1.0 - factor) if k == "illumination" else (scale * factor, scale * (1.0 - factor))
            if k == "gloss":
                slope, start = -slope, 1.0 - start
            if (slope, start) != (1.0, 0.0):
                out = math_node('MULTIPLY_ADD', -650, -150 - 180 * i, out, slope, start)
            if k == "illumination":
                mix = node("Mix", -250, -700, data_type='RGBA', blend_type='MULTIPLY')
                mix.inputs[0].default_value = 1.0
                links.new(texture.outputs["Color"], mix.inputs[6])
                links.new(math_node('POWER', -450, -750, out, mf.GAMMA), mix.inputs[7])
                out = mix.outputs[2]
                for old in [n for n in nodes if n.bl_idname in ('ShaderNodeEmission', 'ShaderNodeShaderToRGB')]:
                    nodes.remove(old)  # the plain glow of make_material()
                strong = bsdf.inputs["Emission Strength"]
                # an .mtl has four digits, a .bin more. The .bin's number serves both if it gives the same line
                strong.default_value = bin_glow if f"{bin_glow:.4f}" == f"{scale:.4f}" else scale
                if min(1.0, strong.default_value) != bin_glow:
                    mat["ILLUM"] = bin_glow
                    say(f"the .bin itself glows by {bin_glow:g}. The material property ILLUM keeps that for an export")
            links.new(out, bsdf.inputs[name])
        image = load_map(mtl, "normal", lines) if "normal" in mtl.maps else None
        if image:
            loaded.append(f"normal map {image.name}")
            nm = node("NormalMap", -200, -450)
            nm.inputs["Strength"].default_value = strength = lit["normal"][0]
            stems["normal"] = ""
            if "normal" not in mtl.shader:
                say("there is no line shader normal. NewDark's default is 0, so the normal map does not show")
            out = node("TexImage", -1150, -800, image=image).outputs["Color"]
            if mtl.down is None:
                say("it does not say which way green points in the normal map. Taken as up. If bumps look like"
                    " dents, green points down")
            elif mtl.down and hasattr(nm, "convention"):
                nm.convention = 'DIRECTX'
            elif mtl.down:
                split, turned = node("SeparateColor", -850, -900), node("CombineColor", -450, -900)
                links.new(out, split.inputs[0])
                for c in (0, 2):
                    links.new(split.outputs[c], turned.inputs[c])
                links.new(math_node('MULTIPLY_ADD', -650, -1000, split.outputs[1], -1.0, 1.0), turned.inputs[1])
                out = turned.outputs[0]
            links.new(out, nm.inputs["Color"])
            links.new(nm.outputs[0], bsdf.inputs["Normal"])
        elif lit["normal"][0]:
            mtl.unused.append(f"shader normal {lit['normal'][0]:g} (there is no normal map)")
    if mapped:
        stems["specular"] = ""
    ours = mf.shader_lines(stems, "", {k: bsdf.inputs[k].default_value for k, _ in mf.CHANNELS[:3] if k not in mapped}, mapped,
                           strength, 1.0, {k: default for k, (default, _) in mf.OPTIONS.items()})
    absent = [x for x in ours if x.startswith("shader ") and x.split()[1] not in ("map", *mtl.shader)]
    if absent:
        mat[mf.ABSENT] = "; ".join(absent if mtl.shader or mtl.maps else ["all", *absent])
    say(", ".join(loaded + [f"alpha setting {mtl.alpha}"] * bool(mtl.alpha)) or "read, no maps")
    if mtl.kept:
        mat[mf.KEPT] = "; ".join(mtl.kept.values())
        say(f"kept for an export, not shown in Blender: {mat[mf.KEPT]}")
    if mtl.unused:
        more = len(mtl.unused) - 8
        say("not used, and an export does not write it: " + "; ".join(mtl.unused[:8])
            + (f"; and {more} more, see the system console" if more > 0 else ""))
        for x in mtl.unused[8:500]:
            print(f"[dark_bin] Material file {mtl.name}: not used: {x}")


def look(mat):
    """Everything apply() sets, to compare two materials."""
    bsdf = next(n for n in mat.node_tree.nodes if n.bl_idname == 'ShaderNodeBsdfPrincipled')
    seen, found = {}, [mat.dark_mtl_alpha, *map(mat.get, (mf.KEPT, mf.ABSENT, "ILLUM"))]
    for name in (*(k for k, _ in mf.CHANNELS), "Normal", "Emission Strength"):
        out = mf.source(bsdf.inputs[name])
        found.append(mf.signature(out, seen) if out else mf.plain(bsdf.inputs[name].default_value))
    return found
