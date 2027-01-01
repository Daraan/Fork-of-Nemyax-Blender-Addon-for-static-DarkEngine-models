"""Copies the textures of an exported model into the txt16 folder beside its .bin.

Never replaces a file: a texture that is in txt16 or txt already, with whatever extension, stays."""

import os
import re
import struct

import bpy

from . import export_bin, material_import
from . import material_files as mf

MAGIC = ((b"\x89PNG", ".png"), (b"GIF8", ".gif"), (b"DDS ", ".dds"), (b"BM", ".bmp"))  # of a packed picture
FILE_NAME = re.compile(r'[^<>:"/\\|?*\x00-\x1f]+')


class NotCopied(Exception):
    """The text says why."""


def source(img):
    """(bytes, extension) of the picture as the game would read it."""
    path = bpy.path.abspath(img.filepath, library=img.library) if img.filepath else ""
    gif = img.get(material_import.GIF)
    if gif and img.packed_file and os.path.normcase(os.path.realpath(path)) == os.path.normcase(gif + ".png"):
        edit = material_import.gif_edit(img)  # an imported GIF: its own file, unless it was painted on
        if edit != "file":
            path = gif if not edit and os.path.isfile(gif) else ""  # "": the packed pixels
    if os.path.isfile(path):
        ext = os.path.splitext(path)[1].lower()
        if ext not in mf.IMAGE_EXTS:
            raise NotCopied(f"the game cannot read {ext or 'such'} files, save it as PNG")
        with open(path, "rb") as f:
            return f.read(), ext
    if img.packed_file:
        data = bytes(img.packed_file.data)
        for magic, ext in MAGIC:
            if data.startswith(magic):
                return data, ext
        raise NotCopied("the game cannot read the format of the packed picture, save it as PNG")
    return None, ""


def _pictures(materials, options):
    """({texture name, as the .bin has it: its image, None: no picture linked}, {name: file name without extension},
    the folders the game looks in: txt16, txt)"""
    pictures = {}  # texture name, as the .bin has it -> its image, None: no picture linked
    for m in materials:
        name = mf.texture_name(m, options)
        # without "Texture name from image" the linked picture still is the texture
        pictures[name] = pictures.get(name) or export_bin._base_image(m, {"node_texture": True})
    return pictures, mf.base_names(pictures)


def compressed_without_mips(head):
    """True for a DXT .dds without mip levels. head: the first 128 bytes of a picture file."""
    if len(head) < 128 or head[:4] != b"DDS " or head[84:87] != b"DXT":
        return False
    height, width = struct.unpack_from("<2I", head, 12)
    return struct.unpack_from("<I", head, 28)[0] <= 1 and max(width, height) > 1


def file_warnings(file_path, materials, options):
    """What the game will miss among the textures, looked at where it looks: beside the .bin, else the picture in
    Blender. A name with neither has no texture (a material named after a texture that is there is fine). A DXT
    .dds without mip levels gets none from the game (NewDark's modders_notes.txt)."""
    pictures, stems = _pictures(materials, options)
    where = material_import.folders(os.path.dirname(os.path.abspath(file_path)))
    out, missing = [], []
    for name, img in pictures.items():
        try:
            found = material_import.find(where, stems[name], mf.IMAGE_EXTS)
            if found:
                with open(found, "rb") as f:
                    head = f.read(128)
            else:
                data = source(img)[0] if img else None
                if not data:
                    missing.append(name)
                    continue
                head = data[:128]
        except (NotCopied, OSError):  # copy() says so
            continue
        if compressed_without_mips(head):
            out.append(f"Texture {name} is a DXT .dds without mip levels: the game makes none, so it will look grainy"
                       " and shimmer at a distance. Save it with mipmaps")
    if missing:
        # the common way to get here with a picture: a node between it and the shader
        behind = [m.name for m in materials
                  if mf.texture_name(m, options) in missing and m.node_tree
                  and not export_bin._base_image(m, {"node_texture": True})
                  and any(n.type == 'TEX_IMAGE' and n.image for n in m.node_tree.nodes)]
        out.insert(0, f"No texture file for {', '.join(missing)}: there is no picture in Blender to copy, and txt16 and"
                   " txt beside the .bin have none. The game needs a picture of that name there, or in the mission's"
                   " obj/txt16" + (f". {', '.join(behind)}: the picture is not plugged straight into Base Color of the"
                                   " Principled BSDF" if behind else ""))
    return out


def copy(file_path, materials, options):
    """[(level, sentence)] for the report: what was copied, what was there, what could not be copied."""
    pictures, stems = _pictures(materials, options)
    model_dir = os.path.dirname(os.path.abspath(file_path))
    where = material_import.folders(model_dir)  # txt16, txt
    target = next((f for f in where if f.lower().endswith("txt16")), os.path.join(model_dir, "txt16"))
    copied, there, problems, unsaved = [], [], [], []
    for name, img in pictures.items():
        stem = stems[name]
        try:
            if not FILE_NAME.fullmatch(stem) or not stem.strip(".") or export_bin.DEVICES.fullmatch(stem):
                raise NotCopied("its name cannot be a file name")
            found = material_import.find(where, stem, mf.IMAGE_EXTS)
            if found:
                there.append(os.path.basename(found))
                continue
            data, ext = source(img) if img else (None, "")
            if data is None:  # file_warnings() says so
                continue
            dest = os.path.join(target, stem + ext)
            os.makedirs(target, exist_ok=True)
            f = open(dest, "xb")  # never over a file, also not one that has just appeared
            try:
                with f:
                    f.write(data)
            except OSError:  # also from closing, where a small file is written: half a file would stay for good
                os.remove(dest)
                raise
            copied.append(stem + ext)
            if img.is_dirty:
                unsaved.append(name)
        except NotCopied as e:
            problems.append(f"Texture {name} not copied: {e}")
        except OSError as e:
            problems.append(f"Texture {name} not copied: {e.strerror or e}")
    out = [("WARNING", p) for p in problems]
    if unsaved:
        out.append(("WARNING", f"Unsaved paint changes are not in the copy of {', '.join(unsaved)}: save the image"))
    if copied:
        out.append(("INFO", f"Textures copied to txt16: {', '.join(copied)}"))
    if there:
        out.append(("INFO", f"Textures already there, not replaced: {', '.join(there)}"))
    return out
