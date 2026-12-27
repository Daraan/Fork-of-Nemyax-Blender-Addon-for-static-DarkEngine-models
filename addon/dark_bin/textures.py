"""Copies the textures of an exported model into the txt16 folder beside its .bin.

Never replaces a file: a texture that is in txt16 or txt already, with whatever extension, stays."""

import os
import re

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


def copy(file_path, materials, options):
    """[(level, sentence)] for the report: what was copied, what was there, what could not be copied."""
    pictures = {}  # texture name, as the .bin has it -> its image, None: no picture linked
    for m in materials:
        name = mf.texture_name(m, options)
        # without "Texture name from image" the linked picture still is the texture
        pictures[name] = pictures.get(name) or export_bin._base_image(m, {"node_texture": True})
    stems = mf.base_names(pictures)
    model_dir = os.path.dirname(os.path.abspath(file_path))
    where = material_import.folders(model_dir)  # txt16, txt
    target = next((f for f in where if f.lower().endswith("txt16")), os.path.join(model_dir, "txt16"))
    copied, there, nothing, problems, unsaved = [], [], [], [], []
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
            if data is None:
                nothing.append(name)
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
    if nothing:
        out.append(("INFO", f"Not copied, no picture file in Blender: {', '.join(nothing)}. The game needs"
                            " them in txt16 beside the .bin or in the mission's textures"))
    return out
