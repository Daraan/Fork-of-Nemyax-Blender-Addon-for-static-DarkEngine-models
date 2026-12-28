"""EXPERIMENTAL: the .mtl of a material as a Blender Text, and its way to and from files. No panel, no operators.

A material with a text (Material.dark_mtl_text) owns its .mtl: the text decides, the nodes only give the maps it names.
What a line means comes from darkbsp.mtl, the same rules as in Viewer2. A file that is written from a text says so in its
header, and no export from nodes replaces it without a question. The panel is material_builder.py, the picture in the
viewport material_preview.py. Reference: docs/dev/material-files.md.
"""

import os
import re

import bpy

from . import export_bin
from . import material_files as mf
from . import material_import as mi

MAX_BYTES, MAX_LINES = 256 * 1024, 2000  # of a file that is opened
# custom properties of a text: the file it was opened from or saved to; the checksum of the bytes it had then; its line
# ends are CRLF; {name in the .mtl, lower case: file} of pictures that were picked and are not beside the .mtl yet
FILE, DISK, CRLF, PICTURES = "dark_mtl_file", "dark_mtl_disk", "dark_mtl_crlf", "dark_mtl_pictures"
WROTE = {}  # text name: checksums of all files written from it in this session. An undo takes back DISK, not a file
NO_CORE = "the material builder needs the darkbsp core, which is missing"
SAME_IMAGE = {"node_texture": True}  # the texture's name comes from the Base Color image, as by default
HEADER = re.compile(rf"# {mf.MARK}[0-9a-f]{{16}}\n(#[^\n]*(?:{re.escape(mf.WRITTEN)}|{re.escape(mf.BUILT)})[^\n]*\n)?")


class Refused(Exception):
    """This file cannot be opened; the text says why."""


def rules():
    """The module darkbsp.mtl, None without the native core."""
    try:
        from darkbsp import mtl
    except ImportError:
        return None
    return mtl


def of(m):
    """The text that owns this material's .mtl, or None."""
    return getattr(m, "dark_mtl_text", None)


# --- text and file ------------------------------------------------------------------------------

def body(text):
    """What the user wrote: LF, no header, a line end at the end."""
    s = HEADER.sub("", text.as_string().replace("\r\n", "\n"), count=1)
    return s if not s or s.endswith("\n") else s + "\n"


def with_header(s, m, base):
    s = f"# {mf.label(m.name)}{mf.BUILT}{mf.FOR}{base}\n{s}"
    return f"# {mf.MARK}{mf.checksum(s.encode())}\n{s}"


def read_file(path):
    """(text with LF and without our header, bytes) of a .mtl. Raises Refused."""
    name = os.path.basename(path)
    try:
        with open(path, "rb") as f:
            data = f.read(MAX_BYTES + 1)
    except OSError as e:
        raise Refused(f"{name}: {mf.os_error(e)}") from e
    if len(data) > MAX_BYTES or data.count(b"\n") >= MAX_LINES:
        raise Refused(f"{name} is too long for the builder (more than {MAX_LINES} lines or {MAX_BYTES // 1024} KB)")
    try:
        s = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        s = "\0"
    if "\0" in s:
        raise Refused(f"{name} is not a UTF-8 text. Edit it in your own editor")
    return HEADER.sub("", s.replace("\r\n", "\n"), count=1), data


def new(name, s=""):
    text = bpy.data.texts.new(name)
    text.from_string(s)
    return text


def open_file(path):
    """A new text with the content of this file. Raises Refused."""
    s, data = read_file(path)
    text = new(os.path.basename(path), s)
    remember(text, path, data)
    return text


def remember(text, path, data):
    text[FILE], text[DISK] = os.path.abspath(path), mf.checksum(data)
    text[CRLF] = b"\r\n" in data


def known(text):
    """Checksums of the files that this text may replace without a question."""
    return {text.get(DISK, "")} | WROTE.get(text.name, set())


def written(name, path, data):
    """The file was written from the text `name`."""
    WROTE.setdefault(name, set()).add(mf.checksum(data))
    text = bpy.data.texts.get(name)
    if text and os.path.normcase(text.get(FILE, "")) == os.path.normcase(path):
        text[DISK] = mf.checksum(data)


def file_changed(text):
    """Somebody else wrote the text's file since we read or wrote it."""
    try:
        with open(text.get(FILE, ""), "rb") as f:
            data = f.read(MAX_BYTES + 1)
    except (OSError, ValueError):
        return False
    return mf.checksum(data) not in known(text)


# --- names and pictures -------------------------------------------------------------------------

def base_name(m):
    name = mf.texture_name(m, SAME_IMAGE)
    return mf.base_names([name])[name]


def home(m, text):
    """The folder of the .mtl: where the text was opened from or saved to, else that of the texture's picture. "": not known."""
    folder = os.path.dirname(text.get(FILE, "")) if text else ""
    if not os.path.isdir(folder):
        image = export_bin._base_image(m, SAME_IMAGE)
        folder = (os.path.dirname(mf.file_of(image)) if image and image.source == "FILE" and image.filepath
                  and not image.packed_file else "")
    return folder if os.path.isdir(folder) else ""


def split_word(word):
    """(folder, name without a picture's extension) of a picture as a .mtl names it."""
    folder, _, name = word.replace("\\", "/").rpartition("/")
    stem, ext = os.path.splitext(name)
    return folder.strip("/"), stem if ext.lower() in mf.IMAGE_EXTS else name


def own_name(m, text=None):
    """Folder and name of the texture, as a new line writes them."""
    folder = ""
    for line in text.as_string().split("\n") if text else ():
        words = line.split()
        if len(words) == 4 and [w.lower() for w in words[:2]] == ["shader", "map"] and words[2].lower() != "environment":
            folder = folder or split_word(words[3].strip('"'))[0]
    return f"{folder or mf.resource_folder(home(m, text))}/" + re.sub(r'[\s;"{}]', "_", base_name(m))


def picture(m, text, word):
    """The file of a picture that the .mtl names, None: not found. Names are only compared with the lists of folders."""
    folder, stem = split_word(word)
    picked = text.get(PICTURES, {}).get(stem.lower()) if text else None
    if picked and os.path.isfile(bpy.path.abspath(picked)):
        return bpy.path.abspath(picked)
    here = home(m, text)
    if not here or not stem:
        return None
    where = [here, *mi.folders(os.path.dirname(here))]
    up = here
    for _ in range(8 if re.fullmatch(r"[\w\- ]+(/[\w\- ]+)*", folder) else 0):  # obj/txt16, tex/envmaps ... of this game or mod
        up = os.path.dirname(up)
        if os.path.isdir(os.path.join(up, folder)):
            where.insert(0, os.path.join(up, folder))
            break
    return mi.find(where, stem, mf.IMAGE_EXTS)


def pick(m, text, path, cube=False):
    """How the .mtl names this file; it is copied beside the .mtl when that is written. Raises Refused."""
    path = os.path.abspath(bpy.path.abspath(path))
    name = os.path.basename(path)
    stem, ext = os.path.splitext(name)
    if not os.path.isfile(path):
        raise Refused(f"{name}: no such file")
    if ext.lower() not in mf.IMAGE_EXTS or cube and ext.lower() != ".dds":
        raise Refused(f"{name}: the game needs {'a cube map (.dds)' if cube else 'one of ' + ', '.join(mf.IMAGE_EXTS)}")
    if re.search(r'[\s;"{}]', stem) or len(stem) > 60:  # 63 letters are Blender's limit for the key in PICTURES
        raise Refused(f"{name}: a .mtl cannot name a file with spaces, ; {{ }}, \" or more than 60 letters")
    parts = path.replace("\\", "/").split("/")[:-1]
    if [p.lower() for p in parts[-2:]] == ["tex", "envmaps"]:
        return f"tex/envmaps/{stem}"  # used where it is
    word = own_name(m, text).rpartition("/")[0] + "/" + stem
    there = picture(m, text, word)
    if not there or os.path.normcase(there) != os.path.normcase(path):
        text[PICTURES] = {**dict(text.get(PICTURES, {})), stem.lower(): path}
    return word


def from_nodes_stems(m, base):
    """The maps that an export can make from this material's nodes."""
    shader = export_bin._surface_shader(m)
    if shader is None or shader.bl_idname != "ShaderNodeBsdfPrincipled":
        return set()
    has = {k for k in (*(k for k, _ in mf.CHANNELS), "Normal") if mf.source(shader.inputs[k])}
    return {f"{base}_{k}".lower() for k, given in (("n", "Normal" in has), ("s", has - {"Normal"})) if given}


# --- reading for the panel ----------------------------------------------------------------------

CACHE = {}  # what was read last: {(what, name): (key, result)}


def cached(slot, key, make):
    if CACHE.get(slot, (None,))[0] != key:
        if len(CACHE) > 200:
            CACHE.clear()
        CACHE[slot] = key, make()
    return CACHE[slot][1]


def lines(text):
    """The lines of a text without a look at files. Quick, for the controls."""
    s = text.as_string()
    return cached(("lines", text.name), s, lambda: rules().read(s)["lines"])


def read(m, text):
    """rules().read() with the files looked up, and "files": {word: path or None}, "checked": the folder is known,
    "base": the texture's name, "made": the maps that the nodes give."""
    s, here, base = text.as_string(), home(m, text), base_name(m)
    made = from_nodes_stems(m, base)
    picked = dict(text.get(PICTURES, {}))
    stamp = tuple(os.stat(d).st_mtime_ns for d in ([here, *mi.folders(os.path.dirname(here))] if here else ()) if os.path.isdir(d))

    def go():
        files = {}

        def found(name, kind):
            if kind == "include":
                return not here or included(here, name) is not None
            files[name] = picture(m, text, name)
            return not here or files[name] is not None or split_word(name)[1].lower() in made
        out = rules().read(s, lambda name: include(here, name), found)
        return {**out, "files": files, "checked": bool(here), "base": base, "made": made}
    return cached(("read", m.name), (s, here, base, tuple(sorted(made)), str(picked), stamp), go)


def included(folder, name):
    return mi.find([folder], name, ("",)) if folder else None


def include(folder, name):
    path = included(folder, name)
    if not path:
        return None
    try:
        with open(path, "rb") as f:
            return f.read(MAX_BYTES).decode("utf-8", "replace")
    except OSError:
        return None


# --- from nodes, and to files -------------------------------------------------------------------

def from_nodes(m):
    """The .mtl that an export would write from the nodes, without its header. Raises mf.Unusable."""
    o = {**{k: default for k, (default, _) in mf.OPTIONS.items()}, "alpha": m.dark_mtl_alpha, "maps": "BAKE"}
    args = m, base_name(m), home(m, None)
    try:
        try:
            r = mf.node_recipe(*args, o, [])
        except mf.Nothing:
            raise
        except mf.Unusable:  # no Cycles, or one input that only a bake needs
            r = mf.node_recipe(*args, {**o, "maps": "IMAGES"}, [])
    except mf.Nothing:
        return ""
    return HEADER.sub("", r.text, count=1)


def recipe(m, text, base, directory, o, notes):
    """The mf.Recipe of a material with a text: the text as it is, the maps it names from the nodes, picked pictures."""
    mtl = rules()
    if mtl is None:
        raise mf.Unusable(NO_CORE)
    s, r, trouble = body(text), mf.Recipe(), ""
    named = [k for k in "ns" if mtl.names(s, f"{base}_{k}")]
    if named and o["maps"] != "FLAGS":
        said = []
        try:
            r = mf.node_recipe(m, base, directory, {**o, **{k: mf.OPTIONS[k][0] for k in mf.FLAGS}}, said)
        except mf.Unusable as e:
            trouble = f" ({e})"
        for k, inputs in (("n", ["Normal"]), ("s", [k for k, _ in mf.CHANNELS])):
            if k not in named:
                r.whole.pop({"n": "normal", "s": "specular"}[k], None)
                for x in inputs:
                    r.inputs.pop(x, None)
                    r.packed.pop(x, None)
                said = [n for n in said if not n.startswith((f"{inputs[0]} left out", "Bump direction") if k == "n" else
                                                             tuple(f"{x} left out" for x in inputs))]
        r.maps = [f for f in r.maps if f[-5] in named]
        if not r.inputs and not r.packed:
            r.size = ()
        notes += said
    if any(f[-5] == "n" for f in r.maps):  # the comment that says which way green points must fit the new map
        s = mi.GREEN.sub("# green 255 = towards the " + ("top" if o["green"] == "UP" else "bottom") + " of the image", s)
    found = mtl.read(s)
    ours, here = {os.path.splitext(f)[0].lower() for f in r.maps}, mf.resource_folder(directory)
    for word, kind in pictures(mtl, found):
        folder, stem = split_word(word)
        if stem.lower() in ours:
            continue
        if kind == "include":
            path = None if included(directory, word) else included(home(m, text), word)
            missing = path is None and not included(directory, word)
            name = word
        elif folder and folder.lower() != here:
            if picture(m, text, word) is None:
                notes.append(f"the .mtl names {word}, which is in another folder. It must be there in the game")
            continue
        else:
            path = None if mi.find([directory], stem, mf.IMAGE_EXTS) else picture(m, text, word)
            missing = path is None and not mi.find([directory], stem, mf.IMAGE_EXTS)
            name = stem + os.path.splitext(path)[1].lower() if path else word
        if path:
            r.bring[name] = path
        elif missing:
            why = "" if stem.lower() not in from_nodes_stems(m, base) else trouble or mf.BAKE_IT * (o["maps"] != "BAKE")
            if not why and stem.lower() in from_nodes_stems(m, base_name(m)):  # another name than the text was built with
                why = '. The nodes give it only with "Texture name from image" on'
            notes.append(f"warning: the .mtl names {word}, which is not there{why}")
    if found["problems"]:
        notes.append(f"{len(found['problems'])} problem{'s' * (len(found['problems']) > 1)} in the .mtl text. See Material > Dark BIN")
    r.text, r.crlf, r.known, r.source = with_header(s, m, base), bool(text.get(CRLF)), known(text), text.name
    return r


def pictures(mtl, seen):
    """[(word, kind)] of the files that the lines of a .mtl name, each once."""
    out = {}
    for line in seen["lines"]:
        if line["param"] is None:
            continue
        for arg, at in zip(mtl.TABLE["params"][line["param"]]["args"], line["bound"]):
            if at is not None and arg["kind"] in ("picture", "cube", "pictures", "include"):
                for word in line["words"][at:] if arg["kind"] == "pictures" else line["words"][at:at + 1]:
                    if word and not word.startswith("$"):
                        out[word] = arg["kind"]
    return list(out.items())


def save(m, text, path):
    """Writes the text to this file, and the picked pictures beside it. An old file that is not this text's own becomes
    .bak1. Returns report lines as mf.write() does. Raises mf.Unusable, OSError."""
    directory, name = os.path.split(os.path.abspath(path))
    base, notes, out = os.path.splitext(name)[0], [], []
    options = {**{k: default for k, (default, _) in mf.OPTIONS.items()}, "maps": "FLAGS"}
    r = recipe(m, text, base, directory, options, notes)
    for n, source in r.bring.items():
        with open(source, "rb") as f:
            data = f.read()
        mf.put(directory, n, data, mf.NEW, [], out)
        out.append(f"{n}: written")
    data = r.data()
    now, _, old = mf.state(directory, name, base, mf.label(m.name), data, known=r.known)
    if now == mf.IDENTICAL:
        out.append(f"{name}: already up to date")
    else:
        mf.put(directory, name, data, now, old, out)
        out.append(f"{name}: written")
    text[FILE] = os.path.join(directory, name)  # not before: recipe() looks for pictures beside the old file
    written(text.name, text[FILE], data)
    made = from_nodes_stems(m, base)
    for n in notes:
        stem = next((s for s in made if f"/{s}," in n.lower()), None)
        out.append(f"note: {stem} comes from the nodes: File > Export > Dark Engine material files makes it" if stem else
                   n if n.startswith("warning: ") else f"note: {n}")
    return out


def write_beside(file_path, materials, options):
    """After a .bin export: the .mtl of each material that has a text, into txt16 beside the .bin, with the maps that
    are missing there and can be copied. Never bakes, never replaces a map. [(level, sentence)] for the report."""
    if not any(of(m) for m in materials):
        return []
    where = mi.folders(os.path.dirname(os.path.abspath(file_path)))
    target = next((f for f in where if f.lower().endswith("txt16")),
                  os.path.join(os.path.dirname(os.path.abspath(file_path)), "txt16"))
    built = {mf.key(m) for m in materials if of(m)}

    def plan(maps):
        p = mf.plan(target, materials, maps=maps, node_texture=options["node_texture"])
        p.textures = [t for t in p.textures if t.key in built]
        return p
    out, wrote, half = [], [], set()
    by_bake = ". File > Export > Dark Engine material files with Maps: Bake makes it"
    try:
        os.makedirs(target, exist_ok=True)
        p = plan("IMAGES")
        for t in p.textures:
            for n in t.notes:  # half a map would look finished to the next export
                k = "_n" if n.startswith("Normal") else "_s"
                if mf.BAKE_IT in n and any(f.name == f"{t.base}{k}.png" and f.state == mf.NEW for f in t.files):
                    half.add(f"{t.base}{k}.png")
                    out.append(("WARNING", f"Material file of {t.material}: map {t.base}{k} not made: {n.replace(mf.BAKE_IT, by_bake)}"))
        if not any(f.state == mf.NEW and f.name in (t.base + "_n.png", t.base + "_s.png")
                          for t in p.textures for f in t.files):
            p = plan("FLAGS")  # no new map that can be copied: no need to read pixels
        for _ in mf.make(p):
            pass
    except OSError as e:
        return [("WARNING", f"Built .mtl files not written: {mf.os_error(e)}")]
    for t in p.textures:  # a map that is there may be a bake, which is better than a copy
        t.files = [f for f in t.files if f.name.endswith(".mtl") or f.state == mf.NEW and f.name not in half]
    how = ". To replace it: File > Export > Dark Engine material files"
    for line in mf.write(p):
        if line.startswith(("error: ", "warning: ")):
            out.append(("WARNING", "Material file: " + line.partition(": ")[2] + how * (": not written, kept" in line)))
        elif ": written" in line:
            wrote.append(line.split(": written")[0])
    out += [("WARNING", f"Material file of {t.material}: {n.removeprefix('warning: ').replace(mf.BAKE_IT, by_bake)}")
            for t in p.textures for n in t.notes if n.startswith("warning: ")]
    if wrote:
        out.append(("INFO", f"Built material files written to {os.path.basename(target)}: {', '.join(wrote)}"))
    return out
