"""EXPERIMENTAL: the material builder: builds a NewDark .mtl in Material Properties > Dark BIN and in the Shader Editor.

The controls are properties of the text (Text.dark_mtl), made from the table of darkbsp.mtl, the same as in Viewer2. They
hold no value of their own: get reads a word of the text, set writes it, so typing in the Text Editor and the controls
never disagree. Reference: docs/dev/material-files.md.
"""

import os
import re
import struct
import textwrap
import uuid

import bpy
import bpy.utils.previews
import numpy as np
from bpy.props import (BoolProperty, EnumProperty, FloatProperty, FloatVectorProperty, IntProperty, PointerProperty,
                       StringProperty)
from bpy_extras.io_utils import ExportHelper, ImportHelper

from . import gifread
from . import material_files as mf
from . import material_import as mi
from . import material_preview as preview
from . import material_text as mt

ROWS = 400  # lines with controls. shortcut: each one is a registered property; longer files are for the Text Editor
FROM_FILE = "dark_mtl_file"  # custom property of a material: the .mtl it was imported with
PARTS = (("ALL", "All", "Read by every renderer"),
         ("HWTL", "HWTL", "Only the new renderer of NewDark (inside .ifdef HWTL)"),
         ("OTHER", "Without HWTL", "Only the older renderers (.else of .ifdef HWTL). The preview shows what they read"))
FILES = ("picture", "cube", "include")
BAD = re.compile(r'[\s;"{}]')
# what material_preview.py shows
SHOWN = {"include", "tile_factor", "force_opaque", "force_alpha_key", "uv_clamp", "env_map", "illum_map", "shader map normal",
         "shader normal", "shader map specular", "shader specular", "shader gloss", "shader environment", "shader illumination",
         "shader diffuse"}
CHANNELS = {"shader map normal": ((None, "RGB normal"), (3, "A height")),
            "shader map specular": ((0, "R strength"), (1, "G gloss"), (2, "B reflect"), (3, "A glow"))}
TITLES = {"texture {": "texture { list }", "texture *": "texture (numbered)", "texture *_": "texture (numbered with _)"}
SAID = {}  # text name: why the last input did not count
THUMBS = None  # small pictures: the collection of bpy.utils.previews
ASKED, WAITING = set(), {}  # names of pictures a panel wanted; {name: (file, channel)} not read yet
SMALL = 128
WIDE = 340  # from this panel width on, two numbers fit beside each other with their names


def table():
    rules = mt.rules()
    return rules.TABLE["params"] if rules else []


def active(context):
    """The material that the panel shows or a dropped file is for."""
    space = context.space_data
    if getattr(space, "type", "") == "NODE_EDITOR" and isinstance(space.id, bpy.types.Material):
        return space.id
    return getattr(context, "material", None) or (context.object.active_material if context.object else None)


def user_of(text):
    """A material with this text: it gives new lines their names."""
    now = active(bpy.context)
    return now if now and mt.of(now) == text else next((m for m in bpy.data.materials if mt.of(m) == text), None)


def change(text, s):
    SAID.pop(text.name, None)
    if s != text.as_string():
        text.from_string(s)
        preview.changed(text)


# --- the controls -------------------------------------------------------------------------------

def here(self):
    """(text, number of the line, what the rules say of it) of a control."""
    text, i = self.id_data, int(self.path_from_id().rpartition(".l")[2])
    lines = mt.lines(text)
    return text, i, lines[i] if i < len(lines) else None


def word(line, p, k):
    at = line["bound"][k] if line and line["param"] == p and k < len(line["bound"]) else None
    return line["words"][at] if at is not None else None


def write(self, k, value):
    text, i, line = here(self)
    if line and line["param"] is not None:
        m = user_of(text)
        name = mt.own_name(m, text) if m else "obj/txt16/texture"
        change(text, mt.rules().set_word(text.as_string(), i, k, value, name))


def number(value, whole):
    """As the file has it: four digits, no float noise."""
    return str(int(value)) if whole else f"{round(value, 4) + 0.0:.4f}".rstrip("0").rstrip(".")


def fits(w, arg):
    """Whether the control can show this word."""
    v = mi.number(w)
    return v is not None and (not arg["int"] or v == int(v))


def control(p, k, param, arg):
    """The property of one argument."""
    kind = arg["kind"]
    about = param["help"].replace("{n}", "name") + (f" {param['note']}" if param["note"] else "")
    about = about.rstrip(".")
    label = arg["name"][:1].upper() + arg["name"][1:]

    def get_word(self):
        return word(here(self)[2], p, k)
    if kind == "number":
        whole = arg["int"]

        def get(self):
            v = mi.number(get_word(self) or "") or 0.0
            return max(-2**31, min(2**31 - 1, int(v))) if whole else v

        def set(self, value):
            if number(value, whole) != number(get(self), whole):
                write(self, k, number(value, whole))
        if whole:
            return IntProperty(name=label, description=about, soft_min=int(arg["low"]), soft_max=int(arg["high"]), get=get, set=set)
        return FloatProperty(name=label, description=about, soft_min=arg["low"], soft_max=arg["high"],
                             step=max(1, min(100, round(arg["step"] * 20))), precision=3, get=get, set=set)
    if kind in ("flag", "star"):
        return BoolProperty(
            name="On" if kind == "flag" else "Mission's map first (*)",
            description=about + (". Off writes 0" if kind == "flag" else ". Writes *: a map the mission defines goes before the picture"),
            get=lambda self: get_word(self) != "0" if kind == "flag" else get_word(self) is not None,
            set=lambda self, v: write(self, k, ("1" if v else "0") if kind == "flag" else "*" if v else None))
    if kind == "word":
        words = arg["words"]

        def get(self):
            w = (get_word(self) or "").upper()
            return words.index(w) if w in words else len(words)
        return EnumProperty(name=label, description=about, items=[*((w, w, "") for w in words), ("?", "(other)", "A word the documents do not know")],
                            get=get, set=lambda self, v: write(self, k, words[v]) if v < len(words) else None)
    if kind == "words":
        words = arg["words"]

        def given(self):
            line = here(self)[2]
            return line["words"] if line and line["param"] == p else []

        def set(self, value):
            text, i, line = here(self)
            if line and line["param"] == p:
                keep = [w for w in line["words"] if w.upper() not in words or value >> words.index(w.upper()) & 1]
                keep += [w for n, w in enumerate(words) if value >> n & 1 and w not in map(str.upper, keep)]
                change(text, mt.rules().set_args(text.as_string(), i, keep))
        return EnumProperty(name=label, description=about, items=[(w, w, "", 1 << n) for n, w in enumerate(words)], options={'ENUM_FLAG'},
                            get=lambda self: sum(1 << words.index(w) for w in {x.upper() for x in given(self)} if w in words), set=set)

    def get(self):
        line = here(self)[2]
        return " ".join(line["words"]) if kind == "pictures" and line and line["param"] == p else get_word(self) or ""

    def set(self, value):
        text, i, line = here(self)
        m = user_of(text)
        if kind == "pictures":
            words = [re.sub(r'[;"{}]', "_", w) for w in value.split()]
            if words and line:
                change(text, mt.rules().set_args(text.as_string(), i, words))
            return
        image = bpy.data.images.get(value)
        try:
            if image and m and kind != "include":  # chosen from the list of images
                if image.packed_file or not image.filepath:
                    raise mt.Refused(f"{value} has no file. Save the image first")
                value = mt.pick(m, text, bpy.path.abspath(image.filepath, library=image.library), kind == "cube")
        except mt.Refused as e:
            SAID[text.name] = str(e)
            return
        if value.strip():
            write(self, k, BAD.sub("_", value.strip()))
    return StringProperty(name=label, description=about + (". Type a name, or choose an image" if kind != "include" else ""),
                          get=get, set=set)


def colour(p, param, at):
    """A colour field for the arguments r, g, b."""
    high = param["args"][at]["high"]

    def get(self):
        line = here(self)[2]
        return [min(1.0, max(0.0, (mi.number(word(line, p, at + c) or "") or 0.0) / high)) for c in range(3)]

    def set(self, value):
        for c, v in enumerate(value):
            if abs(v - get(self)[c]) > 1e-4:
                write(self, at + c, number(round(v * high) if high > 1 else v, high > 1))
    return FloatVectorProperty(name="Colour", description=param["help"].rstrip("."), subtype='COLOR_GAMMA', size=3, min=0.0, max=1.0, get=get, set=set)


def first_of_colour(param):
    names = [a["name"] for a in param["args"]]
    return next((i for i in range(len(names)) if names[i:i + 3] == ["r", "g", "b"]), None)


def raw():
    def get(self):
        line = here(self)[2]
        return line["text"].strip() if line else ""

    def set(self, value):
        text, i, line = here(self)
        rows = text.as_string().split("\n")
        if line and value.strip():
            rows[i] = re.match(r"\s*", rows[i])[0] + re.sub(r"[\r\n\0]", " ", value.strip())
            change(text, "\n".join(rows))
    return StringProperty(name="Line", description="The whole line as it stands in the file", get=get, set=set)


def make_classes():
    """The property groups: a line with every argument of the table, and a text with its lines."""
    fields = {"raw": raw()}
    for p, param in enumerate(table()):
        for k, arg in enumerate(param["args"]):
            fields[f"p{p}_{k}"] = control(p, k, param, arg)
        at = first_of_colour(param)
        if at is not None:
            fields[f"c{p}"] = colour(p, param, at)
    line = type("DARKBIN_MtlLine", (bpy.types.PropertyGroup,), {"__annotations__": fields})
    part = EnumProperty(name="Renderer", items=PARTS, default="HWTL", description="Which renderer's lines are shown",
                        update=lambda self, context: preview.changed(self.id_data))
    rows = range(ROWS if table() else 0)
    text = type("DARKBIN_MtlText", (bpy.types.PropertyGroup,), {
        "__annotations__": {"part": part, **{f"l{i}": PointerProperty(type=line) for i in rows}}})
    return line, text


# --- small pictures -----------------------------------------------------------------------------

def pixels(path):
    """(height, width, 4) floats of a small copy of a picture as its file has it, bottom row first; None: it cannot be shown."""
    if path.lower().endswith(".gif"):
        w, h, rgba = gifread.load(path)
        full = np.frombuffer(rgba, np.uint8).reshape(h, w, 4)
        return full[::max(1, h // SMALL), ::max(1, w // SMALL)].astype(np.float32) / 255
    if max(mi.side_lengths(path)) > mf.MAX_SIZE:
        return None
    image = bpy.data.images.load(path)
    try:
        image.colorspace_settings.name, image.alpha_mode = "Non-Color", "CHANNEL_PACKED"  # Blender's own previews multiply by alpha
        w, h = image.size
        if not w or not h:
            return None
        if max(w, h) > SMALL:
            image.scale(max(1, w * SMALL // max(w, h)), max(1, h * SMALL // max(w, h)))
        px = np.empty(len(image.pixels), np.float32)
        image.pixels.foreach_get(px)
        px = px.reshape(image.size[1], image.size[0], image.channels)
        return px if image.channels == 4 else np.dstack((*[px[..., min(c, image.channels - 1)] for c in range(3)], np.ones(px.shape[:2], np.float32)))
    finally:
        bpy.data.images.remove(image)


def make_thumbs():
    """The timer that reads the pictures: drawing a panel must not add data to the file."""
    for name, (path, channel) in list(WAITING.items()):
        del WAITING[name]
        try:
            px = pixels(path)
        except (OSError, struct.error, RuntimeError, gifread.Broken):
            px = None
        if THUMBS is None or px is None or name in THUMBS:
            continue
        px = px.copy()
        if channel is not None:
            px[..., :3] = px[..., channel, None]
        px[..., 3] = 1.0
        made = THUMBS.new(name)
        made.image_size = px.shape[1], px.shape[0]
        made.image_pixels_float.foreach_set(px.ravel())
    for window in bpy.context.window_manager.windows:
        for area in window.screen.areas:
            if area.type in ("PROPERTIES", "NODE_EDITOR"):
                area.tag_redraw()


def thumb(path, channel=None):
    """Icon number of a picture, or of one of its channels in grey. 0: none, or not read yet."""
    try:
        name = f"{os.path.getmtime(path)}|{channel}|{path}"
    except OSError:
        return 0
    if name in THUMBS:
        return THUMBS[name].icon_id
    if name not in ASKED:
        if len(ASKED) > 300:
            THUMBS.clear()
            ASKED.clear()
        ASKED.add(name)
        WAITING[name] = path, channel
        if not bpy.app.timers.is_registered(make_thumbs):
            bpy.app.timers.register(make_thumbs, first_interval=0.01)
    return 0


# --- operators ----------------------------------------------------------------------------------

class Edit:
    """An operator on the text of the active material."""
    bl_options = {'INTERNAL', 'UNDO'}

    @classmethod
    def poll(cls, context):
        m = active(context)
        return bool(m and not m.library and mt.rules() and (mt.of(m) is None or not mt.of(m).library))

    def said(self, lines):
        """Report lines of mt.save()."""
        for line in lines:
            print("[dark_bin]", line)
        bad = [x for x in lines if x.startswith("warning: ")]
        self.report({'WARNING' if bad else 'INFO'}, ". ".join(bad or lines).replace("warning: ", ""))


def choose_part(text):
    sides = [x["side"] for x in mt.lines(text) if x["what"] == "code"]
    text.dark_mtl.part = next((s for s in ("HWTL", "ALL", "OTHER") if s in sides), "HWTL")


def give(m, text):
    m.dark_mtl_text = text
    choose_part(text)
    preview.sync(m)


class DARKBIN_OT_mtl_start(Edit, bpy.types.Operator):
    """Start a .mtl for this material"""
    bl_idname = "dark_bin.mtl_start"
    bl_label = "New .mtl"

    # NODES, EMPTY, FILE, the number of a preset; "": the button of Blender's selector, a copy if there is a text
    kind: StringProperty(options={'SKIP_SAVE'})

    @classmethod
    def description(cls, context, props):
        return {"": "A new .mtl from this material's nodes. If it has one: a copy, for this material alone",
                "NODES": "What the export would write for this material's nodes today, as a text to go on from",
                "EMPTY": "A .mtl without lines", "FILE": "The .mtl that this material was imported with"}.get(
                    getattr(props, "kind", "")) or mt.rules().TABLE["presets"][int(props.kind)]["help"].rstrip(".")

    def execute(self, context):
        m = active(context)
        text, name = mt.of(m), mt.base_name(m) + ".mtl"
        if not self.kind and text:
            text = text.copy()
            for k in (mt.DISK, mt.SAVED):  # the files belong to the first text
                text.pop(k, None)
            text[mt.OWN] = uuid.uuid4().hex
            give(m, text)
            return {'FINISHED'}
        if self.kind.isdigit():
            old = text.as_string() if text else ""
            made = mt.rules().preset(old, int(self.kind), mt.own_name(m, text))
            if text:
                change(text, made)
                if text.dark_mtl.part == "ALL":
                    text.dark_mtl.part = "HWTL"
            else:
                give(m, mt.new(name, made))
            return {'FINISHED'}
        try:
            if self.kind == "FILE":
                text = mt.open_file(m.get(FROM_FILE, ""))
            else:
                text = mt.new(name, mt.from_nodes(m) if self.kind != "EMPTY" else "")
        except (mt.Refused, mf.Unusable) as e:
            self.report({'WARNING'}, f"{m.name}: {e}")
            return {'CANCELLED'}
        give(m, text)
        if self.kind != "EMPTY" and not text.as_string():
            self.report({'INFO'}, "The nodes give no line yet. Add lines, or start from a set")
        return {'FINISHED'}


class DARKBIN_OT_mtl_open(Edit, bpy.types.Operator, ImportHelper):
    """Open a .mtl file for this material. The file is only read"""
    bl_idname = "dark_bin.mtl_open"
    bl_label = "Open .mtl"

    filename_ext = ".mtl"
    filepath: StringProperty(subtype='FILE_PATH', options={'SKIP_SAVE'})
    filter_glob: StringProperty(default="*.mtl", options={'HIDDEN'})

    def invoke(self, context, event):
        if self.filepath:  # dropped
            return self.execute(context)
        where = mt.home(active(context), mt.of(active(context)))
        if where:
            self.filepath = os.path.join(where, "")
        context.window_manager.fileselect_add(self)
        return {'RUNNING_MODAL'}

    def execute(self, context):
        m = active(context)
        try:
            text = mt.open_file(self.filepath)
        except mt.Refused as e:
            self.report({'ERROR'}, str(e))
            return {'CANCELLED'}
        give(m, text)
        self.report({'INFO'}, f"{os.path.basename(self.filepath)} is the .mtl of {m.name} now")
        return {'FINISHED'}


class DARKBIN_FH_mtl(bpy.types.FileHandler):
    bl_idname = "DARKBIN_FH_mtl"
    bl_label = "NewDark material file"
    bl_import_operator = "dark_bin.mtl_open"
    bl_file_extensions = ".mtl"

    @classmethod
    def poll_drop(cls, context):
        return (context.area and context.area.type in ("PROPERTIES", "VIEW_3D", "NODE_EDITOR")
                and DARKBIN_OT_mtl_open.poll(context))


def addable(text, part, pass_line):
    """[(heading, [numbers of the parameters that fit])] for a part, or for the render_pass at pass_line."""
    have, sides = mt.lines(text), {part, "ALL"} if part != "ALL" else {"ALL", "HWTL", "OTHER"}

    def there(p):
        return any(x["param"] == p and (x["pass"] == pass_line if pass_line >= 0 else
                                        x["live"] and x["pass"] is None and x["side"] in sides) for x in have)
    groups = [("pass", "In this layer")] if pass_line >= 0 else {
        "HWTL": [("shader", "HWTL (shader lines)"), ("general", "General")],
        "OTHER": [("layer", "Older material layers"), ("general", "General")]}.get(
            part, [("general", "General"), ("layer", "Older material layers"), ("shader", "HWTL (shader lines)")])
    return [(heading, [p for p, param in enumerate(table()) if param["group"] == group and not param["off"]
                       and (param["many"] or not there(p))]) for group, heading in groups]


class DARKBIN_OT_mtl_add(Edit, bpy.types.Operator):
    """Every parameter that fits here, with what it does"""
    bl_idname = "dark_bin.mtl_add"
    bl_label = "Add a line"

    part: StringProperty(default="ALL", options={'SKIP_SAVE'})
    pass_line: IntProperty(default=-1, options={'SKIP_SAVE'})
    what: IntProperty(default=-1, options={'SKIP_SAVE'})  # number of the parameter, -1: ask with a menu

    @classmethod
    def description(cls, context, props):
        p = getattr(props, "what", -1)
        return cls.__doc__ if p < 0 else " ".join(DARKBIN_OT_mtl_help.about(p)).rstrip(".")

    def invoke(self, context, event):
        text = mt.of(active(context))
        if self.what >= 0 or text is None:
            return self.execute(context)
        part, pass_line = self.part, self.pass_line
        groups = addable(text, part, pass_line)

        def draw(popup, context):  # not operator_menu_enum: Blender makes its items with the defaults of part and pass_line
            row = popup.layout.row()
            for heading, params in groups:
                for start in range(0, len(params), 18):
                    col = row.column()
                    col.label(text=heading if not start else "")
                    for p in params[start:start + 18]:
                        key = table()[p]["key"]
                        op = col.operator(DARKBIN_OT_mtl_add.bl_idname, text=TITLES.get(key, key))
                        op.part, op.pass_line, op.what = part, pass_line, p
        context.window_manager.popup_menu(draw)
        return {'INTERFACE'}

    def execute(self, context):
        m = active(context)
        text = mt.of(m)
        if text is None or self.what < 0:
            return {'CANCELLED'}
        try:
            s, _ = mt.rules().add(text.as_string(), self.what, self.part, self.pass_line if self.pass_line >= 0 else None,
                                  mt.own_name(m, text))
        except ValueError as e:
            self.report({'ERROR'}, str(e))
            return {'CANCELLED'}
        change(text, s)
        return {'FINISHED'}


class DARKBIN_OT_mtl_edit(Edit, bpy.types.Operator):
    """Change a line"""
    bl_idname = "dark_bin.mtl_edit"
    bl_label = "Change a line"

    ABOUT = {"REMOVE": "Remove this line from the file", "UP": "Move this layer above the one before",
             "DOWN": "Move this layer below the next one", "SET": "Give this value too. Without it: the game's default",
             "UNSET": "Leave this value out", "MORE": "One more picture at the end", "LESS": "Remove the last picture",
             "SPLIT": "Moves shader lines into .ifdef HWTL and layers into its .else. Other lines stay",
             "NODES": "Set the shader lines that this material's nodes give, and leave every other line as it is"}
    action: StringProperty(options={'SKIP_SAVE'})
    line: IntProperty(options={'SKIP_SAVE'})
    argument: IntProperty(options={'SKIP_SAVE'})

    @classmethod
    def description(cls, context, props):
        return cls.ABOUT.get(props.action, "")

    def execute(self, context):
        m = active(context)
        text, rules = mt.of(m), mt.rules()
        if text is None:
            return {'CANCELLED'}
        s, i, k = text.as_string(), self.line, self.argument
        lines, name = mt.lines(text), mt.own_name(m, text)
        if self.action == "SPLIT":
            change(text, rules.split_renderers(s))
            choose_part(text)
            return {'FINISHED'}
        if self.action == "NODES":
            try:
                change(text, rules.follow(s, mt.from_nodes(m)))
            except mf.Unusable as e:
                self.report({'WARNING'}, f"{m.name}: {e}")
                return {'CANCELLED'}
            return {'FINISHED'}
        if not 0 <= i < len(lines):
            return {'CANCELLED'}
        line, words = lines[i], list(lines[i]["words"])
        if self.action == "REMOVE":
            new = rules.remove(s, i, line["last"])
        elif self.action in ("UP", "DOWN"):
            new = rules.move_layer(s, i, self.action == "UP") or s
        elif self.action == "SET":
            new = rules.set_word(s, i, k, rules.start_word(line["param"], k, name), name)
        elif self.action == "UNSET":
            new = rules.set_word(s, i, k, None, name)
        else:
            new = rules.set_args(s, i, words + [f"{name}_fx{len(words) + 1}"] if self.action == "MORE" else words[:-1] or words)
        change(text, new)
        return {'FINISHED'}


class DARKBIN_OT_mtl_pick(Edit, bpy.types.Operator, ImportHelper):
    """Choose a picture. If it is not beside the .mtl, writing the .mtl puts a copy there"""
    bl_idname = "dark_bin.mtl_pick"
    bl_label = "Choose picture"

    filter_glob: StringProperty(default=";".join("*" + e for e in mf.IMAGE_EXTS), options={'HIDDEN'})
    filepath: StringProperty(subtype='FILE_PATH', options={'SKIP_SAVE'})
    line: IntProperty(options={'HIDDEN', 'SKIP_SAVE'})
    argument: IntProperty(options={'HIDDEN', 'SKIP_SAVE'})

    def invoke(self, context, event):
        where = mt.home(active(context), mt.of(active(context)))
        if where:
            self.filepath = os.path.join(where, "")
        self.for_text = mt.of(active(context)).name
        context.window_manager.fileselect_add(self)
        return {'RUNNING_MODAL'}

    def execute(self, context):
        m, text = active(context), bpy.data.texts.get(getattr(self, "for_text", ""))
        m = m if m and mt.of(m) == text else user_of(text) if text else m
        text = text or mt.of(m)
        lines = mt.lines(text) if text else []
        if m is None or self.line >= len(lines) or lines[self.line]["param"] is None:
            return {'CANCELLED'}
        arg = table()[lines[self.line]["param"]]["args"][self.argument]
        try:
            name = mt.pick(m, text, self.filepath, arg["kind"] == "cube")
        except mt.Refused as e:
            self.report({'ERROR'}, str(e))
            return {'CANCELLED'}
        change(text, mt.rules().set_word(text.as_string(), self.line, self.argument, name, mt.own_name(m, text)))
        preview.changed(text)  # the same name can stand for another file now
        return {'FINISHED'}


class DARKBIN_OT_mtl_save(Edit, bpy.types.Operator, ExportHelper):
    """Write the text to its .mtl file, and pictures you picked elsewhere beside it. A file made by hand, or built from another text, is kept as .bak1"""
    bl_idname = "dark_bin.mtl_save"
    bl_label = "Save .mtl"  # with UNDO: a later undo must not take back which file the text belongs to

    filename_ext = ".mtl"
    filepath: StringProperty(subtype='FILE_PATH', options={'SKIP_SAVE'})
    filter_glob: StringProperty(default="*.mtl", options={'HIDDEN'})
    ask: BoolProperty(options={'HIDDEN', 'SKIP_SAVE'})  # Save as

    @classmethod
    def poll(cls, context):
        return super().poll(context) and mt.of(active(context)) is not None

    def invoke(self, context, event):
        m = active(context)
        text = mt.of(m)
        path = saved_as(m, text)
        if path and not self.ask:
            self.filepath = path
            if mt.file_changed(text):
                return context.window_manager.invoke_confirm(
                    self, event, title="The file was changed outside Blender", icon='WARNING', confirm_text="Replace",
                    message=f"{os.path.basename(path)} is not what this text was opened from. Replace keeps it as .bak1")
            return self.execute(context)
        where = mt.home(m, text) or os.path.dirname(bpy.data.filepath)
        self.filepath = os.path.join(where, mt.base_name(m) + ".mtl")
        context.window_manager.fileselect_add(self)
        return {'RUNNING_MODAL'}

    def execute(self, context):
        m = active(context)
        try:
            self.said(mt.save(m, mt.of(m), bpy.path.abspath(self.filepath)))
        except (OSError, mf.Unusable) as e:
            self.report({'ERROR'}, f"{os.path.basename(self.filepath)} not written: {mf.os_error(e) if isinstance(e, OSError) else e}")
            return {'CANCELLED'}
        return {'FINISHED'}


class DARKBIN_OT_mtl_reload(Edit, bpy.types.Operator):
    """Read the file again. What was changed in Blender since is lost (Undo brings it back)"""
    bl_idname = "dark_bin.mtl_reload"
    bl_label = "Reload from file"

    def execute(self, context):
        text = mt.of(active(context))
        path = text.get(mt.FILE, "") if text else ""
        try:
            s, data = mt.read_file(path)
        except mt.Refused as e:
            self.report({'ERROR'}, str(e))
            return {'CANCELLED'}
        mt.remember(text, path, data)
        change(text, s)
        return {'FINISHED'}


class DARKBIN_OT_mtl_show_text(bpy.types.Operator):
    """Show the text in a Text Editor. Typing there and the controls here work on the same text"""
    bl_idname = "dark_bin.mtl_show_text"
    bl_label = "Open in Text Editor"
    bl_options = {'INTERNAL'}

    line: IntProperty(default=0, options={'SKIP_SAVE'})

    def execute(self, context):
        m = active(context)
        text = mt.of(m) if m else None
        if text is None:
            return {'CANCELLED'}
        window, area = next(((w, a) for w in context.window_manager.windows for a in w.screen.areas if a.type == "TEXT_EDITOR"), (None, None))
        if area is None:
            before = set(context.window_manager.windows)
            bpy.ops.wm.window_new()
            window = next(w for w in context.window_manager.windows if w not in before)
            area = window.screen.areas[0]
            area.type = "TEXT_EDITOR"
        area.spaces.active.text = text
        area.spaces.active.show_line_numbers = True
        text.cursor_set(self.line)
        area.spaces.active.top = max(0, self.line - 5)
        area.tag_redraw()
        return {'FINISHED'}


class DARKBIN_OT_mtl_help(bpy.types.Operator):
    bl_idname = "dark_bin.mtl_help"
    bl_label = "What this line does"
    bl_options = {'INTERNAL'}

    param: IntProperty(default=-1, options={'SKIP_SAVE'})
    line: IntProperty(options={'SKIP_SAVE'})

    @staticmethod
    def about(p):
        if not 0 <= p < len(table()):
            return ["The documents do not know this line. It stays in the file as it is"]
        param = table()[p]
        out = [param["help"].replace("{n}", "name")]
        if param["note"]:
            out.append(param["note"])
        if param["key"] != "render_pass" and param["default"] != "not described":
            out.append(f"Without this line: {param['default']}.")
        if param["key"] not in SHOWN:
            out.append("Blender's preview does not show it.")
        return out

    @classmethod
    def description(cls, context, props):
        return " ".join(cls.about(props.param)).rstrip(".")

    def execute(self, context):  # a click: the same, to stay on screen, and the way to the line
        lines, line = self.about(self.param), self.line

        def draw(popup, context):
            for text in lines:
                for part in textwrap.wrap(text, 70):
                    popup.layout.label(text=part)
            popup.layout.operator(DARKBIN_OT_mtl_show_text.bl_idname, text=f"Show line {line + 1} in the Text Editor", icon='TEXT').line = line
        context.window_manager.popup_menu(draw, title=table()[self.param]["key"] if self.param >= 0 else "Unknown line")
        return {'FINISHED'}


# --- the panel ----------------------------------------------------------------------------------

def saved_as(m, text):
    """The file that Save writes, "": it has to be chosen."""
    path = text.get(mt.FILE, "")
    stem = os.path.splitext(os.path.basename(path))[0]
    return path if path and os.path.isdir(os.path.dirname(path)) and stem.lower() == mt.base_name(m).lower() else ""


def say(layout, text, width, icon='ERROR'):
    col = layout.column(align=True)
    col.scale_y = 0.8
    for i, part in enumerate(textwrap.wrap(text, max(20, int(width / 7) - 6))):
        col.label(text=part, icon=icon if not i else 'BLANK1')


def files_row(col, m, seen, line, control, i, k, param, arg, width):
    """A file argument: name, button, small picture and, for packed maps, their channels."""
    w = word(line, line["param"], k)
    path = seen["files"].get(w)
    row = col.row(align=True)
    given = w is None or arg["kind"] == "include" or w.startswith("$") or path or not seen["checked"]
    row.alert = not given and mt.split_word(w)[1].lower() not in seen["made"]
    attr = f"p{line['param']}_{k}"
    if arg["kind"] == "include":
        row.prop(control, attr, text="")
        return
    row.prop_search(control, attr, bpy.data, "images", text="", results_are_suggestions=True, icon='IMAGE_DATA')
    op = row.operator(DARKBIN_OT_mtl_pick.bl_idname, text="", icon='FILEBROWSER')
    op.line, op.argument = i, k
    if not path:
        if mt.split_word(w or "")[1].lower() in seen["made"]:
            col.label(text="An export makes it from the nodes", icon='INFO')
        return
    boxes = CHANNELS.get(param["key"], ((None, ""),))
    row = col.grid_flow(row_major=True, columns=len(boxes) if width > WIDE else 2, align=True)
    for channel, meaning in boxes:
        icon = thumb(path, channel)
        if icon:
            box = row.column(align=True)
            box.template_icon(icon_value=icon, scale=3.0 if width > WIDE else 2.0)
            if meaning:
                box.label(text=meaning)


def entry(layout, m, text, seen, i, width):
    """One line of the file: name, buttons, a control for each argument, what is wrong with it."""
    line, rows = seen["lines"][i], text.dark_mtl
    p = line["param"]
    param = table()[p] if p is not None else None
    col = layout.column(align=True)
    head = col.row(align=True)
    left = head.row(align=True)
    left.alignment = 'LEFT'
    title = TITLES.get(param["key"], param["key"]) if param else "unknown line"
    op = left.operator(DARKBIN_OT_mtl_help.bl_idname, text=title, emboss=False)
    op.param, op.line = -1 if p is None else p, i
    right = head.row(align=True)
    right.alignment = 'RIGHT'

    def button(where, action, icon, k=0, text=""):
        op = where.operator(DARKBIN_OT_mtl_edit.bl_idname, text=text, icon=icon, emboss=bool(text))
        op.action, op.line, op.argument = action, i, k
    if param and param["group"] == "layer" and line["pass"] is None:
        button(right, "UP", 'TRIA_UP')
        button(right, "DOWN", 'TRIA_DOWN')
    button(right, "REMOVE", 'X')
    if i >= ROWS:
        col.label(text=line["text"].strip()[:60])
        col.label(text="Too far down for controls: use the Text Editor", icon='INFO')
        return
    control = getattr(rows, f"l{i}")
    args = param["args"] if param else []
    words = [word(line, p, k) for k in range(len(args))]
    if param is None or any(w is not None and a["kind"] == "number" and not fits(w, a) for w, a in zip(words, args)):
        col.prop(control, "raw", text="")
        args = []
    numbers = [k for k, a in enumerate(args) if a["kind"] == "number"]
    at = first_of_colour(param) if args else None
    if at is not None:
        col.prop(control, f"c{p}", text="")
    grid = col.grid_flow(row_major=True, columns=2 if len(numbers) > 1 and width > WIDE else 1, even_columns=True, align=True) if numbers else None
    for k, arg in enumerate(args):
        kind, attr = arg["kind"], f"p{p}_{k}"
        where = grid if kind == "number" else col
        if arg["optional"] and words[k] is None and kind != "flag":
            button(where, "SET", 'ADD', k, arg["name"])
        elif kind == "number":
            row = where.row(align=True)
            row.prop(control, attr, slider=arg["high"] - arg["low"] <= 2)
            if arg["optional"]:
                button(row, "UNSET", 'X', k)
        elif kind == "words":
            row = where.row(align=True)
            row.prop(control, attr)
        elif kind == "pictures":
            where.prop(control, attr, text="")
            row = where.row(align=True)
            button(row, "MORE", 'ADD', text="Frame")
            button(row, "LESS", 'REMOVE', text="Last frame")
        elif kind in FILES:
            files_row(where, m, seen, line, control, i, k, param, arg, width)
        else:
            where.prop(control, attr)
    if line["cond"]:
        say(col, f"Only with .ifdef: {line['cond']}", width, 'INFO')
    if line["side"] == "NEVER":
        say(col, "Never read: inside both branches of HWTL", width)
    for at, problem in seen["problems"]:
        if at == i:
            say(col, problem, width)


class Builder:
    bl_label = "Material file (.mtl)"

    @classmethod
    def poll(cls, context):
        return active(context) is not None

    def draw(self, context):
        m, layout = active(context), self.layout
        width = context.region.width / context.preferences.system.ui_scale
        text = mt.of(m)
        layout.enabled = not m.library and not (text and text.library)
        layout.template_ID(m, "dark_mtl_text", new=DARKBIN_OT_mtl_start.bl_idname, open=DARKBIN_OT_mtl_open.bl_idname)
        if mt.rules() is None:
            say(layout, "This build has no darkbsp core, which knows the lines of a .mtl. The text can still be edited in the Text Editor", width)
            return
        if text is None:
            say(layout, "The export makes the .mtl from the nodes. Build it yourself, starting from:", width, 'INFO')
            self.starts(layout, m, True)
            return
        if len(text.lines) > mt.MAX_LINES:
            say(layout, f"More than {mt.MAX_LINES} lines: use the Text Editor", width)
            return
        self.build(layout, m, text, width)

    @staticmethod
    def starts(layout, m, fresh):
        col = layout.column(align=True)
        kinds = [("NODES", "This material's nodes", 'NODETREE'), ("EMPTY", "Empty", 'FILE_NEW')] if fresh else []
        if fresh and os.path.isfile(m.get(FROM_FILE, "")):
            kinds.insert(0, ("FILE", f"The imported {os.path.basename(m[FROM_FILE])}", 'IMPORT'))
        for kind, label, icon in kinds + [(str(n), p["name"][:1].upper() + p["name"][1:], 'PRESET')
                                          for n, p in enumerate(mt.rules().TABLE["presets"])]:
            col.operator(DARKBIN_OT_mtl_start.bl_idname, text=label, icon=icon).kind = kind

    def build(self, layout, m, text, width):
        seen, part = mt.read(m, text), text.dark_mtl.part
        top = [i for i, x in enumerate(seen["lines"]) if x["what"] == "code" and x["pass"] is None]

        def of_part(side):
            return [i for i in top if seen["lines"][i]["side"] == side or side == "ALL" and seen["lines"][i]["side"] == "NEVER"]
        layout.prop(m, "dark_mtl_preview", icon='HIDE_OFF' if preview.is_on(m) else 'HIDE_ON')
        if preview.is_on(m):
            other = preview.hidden_in(m)
            if other:
                say(layout, f"Another Material Output, made for {' and '.join(other)}, is shown there", width)
        tabs = layout.row(align=True)
        for side, name, _ in PARTS:
            tabs.prop_enum(text.dark_mtl, "part", side, text=f"{name} ({len(of_part(side))})")
        if text.name in SAID:
            say(layout, SAID[text.name], width)
        if seen["mixed"]:
            say(layout, "Layers and shader lines meet in one renderer. NewDark does not support that", width)
            layout.operator(DARKBIN_OT_mtl_edit.bl_idname, text="Split by renderer").action = "SPLIT"
        for at, problem in seen["problems"]:
            if at < 0:
                say(layout, problem, width)
        if not of_part(part):
            say(layout, "Nothing in this part yet. Add a line, or start from a set", width, 'INFO')
        for i in of_part(part):
            box, line = layout.box(), seen["lines"][i]
            entry(box, m, text, seen, i, width)
            if line["last"] > i:  # render_pass
                inner = box.column()
                for j in range(i + 1, line["last"] + 1):
                    if seen["lines"][j]["what"] == "code":
                        inner.separator(factor=0.5)
                        entry(inner, m, text, seen, j, width)
                op = box.operator(DARKBIN_OT_mtl_add.bl_idname, text="Add to this layer", icon='ADD')
                op.part, op.pass_line = part, i
        row = layout.row(align=True)
        op = row.operator(DARKBIN_OT_mtl_add.bl_idname, text="Add a line", icon='ADD')
        op.part, op.pass_line = part, -1
        row.menu(DARKBIN_MT_mtl_sets.bl_idname, text="Start from")
        self.file(layout.column(), m, text, seen, width)

    @staticmethod
    def file(col, m, text, seen, width):
        """Where the text is saved."""
        path = saved_as(m, text)
        if not path:
            say(col, f"Not saved as {seen['base']}.mtl yet. The exports write it too", width, 'INFO')
        elif mt.file_changed(text):
            say(col, f"{os.path.basename(path)} was changed outside Blender", width)
            col.operator(DARKBIN_OT_mtl_reload.bl_idname, icon='FILE_REFRESH')
        if not seen["checked"]:
            say(col, "Files are not checked: the folder of this material is not known before the first Save", width, 'INFO')
        row = col.row(align=True)
        row.operator(DARKBIN_OT_mtl_save.bl_idname, text="Save", icon='FILE_TICK')
        row.operator(DARKBIN_OT_mtl_save.bl_idname, text="Save as").ask = True
        row.operator(DARKBIN_OT_mtl_show_text.bl_idname, text="", icon='TEXT')


class DARKBIN_MT_mtl_sets(bpy.types.Menu):
    bl_idname = "DARKBIN_MT_mtl_sets"
    bl_label = "Start from"
    bl_description = "Sets of lines. Lines that are there already stay as they are"

    def draw(self, context):
        m = active(context)
        Builder.starts(self.layout, m, False)
        self.layout.separator()
        self.layout.operator(DARKBIN_OT_mtl_edit.bl_idname, text="Values from this material's nodes", icon='NODETREE').action = "NODES"


class DARKBIN_PT_mtl_material(Builder, bpy.types.Panel):
    bl_space_type = 'PROPERTIES'
    bl_region_type = 'WINDOW'
    bl_context = "material"
    bl_parent_id = "DARKBIN_PT_material"


class DARKBIN_PT_mtl_nodes(Builder, bpy.types.Panel):
    bl_space_type = 'NODE_EDITOR'
    bl_region_type = 'UI'
    bl_category = "Dark BIN"

    @classmethod
    def poll(cls, context):
        return context.space_data.tree_type == "ShaderNodeTree" and context.space_data.shader_type == "OBJECT" and super().poll(context)


CLASSES = (DARKBIN_OT_mtl_start, DARKBIN_OT_mtl_open, DARKBIN_FH_mtl, DARKBIN_OT_mtl_add, DARKBIN_OT_mtl_edit, DARKBIN_OT_mtl_pick,
           DARKBIN_OT_mtl_save, DARKBIN_OT_mtl_reload, DARKBIN_OT_mtl_show_text, DARKBIN_OT_mtl_help, DARKBIN_MT_mtl_sets,
           DARKBIN_PT_mtl_material, DARKBIN_PT_mtl_nodes)
MADE = []  # the property groups, made from the table at register()


def register():
    global THUMBS
    THUMBS = bpy.utils.previews.new()
    MADE[:] = make_classes()
    for c in (*MADE, *CLASSES):
        bpy.utils.register_class(c)
    bpy.types.Text.dark_mtl = PointerProperty(type=MADE[1])
    bpy.types.Material.dark_mtl_text = PointerProperty(
        name=".mtl text", type=bpy.types.Text, update=lambda self, context: preview.sync(self),
        description="The .mtl of this material as a text. Exports write it as it is, and the nodes only give the maps it names")
    bpy.types.Material.dark_mtl_preview = BoolProperty(
        name="Show in viewport", get=preview.is_on, set=preview.switch,
        description="Shows the .mtl in Material Preview and in renders, with nodes of its own. Your nodes and the exports"
                    " stay as they are. Blender's light is not the game's")
    bpy.app.handlers.load_post.append(mt.forget)
    preview.register()


def unregister():
    global THUMBS
    preview.unregister()
    bpy.app.handlers.load_post.remove(mt.forget)
    del bpy.types.Material.dark_mtl_preview, bpy.types.Material.dark_mtl_text, bpy.types.Text.dark_mtl
    for c in reversed((*MADE, *CLASSES)):
        bpy.utils.unregister_class(c)
    if bpy.app.timers.is_registered(make_thumbs):
        bpy.app.timers.unregister(make_thumbs)
    ASKED.clear()
    WAITING.clear()
    bpy.utils.previews.remove(THUMBS)
    THUMBS = None
