"""EXPERIMENTAL: File > Export > Dark Engine material files (.mtl). Writes .mtl files and maps, no .bin.

Steps: file browser (folder and options) > plan() > popup for files that are not ours > make() one
material per timer event (progress in the status bar, Esc cancels, other input waits) > write() > report.
Called from a script, it runs at once and keeps every file that is not ours. See docs/dev/addon.md.
"""

import itertools
import os
import textwrap
import traceback

import bpy
from bpy.props import BoolProperty, CollectionProperty, EnumProperty, StringProperty

from . import export_bin
from . import material_files as mf

# job: {"plan", "backup"}, handed from the export to its popup and run. Each removes only its own job,
# so two exports (two windows) never mix. Cancel = drop the job, never write()
PENDING = {}
JOBS = itertools.count(1)
REPORT = []  # lines of the last .mtl export, for the report panel; the .bin report stays as it is
MANY = 8  # more files than this: one choice for all, so OK stays in view

ALPHAS = (("AUTO", "Auto", "No alpha flag in the .mtl"),
          ("OPAQUE", "Opaque", "Writes force_opaque"),
          ("ALPHA_KEY", "Alpha test", "Writes force_alpha_key"),
          ("FULL_ALPHA", "Blended", "Writes force_full_alpha"))


def options_of(op):
    return {"maps": op.maps, "green": op.green, "node_texture": op.node_texture, "size": int(op.size)}


def per_material(materials):
    return {m.name: {"alpha": m.dark_mtl_alpha} for m in materials if m.dark_mtl_alpha != "AUTO"}


def foreign(p):
    return [f for t in p.textures for f in t.files if f.state == "FOREIGN"]


def warnings(p):
    """Notes the user should see before writing (two materials, one texture)."""
    return [f"{t.material}: {n[len('warning: '):]}" for t in p.textures for n in t.notes if n.startswith("warning: ")]


def plural(n, word):
    return f"{n} {word}{'s' * (n != 1)}"


def sentence(p, lines, notes):
    """(level, the one line for the status bar and the top of the panel). Left-out inputs count as a
    warning there, but stay notes in the list (no popup for them)."""
    wrote = [ln.split(": written")[0] for ln in lines if ": written" in ln and not ln.startswith(("error: ", "warning: "))]
    mtl = sum(n.endswith(".mtl") for n in wrote)
    folder = os.path.basename(os.path.normpath(p.directory)) or p.directory
    if wrote:
        text = f"Wrote {plural(mtl, '.mtl file')} and {plural(len(wrote) - mtl, 'map')} to {folder}"
    elif lines and all(ln.endswith(": already up to date") for ln in lines):
        text = f"Material files in {folder} already up to date"
    else:
        text = "No material file written"
    left = sum(" left out: " in n for t in p.textures for n in t.notes)
    errors = sum(ln.startswith("error: ") for ln in lines + notes)
    warned = sum(ln.startswith("warning: ") for ln in lines + notes)
    text += ((f", {plural(left, 'input')} left out" if left else "")
             + (f", {plural(errors, 'error')}" if errors else "") + (f", {plural(warned, 'warning')}" if warned else "") + ".")
    return ('WARNING' if left or errors or warned else 'INFO'), text


def finish(op, p, backup):
    """write() and report; returns the operator result."""
    lines = mf.write(p, backup)
    who = {}  # note: materials. The same note (green, scaled maps ...) once per export
    for t in p.textures:
        for n in t.notes:
            if t.material not in who.setdefault(n, []):
                who[n].append(t.material)
    notes = [f"warning: {', '.join(ms)}: {n[len('warning: '):]}" if n.startswith("warning: ") else f"note: {', '.join(ms)}: {n}"
             for n, ms in who.items()]
    level, head = sentence(p, lines, notes)
    REPORT[:] = [head, "Material files (experimental) in " + p.directory] + lines + notes
    for line in REPORT:
        print("[dark_bin]", line)
    # WARNING, not ERROR: the other materials were written, and ERROR raises in a script call
    op.report({level}, head + export_bin.DETAILS)
    return {'FINISHED'}


NONE_ON = {"selected": "the selected objects. Check Materials of, or add a material",
           "visible": "the visible objects. Check Materials of, or add a material",
           "collection": "the objects of the active collection. Check Materials of, or add a material",
           "all": "any object. Add a material"}


CHOICES = (("KEEP", "Keep", "Leave the file as it is"),
           ("BACKUP", "Overwrite with backup", "Rename the old file to .bak1 and write the new one"))


class DARKBIN_MtlFile(bpy.types.PropertyGroup):
    name: StringProperty()
    why: StringProperty()
    old: StringProperty()
    choice: EnumProperty(name="", items=CHOICES, default="KEEP")


class ExportDarkMtl(bpy.types.Operator):
    '''Write NewDark material files (.mtl) and maps for the materials, without a .bin. Experimental'''
    bl_idname = "export_scene.dark_mtl"
    bl_label = "Write material files"
    bl_options = {'PRESET'}

    # SKIP_PRESET: a preset holds the options only; it must not switch off the popup (ask)
    directory: StringProperty(subtype='DIR_PATH', options={'SKIP_PRESET'})
    filter_folder: BoolProperty(default=True, options={'HIDDEN', 'SKIP_PRESET'})
    ask: BoolProperty(default=False, options={'HIDDEN', 'SKIP_SAVE', 'SKIP_PRESET'})  # set by invoke: popup and progress
    maps: EnumProperty(
        name="Maps",
        items=(("FLAGS", "No maps", "Only the alpha setting of each material (Material > Dark BIN)"),
               ("IMAGES", "Copy images", "Copies images linked straight to the shader. Other nodes need Bake"),
               ("BAKE", "Bake", "Bakes the shader inputs with Cycles. Slow")),
        default="IMAGES",
        description="What goes beside the .mtl files")
    green: EnumProperty(
        name="Bump direction",
        items=(("UP", "As in Blender", "Normal map green leans to the image's top, as in Blender"),
               ("DOWN", "Inverted", "Normal map green leans to the image's bottom")),
        default="UP",
        description="Which way the normal maps' bumps point. Which way the game needs is not tested")
    node_texture: BoolProperty(
        name="Texture name from image",
        default=True,
        description="As in the .bin export; must match it, or the names differ")
    export_filter: EnumProperty(
        name="Materials of",
        items=(("selected", "Selected", "Selected objects"),
               ("visible", "Visible", "Visible objects"),
               ("collection", "Active Collection", "Objects in the active collection"),
               ("all", "All", "All objects in the file")),
        default="visible")
    size: EnumProperty(
        name="Map size",
        items=(("0", "Like the images", "Copy images: the largest linked image. Bake: the Base Color image, else 512"),
               *((str(n), f"{n} x {n}", "") for n in (64, 128, 256, 512, 1024, 2048, 4096))),
        default="0",
        description="Size of the normal and specular maps")

    def invoke(self, context, event):
        self.ask = True
        context.window_manager.fileselect_add(self)
        return {'RUNNING_MODAL'}

    def draw(self, context):
        self.layout.label(text="Experimental", icon='EXPERIMENTAL')
        for prop in ('maps', 'size', 'green', 'export_filter'):  # label above: the side panel is narrow
            self.layout.label(text=self.properties.bl_rna.properties[prop].name + ":")
            self.layout.prop(self, prop, text="")
        self.layout.prop(self, 'node_texture')
        self.layout.label(text="Alpha per material: Material > Dark BIN")

    def execute(self, context):
        if self.directory.startswith("//") and not bpy.data.filepath:
            self.report({'ERROR'}, "Save the .blend first: the folder // is relative to it")
            return {'CANCELLED'}
        objs = export_bin.get_objs_toexport(self.export_filter)
        materials, _ = export_bin.gather_materials(objs)
        materials = [m for m in materials if export_bin.split_mode(m) != "drop"]  # not in the .bin
        try:
            p = mf.plan(self.directory, materials, objs, per_material=per_material(materials),
                        **options_of(self))
        except OSError as e:  # a folder that cannot be read
            self.report({'ERROR'}, f"Material files: {e.strerror or e}: {e.filename or self.directory}")
            return {'CANCELLED'}
        if p.error:
            self.report({'ERROR'}, p.error)
            return {'CANCELLED'}
        if not any(t.files for t in p.textures) and not any(t.error for t in p.textures):
            every_skipped = p.textures and all(t.skipped for t in p.textures)
            self.report({'WARNING'}, "No maps: set Alpha in .mtl on a material (Material > Dark BIN)"
                        if every_skipped else f"No materials found on {NONE_ON[self.export_filter]}."
                        if not p.textures else "No material files to write")
            return {'CANCELLED'}
        if not self.ask:  # script: no questions, files that are not ours are kept
            for _ in mf.make(p):
                pass
            return finish(self, p, ())
        job = str(next(JOBS))
        PENDING[job] = {"plan": p, "backup": set(), "maps": self.maps}
        # the popup and the modal run take over; this operator is done
        if foreign(p) or warnings(p):
            bpy.ops.dark_bin.mtl_confirm('INVOKE_DEFAULT', job=job)
        else:
            bpy.ops.dark_bin.mtl_run('INVOKE_DEFAULT', job=job)
        return {'FINISHED'}


class DARKBIN_OT_mtl_confirm(bpy.types.Operator):
    '''Files that are already there and are not ours: keep them or overwrite with a backup'''
    bl_idname = "dark_bin.mtl_confirm"
    bl_label = "Write material files?"
    bl_options = {'INTERNAL'}

    job: StringProperty(options={'HIDDEN', 'SKIP_SAVE'})
    folder: StringProperty()
    files: CollectionProperty(type=DARKBIN_MtlFile)
    warnings: StringProperty()  # one per line
    choice: EnumProperty(name="", items=CHOICES, default="KEEP")  # for all files, when there are many

    def invoke(self, context, event):
        job = PENDING.get(self.job)
        if job is None:
            return {'CANCELLED'}
        p = job["plan"]
        self.folder = p.directory
        self.files.clear()
        for f in foreign(p):
            item = self.files.add()
            item.name, item.why, item.old = f.name, f.why, ", ".join(f.old)
        self.warnings = "\n".join(warnings(p))
        return context.window_manager.invoke_props_dialog(self, width=520)

    def draw(self, context):
        col = self.layout.column()
        for i, part in enumerate(textwrap.wrap("Folder: " + self.folder, 90)):
            col.label(text=part, icon='FILE_FOLDER' if not i else 'BLANK1')
        for line in filter(None, self.warnings.split("\n")):
            for i, part in enumerate(textwrap.wrap(line, 90)):
                col.label(text=part, icon='ERROR' if not i else 'BLANK1')
        usual = all(i.why == mf.CHANGED_BY_HAND for i in self.files)  # one reason for all: once, in the heading
        there = "already there" + (", changed by hand or not made by this add-on:" if usual else ":")
        if len(self.files) > MANY:
            names = ", ".join(i.name for i in self.files)
            col.label(text=f"{len(self.files)} files are {there}")
            for part in textwrap.wrap(names, 75, max_lines=3, placeholder=" ..."):
                col.label(text=part, icon='BLANK1')
            for start, text in ((mf.IN_USE, "used by materials in Blender, which would then show the new maps"),
                                (mf.ONLY_COPY, "imported, maybe the only copy")):
                n = sum(i.why.startswith(start) for i in self.files)
                if n:
                    col.label(text=f"{n} of them: {text}", icon='ERROR')
            row = col.row()
            row.label(text="All of them:")
            row.prop_enum(self, "choice", "KEEP")
            row.prop_enum(self, "choice", "BACKUP")
        elif self.files:
            col.label(text=f"{'This file is' if len(self.files) == 1 else 'These files are'} {there}")
        for item in self.files if len(self.files) <= MANY else ():
            row = col.row()
            row.label(text=item.name)
            row.prop_enum(item, "choice", "KEEP")
            row.prop_enum(item, "choice", "BACKUP")  # expand=True loses the labels in a popup
            why = ("" if usual else item.why) + (
                f" (replaces {item.old})" if item.old and item.old != item.name else "")
            # with one file, what Keep means: on its own line, as in the button a long name is cut off
            for line in (why, f"Keep: {item.name} is not updated." if len(self.files) == 1 else ""):
                for part in textwrap.wrap(line, 80):
                    col.label(text=part, icon='BLANK1')
        col.label(text="OK writes the new files and those set to Overwrite. Cancel writes nothing.")

    def execute(self, context):
        job = PENDING.get(self.job)
        if job is None:  # dropped meanwhile, e.g. by loading a file
            self.report({'WARNING'}, "Material files: this export was dropped, nothing written")
            return {'CANCELLED'}
        many = len(self.files) > MANY
        job["backup"] = {i.name for i in self.files if (self.choice if many else i.choice) == "BACKUP"}
        bpy.ops.dark_bin.mtl_run('INVOKE_DEFAULT', job=self.job)
        return {'FINISHED'}

    def cancel(self, context):
        PENDING.pop(self.job, None)
        print("[dark_bin]", CANCEL_TEXT)
        bpy.app.timers.register(say_cancelled, first_interval=0.01)


class DARKBIN_OT_mtl_run(bpy.types.Operator):
    '''Make the maps one material at a time, then write'''
    bl_idname = "dark_bin.mtl_run"
    bl_label = "Write material files"
    bl_options = {'INTERNAL'}

    job: StringProperty(options={'HIDDEN', 'SKIP_SAVE'})

    def invoke(self, context, event):
        job = PENDING.get(self.job)
        if job is None:
            return {'CANCELLED'}
        self.plan, self.backup, self.maps = job["plan"], job["backup"], job.get("maps")
        self.steps = mf.make(self.plan)
        wm = context.window_manager
        self.timer = wm.event_timer_add(0.05, window=context.window)
        wm.modal_handler_add(self)
        wm.progress_begin(0, max(1, len(self.plan.textures)))
        return {'RUNNING_MODAL'}

    def modal(self, context, event):
        if event.type == 'ESC':
            self.end(context)
            REPORT[:] = [CANCEL_TEXT]
            self.report({'INFO'}, CANCEL_TEXT)
            return {'CANCELLED'}
        if event.type != 'TIMER':
            return {'RUNNING_MODAL'}  # input waits: every Esc is ours, nothing else starts meanwhile
        try:
            done, total, name = next(self.steps)  # makes the previous material: Blender waits here
        except StopIteration:
            self.end(context)
            return finish(self, self.plan, self.backup)
        except Exception as e:  # a bug: say so in one line, leave nothing running
            traceback.print_exc()
            self.end(context)
            self.report({'ERROR'}, f"Material files: stopped by an error, nothing written ({type(e).__name__}: {e})."
                                   " Details in the console")
            return {'CANCELLED'}
        context.window_manager.progress_update(done)
        doing = {"BAKE": "Baking", "IMAGES": "Copying images:"}.get(self.maps, "Material files:")
        context.workspace.status_text_set(f"{doing} {name} ({done + 1}/{total}). Esc cancels after this material")
        return {'RUNNING_MODAL'}

    def cancel(self, context):  # Blender ends the run, e.g. a file is loaded
        self.end(context)

    def end(self, context):
        PENDING.pop(self.job, None)
        if self.timer is None:  # ended already
            return
        context.window_manager.event_timer_remove(self.timer)
        self.timer = None
        context.window_manager.progress_end()
        if context.workspace:
            context.workspace.status_text_set(None)


CANCEL_TEXT = "Material files: cancelled, nothing written"


def status(text):
    """Status text in every window; None clears it."""
    for w in bpy.context.window_manager.windows:
        with bpy.context.temp_override(window=w):
            w.workspace.status_text_set(text)


def say_cancelled():
    # a report from a popup's cancel(), or from an operator a timer calls, never reaches the window
    REPORT[:] = [CANCEL_TEXT]
    status(CANCEL_TEXT)
    bpy.app.timers.register(lambda: status(None) if not PENDING else None, first_interval=5.0)


def menu_func(self, context):
    self.layout.operator(ExportDarkMtl.bl_idname, text="Dark Engine material files (.mtl, experimental)")


CLASSES = (DARKBIN_MtlFile, ExportDarkMtl, DARKBIN_OT_mtl_confirm, DARKBIN_OT_mtl_run)


def register():
    for c in CLASSES:
        bpy.utils.register_class(c)
    bpy.types.Material.dark_mtl_alpha = EnumProperty(
        name="Alpha in .mtl", items=ALPHAS, default="AUTO",
        description="Experimental material files: the alpha flag in this material's .mtl")
    bpy.types.TOPBAR_MT_file_export.append(menu_func)


def unregister():
    bpy.types.TOPBAR_MT_file_export.remove(menu_func)
    del bpy.types.Material.dark_mtl_alpha
    for c in reversed(CLASSES):
        bpy.utils.unregister_class(c)
