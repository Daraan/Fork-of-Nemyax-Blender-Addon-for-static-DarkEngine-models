"""EXPERIMENTAL: File > Export > Dark Engine material files (.mtl). Writes .mtl files and maps, no .bin.

Steps: file browser (folder and options) > plan() > popup for files that are not ours > make() one
material per timer event (progress in the status bar, Esc cancels) > write() > report. Called from a
script, it runs at once and keeps every file that is not ours. See docs/dev/material-files.md.
"""

import textwrap

import bpy
from bpy.props import BoolProperty, CollectionProperty, EnumProperty, StringProperty

from . import export_bin
from . import material_files as mf

PENDING = {}  # the plan between the operators: plan, backup. Cancel = clear it, never write()

ALPHAS = (("AUTO", "Auto", "No alpha flag in the .mtl"),
          ("OPAQUE", "Opaque", "Writes force_opaque"),
          ("ALPHA_KEY", "Alpha test", "Writes force_alpha_key"),
          ("FULL_ALPHA", "Blended", "Writes force_full_alpha"))


def options_of(op):
    return {"maps": op.maps, "green": op.green, "node_texture": op.node_texture}


def per_material(materials):
    return {m.name: {"alpha": m.dark_mtl_alpha} for m in materials if m.dark_mtl_alpha != "AUTO"}


def foreign(p):
    return [f for t in p.textures for f in t.files if f.state == "FOREIGN"]


def warnings(p):
    """Notes the user should see before writing (two materials, one texture)."""
    return [f"{t.material}: {n[len('warning: '):]}" for t in p.textures for n in t.notes if n.startswith("warning: ")]


def finish(op, p, backup):
    """write() and report; returns the operator result."""
    lines = mf.write(p, backup)
    notes = [f"warning: {t.material}: {n[len('warning: '):]}" if n.startswith("warning: ") else f"note: {t.material}: {n}"
             for t in p.textures for n in t.notes]
    lines = ["Material files (experimental) in " + p.directory] + lines + notes
    export_bin.LAST_REPORT.update(lines=lines, items=[], relaxed=None, textures=[])
    for line in lines:
        print("[dark_bin]", line)
    problems = [ln for ln in lines if ln.startswith(("error: ", "warning: "))]
    # WARNING, not ERROR: the other materials were written, and ERROR raises in a script call
    op.report({'WARNING'} if problems else {'INFO'}, "\n".join(problems or lines))
    return {'FINISHED'}


class DARKBIN_MtlFile(bpy.types.PropertyGroup):
    name: StringProperty()
    why: StringProperty()
    old: StringProperty()
    choice: EnumProperty(name="", items=(("KEEP", "Keep", "Leave the file as it is"),
                                         ("BACKUP", "Overwrite with backup",
                                          "Rename the old file to .bak1 and write the new one")),
                         default="KEEP")


class ExportDarkMtl(bpy.types.Operator):
    '''Write NewDark material files (.mtl) and maps for the materials, without a .bin. Experimental'''
    bl_idname = "export_scene.dark_mtl"
    bl_label = "Write material files"

    directory: StringProperty(subtype='DIR_PATH')
    filter_folder: BoolProperty(default=True, options={'HIDDEN'})
    ask: BoolProperty(default=False, options={'HIDDEN', 'SKIP_SAVE'})  # set by invoke: popup and progress
    maps: EnumProperty(
        name="Maps",
        items=(("FLAGS", "No maps", "Only the alpha setting of each material (Material > Dark BIN)"),
               ("IMAGES", "Copy images", "Copies images linked straight to the shader. Other nodes need Bake"),
               ("BAKE", "Bake", "Bakes the shader inputs with Cycles. Slow")),
        default="IMAGES",
        description="What goes beside the .mtl files")
    green: EnumProperty(
        name="Normal map green",
        items=(("UP", "Up (Blender)", "Green leans to the image's top, as in Blender"),
               ("DOWN", "Down", "Green leans to the image's bottom")),
        default="UP",
        description="Which way normal maps lean. Not checked in the game")
    node_texture: BoolProperty(
        name="Use image instead of material name",
        default=True,
        description="As in the .bin export; must match it, or the names differ")
    export_filter: EnumProperty(
        name="Materials of",
        items=(("selected", "Selected", "Selected objects"),
               ("visible", "Visible", "Visible objects"),
               ("collection", "Active Collection", "Objects in the active collection"),
               ("all", "All", "All objects in the file")),
        default="visible")

    def invoke(self, context, event):
        self.ask = True
        context.window_manager.fileselect_add(self)
        return {'RUNNING_MODAL'}

    def draw(self, context):
        self.layout.label(text="Experimental", icon='EXPERIMENTAL')
        for prop in ('maps', 'green', 'export_filter'):  # label above: the side panel is narrow
            self.layout.label(text=self.properties.bl_rna.properties[prop].name + ":")
            self.layout.prop(self, prop, text="")
        self.layout.prop(self, 'node_texture')
        self.layout.label(text="Alpha per material: Material > Dark BIN")

    def execute(self, context):
        PENDING.clear()
        objs = export_bin.get_objs_toexport(self.export_filter)
        materials, _ = export_bin.gather_materials(objs)
        p = mf.plan(self.directory, materials, objs, per_material=per_material(materials),
                    **options_of(self))
        if p.error:
            self.report({'ERROR'}, p.error)
            return {'CANCELLED'}
        if not any(t.files for t in p.textures) and not any(t.error for t in p.textures):
            self.report({'WARNING'}, "No materials to write")
            return {'CANCELLED'}
        if not self.ask:  # script: no questions, files that are not ours are kept
            for _ in mf.make(p):
                pass
            return finish(self, p, ())
        PENDING.update(plan=p, backup=set())
        # the popup and the modal run take over; this operator is done
        if foreign(p) or warnings(p):
            bpy.ops.dark_bin.mtl_confirm('INVOKE_DEFAULT')
        else:
            bpy.ops.dark_bin.mtl_run('INVOKE_DEFAULT')
        return {'FINISHED'}


class DARKBIN_OT_mtl_confirm(bpy.types.Operator):
    '''Files that are already there and are not ours: keep them or overwrite with a backup'''
    bl_idname = "dark_bin.mtl_confirm"
    bl_label = "Write material files?"
    bl_options = {'INTERNAL'}

    files: CollectionProperty(type=DARKBIN_MtlFile)
    warnings: StringProperty()  # one per line

    def invoke(self, context, event):
        self.files.clear()
        for f in foreign(PENDING["plan"]):
            item = self.files.add()
            item.name, item.why, item.old = f.name, f.why, ", ".join(f.old)
        self.warnings = "\n".join(warnings(PENDING["plan"]))
        return context.window_manager.invoke_props_dialog(self, width=520)

    def draw(self, context):
        col = self.layout.column()
        for line in filter(None, self.warnings.split("\n")):
            for i, part in enumerate(textwrap.wrap(line, 90)):
                col.label(text=part, icon='ERROR' if not i else 'BLANK1')
        if self.files:
            col.label(text="These files were not written by us, or were changed:")
        for item in self.files:
            row = col.row()
            row.label(text=item.name)
            row.prop_enum(item, "choice", "KEEP")
            row.prop_enum(item, "choice", "BACKUP")  # expand=True loses the labels in a popup
            why = item.why + (f" (replaces {item.old})" if item.old and item.old != item.name else "")
            for part in textwrap.wrap(why, 80):
                col.label(text=part, icon='BLANK1')
        col.label(text="OK writes the other files. Cancel writes nothing.")

    def execute(self, context):
        if "plan" not in PENDING:
            return {'CANCELLED'}
        PENDING["backup"] = {i.name for i in self.files if i.choice == "BACKUP"}
        bpy.ops.dark_bin.mtl_run('INVOKE_DEFAULT')
        return {'FINISHED'}

    def cancel(self, context):
        PENDING.clear()
        self.report({'INFO'}, "Material files: cancelled, nothing written")


class DARKBIN_OT_mtl_run(bpy.types.Operator):
    '''Make the maps one material at a time, then write'''
    bl_idname = "dark_bin.mtl_run"
    bl_label = "Write material files"
    bl_options = {'INTERNAL'}

    def invoke(self, context, event):
        if "plan" not in PENDING:
            return {'CANCELLED'}
        # its own copy: a second export started between two steps replaces PENDING
        self.plan, self.backup = PENDING["plan"], PENDING.get("backup", set())
        self.steps = mf.make(self.plan)
        wm = context.window_manager
        self.timer = wm.event_timer_add(0.05, window=context.window)
        wm.modal_handler_add(self)
        wm.progress_begin(0, max(1, len(self.plan.textures)))
        return {'RUNNING_MODAL'}

    def modal(self, context, event):
        if event.type == 'ESC':
            self.end(context)
            self.report({'INFO'}, "Material files: cancelled, nothing written")
            return {'CANCELLED'}
        if event.type != 'TIMER':
            return {'PASS_THROUGH'}
        try:
            done, total, name = next(self.steps)  # makes the previous material: Blender waits here
        except StopIteration:
            self.end(context)
            return finish(self, self.plan, self.backup)
        context.window_manager.progress_update(done)
        context.workspace.status_text_set(f"Material files: {name} ({done + 1}/{total}). Esc cancels")
        return {'RUNNING_MODAL'}

    def end(self, context):
        if PENDING.get("plan") is self.plan:
            PENDING.clear()
        context.window_manager.event_timer_remove(self.timer)
        context.window_manager.progress_end()
        context.workspace.status_text_set(None)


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
