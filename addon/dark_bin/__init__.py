"""Dark Engine static model (.bin) import/export for Blender 4.2+ (extension).

Based on nemyax's exporter and the Daraan fork 0.5.7 (io_scene_dark_bin.py on main).
"""

import json
import os
import textwrap

import bmesh
import bpy
from bpy.props import BoolProperty, EnumProperty, FloatProperty, IntProperty, StringProperty
from bpy_extras.io_utils import ExportHelper, ImportHelper, path_reference_mode

from . import bsp_adapter, export_bin, export_run, full_speed, import_bin, material_builder, material_ui, merge_faces, writer

DETAILS = export_bin.DETAILS


def labelled(layout, data, prop):
    """A menu with its label above: beside it, the label is cut at the default dialog width."""
    col = layout.column(align=True)
    col.label(text=data.bl_rna.properties[prop].name + ":")
    col.prop(data, prop, text="")


class ImportDarkBin(bpy.types.Operator, ImportHelper):
    '''Load a Dark Engine Static Model File'''
    bl_idname = "import_scene.dark_bin"
    bl_label = 'Import BIN'
    bl_options = {'PRESET', 'UNDO'}
    filename_ext = ".bin"
    check_extension = True

    filter_glob: StringProperty(
        default="*.bin",
        options={'HIDDEN'})
    use_collections: BoolProperty(
        name="Group in new collection",
        default=True,
        description="Group together in a new collection. Else in scene.")
    fancy_txtrepl: BoolProperty(
        name="Test pattern for replace0-3",
        default=True,
        description="Textures named replace0 to replace3 (the game fills them in) get a grid image."
                    " Off: loaded like other textures, for your own replace files")
    undo_cuts: BoolProperty(
        name="Undo BSP cuts",
        default=True,
        description="Join the pieces of faces that a BSP tree has cut")
    custom_normals: BoolProperty(
        name="Custom normals",
        default=True,
        description="Take the light normals from the file as custom normals. Off: flat shading")
    merge_flat: BoolProperty(
        name="Merge flat faces",
        default=False,
        description="Also merge neighbouring faces that lie in one plane, if material, texture and"
                    " (with custom normals) light fit. The results stay convex")
    dbl_pairs: BoolProperty(
        name="Double-sided faces to DBL",
        default=False,
        description="Keep only the front of double-sided faces and give the material the property"
                    " DBL. Only for materials whose faces all have a back with the same UVs")
    material_files: BoolProperty(
        name="Material files (.mtl)",
        default=True,
        description="Experimental. Also load bumps, highlights and glow from the .mtl files and maps beside"
                    " the textures. Off: only the textures")
    support_3ds_export: BoolProperty(
        name="For 3ds + BSP.exe (old way)",
        default=False,
        description="Experimental. VHots and joint axes as marker meshes, for a .3ds export and the"
                    " external BSP.exe. This add-on's .bin export refuses such a scene")
    path_mode: path_reference_mode

    def draw(self, context):
        for prop in ('use_collections', 'undo_cuts', 'custom_normals', 'merge_flat', 'dbl_pairs',
                     'material_files', 'fancy_txtrepl', 'support_3ds_export'):
            self.layout.prop(self, prop)

    def execute(self, context):
        try:
            lines, objs = import_bin.do_import(
                self.filepath, {k: getattr(self, k) for k in import_bin.OPTIONS})
        except import_bin.ImportFailed as e:
            import_bin.LAST.update(result=("ERROR", str(e)), lines=[])
            self.report({'ERROR'}, str(e))
            return {'CANCELLED'}
        for line in lines:
            print("[dark_bin]", line)
        level, sentence = import_bin.result(self.filepath, lines, objs)
        import_bin.LAST.update(result=(level, sentence), lines=lines)
        self.report({level}, sentence + DETAILS)
        return {'FINISHED'}


class ExportDarkBin(bpy.types.Operator, ExportHelper):
    '''Save a Dark Engine Static Model File'''
    bl_idname = "export_scene.dark_bin"
    bl_label = 'Export BIN'
    bl_options = {'PRESET'}
    filename_ext = ".bin"
    check_extension = True
    path_mode: path_reference_mode

    filter_glob: StringProperty(
        default="*.bin",
        options={'HIDDEN'})
    show_expert: BoolProperty(
        name="Expert options",
        default=False,
        description="Settings most models do not need. The guide says when each one helps")
    clear: BoolProperty(
        name="Use Alpha",
        default=True,
        description="The game uses the materials' transparency (Alpha, or TRANSP). Off: every"
                    " face opaque")
    bright: BoolProperty(
        name="Use Emission",
        default=True,
        description="The game uses the materials' glow (Emission, or ILLUM). Off: nothing glows")
    double_sided: BoolProperty(
        name="Double-sided materials (DBL)",
        default=True,
        description="Materials with the custom property DBL are visible from both sides. Cost:"
                    " twice their faces")
    bright_faces: BoolProperty(
        name="Unlit faces (bright)",
        default=True,
        description="Materials with the custom property bright ignore the game's lights")
    custom_props: BoolProperty(
        name="TRANSP / ILLUM properties",
        default=True,
        description="A material without a Principled BSDF takes transparency and glow from its"
                    " custom properties TRANSP and ILLUM. Off: opaque, no glow")
    fix_zero_normals: BoolProperty(
        name="Positive zero in normals",
        default=writer.FIX_ZERO_NORMALS,
        description="Writes -0.0 in normals as 0.0. Off: the old exporter's exact bytes, for"
                    " comparing files")
    vertex_normals: BoolProperty(
        name="Vertex normals (old exporter)",
        default=False, options={'HIDDEN'},
        description="Light normals from the vertex normals, ignoring Shading and the materials'"
                    " setting. Gives the old exporter's bytes (tests)")
    shading: EnumProperty(
        name="Shading",
        items=export_bin.SHADINGS,
        default=export_bin.DEFAULT_SHADING,
        description="How light falls on the faces in the game. A material can override it"
                    " (Material Properties > Dark BIN). The mesh is not changed")
    node_texture: BoolProperty(
        name="Texture name from image",
        default=True,
        description="Texture name = the Base Color image's name (wood.gif). Off: the material's"
                    " name")
    copy_textures: BoolProperty(
        name="Copy textures",
        default=True,
        description="Copies the textures that are missing into the folder txt16 beside the .bin."
                    " Never replaces a file")
    mtl_files: BoolProperty(
        name="Built .mtl files",
        default=True,
        description="Materials whose .mtl was built in Blender (Material Properties > Dark BIN): writes it into"
                    " the folder txt16 beside the .bin. Keeps files that are not from this material")
    sorting: EnumProperty(
        name="Draw order",
        items=(
            ("bsp", "Old exporter (for comparing)", "The old exporter's sort. Wrong order from some sides; for"
                                 " comparing with old files", 'NLA', 1),
            ("vgs", "By vertex group",
             "Faces in the alphabetical order of their vertex groups: you set the order. No cuts",
             'GROUP_VERTEX', 2),
            ("none", "Don't sort", "The mesh's own order. No cuts", 'BLANK', 3),
            ("tree", "Automatic (BSP tree)",
             "Right order from every side, with few cuts. Recommended", 'NONE', 4),
            ("visible", "By what is seen (test)",
             "For trees and bushes that are too big for the BSP tree. The order that shows the fewest errors from all"
             " round; only the faces that cost most are cut, while there is room. A few errors stay. Not for models"
             " that the BSP tree can hold", 'HIDE_OFF', 5)),
        default="tree",
        description="The order in which the game draws the faces")
    bsp_mode: EnumProperty(
        name="Faces to sort",
        items=(("full", "All faces", "Right for every object"),
               ("partial", "Only see-through faces",
                "Solid faces are written first and not cut: often a much smaller file. Only for objects without the"
                " Transparency (alpha) property in DromEd; with it the model looks wrong")),
        default="full",
        description="Which faces the tree orders")
    bsp_effort: EnumProperty(
        name="Search effort",
        items=(("fast", "Fast", "Quick tree, no search: the shortest export, often with more cuts"),
               ("normal", "Normal", "One search for fewer cuts. A model that is too big goes on as Thorough"),
               ("thorough", "Thorough", "Five different searches side by side, the best tree is kept. Longer export,"
                                        " more processor cores"),
               ("maximum", "Maximum", "As Thorough, with a much higher work limit for the exact order. The longest export"),
               ("custom", "Custom", "One search with a work limit that you set")),
        default=bsp_adapter.DEFAULT_EFFORT,
        description="How long the export searches for a tree with fewer cuts, which gives a smaller file."
                    " The same model and settings give the same file on every PC")
    bsp_work_millions: IntProperty(
        name="Work limit (millions)",
        default=bsp_adapter.EFFORTS[bsp_adapter.DEFAULT_EFFORT] // 1_000_000, min=0, max=100_000,
        description="Work of one search. Normal 250, Thorough 700, Maximum 5000 (the last two per each of"
                    " their five searches); 0 = no search")
    bsp_strategy: EnumProperty(  # tests and comparisons; the dialog shows Search effort
        name="Strategy",
        items=[(s, s, "") for s in bsp_adapter.STRATEGIES],
        default="auto", options={'HIDDEN'})
    bsp_traversal: EnumProperty(
        name="Traversal",
        items=[(p, p, "How we think the engine walks the tree. H0 fits what DromEd showed so far; leave it")
               for p in bsp_adapter.PRESETS],
        default="H0")
    bsp_repair: BoolProperty(
        name="Repair bad faces",
        default=True,
        description="Splits warped or non-convex faces, and those with over 64 edges, into triangles on a copy (your mesh is not"
                    " changed). Off: such faces cancel the export")
    bsp_planar_tol: FloatProperty(
        name="Planarity tolerance",
        default=bsp_adapter.DEFAULT_PLANAR_TOL, min=0.0, max=bsp_adapter.MAX_PLANAR_TOL,
        precision=3, step=0.1,
        description="How warped a face may be and stay whole (0 = strict). Higher: fewer"
                    " triangles, but warped faces may be drawn in the wrong order")
    bsp_hidden: BoolProperty(
        name="Leave out hidden faces",
        default=False,
        description="Does not write faces, or pieces of them, that lie inside a solid part, such as the end of a"
                    " beam in a wall. Smaller file. Not for objects that become see-through in the game, nor for a closed"
                    " body that the player can get into: its walls are missing from inside")
    bsp_free_planes: BoolProperty(
        name="Free split planes",
        default=bsp_adapter.DEFAULT_FREE_PLANES,
        description="Also splits between faces where that avoids a cut. Helps models with gaps"
                    " between crossing parts. Cost: up to 2x build time")
    bsp_sweep_planes: IntProperty(
        name="Sweep planes",
        default=bsp_adapter.DEFAULT_SWEEP_PLANES, min=0, max=bsp_adapter.MAX_SWEEP_PLANES,
        description="Also splits along fixed directions where that avoids a cut. 0 = off, 1 = 13 directions,"
                    " 2 = also the faces' own directions (up to 3x build time). A few models get a bigger file")
    bsp_graze: FloatProperty(
        name="Allowed overhang",
        default=0.0, min=0.0, max=bsp_adapter.MAX_GRAZE * 100, precision=3, step=1, subtype='PERCENTAGE',
        description="Percent of the model's size. A face is not cut if its piece across a split plane is no larger"
                    " than a square of this size: smaller file, but such pieces can be drawn in the wrong order."
                    " 0 = exact order. A model that is too big raises it by itself, up to 5 %")
    bsp_warp: EnumProperty(
        name="Not quite flat faces",
        items=(("SMALL", "Smaller file",
                "Slightly warped faces count as flat: fewer cuts, but faces next to them may be"
                " drawn in the wrong order from some sides"),
               ("ACCURATE", "Better order",
                "Faces next to warped faces in the right order. Cost: a bigger file (a rock: +11 %)")),
        default="SMALL",
        description="How faces that are only slightly warped are ordered. Without such faces both give"
                    " the same file")
    bsp_merge: EnumProperty(
        name="Merge faces",
        items=(("OFF", "Off", "Write the faces as they are"),
               ("FLAT", "Flat",
                "Merges faces in one plane into one face where material, UV and light fit."
                " Triangulated models get smaller. Cost: 2x build time"),
               ("FOLDED", "Folded (untested)",
                "Flat, plus faces meeting at a small angle become one polygon. Smaller round"
                " shapes. In the game such faces change shape where the edge of the screen cuts them, and"
                " thin gaps may show at the outline")),
        default="OFF")
    bsp_fold_angle: FloatProperty(
        name="Fold angle",
        default=merge_faces.FOLD_ANGLE, min=1.0, max=45.0, precision=1, step=100,
        description="Folded: how many degrees a face may turn away from the polygon it joins")
    use_origin: EnumProperty(
        name="Origin",
        items=(
            ("World", "World origin", "Model origin is at world origin", 'EMPTY_ARROWS', 1),
            ("Center", "Bounding Box center", "Bounding box center.", 'LIGHTPROBE_CUBEMAP', 2),
            ("Custom", "Object origin", "Use origin like defined in blender.", 'TRANSFORM_ORIGINS', 3)),
        default="Center")
    ask: BoolProperty(default=False, options={'HIDDEN', 'SKIP_SAVE'})  # set by invoke: may run in the background
    background: BoolProperty(
        name="Keep Blender responsive",
        default=True,
        description="Shows the progress and lets Esc cancel the export. Off: Blender waits until the"
                    " file is written")
    export_filter: EnumProperty(
        name="Objects",
        items=(
            ("selected", "Selected", "Only currently selected.", 'SELECT_SET', 1),
            ("visible", "Visible", "Hidden objects are ignored.", 'HIDE_OFF', 2),
            ("collection", "Active Collection", "Exports objects in the current active collection.", 'GROUP', 4),
            ("all", "All", "Export all objects in the file.", 'BLENDER', 8)),
        default="visible")
    batch: BoolProperty(
        name="One file per model",
        default=False,
        description="Each object without a parent is written with its children to its own .bin, named after"
                    " it. The file name above is not used. Existing files are replaced")

    def draw(self, context):
        layout = self.layout
        if not self.batch and export_bin.name_warning(self.filepath):  # the game's limit; the full sentence is in the report
            layout.label(text=f"File name too long (max. {export_bin.MAX_NAME_LEN})", icon='ERROR')
        labelled(layout, self.properties, 'export_filter')
        layout.prop(self, 'batch')
        labelled(layout, self.properties, 'use_origin')
        layout.prop(self, 'node_texture')
        layout.prop(self, 'copy_textures')
        labelled(layout, self.properties, 'shading')
        layout.prop(self, 'double_sided')
        labelled(layout, self.properties, 'sorting')
        if self.sorting in TREES:
            bsp = bsp_adapter.load()
            if not bsp or bsp.BACKEND != "native":
                layout.label(text=f"darkbsp backend: {bsp.BACKEND}" if bsp else "darkbsp missing", icon='ERROR')
            if self.sorting == 'tree':
                labelled(layout, self.properties, 'bsp_effort')
                if self.bsp_effort == 'custom':
                    layout.prop(self, 'bsp_work_millions')
                labelled(layout, self.properties, 'bsp_warp')
        changed = expert_changed(self)
        row = layout.row()
        row.alignment = 'LEFT'
        row.prop(self, 'show_expert', emboss=False, icon='DOWNARROW_HLT' if self.show_expert else 'RIGHTARROW',
                    text=f"Expert options ({len(changed)} changed)" if changed else "Expert options")
        if not self.show_expert:
            col = layout.column(align=True)
            for line in changed:  # options that stay active while hidden
                col.label(text=line, icon='BLANK1')
        else:
            box = layout.box()
            for prop in ('clear', 'bright', 'custom_props', 'bright_faces', 'mtl_files'):  # Positive zero, Traversal: tests only, not shown
                box.prop(self, prop)
            if self.sorting in TREES:
                box.label(text="BSP tree")
                labelled(box, self.properties, 'bsp_merge')
                if self.bsp_merge == "FOLDED":
                    box.prop(self, 'bsp_fold_angle')
                labelled(box, self.properties, 'bsp_mode')
                for prop in ('bsp_hidden', 'bsp_repair', 'bsp_planar_tol') + (
                        ('bsp_graze', 'bsp_free_planes', 'bsp_sweep_planes') if self.sorting == 'tree' else ()):
                    box.prop(self, prop)
                if export_run.available():
                    box.prop(self, 'background')
            box.operator(DARKBIN_OT_reset_expert.bl_idname, icon='LOOP_BACK')
        layout.separator()
        objs = export_bin.get_objs_toexport(self.export_filter)
        if self.batch:
            tops = [top for top, _ in export_bin.split_models(objs)[0]]
            folder = os.path.dirname(bpy.path.abspath(self.filepath))
            layout.label(text=f"Writes {len(tops)} file{'' if len(tops) == 1 else 's'}:")
            for name in export_bin.model_file_names(tops):
                exists = os.path.exists(os.path.join(folder, name))
                layout.label(text=name + " (replaces a file)" * exists)
            return
        layout.label(text=f"Exports {len(objs)} object{'' if len(objs) == 1 else 's'}:")
        for o in objs:
            layout.label(text=o.name + " (split planes only)" * export_bin.is_helper(o))

    def invoke(self, context, event):
        self.ask = True
        return super().invoke(context, event)

    def execute(self, context):
        if export_run.RUN:  # possible from a second window or a script
            self.report({'ERROR'}, "An export is still running. Wait for it, or cancel it with Esc")
            return {'CANCELLED'}
        options = {
            'clear': self.clear,
            'bright': self.bright,
            'use_origin': self.use_origin,
            'sorting': 'tree' if self.sorting in TREES else self.sorting,
            'export_filter': self.export_filter,
            'node_texture': self.node_texture,
            'copy_textures': self.copy_textures,
            'mtl_files': self.mtl_files,
            'double_sided': self.double_sided,
            'bright_faces': self.bright_faces,
            'custom_props': self.custom_props,
            'fix_zero_normals': self.fix_zero_normals,
            'vertex_normals': self.vertex_normals,
            'shading': self.shading,
            'bsp_mode': self.bsp_mode,
            'bsp_hidden': self.bsp_hidden,
            # Fast is plain greedy; a strategy set from a script (tests) wins
            'bsp_strategy': bsp_adapter.VISIBLE if self.sorting == 'visible' else
                            'greedy' if self.bsp_effort == 'fast' and self.bsp_strategy == 'auto' else self.bsp_strategy,
            'bsp_work_limit': (self.bsp_work_millions * 1_000_000 if self.bsp_effort == 'custom'
                               else bsp_adapter.EFFORTS[self.bsp_effort]),
            'bsp_portfolio': self.bsp_effort in bsp_adapter.PORTFOLIO_EFFORTS,
            'bsp_graze': self.bsp_graze / 100,
            'bsp_traversal': self.bsp_traversal,
            'bsp_repair': self.bsp_repair,
            'bsp_planar_tol': self.bsp_planar_tol,
            'bsp_free_planes': self.bsp_free_planes,
            'bsp_sweep_planes': self.bsp_sweep_planes,
            'bsp_warp': self.bsp_warp,
            'bsp_merge': self.bsp_merge,
            'bsp_fold_angle': self.bsp_fold_angle}
        for o in bpy.data.objects:  # Edit Mode keeps its changes apart from the mesh the export reads
            if o.mode == 'EDIT':
                o.update_from_editmode()
        path = os.path.abspath(bpy.path.abspath(self.filepath))  # a script may pass //model.bin
        folder = os.path.dirname(path)  # batch export
        if self.ask and self.background and self.sorting in TREES and export_run.available():
            return export_run.begin(self, export_bin.batch_steps(folder, options) if self.batch
                                    else export_bin.export_steps(path, options))
        win = None if bpy.app.background or self.sorting not in TREES else context.window
        full_speed.off()
        try:
            if win:  # Blender blocks during the build: say so first
                win.cursor_modal_set('WAIT')
                context.workspace.status_text_set("Building the BSP tree. Blender does not respond meanwhile"
                                                  " (large models: a minute or more)")
                try:
                    bpy.ops.wm.redraw_timer(type='DRAW_WIN_SWAP', iterations=1)
                except RuntimeError:  # no redraw here: the export runs anyway
                    pass
            if self.batch:
                msg, result = export_bin.do_batch(folder, options)
            else:
                msg, result = export_bin.do_export(path, options)
        finally:
            full_speed.restore()
            if win:
                win.cursor_modal_restore()
                context.workspace.status_text_set(None)
        return self.finish(self, msg, result)

    @staticmethod
    def finish(op, msg, result):
        """Report of a finished export, through the operator that ends it."""
        for line in export_bin.LAST_REPORT["lines"]:
            print("[dark_bin]", line)
        print("[dark_bin]", msg)
        if result == {'CANCELLED'}:
            op.report({'ERROR'}, msg)
        else:
            op.report({export_bin.LAST_REPORT["result"][0]}, msg + DETAILS)
        return result


TREES = ('tree', 'visible')  # draw orders that the darkbsp core makes
EXPERT = ('clear', 'bright', 'custom_props', 'bright_faces', 'mtl_files', 'fix_zero_normals', 'bsp_merge', 'bsp_fold_angle',
          'bsp_mode', 'bsp_hidden', 'bsp_repair', 'bsp_planar_tol', 'bsp_graze', 'bsp_free_planes', 'bsp_sweep_planes', 'bsp_traversal',
          'background')


def expert_changed(op):
    """'Name: value' for each expert option that differs from its default."""
    out = []
    for prop in EXPERT:
        rna, value = op.properties.bl_rna.properties[prop], getattr(op, prop)
        if rna.type == 'FLOAT':
            if abs(value - rna.default) < 1e-6:
                continue
            shown = f"{value:g}"
        elif value == rna.default:
            continue
        elif rna.type == 'BOOLEAN':
            shown = "on" if value else "off"
        elif rna.type == 'ENUM':
            shown = rna.enum_items[value].name
        else:
            shown = str(value)
        out.append(f"{rna.name}: {shown}")
    return out


class DARKBIN_OT_reset_expert(bpy.types.Operator):
    """Set every expert option back to its default"""
    bl_idname = "dark_bin.reset_expert"
    bl_label = "Reset to defaults"
    bl_options = {'INTERNAL'}

    def execute(self, context):
        op = getattr(context.space_data, "active_operator", None)
        if op is None or op.bl_idname != "EXPORT_SCENE_OT_dark_bin":
            return {'CANCELLED'}
        for prop in EXPERT:
            op.properties.property_unset(prop)
        return {'FINISHED'}


class SelectDarkBinPolys(bpy.types.Operator):
    '''Select the faces behind polygon ids of the last export report'''
    bl_idname = "dark_bin.select_polys"
    bl_label = "Select faces"
    bl_options = {'REGISTER', 'UNDO'}

    ids: StringProperty(name="Polygon ids", description="Comma-separated, as in the report")

    def execute(self, context):
        face_ids = export_bin.LAST_REPORT["face_ids"]
        want = {}
        for tok in self.ids.replace(" ", "").split(","):
            if tok.isdigit() and int(tok) < len(face_ids):
                name, fi = face_ids[int(tok)]
                want.setdefault(name, set()).add(fi)
        objs = [bpy.data.objects.get(n) for n in want]
        # export filter "all" also takes hidden objects and objects outside the view layer: they
        # cannot enter edit mode
        objs = [o for o in objs if o is not None and o.type == 'MESH' and o.name in context.view_layer.objects
                and o.visible_get()]
        if not objs:
            self.report({'WARNING'}, "No faces found for these ids (scene changed since export,"
                                     " or the objects are hidden or not in this view layer?)")
            return {'CANCELLED'}
        if context.object and context.object.mode != 'OBJECT':
            bpy.ops.object.mode_set(mode='OBJECT')
        for o in context.view_layer.objects:
            o.select_set(o in objs)
        context.view_layer.objects.active = objs[0]
        bpy.ops.object.mode_set(mode='EDIT')
        bpy.ops.mesh.select_mode(type='FACE')
        missed = 0
        for o in objs:
            bm = bmesh.from_edit_mesh(o.data)
            bm.faces.ensure_lookup_table()
            for f in bm.faces:
                f.select_set(False)
            for fi in want[o.name]:
                if fi < len(bm.faces):
                    bm.faces[fi].select_set(True)
                else:
                    missed += 1
            bmesh.update_edit_mesh(o.data)
        if missed:  # face ids are those of the evaluated mesh (modifiers can renumber them)
            self.report({'WARNING'}, f"{missed} face(s) not found: modifiers change face numbering")
        return {'FINISHED'}


ICONS = {"INFO": 'CHECKMARK', "WARNING": 'ERROR', "ERROR": 'CANCEL'}


class DARKBIN_PT_report(bpy.types.Panel):
    bl_label = "Dark BIN report"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = "Dark BIN"

    def draw(self, context):
        rep, imp = export_bin.LAST_REPORT, import_bin.LAST
        width, scale = context.region.width, context.preferences.system.ui_scale
        if export_run.RUN:
            export_run.draw(self.layout, lambda line: wrapped([line], width, scale))
            return

        def text(layout, line, icon='NONE'):
            col = layout.column(align=True)
            col.scale_y = 0.8  # tighter than Blender's rows
            for i, part in enumerate(wrapped([line], width, scale)):
                col.label(text=part, icon=icon if i == 0 else ('BLANK1' if icon != 'NONE' else 'NONE'))

        if not rep["result"] and not rep["lines"] and not imp["result"] and not material_ui.REPORT:
            self.layout.label(text="No export or import yet in this session.")
        if rep["result"] or rep["lines"]:
            box = self.layout.box()
            if rep["result"]:
                text(box, rep["result"][1], ICONS[rep["result"][0]])
            for m in rep["messages"]:
                text(box, m["text"], 'INFO' if m["level"] == "INFO" else ICONS[m["level"]])  # usually harmless
                if m["polys"]:
                    op = box.operator(SelectDarkBinPolys.bl_idname, text=m["button"], icon='RESTRICT_SELECT_OFF')
                    op.ids = ",".join(map(str, m["polys"]))
            for line in rep["lines"]:  # the technical record; the problems are above in plain words
                if not line.startswith(("warning: ", "error: ", "info: ")):
                    text(box, line)
        if imp["result"]:
            box = self.layout.box()
            text(box, imp["result"][1], ICONS[imp["result"][0]])
            for line in imp["lines"]:
                text(box, line)
        if material_ui.REPORT:
            box = self.layout.box()
            for line in material_ui.REPORT:
                text(box, line)


def wrapped(lines, width, scale):
    """Report lines cut to the panel's width in pixels: a label too long loses its middle."""
    # at scale 1: tabs and margins about 60 px, a character up to 7.5 px (paths with capitals)
    chars = max(20, int((width - 60 * scale) / (7.5 * scale)))
    return [part for line in lines for part in textwrap.wrap(line, chars, subsequent_indent="  ") or [""]]


def menu_func_import_bin(self, context):
    self.layout.operator(ImportDarkBin.bl_idname, text="Dark Engine Static Model (.bin)")


def menu_func_export_bin(self, context):
    self.layout.operator(ExportDarkBin.bl_idname, text="Dark Engine Static Model (.bin)")


class DARKBIN_PT_material(bpy.types.Panel):
    """Material properties: the shader the .bin export uses for this material's faces."""
    bl_label = "Dark BIN"
    bl_space_type = 'PROPERTIES'
    bl_region_type = 'WINDOW'
    bl_context = "material"

    @classmethod
    def poll(cls, context):
        return context.material is not None

    def draw(self, context):
        labelled(self.layout, context.material, "dark_shader")
        self.layout.prop(context.material, "dark_dbl")
        self.layout.prop(context.material, "dark_bright")
        row = self.layout.row()
        row.enabled = not context.material.dark_mtl_text  # then the text has the line
        labelled(row, context.material, "dark_mtl_alpha")
        m = context.material
        labelled(self.layout, m, "dark_split")
        if export_bin.SPLIT_KEY not in m and export_bin.split_mode(m):
            self.layout.label(text="From the custom property TRANSP 100", icon='INFO')


def custom_switch(key):
    """get and set of a check box that is the material's custom property `key` (1, or absent), so
    files with DBL / bright set by hand and scripts that set them keep working."""
    def get(self):
        return export_bin._flag(self, key)

    def set(self, value):
        if value:
            self[key] = 1
        elif key in self:
            del self[key]
    return get, set


def build_label():
    """Version and source commit, from the build_info.json that a release zip carries."""
    try:
        with open(os.path.join(os.path.dirname(__file__), "build_info.json"), encoding="utf-8") as f:
            info = json.load(f)
        return f"Version {info['version']}, commit {info['commit']}"
    except (OSError, ValueError, KeyError):
        return "Development build (no commit recorded)"


class DARKBIN_AP_preferences(bpy.types.AddonPreferences):
    bl_idname = __package__

    def draw(self, context):
        self.layout.label(text=build_label())


CLASSES = (DARKBIN_AP_preferences, ImportDarkBin, ExportDarkBin, export_run.DARKBIN_OT_export_run,
           export_run.DARKBIN_OT_export_block, DARKBIN_OT_reset_expert, SelectDarkBinPolys, DARKBIN_PT_report, DARKBIN_PT_material)


def register():
    for c in CLASSES:
        bpy.utils.register_class(c)
    bpy.types.Material.dark_shader = EnumProperty(
        name="Shading", items=export_bin.SHADERS, default=export_bin.DEFAULT_SHADER,
        description="Light normals of this material's faces in the exported .bin, instead of the"
                    " export option. The Blender mesh is not changed")
    bpy.types.Material.dark_split = EnumProperty(
        name="BSP split planes", items=export_bin.SPLITS, get=export_bin.split_get, set=export_bin.split_set,
        description="Split planes set by hand, for the Draw order Automatic (BSP tree). A plane is used where"
                    " faces have to be cut apart and it has faces on both sides")
    get, set = custom_switch("DBL")
    bpy.types.Material.dark_dbl = BoolProperty(
        name="Double-sided (DBL)", get=get, set=set,
        description="The game shows this material's faces from both sides (custom property DBL). Cost:"
                    " twice its faces in the .bin")
    get, set = custom_switch("bright")
    bpy.types.Material.dark_bright = BoolProperty(
        name="Unlit (bright)", get=get, set=set,
        description="The game's lights do not change this material's faces (custom property bright)")
    bpy.types.TOPBAR_MT_file_import.append(menu_func_import_bin)
    bpy.types.TOPBAR_MT_file_export.append(menu_func_export_bin)
    material_ui.register()
    material_builder.register()


def unregister():
    export_run.stop()
    material_builder.unregister()
    material_ui.unregister()
    bpy.types.TOPBAR_MT_file_export.remove(menu_func_export_bin)
    bpy.types.TOPBAR_MT_file_import.remove(menu_func_import_bin)
    del bpy.types.Material.dark_shader, bpy.types.Material.dark_dbl, bpy.types.Material.dark_bright
    del bpy.types.Material.dark_split
    for c in reversed(CLASSES):
        bpy.utils.unregister_class(c)
