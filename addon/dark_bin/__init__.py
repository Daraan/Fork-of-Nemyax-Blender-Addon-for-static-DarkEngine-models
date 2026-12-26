"""Dark Engine static model (.bin) import/export for Blender 4.5+ (extension).

Based on nemyax's exporter and the Daraan fork 0.5.7 (io_scene_dark_bin.py on main).
"""

import bmesh
import bpy
from bpy.props import BoolProperty, EnumProperty, FloatProperty, IntProperty, StringProperty
from bpy_extras.io_utils import ExportHelper, ImportHelper, path_reference_mode

from . import bsp_adapter, export_bin, import_bin, merge_faces, writer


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
        name="Use fancy replace0.gif",
        default=True,
        description="Uses special images for replace# image names."
                    " Deactivate if you have a custom replace# texture")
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
    support_3ds_export: BoolProperty(
        name="(Experimental) Oldschool VHots+Axis",
        default=False,
        description="To be used with 3ds export and extern bsp.exe."
                    " NOT COMPATIBLE with static exporter")
    path_mode: path_reference_mode

    def draw(self, context):
        self.layout.prop(self, 'use_collections', icon='GROUP')
        for prop in ('undo_cuts', 'custom_normals', 'merge_flat', 'dbl_pairs'):
            self.layout.prop(self, prop)
        self.layout.prop(self, 'fancy_txtrepl', icon='TEXTURE_DATA')
        self.layout.prop(self, 'support_3ds_export', icon='ERROR')

    def execute(self, context):
        try:
            lines, _ = import_bin.do_import(
                self.filepath, {k: getattr(self, k) for k in import_bin.OPTIONS})
        except import_bin.ImportFailed as e:
            self.report({'ERROR'}, str(e))
            return {'CANCELLED'}
        for line in lines:
            print("[dark_bin]", line)
        self.report({'INFO'}, "\n".join(lines))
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
        description="Show the settings most models do not need. Each one says what it gains and"
                    " what it costs")
    clear: BoolProperty(
        name="Use Alpha",
        default=True,
        description="Switch in the file: the game uses the materials' transparency. The value is"
                    " the Principled BSDF's Alpha, or TRANSP for other materials (see TRANSP /"
                    " ILLUM). Off: every face opaque in the game, whatever the material says")
    bright: BoolProperty(
        name="Use Emission",
        default=True,
        description="Switch in the file: the game uses the materials' glow. The value is the"
                    " Emission strength (Emission node, else the highest of R, G, B of Emission), or"
                    " ILLUM for other materials. Off: nothing glows in the game")
    double_sided: BoolProperty(
        name="Double-sided (DBL)",
        default=True,
        description="Materials with the custom property DBL get a back face: visible from both"
                    " sides. Cost: twice the faces of those materials. Off: such faces are seen from"
                    " the front only")
    bright_faces: BoolProperty(
        name="Unlit faces (bright)",
        default=True,
        description="Materials with the custom property bright ignore the game's lights (always"
                    " full brightness). Off: they are lit like the rest")
    custom_props: BoolProperty(
        name="TRANSP / ILLUM properties",
        default=True,
        description="Where the values come from for a material without a Principled BSDF: its"
                    " custom properties TRANSP and ILLUM (as the NewDark Toolkit does). Off: such"
                    " materials count as opaque and unlit. Use Alpha / Use Emission still decide"
                    " whether the game uses the values")
    fix_zero_normals: BoolProperty(
        name="Positive zero in normals",
        default=writer.FIX_ZERO_NORMALS,
        description="Writes -0.0 in face normals as 0.0. No visible change is known; off gives"
                    " exactly the old exporter's bytes, for comparing files")
    vertex_normals: BoolProperty(
        name="Vertex normals (old exporter)",
        default=False, options={'HIDDEN'},
        description="Light normals from the vertex normals, ignoring Shading and the materials'"
                    " setting. Gives the old exporter's bytes (tests)")
    shading: EnumProperty(
        name="Shading",
        items=export_bin.SHADINGS,
        default=export_bin.DEFAULT_SHADING,
        description="How light falls on the faces in the game. A material can override this"
                    " (Material Properties > Dark BIN). The Blender mesh is not changed")
    node_texture: BoolProperty(
        name="Use image instead of material name",
        default=True,
        description="The texture name in the file is the Base Color image's name (wood.gif)."
                    " Off: the material's name, for textures you name by hand")
    sorting: EnumProperty(
        name="Sort",
        items=(
            ("bsp", "BSP (old)", "The old exporter's sort (nemyax, 2016): cuts faces and writes one"
                                 " fixed list, so the order is wrong from some sides wherever a"
                                 " tree is needed. For comparing with old files", 'NLA', 1),
            ("vgs", "By vertex group",
             "Faces in the alphabetical order of their vertex group names: you set the draw order"
             " by hand. Nothing is cut", 'GROUP_VERTEX', 2),
            ("none", "Don't sort", "Faces in the mesh's own order. Nothing is cut", 'BLANK', 3),
            ("tree", "BSP tree (darkbsp)",
             "A real BSP tree with few cuts: every face drawn in the right order from every side",
             'NONE', 4)),
        default="tree")
    bsp_mode: EnumProperty(
        name="Mode",
        items=(("full", "Full", "Every face drawn in the right order"),
               ("partial", "Partial (weaker)",
                "Gain: smaller file. Cost: only see-through faces are ordered, and NewDark does not"
                " depth-test faces inside an object (DromEd test 2026-12-24), so solid faces can"
                " show through each other")),
        default="full")
    bsp_effort: EnumProperty(
        name="Search effort",
        items=(("fast", "Fast", "The quick tree only, no search. The largest test model (5000"
                                " faces, DTrees): about 6 s"),
               ("normal", "Normal", "Searches for a tree with fewer cuts. Small models: under a"
                                    " second. DTrees: about 35 s, file 6 % smaller"),
               ("thorough", "Thorough", "Searches longer. DTrees: about 50 s; it fits with less"
                                        " relaxed order there, which costs some bytes"),
               ("maximum", "Maximum", "The full search. DTrees: about 3 min, file 15 % smaller,"
                                      " less relaxed order. Blender does not respond until done"),
               ("custom", "Custom", "Set the work limit yourself")),
        default=bsp_adapter.DEFAULT_EFFORT,
        description="More effort: fewer cuts, longer export. The same model and setting give the"
                    " same file on every PC. Times are whole exports, also of a model that is"
                    " built again with relaxed order to fit the size limit")
    bsp_work_millions: IntProperty(
        name="Work limit (millions)",
        default=bsp_adapter.EFFORTS[bsp_adapter.DEFAULT_EFFORT] // 1_000_000, min=0, max=100_000,
        description="The search's work limit. Normal is 250, Thorough 700, Maximum 5000; 0 = no"
                    " search. DTrees takes about 1 s per 10 million")
    bsp_strategy: EnumProperty(  # tests and comparisons; the dialog shows Search effort
        name="Strategy",
        items=[(s, s, "") for s in bsp_adapter.STRATEGIES],
        default="auto", options={'HIDDEN'})
    bsp_traversal: EnumProperty(
        name="Traversal",
        items=[(p, p, "How the engine is assumed to walk the tree. H0 is what NewDark does as far"
                      " as tested; the others are for an engine that does not") for p in bsp_adapter.PRESETS],
        default="H0")
    bsp_repair: BoolProperty(
        name="Repair bad faces",
        default=True,
        description="Warped or non-convex faces are split into triangles on a copy (your mesh is"
                    " not changed), and the tree is built again. Gain: the export works. Cost: more"
                    " faces and a second build. Off: such faces cancel the export")
    bsp_planar_tol: FloatProperty(
        name="Planarity tolerance",
        default=bsp_adapter.DEFAULT_PLANAR_TOL, min=0.0, max=bsp_adapter.MAX_PLANAR_TOL,
        precision=3, step=0.1,
        description="How warped a face may be and still be kept whole (off-plane distance / face"
                    " size; 0 = strict). Higher: fewer triangles from Repair. Cost: a warped face"
                    " can be drawn in the wrong order")
    bsp_free_planes: BoolProperty(
        name="Free split planes",
        default=bsp_adapter.DEFAULT_FREE_PLANES,
        description="Also splits on planes that pass between two faces, where that avoids a cut."
                    " Gain: models with gaps between crossing parts (bottles in a crate: 10 % smaller"
                    " file, no cut). Cost: build up to about 2 times slower (DTrees 70 -> 105 s);"
                    " on dense models the extra plane normals can make the file a little bigger"
                    " (DTrees +0.5 %). Independent of Sweep planes")
    bsp_sweep_planes: IntProperty(
        name="Sweep planes",
        default=bsp_adapter.DEFAULT_SWEEP_PLANES, min=0, max=bsp_adapter.MAX_SWEEP_PLANES,
        description="Another source of planes that cut nothing, independent of Free split planes:"
                    " 1 = 13 fixed directions, 2 = also along the faces' own directions. 0 = off."
                    " Gain: helps some models with gaps (bottles in a crate). Cost: each direction"
                    " used adds a plane normal, so on most test models the file got bigger (up to"
                    " +7 %); level 2 builds up to about 3 times slower. Leave at 0 unless a model"
                    " gains")
    bsp_warp: EnumProperty(
        name="Warped faces",
        items=(("SMALL", "Smaller file",
                "A slightly warped face counts as flat for its neighbours too: fewer cuts. Cost:"
                " near warped faces a pair may be drawn in the wrong order from some side (a rock"
                " with 44 warped faces: 1251 such pairs)"),
               ("ACCURATE", "More accurate",
                "Only a face's own warp is allowed slack, flat faces are ordered exactly. Gain:"
                " the rock above 156 pairs instead of 1251. Cost: more cuts, file 11 % bigger"
                " there. Applies to the tree without relaxed order; a model that only fits with"
                " relaxed order gets the Smaller file rule for it (the report says so)")),
        default="SMALL",
        description="Size against correctness for faces that are not quite flat. A model without"
                    " warped faces gives the same file with both. The other way to exact order:"
                    " Planarity tolerance 0 (Expert options) splits every warped face into"
                    " triangles")
    bsp_merge: EnumProperty(
        name="Merge faces",
        items=(("OFF", "Off", "Write the faces as they are"),
               ("FLAT", "Flat",
                "Merge faces of one material that lie in one plane into one convex face, where one"
                " UV map and one light normal (or a linear change of it) fit all of them, and"
                " remove corners on straight edges. The tree is built with and without merging and"
                " the smaller one is written, so the build takes about twice as long"),
               ("FOLDED", "Folded (not checked in the game)",
                "Flat, and then, after the tree is built, faces that meet at a small angle become"
                " one folded polygon where material, UV and light normal fit at the shared corners."
                " Smaller files for round shapes. Not checked in the game: the 1998 viewer leaves"
                " thin gaps at the outline of such polygons")),
        default="OFF")
    bsp_fold_angle: FloatProperty(
        name="Fold angle",
        default=merge_faces.FOLD_ANGLE, min=1.0, max=45.0, precision=1, step=100,
        description="Merge faces, Folded: how many degrees a face may turn away from the folded"
                    " polygon it becomes a part of")
    use_origin: EnumProperty(
        name="Origin",
        items=(
            ("World", "World origin", "Model origin is at world origin", 'EMPTY_ARROWS', 1),
            ("Center", "Bounding Box center", "Bounding box center.", 'LIGHTPROBE_CUBEMAP', 2),
            ("Custom", "Object origin", "Use origin like defined in blender.", 'TRANSFORM_ORIGINS', 3)),
        default="Center")
    export_filter: EnumProperty(
        name="Export only",
        items=(
            ("selected", "Selected", "Only currently selected.", 'SELECT_SET', 1),
            ("visible", "Visible", "Hidden objects are ignored.", 'HIDE_OFF', 2),
            ("collection", "Active Collection", "Exports objects in the current active collection.", 'GROUP', 4),
            ("all", "All", "Export all objects in the file.", 'BLENDER', 8)),
        default="visible")

    def draw(self, context):
        layout = self.layout
        if context.active_object and context.active_object.mode == 'EDIT':
            layout.label(text="You are in Edit Mode.\nMesh data maybe not up to date", icon='ERROR')
        if export_bin.name_warning(self.filepath):
            layout.label(text=f"File name over {export_bin.MAX_NAME_LEN} characters: DromEd"
                              " will not load it", icon='ERROR')
        layout.prop(self, 'sorting')
        if self.sorting == 'tree':
            bsp = bsp_adapter.load()
            if not bsp or bsp.BACKEND != "native":
                layout.label(text=f"darkbsp backend: {bsp.BACKEND}" if bsp else "darkbsp missing", icon='ERROR')
            layout.prop(self, 'bsp_effort')
            if self.bsp_effort == 'custom':
                layout.prop(self, 'bsp_work_millions')
            layout.prop(self, 'bsp_warp')
        for prop in ('shading', 'node_texture', 'double_sided', 'use_origin', 'export_filter'):
            layout.prop(self, prop)
        layout.prop(self, 'show_expert', icon='PREFERENCES')
        if self.show_expert:
            box = layout.box()
            box.prop(self, 'clear', icon='XRAY')
            box.prop(self, 'bright', icon='LIGHT')
            for prop in ('custom_props', 'bright_faces', 'fix_zero_normals'):
                box.prop(self, prop)
            if self.sorting == 'tree':
                box.label(text="BSP tree")
                box.prop(self, 'bsp_merge')
                if self.bsp_merge == "FOLDED":
                    box.prop(self, 'bsp_fold_angle')
                for prop in ('bsp_mode', 'bsp_repair', 'bsp_planar_tol', 'bsp_free_planes',
                             'bsp_sweep_planes', 'bsp_traversal'):
                    box.prop(self, prop)
        layout.separator()
        layout.label(text="-- Objects to be exported --")
        for o in export_bin.get_objs_toexport(self.export_filter):
            layout.label(text=o.name)

    def execute(self, context):
        options = {
            'clear': self.clear,
            'bright': self.bright,
            'use_origin': self.use_origin,
            'sorting': self.sorting,
            'export_filter': self.export_filter,
            'node_texture': self.node_texture,
            'double_sided': self.double_sided,
            'bright_faces': self.bright_faces,
            'custom_props': self.custom_props,
            'fix_zero_normals': self.fix_zero_normals,
            'vertex_normals': self.vertex_normals,
            'shading': self.shading,
            'bsp_mode': self.bsp_mode,
            # Fast is plain greedy; a strategy set from a script (tests) wins
            'bsp_strategy': 'greedy' if self.bsp_effort == 'fast' and self.bsp_strategy == 'auto' else self.bsp_strategy,
            'bsp_work_limit': (self.bsp_work_millions * 1_000_000 if self.bsp_effort == 'custom'
                               else bsp_adapter.EFFORTS[self.bsp_effort]),
            'bsp_traversal': self.bsp_traversal,
            'bsp_repair': self.bsp_repair,
            'bsp_planar_tol': self.bsp_planar_tol,
            'bsp_free_planes': self.bsp_free_planes,
            'bsp_sweep_planes': self.bsp_sweep_planes,
            'bsp_warp': self.bsp_warp,
            'bsp_merge': self.bsp_merge,
            'bsp_fold_angle': self.bsp_fold_angle}
        msg, result = export_bin.do_export(self.filepath, options)
        lines = export_bin.LAST_REPORT["lines"]
        long_name = export_bin.name_warning(self.filepath)
        if long_name and result == {'FINISHED'}:  # written anyway; every sort mode
            lines.append("warning: " + long_name)
            self.report({'WARNING'}, long_name)
        if export_bin.LAST_REPORT["relaxed"]:  # tree over the size limits, relaxed cut rule used
            self.report({'WARNING'}, export_bin.LAST_REPORT["relaxed"])
        for line in export_bin.LAST_REPORT["textures"]:
            self.report({'WARNING'}, line)
        for line in lines:
            print("[dark_bin]", line)
        self.report({'INFO'}, "\n".join(lines))
        if result == {'CANCELLED'}:
            self.report({'ERROR'}, msg)
        print(msg)
        return result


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


class DARKBIN_PT_report(bpy.types.Panel):
    bl_label = "Dark BIN export report"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = "Dark BIN"

    def draw(self, context):
        rep = export_bin.LAST_REPORT
        if not rep["lines"]:
            self.layout.label(text="No export yet in this session.")
        for line in rep["lines"]:
            self.layout.label(text=line)
        for code, polys in rep["items"]:
            op = self.layout.operator(SelectDarkBinPolys.bl_idname,
                                      text=f"Select {code} ({len(polys)})", icon='RESTRICT_SELECT_OFF')
            op.ids = ",".join(map(str, polys))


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
        self.layout.prop(context.material, "dark_shader")


CLASSES = (ImportDarkBin, ExportDarkBin, SelectDarkBinPolys, DARKBIN_PT_report, DARKBIN_PT_material)


def register():
    for c in CLASSES:
        bpy.utils.register_class(c)
    bpy.types.Material.dark_shader = EnumProperty(
        name="Shading", items=export_bin.SHADERS, default=export_bin.DEFAULT_SHADER,
        description="Light normals of this material's faces in the exported .bin, instead of the"
                    " export option. The Blender mesh is not changed")
    bpy.types.TOPBAR_MT_file_import.append(menu_func_import_bin)
    bpy.types.TOPBAR_MT_file_export.append(menu_func_export_bin)


def unregister():
    bpy.types.TOPBAR_MT_file_export.remove(menu_func_export_bin)
    bpy.types.TOPBAR_MT_file_import.remove(menu_func_import_bin)
    del bpy.types.Material.dark_shader
    for c in reversed(CLASSES):
        bpy.utils.unregister_class(c)
