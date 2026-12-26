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
    clear: BoolProperty(
        name="Use Alpha",
        default=True,
        description="Use the Alpha value from Material->Surface")
    bright: BoolProperty(
        name="Use Emission",
        default=True,
        description="Use the Emission value from Material->Surface."
                    " Preferred is Strength from Emission node, else highest R,G or B")
    double_sided: BoolProperty(
        name="Double-sided (DBL)",
        default=True,
        description="Materials with the custom property DBL: export each face twice, the copy"
                    " with reversed winding and the opposite normal")
    bright_faces: BoolProperty(
        name="Unlit faces (bright)",
        default=True,
        description="Materials with the custom property bright: faces are not lit by vertex"
                    " normals (polygon type without the lighting bits)")
    custom_props: BoolProperty(
        name="TRANSP / ILLUM properties",
        default=True,
        description="Materials without a Principled BSDF: take alpha and illumination from the"
                    " custom properties TRANSP and ILLUM (NewDark Toolkit)")
    fix_zero_normals: BoolProperty(
        name="Positive zero in normals",
        default=writer.FIX_ZERO_NORMALS,
        description="Write -0.0 face normal components as 0.0 (WIP branch fix). Off gives the"
                    " old exporter's bytes")
    vertex_normals: BoolProperty(
        name="Vertex normals (old exporter)",
        default=False, options={'HIDDEN'},
        description="Light normals from the vertex normals, ignoring Shading and the materials'"
                    " setting. Gives the old exporter's bytes (tests)")
    shading: EnumProperty(
        name="Shading",
        items=export_bin.SHADINGS,
        default=export_bin.DEFAULT_SHADING,
        description="Light normals written to the file. A material can override this (Material"
                    " Properties > Dark BIN). The Blender mesh is not changed")
    node_texture: BoolProperty(
        name="Use image instead of material name",
        default=True,
        description="Use the Base Color image instead of the material name"
                    " for the models textures.")
    sorting: EnumProperty(
        name="Sort",
        items=(
            ("bsp", "BSP", "May increase the polygon count unpredictably;"
                           " use only if you need transparency support", 'NLA', 1),
            ("vgs", "By vertex group",
             "Follow the alphabetical order of vertex group names", 'GROUP_VERTEX', 2),
            ("none", "Don't sort", "", 'BLANK', 3),
            ("tree", "BSP tree (darkbsp)",
             "Sort with the darkbsp core: a real BSP tree with few cuts", 'NONE', 4)),
        default="vgs")
    bsp_mode: EnumProperty(
        name="Mode",
        items=(("default", "Core default", "darkbsp.DEFAULT_MODE: full, every polygon ordered"),
               ("full", "Full", "Order every polygon"),
               ("partial", "Partial (weaker)",
                "Order translucent polygons only. Weaker: NewDark does not depth-test faces inside"
                " an object (DromEd test 2026-12-24), so opaque faces can show through each other."
                " Smaller files")),
        default="default")
    bsp_strategy: EnumProperty(
        name="Strategy",
        items=[(s, s, "") for s in bsp_adapter.STRATEGIES],
        default="auto")
    bsp_time_budget: FloatProperty(
        name="Search budget (s)",
        default=5.0, min=0.0, max=bsp_adapter.MAX_BUDGET_S,
        description="Time cap for the search when the greedy tree does not fit (auto, restarts)")
    bsp_traversal: EnumProperty(
        name="Traversal",
        items=[(p, p, "Engine traversal model preset") for p in bsp_adapter.PRESETS],
        default="H0")
    bsp_repair: BoolProperty(
        name="Repair bad faces",
        default=True,
        description="Triangulate non-planar / non-convex faces on a temporary copy (never the"
                    " scene's mesh) and build again")
    bsp_planar_tol: FloatProperty(
        name="Planarity tolerance",
        default=bsp_adapter.DEFAULT_PLANAR_TOL, min=0.0, max=bsp_adapter.MAX_PLANAR_TOL,
        precision=3, step=0.1,
        description="Allowed warp of a face: off-plane distance / face diameter (0 = strict)."
                    " Warped faces within it are kept as they are")
    bsp_free_planes: BoolProperty(
        name="Free split planes",
        default=bsp_adapter.DEFAULT_FREE_PLANES,
        description="Also split on planes between faces that are no face's plane, where that"
                    " avoids a cut")
    bsp_sweep_planes: IntProperty(
        name="Sweep planes",
        default=bsp_adapter.DEFAULT_SWEEP_PLANES, min=0, max=bsp_adapter.MAX_SWEEP_PLANES,
        description="Extra cut-free split planes: 0 off; 1 = 13 fixed directions;"
                    " 2 = also face directions, slower")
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
        layout.prop(self, 'clear', icon='XRAY')
        layout.prop(self, 'bright', icon='LIGHT')
        layout.prop(self, 'node_texture', icon='FILE_IMAGE')
        for prop in ('shading', 'double_sided', 'bright_faces', 'custom_props', 'fix_zero_normals'):
            layout.prop(self, prop)
        for prop in ('sorting', 'use_origin', 'export_filter'):
            layout.prop(self, prop)
        if self.sorting == 'tree':
            box = layout.box()
            bsp = bsp_adapter.load()
            box.label(text=f"darkbsp backend: {bsp.BACKEND}" if bsp else "darkbsp missing",
                      icon='NONE' if bsp and bsp.BACKEND == "native" else 'ERROR')
            for prop in ('bsp_mode', 'bsp_strategy', 'bsp_time_budget', 'bsp_traversal', 'bsp_repair',
                         'bsp_planar_tol', 'bsp_free_planes', 'bsp_sweep_planes', 'bsp_merge'):
                box.prop(self, prop)
            if self.bsp_merge == "FOLDED":
                box.prop(self, 'bsp_fold_angle')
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
            'bsp_strategy': self.bsp_strategy,
            'bsp_time_budget': self.bsp_time_budget,
            'bsp_traversal': self.bsp_traversal,
            'bsp_repair': self.bsp_repair,
            'bsp_planar_tol': self.bsp_planar_tol,
            'bsp_free_planes': self.bsp_free_planes,
            'bsp_sweep_planes': self.bsp_sweep_planes,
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
