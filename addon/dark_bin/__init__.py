"""Dark Engine static model (.bin) import/export for Blender 4.5+ (extension).

Based on nemyax's exporter and the Daraan fork 0.5.7 (io_scene_dark_bin.py on main).
"""

import bpy
from bpy.props import BoolProperty, EnumProperty, StringProperty
from bpy_extras.io_utils import ExportHelper, ImportHelper, path_reference_mode

from . import export_bin, import_bin


class ImportDarkBin(bpy.types.Operator, ImportHelper):
    '''Load a Dark Engine Static Model File'''
    bl_idname = "import_scene.dark_bin"
    bl_label = 'Import BIN'
    bl_options = {'PRESET'}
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
    convert_gif: BoolProperty(
        name="Convert gifs",
        default=True,
        description="Gifs will be converted to png and packed in the file."
                    " Blank image on failure. Not using this option will print warnings")
    support_3ds_export: BoolProperty(
        name="(Experimental) Oldschool VHots+Axis",
        default=False,
        description="To be used with 3ds export and extern bsp.exe."
                    " NOT COMPATIBLE with static exporter")
    path_mode: path_reference_mode

    def draw(self, context):
        self.layout.prop(self, 'use_collections', icon='GROUP')
        self.layout.prop(self, 'fancy_txtrepl', icon='TEXTURE_DATA')
        self.layout.prop(self, 'convert_gif', icon='PACKAGE')
        self.layout.prop(self, 'support_3ds_export', icon='ERROR')

    def execute(self, context):
        options = {
            'use_collections': self.use_collections,
            'fancy_txtrepl': self.fancy_txtrepl,
            'convert_gif': self.convert_gif,
            'support_3ds_export': self.support_3ds_export}
        msg, result = import_bin.do_import(self.filepath, options)
        print(msg)
        return result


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
            ("none", "Don't sort", "", 'BLANK', 3)),
        default="vgs")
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
        layout.prop(self, 'clear', icon='XRAY')
        layout.prop(self, 'bright', icon='LIGHT')
        layout.prop(self, 'node_texture', icon='FILE_IMAGE')
        for prop in ('sorting', 'use_origin', 'export_filter'):
            layout.prop(self, prop)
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
            'node_texture': self.node_texture}
        msg, result = export_bin.do_export(self.filepath, options)
        if result == {'CANCELLED'}:
            self.report({'ERROR'}, msg)
        print(msg)
        return result


def menu_func_import_bin(self, context):
    self.layout.operator(ImportDarkBin.bl_idname, text="Dark Engine Static Model (.bin)")


def menu_func_export_bin(self, context):
    self.layout.operator(ExportDarkBin.bl_idname, text="Dark Engine Static Model (.bin)")


def register():
    bpy.utils.register_class(ImportDarkBin)
    bpy.utils.register_class(ExportDarkBin)
    bpy.types.TOPBAR_MT_file_import.append(menu_func_import_bin)
    bpy.types.TOPBAR_MT_file_export.append(menu_func_export_bin)


def unregister():
    bpy.types.TOPBAR_MT_file_export.remove(menu_func_export_bin)
    bpy.types.TOPBAR_MT_file_import.remove(menu_func_import_bin)
    bpy.utils.unregister_class(ExportDarkBin)
    bpy.utils.unregister_class(ImportDarkBin)
