"""Screenshots of the add-on's UI in a real Blender window, driven by simulated clicks, for docs/dev.

    blender --enable-event-simulate --window-geometry 60 60 1280 800 MODEL.blend \
        --python tools/docs_media/ui_capture.py -- OUTDIR SCENARIO

Not with -b: a screenshot needs a window. Run it with BLENDER_USER_RESOURCES at a throwaway folder
and TEMP there too, because Blender writes its session recovery to TEMP (docs/dev/docs-media.md).
The file browser shows the folder of the .blend: keep it neutral.
Blender ignores the real mouse while events are simulated; the script quits Blender at the end.
All scenarios but install register the add-on of this repository, so the profile can be empty. They need
the native core in core/python (core/build_wheel.sh).

Scenarios: export  the whole way from File > Export to the selected faces of an entry of the report
           usage   import a .bin, look at it, change it, export it (start with an empty my_vase.blend beside vase.bin)
           cuts    the model beside the .blend with and without "Undo BSP cuts", side by side
           shading the same with and without "Custom normals"
           report  the twin doors exported, with the face of the first warning selected
           error   a warped and a non-convex face, "Repair bad faces" off: refused, the first one selected
           overhang the DTrees tree, over the size limit: written with an allowed overhang
                   (these three build their own scene and write into OUTDIR; start with any .blend)
           material  the settings of a material and a vhot (lantern.blend of the examples)
           joint     the limits of a moving part (doors.blend)
           install install the zip from disk, check the File > Export entry (profile without the add-on; beside the
                   .blend only dark_bin-0.6.0.zip)
           mtl       write the .mtl files and maps of a copy of the example chest (no maps in its txt16 yet)
           mtl_alpha the setting "Alpha in .mtl" of a material of the chest
           mtl_files the same folder afterwards: the files, an edit by hand, the question before it is replaced
           mtl_import import chest.bin with its .mtl files into the empty .blend beside it: model, report, nodes
Writes numbered PNGs and OUTDIR/SCENARIO_timeline.json, which ui_clip.py turns into a clip.
Exit code 1 and no timeline if the scenario failed.

shortcut: click positions are pixels of the window at ui_scale 0.62 on a 200 % display (height 880 for export,
usage and overhang, else 800), looked up in the screenshots of 5.3.1; measure again when Blender's menus or the
display scaling change.
"""
import json
import os
import sys
import traceback

import bpy
from mathutils import Vector

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT, SCENARIO = sys.argv[sys.argv.index("--") + 1:]
FILE, EXPORT, DARK_ENGINE = (40, 16), (100, 411), (420, 706)
DRAW_ORDER, EXPERT, EXPORT_BIN = (1125, 436), (1070, 574), (1033, -50)  # negative: from the bottom
IMPORT, IMPORT_DARK_ENGINE, FIRST_FILE = (100, 387), (420, 698), (100, 145)
EDIT, PREFERENCES, GET_EXTENSIONS = (89, 16), (153, 323), (65, 255)
PREFS_MENU, INSTALL_FROM_DISK, ZIP_FILE = (1259, 52), (1133, 190), (100, 121)
BACK = (385, 16)
# where the camera looks from
EYES = {"report": (-0.45, -1.0, -0.3), "overhang": (0.6, -1.0, 0.25), "cuts": (0.0, -1.0, 0.3),
        "shading": (0.0, -1.0, 0.3)}
MTL_EXPORT, MTL_FOLDER, MTL_MAPS, MTL_BAKE = (420, 729), (100, 145), (1125, 190), (1120, 269)
SELECT = (1095, 284)
MTL_BACKUP, MTL_OK = (1157, 662), (940, 750)
timeline = []
TIMELINE = os.path.join(OUT, f"{SCENARIO}_timeline.json")


def window():
    return bpy.context.window_manager.windows[0]


def area(kind):
    return next(a for a in window().screen.areas if a.type == kind)


def event(kind, value, at):
    window().event_simulate(kind, value, x=at[0], y=window().height - at[1] % window().height)


def shot(caption, cursor, hold=1.5, click=False):
    """cursor: where the pointer moves to while this picture shows; click: and clicks."""
    name = f"{SCENARIO}_{len(timeline):02d}.png"
    with bpy.context.temp_override(window=window()):
        bpy.ops.screen.screenshot(filepath=os.path.join(OUT, name), check_existing=False)
    timeline.append({"image": name, "caption": caption, "cursor": (cursor[0], cursor[1] % window().height),
                     "hold": hold, "click": click})


def click(at):
    event("MOUSEMOVE", "NOTHING", at)
    yield
    event("LEFTMOUSE", "PRESS", at)
    event("LEFTMOUSE", "RELEASE", at)
    yield
    yield


def prepare():
    view = bpy.context.preferences.view
    view.ui_scale, view.filebrowser_display_type = 0.62, "SCREEN"
    a = area("VIEW_3D")
    space = a.spaces.active
    space.show_region_ui, space.shading.color_type = True, "MATERIAL"
    space.overlay.show_cursor = False
    colours = {"glass": (0.35, 0.65, 0.9, 0.35), "flame": (1.0, 0.6, 0.15, 0.8), "wood": (0.5, 0.33, 0.2, 1.0),
               "leaf": (0.25, 0.55, 0.25, 0.8)}
    for m in bpy.data.materials:
        m.diffuse_color = next((c for k, c in colours.items() if k in m.name.lower()), (0.45, 0.45, 0.5, 1.0))
    yield
    next(r for r in a.regions if r.type == "UI").active_panel_category = "Dark BIN"
    yield
    for other in [x for x in window().screen.areas if x.type != "VIEW_3D"]:
        with bpy.context.temp_override(window=window(), area=other):
            bpy.ops.screen.area_close()
    yield
    a = area("VIEW_3D")
    space, region = a.spaces.active, next(r for r in a.regions if r.type == "WINDOW")
    space.region_3d.view_rotation = Vector(EYES.get(SCENARIO, (0.6, -1.0, 0.45))).to_track_quat("Z", "Y")
    yield
    with bpy.context.temp_override(window=window(), area=a, region=region):
        bpy.ops.view3d.view_all()
    r3d = space.region_3d
    yield
    r3d.view_distance *= 1.15  # and the model into the part left of the sidebar
    r3d.view_location += r3d.view_rotation @ Vector((0.1 * r3d.view_distance, 0.0, 0.0))
    yield


def select_first():
    """As the first "Select ..." button of the report does."""
    first = next(m for m in dark_bin().export_bin.LAST_REPORT["messages"] if m["polys"])
    with bpy.context.temp_override(window=window(), area=area("VIEW_3D")):
        bpy.ops.dark_bin.select_polys(ids=",".join(map(str, first["polys"])))
    assert bpy.context.object.mode == "EDIT", bpy.context.object.mode


def export_scenario():
    shot("A model in Blender. The report of an export will show in the sidebar (N), tab Dark BIN", FILE, 2.0, True)
    yield from export_steps()
    shot("The Select button below an entry selects its faces", SELECT, 2.0, True)
    yield from press(SELECT)
    assert bpy.context.object.mode == "EDIT", "the click missed the Select button"
    shot("The faces are selected in Edit Mode", SELECT, 2.5)


def export_steps():
    yield from press(FILE)
    shot("File > Export", EXPORT, 0.6, True)
    yield from press(EXPORT)
    event("MOUSEMOVE", "NOTHING", DARK_ENGINE)
    yield from wait()
    shot("Dark Engine Static Model (.bin)", DARK_ENGINE, 1.0, True)
    yield from press(DARK_ENGINE)
    space = yield from file_browser()
    assert space.active_operator.bl_idname == "EXPORT_SCENE_OT_dark_bin", space.active_operator.bl_idname
    shot("The options are on the right. The defaults are fine for most models", DRAW_ORDER, 2.5)
    shot("Draw order: Automatic (BSP tree) sorts and cuts the faces for you", EXPERT, 2.5, True)
    yield from press(EXPERT)
    assert space.active_operator.show_expert, "the click missed Expert options"
    if SCENARIO == "export":  # the box is taller than the dialog; usage keeps its shot numbers
        shot("Expert options: most models need none of them", DRAW_ORDER, 2.5)
        yield from scroll_options("scroll_down")
        shot("Scroll down for the rest of the box", DRAW_ORDER, 3.0)
        yield from scroll_options("scroll_up")
    shot("Expert options: most models need none of them", EXPERT, 2.5, True)
    yield from press(EXPERT)
    assert not space.active_operator.show_expert
    shot("Export BIN", EXPORT_BIN, 1.0, True)
    yield from press(EXPORT_BIN)
    while dark_bin().export_run.RUN:  # it runs in the background
        yield
    yield from wait()
    assert dark_bin().export_bin.LAST_REPORT["result"], "no export"
    print("[capture]", *dark_bin().export_bin.LAST_REPORT["lines"], sep="\n   ")
    shot("The status bar says what was written. The report on the right has the details", (900, 200), 4.0)


def scroll_options(op):
    """To the end of the dialog's options column; wheel events may not reach it."""
    browser = area("FILE_BROWSER")
    region = next(r for r in browser.regions if r.type == "TOOL_PROPS")
    with bpy.context.temp_override(window=window(), area=browser, region=region):
        for _ in range(10):
            getattr(bpy.ops.view2d, op)(page=True)
    yield from wait(8)


def frame_all(distance=1.0):
    a = area("VIEW_3D")
    region = next(r for r in a.regions if r.type == "WINDOW")
    with bpy.context.temp_override(window=window(), area=a, region=region):
        bpy.ops.object.select_all(action="DESELECT")
        bpy.ops.view3d.view_all()
    yield
    r3d = a.spaces.active.region_3d
    r3d.view_distance *= distance
    r3d.view_location += r3d.view_rotation @ Vector((0.1 * r3d.view_distance, 0.0, 0.0))
    yield


def usage_scenario():
    space = area("VIEW_3D").spaces.active
    space.shading.type = "MATERIAL"
    shot("Import and export a .bin in Blender. We start with an empty scene", FILE, 1.6, True)
    yield from import_steps(FIRST_FILE)
    yield from frame_all(1.1)
    for _ in range(30):  # Material Preview compiles its shaders
        yield
    shot("The model, with its texture from the folder txt16", (500, 420), 2.2)
    space.overlay.show_wireframes, space.overlay.wireframe_threshold = True, 1.0
    yield
    yield
    mesh = next(o for o in bpy.data.objects if o.type == "MESH").data
    with open(os.path.join(os.path.dirname(bpy.data.filepath), "vase.bin"), "rb") as f:
        pieces = len(dark_bin().binreader.read_bin(f.read())["polygons"])
    shot(f"The cuts in the file are undone: {pieces} pieces are {len(mesh.polygons)} faces again", (560, 300), 2.5)
    top = max(v.co.z for v in mesh.vertices)
    for v in mesh.vertices:  # a visible change: a longer neck
        if v.co.z > top - 0.25:
            v.co.z += 0.35
    mesh.update()
    yield from frame_all(1.1)
    shot("Change it like any other mesh. Here the neck got longer", (560, 300), 2.2)
    space.overlay.show_wireframes = False
    yield
    yield
    shot("Then export it again", FILE, 1.0, True)
    yield from export_steps()


def import_steps(file):
    yield from press(FILE)
    shot("File > Import", IMPORT, 0.6, True)
    yield from press(IMPORT)
    event("MOUSEMOVE", "NOTHING", IMPORT_DARK_ENGINE)
    yield from wait()
    shot("Dark Engine Static Model (.bin)", IMPORT_DARK_ENGINE, 1.0, True)
    yield from press(IMPORT_DARK_ENGINE)
    space = yield from file_browser()
    assert space.active_operator.bl_idname == "IMPORT_SCENE_OT_dark_bin", space.active_operator.bl_idname
    shot("Pick the file. The options are on the right, the defaults are fine", file, 2.5, True)
    yield from press(file)
    assert space.active_operator.filepath.endswith(".bin"), space.active_operator.filepath
    shot("Import BIN", EXPORT_BIN, 1.0, True)
    yield from press(EXPORT_BIN)
    print("[capture]", dark_bin().import_bin.LAST["result"])
    assert dark_bin().import_bin.LAST["result"][0] == "INFO"


def side_by_side(option, left, right):
    """The .bin twice: option off on the left, on on the right."""
    space = area("VIEW_3D").spaces.active
    folder = os.path.dirname(bpy.data.filepath)
    path = os.path.join(folder, next(n for n in os.listdir(folder) if n.endswith(".bin")))
    space.shading.type = "SOLID"
    space.shading.color_type = "SINGLE"
    space.show_region_ui = False
    space.overlay.show_wireframes, space.overlay.wireframe_threshold = option == "undo_cuts", 1.0
    space.overlay.show_relationship_lines = space.overlay.show_floor = space.overlay.show_ortho_grid = False
    space.overlay.show_axis_x = space.overlay.show_axis_y = space.overlay.show_object_origins = False
    space.show_region_toolbar = space.show_gizmo = space.overlay.show_text = False
    for on in (False, True):
        before = set(bpy.data.objects)
        with bpy.context.temp_override(window=window(), area=area("VIEW_3D")):
            bpy.ops.import_scene.dark_bin(filepath=path, **{option: on})
        roots = [o for o in set(bpy.data.objects) - before if o.parent is None]
        for o in roots:
            o.location.x += (1 if on else -1) * 0.6 * max(o.dimensions.x, 0.1)
            print("[capture]", option, on, o.name, len(o.data.polygons), "faces")
    yield from frame_all(0.9)
    r3d = space.region_3d  # nothing beside the models here
    r3d.view_location -= r3d.view_rotation @ Vector((0.1 * r3d.view_distance / 0.9, 0.0, 0.0))
    yield
    yield
    shot(left + " | " + right, (640, 400), 2.0)


def properties_scenario():
    """The 3D view beside the Properties editor. The other areas are closed."""
    for kind in ("OUTLINER", "DOPESHEET_EDITOR", "TIMELINE"):
        for a in [x for x in window().screen.areas if x.type == kind]:
            with bpy.context.temp_override(window=window(), area=a):
                bpy.ops.screen.area_close()
            yield
    edge = area("PROPERTIES").x
    with bpy.context.temp_override(window=window(), area=area("VIEW_3D")):
        bpy.ops.screen.area_move(x=edge - 1, y=window().height // 2, delta=-220)
    yield
    space = area("VIEW_3D").spaces.active
    space.shading.type, space.show_region_ui, space.show_region_toolbar = "MATERIAL", False, False
    space.overlay.show_cursor = False
    space.overlay.show_relationship_lines = space.overlay.show_floor = False
    space.overlay.show_axis_x = space.overlay.show_axis_y = False
    joint = SCENARIO == "joint"
    obj = bpy.data.objects[{"joint": "@s01door", "mtl_alpha": "chest"}.get(SCENARIO, "lantern")]
    if joint:
        for o in bpy.data.objects:
            if o.parent:
                o.rotation_euler.x = 0.6
    elif SCENARIO == "material":
        obj.active_material_index = obj.data.materials.find("flame")
        bpy.data.objects["vhot1"].show_name = bpy.data.objects["vhot1"].show_in_front = True
    space.region_3d.view_rotation = Vector((0.5, -1.0, 0.35)).to_track_quat("Z", "Y")
    yield from frame_all(1.0 if joint else 1.6)
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    yield  # the editor offers the object's tabs after a redraw
    yield
    area("PROPERTIES").spaces.active.context = "CONSTRAINT" if joint else "MATERIAL"
    for _ in range(30):
        yield
    if not joint:  # "Dark BIN" is the last panel; wheel events do not reach the editor
        props = area("PROPERTIES")
        with bpy.context.temp_override(window=window(), area=props,
                                       region=next(r for r in props.regions if r.type == "WINDOW")):
            for _ in range(30):
                bpy.ops.view2d.scroll_down(page=True)
        yield from wait(8)
    shot("Properties", (640, 400))


def faces(*outlines):
    """An object with one face for each list of corners."""
    mesh = bpy.data.meshes.new("faces")
    verts = [v for o in outlines for v in o]
    mesh.from_pydata(verts, [], [tuple(range(i * 4, i * 4 + 4)) for i in range(len(outlines))])
    mesh.uv_layers.new(name="UVMap")
    mesh.materials.append(bpy.data.materials.new("wood"))
    bpy.context.scene.collection.objects.link(bpy.data.objects.new("faces", mesh))


def build_model():
    """The scene of report, error and overhang."""
    sys.path.insert(0, os.path.join(REPO, "tests", "blender"))
    import cases
    import load_model
    if SCENARIO == "report":
        load_model.build_scene(os.path.join(REPO, "bench", "models", "twin_doors.json"))
    elif SCENARIO == "error":
        load_model.clear_scene()
        faces([(-1.6, 0, 0), (-0.6, 0, 0), (-0.6, 1, 0.3), (-1.6, 1, 0)], [(0, 0, 0), (1, 0, 0), (0.35, 0.35, 0), (0, 1, 0)],
              [(-1.6, 1.6, 0), (-0.6, 1.6, 0), (-0.6, 2.6, 0), (-1.6, 2.6, 0)])
    else:  # its two parts; textures are missing, so no pink: plain colours in Solid
        with bpy.data.libraries.load(os.path.join(REPO, "tests", "models", "DTrees292.blend")) as (_, to):
            to.objects = sorted(cases.DTREES_KEEP)
        for o in to.objects:
            bpy.context.scene.collection.objects.link(o)


def direct_scenario(name, **options):
    """Export at once, picture of the report with the faces of its first entry selected."""
    with bpy.context.temp_override(window=window(), area=area("VIEW_3D")):
        try:
            bpy.ops.export_scene.dark_bin(filepath=os.path.join(OUT, name + ".bin"), **options)
        except RuntimeError as e:  # a refused export raises when called from Python
            print("refused:", str(e).splitlines()[0])
    print("[capture]", *dark_bin().export_bin.LAST_REPORT["lines"], sep="\n   ")
    if SCENARIO != "overhang":  # there the first entry has most of the faces
        select_first()
    for a in window().screen.areas:
        a.tag_redraw()
    yield from wait(8)
    shot("The report", (640, 400), 2.0)


def wait(ticks=4):
    for _ in range(ticks):
        yield


def press(at):
    event("MOUSEMOVE", "NOTHING", at)
    yield from wait(3)
    yield from click(at)
    yield from wait()


def file_browser():
    """Folds away the left panel, which lists the user's own folders."""
    space = area("FILE_BROWSER").spaces.active
    space.show_region_toolbar = False
    yield from wait()
    return space


def install_scenario():
    """Edit > Preferences > Get Extensions > Install from Disk, then the entry in File > Export."""
    addon = "bl_ext.user_default.dark_bin"
    assert addon not in bpy.context.preferences.addons, "needs a profile without the add-on"
    for at in ((750, 600), (750, 600)):  # a new window swallows the first clicks
        yield from click(at)
    shot("Install the Dark BIN add-on from its zip. Start in Blender's Edit menu", EDIT, 2.0, True)
    yield from press(EDIT)
    shot("Edit > Preferences", PREFERENCES, 1.0, True)
    yield from press(PREFERENCES)
    shot("Preferences: choose Get Extensions", GET_EXTENSIONS, 1.2, True)
    yield from press(GET_EXTENSIONS)
    shot("No online access needed. Open the menu in the top right corner", PREFS_MENU, 2.2, True)
    yield from press(PREFS_MENU)
    shot("Install from Disk...", INSTALL_FROM_DISK, 1.4, True)
    yield from press(INSTALL_FROM_DISK)
    yield from file_browser()
    shot("Pick dark_bin-0.6.0.zip. Leave \"Enable on Install\" on", ZIP_FILE, 2.2, True)
    yield from press(ZIP_FILE)
    shot("Install from Disk", EXPORT_BIN, 1.2, True)
    yield from press(EXPORT_BIN)
    for _ in range(80):
        if addon in bpy.context.preferences.addons:
            break
        yield
    assert addon in bpy.context.preferences.addons, "not installed"
    yield from wait(8)
    shot("Installed and enabled. Go back to the 3D view", BACK, 3.0, True)
    yield from press(BACK)
    shot("Check: File > Export", FILE, 1.2, True)
    yield from press(FILE)
    shot("File > Export", EXPORT, 0.8, True)
    yield from press(EXPORT)
    event("MOUSEMOVE", "NOTHING", DARK_ENGINE)
    yield from wait()
    shot("The install worked: Dark Engine Static Model (.bin) is there", DARK_ENGINE, 3.0)
    print("[capture] install verified")


def dark_bin():
    return sys.modules["dark_bin"]


def register_addon():
    sys.path[:0] = [os.path.join(REPO, "addon"), os.path.join(REPO, "core", "python")]
    import dark_bin
    dark_bin.register()


def mtl_prepare():
    """The chest in Material Preview, which shows bumps and glow."""
    space = area("VIEW_3D").spaces.active
    space.shading.type, space.overlay.show_floor = "MATERIAL", False
    space.overlay.show_axis_x = space.overlay.show_axis_y = space.overlay.show_relationship_lines = False
    yield from wait(30)


def mtl_folder():
    return os.path.join(os.path.dirname(bpy.data.filepath), "txt16")


def mtl_dialog():
    """File > Export > Dark Engine material files, into txt16, with Bake. Up to the button."""
    yield from press(FILE)
    shot("File > Export", EXPORT, 0.6, True)
    yield from press(EXPORT)
    event("MOUSEMOVE", "NOTHING", MTL_EXPORT)
    yield from wait()
    shot("Dark Engine material files (.mtl, experimental)", MTL_EXPORT, 1.5, True)
    yield from press(MTL_EXPORT)
    space = yield from file_browser()
    assert space.active_operator.bl_idname == "EXPORT_SCENE_OT_dark_mtl", space.active_operator.bl_idname
    shot("Double-click the folder with the textures: txt16", MTL_FOLDER, 1.5, True)
    space.params.directory = os.path.join(mtl_folder(), "").encode()  # simulated double clicks do not count as one
    yield from wait(8)
    shot("Maps decides what is written beside the .mtl files", MTL_MAPS, 1.5, True)
    yield from press(MTL_MAPS)
    event("MOUSEMOVE", "NOTHING", MTL_BAKE)
    yield from wait()
    shot("Bake works with any nodes. Copy images only takes pictures linked straight to the shader", MTL_BAKE, 2.5, True)
    yield from press(MTL_BAKE)
    assert space.active_operator.maps == "BAKE", space.active_operator.maps


def mtl_done():
    for _ in range(100):
        if not sys.modules["dark_bin.material_ui"].PENDING:
            break
        yield
    yield from wait(6)


def mtl_scenario():
    yield from mtl_prepare()
    shot("The example chest: oak with a Bump node, iron with a normal map, a rune with a glow picture", FILE, 3.0, True)
    yield from mtl_dialog()
    shot("Write material files. It writes no .bin", EXPORT_BIN, 1.8, True)
    yield from click(EXPORT_BIN)
    shot("Blender bakes one material after the other", (500, 400), 1.0)
    yield from mtl_done()
    shot("The report is in the sidebar (N), tab Dark BIN", (900, 300), 4.0)
    names = sorted(os.listdir(mtl_folder()))
    assert {"oak.mtl", "oak_n.png", "oak_s.png", "iron.mtl", "iron_n.png", "rune.mtl", "rune_s.png"} <= set(names), names


def mtl_files_scenario():
    yield from mtl_prepare()
    folder = mtl_folder()
    shot("After the export the folder txt16 has new files beside the textures", (640, 400), 2.5)
    left = area("VIEW_3D")
    left.spaces.active.show_region_ui = False
    with bpy.context.temp_override(window=window(), area=left):
        bpy.ops.screen.area_split(direction="VERTICAL", factor=0.42)
    yield
    left, right = sorted(window().screen.areas, key=lambda a: a.x)
    right.type = "IMAGE_EDITOR"
    yield from wait()
    for name, channels, caption in (
            ("oak.png", "COLOR", "oak.png: the texture"),
            ("oak_n.png", "COLOR", "oak_n.png: the normal map, baked from the Bump node"),
            ("oak_s.png", "GREEN", "oak_s.png: the specular map. Its green channel is the gloss"),
            ("rune.png", "COLOR", "rune.png: the texture"),
            ("rune_s.png", "ALPHA", "rune_s.png: its alpha channel says where the rune glows")):
        space = right.spaces.active
        space.image = bpy.data.images.load(os.path.join(folder, name), check_existing=False)
        space.display_channels = channels
        yield
        with bpy.context.temp_override(window=window(), area=right,
                                       region=next(r for r in right.regions if r.type == "WINDOW")):
            bpy.ops.image.view_all(fit_view=True)
        yield from wait()
        shot(caption, (930, 420), 2.2)
    right.type = "TEXT_EDITOR"
    path = os.path.join(folder, "iron.mtl")
    text = right.spaces.active.text = bpy.data.texts.load(path)
    right.spaces.active.font_size = 20
    yield from wait()
    shot("iron.mtl is plain text. NewDark reads it with the texture", (930, 420), 3.5)
    line = next(ln for ln in text.lines if ln.body == "shader normal 1")
    line.body = "shader normal 0.5"
    yield from wait()
    with bpy.context.temp_override(window=window(), area=right):
        bpy.ops.text.save()
    yield from wait()
    shot("You may change it by hand. Here: flatter bumps", (930, 300), 3.0)
    with bpy.context.temp_override(window=window(), area=right):
        bpy.ops.screen.area_close()
    yield
    area("VIEW_3D").spaces.active.show_region_ui = True
    yield from wait()
    next(r for r in area("VIEW_3D").regions if r.type == "UI").active_panel_category = "Dark BIN"
    yield from wait()
    shot("Now export again into the same folder", FILE, 1.8, True)
    yield from mtl_dialog()
    shot("Write material files", EXPORT_BIN, 1.0, True)
    yield from press(EXPORT_BIN)
    yield from wait(6)
    assert sys.modules["dark_bin.material_ui"].PENDING, "no question"
    shot("The add-on sees the change and asks. Keep is the default", MTL_BACKUP, 3.5, True)
    yield from press(MTL_BACKUP)
    shot("Overwrite with backup renames your file to iron.mtl.bak1", MTL_OK, 2.5, True)
    yield from press(MTL_OK)
    yield from mtl_done()
    shot("The report says what was written and what was renamed", (900, 300), 4.0)
    assert os.path.exists(path + ".bak1"), os.listdir(folder)


def mtl_import_scenario():
    yield from mtl_prepare()
    shot("Import a model that has .mtl files beside its textures", FILE, 2.0, True)
    yield from import_steps(FIRST_FILE)
    yield from frame_all(1.1)
    yield from wait(40)
    shot("Bumps, highlights and glow are in the materials. The report names every file", (900, 300), 4.0)
    editor = area("VIEW_3D")
    editor.type, editor.ui_type = "NODE_EDITOR", "ShaderNodeTree"
    obj = next(o for o in bpy.data.objects if o.type == "MESH")
    bpy.context.view_layer.objects.active = obj
    obj.select_set(True)
    for name in ("oak", "rune"):
        obj.active_material_index = next(i for i, m in enumerate(obj.data.materials) if m.name.startswith(name))
        editor.spaces.active.show_region_ui = editor.spaces.active.show_region_toolbar = False
        yield from wait(8)
        with bpy.context.temp_override(window=window(), area=editor,
                                       region=next(r for r in editor.regions if r.type == "WINDOW")):
            bpy.ops.node.select_all(action="DESELECT")
            bpy.ops.node.view_all()
        yield from wait(12)
        shot(f"The nodes of {name}", (640, 600), 3.0)


def steps():
    if os.path.exists(TIMELINE):  # of an earlier run: a failure must not leave it
        os.remove(TIMELINE)
    view = bpy.context.preferences.view
    view.ui_scale, view.show_tooltips = 0.62, False
    yield from wait(8)
    for value in ("PRESS", "RELEASE"):  # the first-start window of an empty profile
        event("ESC", value, (640, 400))
    yield from wait()
    if SCENARIO == "install":
        view.filebrowser_display_type = view.preferences_display_type = "SCREEN"
        yield from install_scenario()
    else:
        register_addon()
        if SCENARIO in ("material", "joint", "mtl_alpha"):
            yield from properties_scenario()
        else:
            if SCENARIO in ("report", "error", "overhang"):
                build_model()
            yield from prepare()
            for _ in range(2):  # a new window swallows the first clicks
                yield from press((200, -40))
            yield from {
                "export": export_scenario, "usage": usage_scenario, "mtl": mtl_scenario, "mtl_files": mtl_files_scenario,
                "mtl_import": mtl_import_scenario,
                "cuts": lambda: side_by_side("undo_cuts", "Undo BSP cuts off", "on"),
                "shading": lambda: side_by_side("custom_normals", "Custom normals off", "on"),
                "report": lambda: direct_scenario("doors"),
                "error": lambda: direct_scenario("faces", bsp_repair=False),
                "overhang": lambda: direct_scenario("tree"),
            }[SCENARIO]()
    with open(TIMELINE, "w", encoding="utf-8") as f:
        json.dump(timeline, f, indent=1)


def tick(run=steps()):
    try:
        next(run)
        return 0.25
    except StopIteration:
        pass
    except Exception:
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(1)  # quit_blender() would end with exit code 0
    bpy.ops.wm.quit_blender()


bpy.app.timers.register(tick, first_interval=1.0)
