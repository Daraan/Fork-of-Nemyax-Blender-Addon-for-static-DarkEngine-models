"""Screenshots of the add-on's UI in a real Blender window, driven by simulated clicks, for docs/dev.

    blender --enable-event-simulate --window-geometry 60 60 1280 800 MODEL.blend \
        --python tools/docs_media/ui_capture.py -- OUTDIR SCENARIO

Not with -b: a screenshot needs a window. Run it with BLENDER_USER_RESOURCES at a throwaway folder
that has the extension installed (docs/dev/docs-media.md), and TEMP there too, because Blender writes
its session recovery to TEMP. The file browser shows the folder of the .blend: keep it neutral.
Blender ignores the real mouse while events are simulated; the script quits Blender at the end.

Scenarios: export  the whole way from File > Export to the selected faces of a warning
           report  export with "BSP tree" at once, picture of the report
           error   the same with "Repair bad faces" off, then select the faces of the first error
           relaxed the same for a model over the size limit: the relaxed-order fallback
           usage   import a .bin, look at it, change it, export it (start with an empty my_vase.blend beside vase.bin)
           cuts    the model beside the .blend with and without "Undo BSP cuts", side by side
           shading the same with and without "Custom normals"
           material  the settings of a material and a vhot (lantern.blend of the examples)
           joint     the limits of a moving part (doors.blend)
           install install the zip from disk, check the File > Export entry (profile without the add-on; beside the
                   .blend only dark_bin-0.6.0.zip)
           mtl       write the .mtl files and maps of a copy of the example chest (no maps in its txt16 yet)
           mtl_alpha the setting "Alpha in .mtl" of a material of the chest
           mtl_files the same folder afterwards: the files, an edit by hand, the question before it is replaced
           background  an export with its progress, then one that Esc cancels (a model that takes 5 s or more)
The mtl scenarios need no installed extension: they register the add-on of this repository.
Writes numbered PNGs and OUTDIR/SCENARIO_timeline.json, which ui_clip.py turns into a clip.
Exit code 1 and no timeline if the scenario failed.

shortcut: click positions are pixels of the 1280 x 800 window at ui_scale 0.62 on a 200 % display, looked
up in the screenshots of 5.3.1; measure again when Blender's menus or the display scaling change.
"""
import json
import os
import sys
import time
import traceback

import bpy
from mathutils import Vector

OUT, SCENARIO = sys.argv[sys.argv.index("--") + 1:]
FILE, EXPORT, DARK_ENGINE = (40, 16), (100, 411), (420, 706)
SORT, SORT_TREE, EXPORT_BIN = (1165, 370), (1120, 475), (1033, -50)  # negative: from the bottom
IMPORT, IMPORT_DARK_ENGINE, FIRST_FILE = (100, 387), (420, 698), (100, 145)
SIDEBAR_X, FIRST_LINE, LINE = 1095, 146, 30
SURFACE, SETTINGS, CUSTOM = (950, 346), (950, 474), (970, 676)
EDIT, PREFERENCES, GET_EXTENSIONS = (89, 16), (153, 323), (65, 255)
PREFS_MENU, INSTALL_FROM_DISK, ZIP_FILE = (1259, 52), (1133, 190), (100, 121)
BACK = (385, 16)
# where the camera looks from
EYES = {"report": (-0.45, -1.0, -0.3), "relaxed": (0.6, -1.0, 0.25), "cuts": (0.0, -1.0, 0.3),
        "shading": (0.0, -1.0, 0.3)}
MTL_EXPORT, MTL_FOLDER, MTL_MAPS, MTL_BAKE = (420, 729), (100, 145), (1125, 160), (1120, 239)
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


def first_select():
    """The first "Select ..." button: it follows the report lines."""
    lines = sys.modules["bl_ext.user_default.dark_bin"].export_bin.LAST_REPORT["lines"]
    return SIDEBAR_X, FIRST_LINE + LINE * len(lines)


def export_scenario():
    shot("A model in Blender. The export report is in the sidebar (N), tab Dark BIN", FILE, 1.6, True)
    yield from export_steps()


def export_steps():
    yield from click(FILE)
    shot("File > Export", EXPORT, 0.6, True)
    yield from click(EXPORT)
    event("MOUSEMOVE", "NOTHING", DARK_ENGINE)
    yield
    yield
    shot("Dark Engine Static Model (.bin)", DARK_ENGINE, 1.0, True)
    yield from click(DARK_ENGINE)
    area("FILE_BROWSER").spaces.active.show_region_toolbar = False
    yield
    yield
    shot("The options are on the right. Sort decides the draw order", SORT, 1.5, True)
    yield from click(SORT)
    event("MOUSEMOVE", "NOTHING", SORT_TREE)
    yield
    shot("BSP tree (darkbsp) is the new sort", SORT_TREE, 1.2, True)
    yield from click(SORT_TREE)
    shot("Its options appear: mode, strategy, search budget, repair, extra planes", EXPORT_BIN, 2.0, True)
    yield from click(EXPORT_BIN)
    yield
    shot("The report: bytes against the limits, faces, cuts, warnings", first_select(), 2.2, True)
    yield from click(first_select())
    shot("Select ... marks the faces of a warning in Edit Mode", first_select(), 2.0)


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
    yield from click(FILE)
    shot("File > Import", IMPORT, 0.6, True)
    yield from click(IMPORT)
    event("MOUSEMOVE", "NOTHING", IMPORT_DARK_ENGINE)
    yield
    yield
    shot("Dark Engine Static Model (.bin)", IMPORT_DARK_ENGINE, 1.0, True)
    yield from click(IMPORT_DARK_ENGINE)
    area("FILE_BROWSER").spaces.active.show_region_toolbar = False
    yield
    yield
    shot("Pick the file. The options are on the right, the defaults are fine", FIRST_FILE, 2.0, True)
    yield from click(FIRST_FILE)
    shot("Import BIN", EXPORT_BIN, 1.0, True)
    yield from click(EXPORT_BIN)
    yield from frame_all(1.1)
    for _ in range(30):  # Material Preview compiles its shaders
        yield
    shot("The model, with its texture from the folder txt16", (500, 420), 2.2)
    space.overlay.show_wireframes, space.overlay.wireframe_threshold = True, 1.0
    yield
    yield
    shot("The cuts in the file are undone: 199 pieces are 114 faces again", (560, 300), 2.5)
    mesh = next(o for o in bpy.data.objects if o.type == "MESH").data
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
    if SCENARIO == "mtl_alpha":  # a new window swallows the first clicks; these would select the chest
        for _ in range(2):
            yield from click((480, 380))
    if not joint:  # fold the long panels, so that "Dark BIN" and "Custom Properties" show
        yield from click(SURFACE)
        yield from click(SETTINGS)
        yield from click(CUSTOM)
    shot("Properties", (640, 400))


def direct_scenario(**options):
    path = os.path.join(os.path.dirname(bpy.data.filepath), os.path.basename(bpy.data.filepath)[:-6] + ".bin")
    with bpy.context.temp_override(window=window(), area=area("VIEW_3D")):
        try:
            bpy.ops.export_scene.dark_bin(filepath=path, sorting="tree", **options)
        except RuntimeError as e:  # a refused export raises when called from Python
            print("refused:", str(e).splitlines()[0])
    for a in window().screen.areas:
        a.tag_redraw()
    yield
    yield
    shot("The report", first_select(), 2.0, True)
    yield from click(first_select())
    shot("The faces", first_select(), 2.0)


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
    yield from wait(12)
    for at in ((750, 600), (750, 600), EDIT):  # a new window swallows the first clicks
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


def register_addon():
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "addon"))
    import dark_bin
    dark_bin.register()
    return dark_bin.material_ui


def mtl_prepare():
    """The chest in Material Preview, which shows bumps and glow."""
    bpy.context.preferences.view.show_tooltips = False
    space = area("VIEW_3D").spaces.active
    space.shading.type, space.overlay.show_floor = "MATERIAL", False
    space.overlay.show_axis_x = space.overlay.show_axis_y = space.overlay.show_relationship_lines = False
    yield from wait(30)
    for at in ((500, 700), (500, 700)):  # a new window swallows the first clicks
        yield from click(at)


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


def running_export(caption, stop_after=None):
    """Clicks Export BIN and takes a picture about three times a second until the export ends. stop_after:
    presses Esc once so many seconds have passed."""
    export_run = sys.modules["bl_ext.user_default.dark_bin.export_run"]
    yield from click(EXPORT_BIN)
    yield from wait(2)
    assert export_run.RUN, "the export does not run in the background"
    start = last = time.perf_counter()
    shots = 0
    while export_run.RUN:
        if stop_after and time.perf_counter() - start > stop_after:
            stop_after = None
            shot("Esc cancels", (640, 400), 1.2)
            event("ESC", "PRESS", (640, 400))
            event("ESC", "RELEASE", (640, 400))
            yield
            continue
        shot(caption, (640, 400))
        shots += 1
        yield
        now = time.perf_counter()
        timeline[-1].update(hold=now - last, live=True)  # the video runs as fast as the export did
        last = now
    print(f"[capture] {shots} pictures in {time.perf_counter() - start:.1f} s")
    assert shots > 5, "too few pictures: Blender was blocked, or the model is too small"
    yield from wait(6)


def open_export():
    yield from press(FILE)
    shot("File > Export", EXPORT, 0.4, True)
    yield from press(EXPORT)
    event("MOUSEMOVE", "NOTHING", DARK_ENGINE)
    yield from wait()
    shot("Dark Engine Static Model (.bin)", DARK_ENGINE, 0.8, True)
    yield from press(DARK_ENGINE)
    return (yield from file_browser())


def background_scenario():
    bpy.context.preferences.view.show_tooltips = False
    path = os.path.splitext(bpy.data.filepath)[0] + ".bin"
    assert not os.path.exists(path), "delete the .bin of the last run"
    for at in ((500, 700), (500, 700)):  # a new window swallows the first clicks
        yield from click(at)
    shot("A rough rock. Its export takes a while", FILE, 2.0, True)
    space = yield from open_export()
    shot("The export runs in the background now. The switch is in the expert options", EXPORT_BIN, 1.8)
    space.active_operator.show_expert = True
    for _ in range(12):
        event("WHEELDOWNMOUSE", "PRESS", (1165, 500))
        yield
    yield from wait()
    shot("Keep Blender responsive: on by default", EXPORT_BIN, 2.5, True)
    yield from running_export("Status bar and sidebar show the progress")
    assert os.path.getsize(path) > 0
    shot("Done. The report is in the sidebar", (900, 300), 3.0)
    with open(path, "rb") as f:
        first = f.read()
    yield from open_export()
    shot("The same export again, to cancel it", EXPORT_BIN, 1.2, True)
    yield from running_export("Changed your mind?", 3.0)
    shot("Cancelled. No file was written", (900, 300), 3.0)
    lines = sys.modules["bl_ext.user_default.dark_bin"].export_bin.LAST_REPORT["lines"]
    assert lines == ["Export cancelled. No file was written."], lines
    with open(path, "rb") as f:
        assert f.read() == first, "the cancelled export changed the file"


def steps():
    if os.path.exists(TIMELINE):  # of an earlier run: a failure must not leave it
        os.remove(TIMELINE)
    if SCENARIO in ("material", "joint", "mtl_alpha"):
        if SCENARIO == "mtl_alpha":
            register_addon()
        bpy.context.preferences.view.ui_scale = 0.62
        yield
        yield from properties_scenario()
    elif SCENARIO == "install":
        view = bpy.context.preferences.view
        view.ui_scale, view.show_tooltips = 0.62, False
        view.filebrowser_display_type = view.preferences_display_type = "SCREEN"
    else:
        if SCENARIO.startswith("mtl"):
            register_addon()
        yield from prepare()
    if SCENARIO in ("material", "joint", "mtl_alpha"):
        pass
    elif SCENARIO == "install":
        yield from install_scenario()
    elif SCENARIO == "export":
        yield from export_scenario()
    elif SCENARIO == "background":
        yield from background_scenario()
    elif SCENARIO == "usage":
        yield from usage_scenario()
    elif SCENARIO == "mtl":
        yield from mtl_scenario()
    elif SCENARIO == "mtl_files":
        yield from mtl_files_scenario()
    elif SCENARIO == "cuts":
        yield from side_by_side("undo_cuts", "Undo BSP cuts off", "on")
    elif SCENARIO == "shading":
        yield from side_by_side("custom_normals", "Custom normals off", "on")
    else:
        yield from direct_scenario(**{"error": {"bsp_repair": False}, "relaxed": {"bsp_effort": "fast"}}.get(SCENARIO, {}))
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
