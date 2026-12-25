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
Writes numbered PNGs and OUTDIR/SCENARIO_timeline.json, which ui_clip.py turns into a clip.

shortcut: click positions are pixels of the 1280 x 800 window at ui_scale 0.62 on a 200 % display, looked
up in the screenshots of 5.3.1; measure again when Blender's menus or the display scaling change.
"""
import json
import os
import sys
import traceback

import bpy
from mathutils import Vector

OUT, SCENARIO = sys.argv[sys.argv.index("--") + 1:]
FILE, EXPORT, DARK_ENGINE = (40, 16), (100, 411), (420, 706)
SORT, SORT_TREE, EXPORT_BIN = (1165, 340), (1120, 445), (1033, 750)
SIDEBAR_X, FIRST_LINE, LINE = 1095, 146, 30
# where the camera looks from
EYES = {"report": (-0.45, -1.0, -0.3), "relaxed": (0.6, -1.0, 0.25)}
timeline = []


def window():
    return bpy.context.window_manager.windows[0]


def area(kind):
    return next(a for a in window().screen.areas if a.type == kind)


def event(kind, value, at):
    window().event_simulate(kind, value, x=at[0], y=window().height - at[1])


def shot(caption, cursor, hold=1.5, click=False):
    """cursor: where the pointer moves to while this picture shows; click: and clicks."""
    name = f"{SCENARIO}_{len(timeline):02d}.png"
    with bpy.context.temp_override(window=window()):
        bpy.ops.screen.screenshot(filepath=os.path.join(OUT, name), check_existing=False)
    timeline.append({"image": name, "caption": caption, "cursor": cursor, "hold": hold, "click": click})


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


def steps():
    yield from prepare()
    if SCENARIO == "export":
        yield from export_scenario()
    else:
        yield from direct_scenario(**{"error": {"bsp_repair": False}, "relaxed": {"bsp_time_budget": 0.0}}.get(SCENARIO, {}))
    with open(os.path.join(OUT, f"{SCENARIO}_timeline.json"), "w", encoding="utf-8") as f:
        json.dump(timeline, f, indent=1)


def tick(run=steps()):
    try:
        next(run)
        return 0.25
    except StopIteration:
        pass
    except Exception:
        traceback.print_exc()
    bpy.ops.wm.quit_blender()


bpy.app.timers.register(tick, first_interval=1.0)
