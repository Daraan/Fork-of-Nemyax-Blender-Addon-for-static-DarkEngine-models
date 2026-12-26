"""The .bin export dialog, the status text before the build and the report panel in a real window:

    blender --factory-startup --enable-event-simulate --window-geometry 60 40 1280 800 \
        --python tests/blender/gui_export_dialog.py -- OUTDIR

Use a throwaway BLENDER_USER_RESOURCES. Saves OUTDIR/gui_NN.png and prints PASS/FAIL lines; the last line is
"gui_export_dialog: N failed", and OUTDIR/result.txt holds N (Blender itself exits 0).
Runs: an expert option changed and the box closed ("1 changed" and its line), the box open, Reset to defaults,
the status text during the build (screenshot taken from inside the export), the report panel after an export
with warnings and after an import, the material panel, the import dialog, the default file browser window.
"""

import os
import sys
import tempfile
import traceback

import bpy

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "..", "addon"), os.path.join(HERE, "..", "..", "core", "python")]
import dark_bin  # noqa: E402

dark_bin.register()
from dark_bin import export_bin, import_bin  # noqa: E402

OUT = os.path.abspath(sys.argv[sys.argv.index("--") + 1])
os.makedirs(OUT, exist_ok=True)
failures, shots = [], [0]


def check(cond, msg):
    print(("PASS " if cond else "FAIL ") + msg, flush=True)
    if not cond:
        failures.append(msg)


def window():
    return bpy.context.window_manager.windows[0]


def area(kind):
    return next((a for a in window().screen.areas if a.type == kind), None)


def event(kind, value, at=(640, 400)):
    window().event_simulate(kind, value, x=at[0], y=window().height - at[1])


def wait(ticks):
    for _ in range(ticks):
        yield


def click(at):
    event("MOUSEMOVE", "NOTHING", at)
    yield from wait(3)
    event("LEFTMOUSE", "PRESS", at)
    event("LEFTMOUSE", "RELEASE", at)
    yield from wait(6)


def shot(what):
    with bpy.context.temp_override(window=window()):
        bpy.ops.screen.screenshot(filepath=os.path.join(OUT, f"gui_{shots[0]:02d}_{what}.png"), check_existing=False)
    shots[0] += 1


def browser_op():
    fb = area("FILE_BROWSER")
    return fb, (fb.spaces.active.active_operator if fb else None)


def open_export(path, **options):
    with bpy.context.temp_override(window=window(), area=area("VIEW_3D")):
        bpy.ops.export_scene.dark_bin('INVOKE_DEFAULT', filepath=path, **options)
    yield from wait(10)
    fb, _ = browser_op()
    if fb:
        fb.spaces.active.show_region_toolbar = False  # no user folders on the screenshots
    yield from wait(4)


def confirm():
    event("MOUSEMOVE", "NOTHING", (640, 300))
    yield from wait(2)
    event("RET", "PRESS")
    event("RET", "RELEASE")
    yield from wait(10)


def steps():
    view = bpy.context.preferences.view
    view.ui_scale, view.show_tooltips = 0.62, False
    view.filebrowser_display_type = "SCREEN"
    yield from wait(12)
    for _ in range(2):  # a new window swallows the first clicks
        yield from click((750, 600))
    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o)
    bpy.ops.mesh.primitive_uv_sphere_add(segments=16, ring_count=8)
    rock = bpy.context.object
    rock.name = "rock"
    rock.data.materials.append(bpy.data.materials.new("granite_boulder_large"))  # over 16 characters
    d = tempfile.mkdtemp()
    path = os.path.join(d, "rock.bin")

    # 1. an expert option changed, the box closed: the count and the line
    yield from open_export(path, bsp_mode="partial", show_expert=False)
    fb, op = browser_op()
    check(op is not None and op.bl_idname == "EXPORT_SCENE_OT_dark_bin", f"export dialog open: {op}")
    check(dark_bin.expert_changed(op) == ["Mode: Partial (weaker)"], f"one expert option changed: {dark_bin.expert_changed(op)}")
    shot("expert_closed_changed")
    # 2. the box open
    op.show_expert = True
    fb.tag_redraw()
    yield from wait(6)
    shot("expert_open")
    # 3. Reset to defaults, as the button runs it (file browser context)
    with bpy.context.temp_override(window=window(), area=fb):
        bpy.ops.dark_bin.reset_expert()
    fb.tag_redraw()
    yield from wait(6)
    check(op.bsp_mode == "full" and dark_bin.expert_changed(op) == [], f"Reset to defaults: {op.bsp_mode}")
    shot("expert_reset")

    # 4. the status text and wait cursor before the build: screenshot from inside the export
    seen = []
    real = export_bin.do_export

    def spy(file_path, options):
        shot("status_during_build")
        seen.append(file_path)
        return real(file_path, options)

    export_bin.do_export = spy
    yield from confirm()
    export_bin.do_export = real
    check(len(seen) == 1 and os.path.exists(path), f"exported, screenshot taken during the build: {seen}")
    rep = export_bin.LAST_REPORT
    check(rep["result"] and rep["result"][0] == "WARNING" and rep["result"][1].startswith("Exported rock.bin:"),
          f"result: {rep['result']}")

    # 5. the report panel after the export
    v3d = area("VIEW_3D")
    space = v3d.spaces.active
    space.show_region_ui = True
    yield from wait(4)
    for r in v3d.regions:
        if r.type == 'UI':
            try:
                r.active_panel_category = "Dark BIN"
            except (AttributeError, TypeError) as e:  # read-only in some versions
                print("tab not switched:", e)
    v3d.tag_redraw()
    yield from wait(8)
    shot("panel_export")

    # 6. the import result in the panel
    with bpy.context.temp_override(window=window(), area=v3d):
        bpy.ops.import_scene.dark_bin(filepath=path)
    check(import_bin.LAST["result"] and import_bin.LAST["result"][1].startswith("Imported rock.bin:"),
          f"import result: {import_bin.LAST['result']}")
    v3d.tag_redraw()
    yield from wait(8)
    shot("panel_import")

    # 7. the material panel: labels above the menus. view2d.scroll_down: wheel events do not reach it
    props = area("PROPERTIES")
    props.spaces.active.context = 'MATERIAL'
    yield from wait(6)
    with bpy.context.temp_override(window=window(), area=props,
                                   region=next(r for r in props.regions if r.type == 'WINDOW')):
        for _ in range(30):  # Dark BIN is the last panel
            bpy.ops.view2d.scroll_down(page=True)
    props.tag_redraw()
    yield from wait(8)
    shot("material_panel")

    # 8. the import dialog: check boxes only
    with bpy.context.temp_override(window=window(), area=v3d):
        bpy.ops.import_scene.dark_bin('INVOKE_DEFAULT', filepath=path)
    yield from wait(10)
    fb, op = browser_op()
    if fb:
        fb.spaces.active.show_region_toolbar = False
    yield from wait(4)
    check(op is not None and op.bl_idname == "IMPORT_SCENE_OT_dark_bin", f"import dialog open: {op}")
    shot("import_dialog")
    event("ESC", "PRESS")
    event("ESC", "RELEASE")
    yield from wait(6)

    # 9. the default file browser, a window of its own: the export runs and ends cleanly
    view.filebrowser_display_type = "WINDOW"
    path2 = os.path.join(d, "rock2.bin")
    with bpy.context.temp_override(window=window(), area=area("VIEW_3D")):
        bpy.ops.export_scene.dark_bin('INVOKE_DEFAULT', filepath=path2)
    yield from wait(15)
    wins = bpy.context.window_manager.windows
    check(len(wins) == 2, f"file browser in its own window: {len(wins)} windows")
    if len(wins) == 2:
        w = wins[1]
        w.event_simulate("MOUSEMOVE", "NOTHING", x=w.width // 2, y=w.height // 2)
        yield from wait(3)
        w.event_simulate("RET", "PRESS")
        w.event_simulate("RET", "RELEASE")
        yield from wait(20)
    check(os.path.exists(path2) and len(bpy.context.window_manager.windows) == 1,
          f"default file browser: exported, browser closed {os.path.exists(path2)}")
    shot("after_default_browser")


def tick(run=steps()):
    try:
        next(run)
        return 0.1
    except StopIteration:
        pass
    except Exception:
        traceback.print_exc()
        failures.append("exception")
    print(f"gui_export_dialog (blender {bpy.app.version_string}): {len(failures)} failed", flush=True)
    with open(os.path.join(OUT, "result.txt"), "w") as f:
        f.write(str(len(failures)))
    bpy.ops.wm.quit_blender()


bpy.app.timers.register(tick, first_interval=1.0)
