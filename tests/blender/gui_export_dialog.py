"""The .bin export dialog, the status text before the build and the report panel in a real window:

    blender --factory-startup --enable-event-simulate --window-geometry 60 40 1280 800 \
        --python tests/blender/gui_export_dialog.py -- OUTDIR

Use a throwaway BLENDER_USER_RESOURCES. Saves OUTDIR/gui_NN.png and prints PASS/FAIL lines; the last line is
"gui_export_dialog: N failed", and OUTDIR/result.txt holds N (Blender itself exits 0).
Runs: an expert option changed and the box closed ("1 changed" and its line), the box open, Reset to defaults,
the status text during a blocking build (screenshot taken from inside the export), the report panel after an
export with warnings and after an import, the material panel, the import dialog, the default file browser window,
the export in the background: same bytes, cancel, every other end, and the Windows slowdown afterwards.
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
from dark_bin import export_bin, export_run, full_speed, import_bin  # noqa: E402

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
    check(dark_bin.expert_changed(op) == ["Faces to sort: Only see-through faces"], f"one expert option changed: {dark_bin.expert_changed(op)}")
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

    # 4. the status text and wait cursor before a blocking build: screenshot from inside the export
    op.background = False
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
    begun, real_begin = [], export_run.begin
    export_run.begin = lambda *a: begun.append(a) or real_begin(*a)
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
    export_run.begin = real_begin
    check(len(begun) == 1, "that export ran in the background")
    direct = os.path.join(d, "rock3.bin")
    bpy.ops.export_scene.dark_bin(filepath=direct)  # a script: blocking
    with open(direct, "rb") as f, open(path2, "rb") as g:
        check(f.read() == g.read(), "in the background: the same bytes as the blocking export")
    yield from background(d)


def background(d):
    """Every way out of an export in the background: nothing keeps running, the Windows slowdown is as before."""
    view = bpy.context.preferences.view
    view.filebrowser_display_type = "SCREEN"
    bpy.ops.mesh.primitive_uv_sphere_add(segments=64, ring_count=32)  # warped: seconds of search
    rough = bpy.context.object
    for i, v in enumerate(rough.data.vertices):
        v.co *= 1 + 0.02 * ((i * 7919) % 13 / 6 - 1)
    rough.data.materials.append(bpy.data.materials.new("granite"))
    start = full_speed.setting()
    path = os.path.join(d, "rough.bin")

    def begin(options=()):
        yield from open_export(path, bsp_effort="maximum", bsp_planar_tol=0.1, **dict(options))
        yield from confirm()
        check(export_run.RUN and full_speed.setting() != start or start is None, "runs, slowdown off")

    def ended(how, level):
        for _ in range(100):
            if not export_run.RUN:
                break
            yield
        yield from wait(4)
        rep = export_bin.LAST_REPORT["result"]
        check(not export_run.RUN and full_speed.setting() == start, f"{how}: ended, slowdown as before {start}")
        check(level is None or rep and rep[0] == level, f"{how}: {rep}")
        check(not os.path.exists(path), f"{how}: no file")

    yield from begin()
    shot("background_running")
    try:
        bpy.ops.export_scene.dark_bin(filepath=path)
        check(False, "a second export is refused")
    except RuntimeError as e:
        check("still running" in str(e), "a second export is refused")
    event("ESC", "PRESS")
    event("ESC", "RELEASE")
    yield from ended("Esc", "WARNING")
    shot("background_cancelled")

    class Broken:
        def share(self):
            return 0.0

        def done(self):
            raise ValueError("on purpose")
    yield from begin()
    export_run.RUN["job"] = Broken()
    yield from ended("error in a step", "ERROR")

    if start is not None:  # somebody else switches the slowdown off meanwhile
        yield from begin()
        full_speed.setting((1, 0))
        event("ESC", "PRESS")
        event("ESC", "RELEASE")
        while export_run.RUN:
            yield
        check(full_speed.setting() == (1, 0), "slowdown switched off by somebody else: stays off")
        full_speed.setting(start)

    export_run.BACKGROUND = False
    seen, real = [], export_bin.do_export
    export_bin.do_export = lambda *a: seen.append(full_speed.setting()) or ("refused on purpose", {'CANCELLED'})
    yield from open_export(path)
    yield from confirm()
    check(len(seen) == 1 and (start is None or seen[0] != start) and full_speed.setting() == start,
          "BACKGROUND = False: blocking export, slowdown off during it")
    export_bin.do_export, export_run.BACKGROUND = real, True
    event("ESC", "PRESS")  # the error popup
    event("ESC", "RELEASE")
    yield from wait(6)

    yield from begin()
    dark_bin.unregister()
    yield from ended("add-on switched off", None)
    dark_bin.register()

    yield from begin()
    bpy.ops.wm.read_homefile(use_empty=True)
    yield from ended("another file loaded", None)
    yield from batch(d)


def two_windows(d):
    """A second window's input waits too, and Esc there cancels."""
    with bpy.context.temp_override(window=window()):
        bpy.ops.wm.window_new()
    yield from wait(12)
    other = bpy.context.window_manager.windows[1]
    view = max(other.screen.areas, key=lambda a: a.width * a.height)
    at = dict(x=view.x + view.width // 2, y=view.y + view.height // 2)

    def press(key):
        other.event_simulate("MOUSEMOVE", "NOTHING", **at)
        yield from wait(3)
        other.event_simulate(key, "PRESS", **at)
        other.event_simulate(key, "RELEASE", **at)
        yield from wait(6)

    bpy.ops.mesh.primitive_uv_sphere_add(segments=64, ring_count=32)
    rough = bpy.context.object
    for i, v in enumerate(rough.data.vertices):
        v.co *= 1 + 0.02 * ((i * 7919) % 13 / 6 - 1)
    rough.data.materials.append(bpy.data.materials.new("granite"))
    yield from open_export(os.path.join(d, "two.bin"), bsp_effort="maximum", bsp_planar_tol=0.1)
    yield from confirm()
    count = len(bpy.data.objects)
    yield from press("X")  # delete the selection: Blender asks first
    yield from press("RET")
    check(export_run.RUN and len(bpy.data.objects) == count, "second window: nothing can be deleted meanwhile")
    yield from press("ESC")
    for _ in range(100):
        if not export_run.RUN:
            break
        yield
    rep = export_bin.LAST_REPORT["result"]
    check(not export_run.RUN and rep and "cancelled" in rep[1], f"Esc in the second window cancels: {rep}")
    with bpy.context.temp_override(window=other):
        bpy.ops.wm.window_close()
    yield from wait(6)
    bpy.data.objects.remove(rough)


def batch(d):
    """"One file per model" in the background: every model gets its file; Esc keeps those written before."""
    yield from wait(6)
    yield from two_windows(d)
    material = bpy.data.materials.new("granite")
    bpy.ops.mesh.primitive_cube_add()
    bpy.context.object.name = "a_box"
    bpy.context.object.data.materials.append(material)
    bpy.ops.mesh.primitive_cube_add(location=(5, 0, 0))
    bpy.context.object.name = "b_box"
    bpy.context.object.data.materials.append(material)
    out = os.path.join(d, "batch")
    os.makedirs(out)

    def run():
        yield from open_export(os.path.join(out, "unused.bin"), batch=True, bsp_effort="maximum", bsp_planar_tol=0.1)
        shot("batch_dialog")
        yield from confirm()

    def finished():
        for _ in range(600):
            if not export_run.RUN:
                break
            yield
        yield from wait(4)

    yield from run()
    yield from finished()
    rep = export_bin.LAST_REPORT["result"]
    check(sorted(f for f in os.listdir(out) if f.endswith(".bin")) == ["a_box.bin", "b_box.bin"]
          and rep and "2 of 2 models written" in rep[1], f"batch in the background: {os.listdir(out)} {rep}")
    shot("batch_done")

    class Failing:  # a tree the core cannot finish: its error goes into the export steps
        def share(self):
            return 0.0

        def done(self):
            return True

        def result(self):
            raise ValueError("on purpose")

    for f in os.listdir(out):
        if f.endswith(".bin"):
            os.remove(os.path.join(out, f))
    real_start, started = export_run.start_job, []

    def start_job(steps, job):  # the first model's tree fails
        started.append(job)
        return Failing() if len(started) == 1 else real_start(steps, job)

    export_run.start_job = start_job
    yield from run()
    yield from finished()
    export_run.start_job = real_start
    rep = export_bin.LAST_REPORT["result"]
    check([f for f in os.listdir(out) if f.endswith(".bin")] == ["b_box.bin"] and rep
          and "1 of 2 models written" in rep[1], f"a failing tree in the background: the next model is written {rep}")

    for f in os.listdir(out):
        if f.endswith(".bin"):
            os.remove(os.path.join(out, f))
    bpy.data.objects.remove(bpy.data.objects["b_box"])
    bpy.ops.mesh.primitive_uv_sphere_add(segments=64, ring_count=32, location=(5, 0, 0))
    rough = bpy.context.object
    rough.name = "b_rough"
    for i, v in enumerate(rough.data.vertices):
        v.co *= 1 + 0.02 * ((i * 7919) % 13 / 6 - 1)
    rough.data.materials.append(material)
    yield from run()
    for _ in range(100):
        if export_bin.WRITTEN and export_run.RUN:
            break
        yield
    check(export_run.RUN and export_bin.CURRENT["name"] == "b_rough.bin (2 of 2)",
          f"second model runs: {export_bin.CURRENT['name']}")
    shot("batch_running")
    event("ESC", "PRESS")
    event("ESC", "RELEASE")
    yield from finished()
    rep = export_bin.LAST_REPORT["result"]
    check(rep == ("WARNING", "Export cancelled. Written before: a_box.bin.")
          and [f for f in os.listdir(out) if f.endswith(".bin")] == ["a_box.bin"], f"batch cancelled: {rep}")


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


bpy.app.timers.register(tick, first_interval=1.0, persistent=True)
