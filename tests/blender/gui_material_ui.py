"""The .mtl export's file browser, popup and progress in a real window (Blender 4.5 / 5.3):

    blender --factory-startup --enable-event-simulate --window-geometry 60 40 1280 800 \
        --python tests/blender/gui_material_ui.py -- OUTDIR

Use a throwaway BLENDER_USER_RESOURCES. Saves OUTDIR/gui_NN.png and prints PASS/FAIL lines; the last line is
"gui_material_ui: N failed", and OUTDIR/result.txt holds N (Blender itself exits 0).
Runs: bake into an empty folder (progress), a file that is not ours (popup, Keep), Esc in the popup, Overwrite
with backup (clicks), Esc during the bake, another extension, a warning, two windows with a popup each, input
during a run, an error during a run, many files (one choice for all), the report panel, a file loaded during a run,
our own export, imported to look at it (each file with its reason),
many maps in use.
"""

import os
import sys
import tempfile
import traceback

import bpy

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "addon"))
import dark_bin  # noqa: E402

dark_bin.register()
from dark_bin import material_files as mf, material_ui  # noqa: E402

OUT = os.path.abspath(sys.argv[sys.argv.index("--") + 1])
os.makedirs(OUT, exist_ok=True)
failures, shots = [], [0]
# popup rows at ui_scale 0.62 in a 1280 x 800 window, measured on the screenshots
# one file, no line below it (the usual reason is in the header); WHY: one file with its own reason below
BACKUP, OK = {4: (920, 462), 5: (794, 337)}, {4: (541, 523), 5: (577, 399)}  # by major version
BACKUP_WHY, OK_WHY = {4: (920, 462), 5: (794, 312)}, {4: (541, 549), 5: (577, 399)}
ALL_BACKUP, MANY_OK = {4: (920, 540), 5: (794, 338)}, {4: (541, 601), 5: (577, 399)}  # many files: the row for all


def check(cond, msg):
    print(("PASS " if cond else "FAIL ") + msg, flush=True)
    if not cond:
        failures.append(msg)


def window(i=0):
    return bpy.context.window_manager.windows[i]


def event(kind, value, at=(640, 400), w=0):
    window(w).event_simulate(kind, value, x=at[0], y=window(w).height - at[1])


def wait(ticks):
    for _ in range(ticks):
        yield


def key(k, w=0):
    event(k, "PRESS", w=w)
    event(k, "RELEASE", w=w)


def click(at):
    event("MOUSEMOVE", "NOTHING", at)
    yield from wait(3)
    event("LEFTMOUSE", "PRESS", at)
    event("LEFTMOUSE", "RELEASE", at)
    yield from wait(6)


def shot(what, w=0):
    with bpy.context.temp_override(window=window(w)):
        bpy.ops.screen.screenshot(filepath=os.path.join(OUT, f"gui_{shots[0]:02d}_{what}.png"), check_existing=False)
    shots[0] += 1


def read(d, name):
    with open(os.path.join(d, name), "rb") as f:
        return f.read()


def scene():
    bpy.ops.mesh.primitive_cube_add()
    cube = bpy.context.active_object
    cube.data.materials.clear()
    wood = bpy.data.materials.new("Wood")
    rough = bpy.data.materials.new("Rough")
    for m in (wood, rough):
        if not m.node_tree:
            m.use_nodes = True
        cube.data.materials.append(m)
    nodes = rough.node_tree.nodes
    noise = nodes.new("ShaderNodeTexNoise")
    rough.node_tree.links.new(noise.outputs["Fac"], nodes["Principled BSDF"].inputs["Roughness"])
    cube.data.polygons[0].material_index = 1


def start(d, **options):
    area3d = next(a for a in window().screen.areas if a.type == "VIEW_3D")
    with bpy.context.temp_override(window=window(), area=area3d):
        bpy.ops.export_scene.dark_mtl('INVOKE_DEFAULT', directory=d + os.sep, **options)
    yield from wait(10)
    for a in window().screen.areas:
        if a.type == "FILE_BROWSER":
            a.spaces.active.show_region_toolbar = False  # no user folders on the screenshots
    yield from wait(4)


def confirm_browser():
    event("MOUSEMOVE", "NOTHING", (640, 300))
    yield from wait(2)
    key("RET")
    yield from wait(10)


def until_done(ticks=200):
    for _ in range(ticks):
        if not material_ui.PENDING:
            return
        yield


def steps():
    view = bpy.context.preferences.view
    view.ui_scale, view.show_tooltips = 0.62, False
    view.filebrowser_display_type = "SCREEN"
    yield from wait(12)
    for _ in range(2):  # a new window swallows the first clicks
        yield from click((750, 600))
    scene()
    d = os.path.join(tempfile.mkdtemp(), "obj", "txt16")
    os.makedirs(d)

    # 1. empty folder, bake: no popup, progress in the status bar
    yield from start(d, maps="BAKE")
    shot("browser")
    event("MOUSEMOVE", "NOTHING", (640, 300))
    yield from wait(2)
    key("RET")
    yield from wait(2)
    shot("progress")
    yield from until_done()
    names = sorted(os.listdir(d))
    check({"Wood.mtl", "Rough.mtl"} <= set(names) and any(n.startswith("Rough_s") for n in names),
          f"bake into an empty folder, no popup: {names}")

    # 2. a file that is not ours: popup, Keep (the default)
    with open(os.path.join(d, "Wood.mtl"), "wb") as f:
        f.write(b"my own\n")
    yield from start(d, maps="BAKE")
    yield from confirm_browser()
    shot("popup")
    check(bool(material_ui.PENDING), "popup open, plan waiting")
    event("MOUSEMOVE", "NOTHING", (640, 400))
    yield from wait(3)
    key("RET")
    yield from wait(3)
    yield from until_done()
    check(read(d, "Wood.mtl") == b"my own\n" and not [n for n in os.listdir(d) if ".bak" in n],
          "Keep: the file stays, no backup")

    # 3. Esc in the popup: nothing written
    before = {n: os.path.getmtime(os.path.join(d, n)) for n in os.listdir(d)}
    yield from start(d, maps="BAKE")
    yield from confirm_browser()
    event("MOUSEMOVE", "NOTHING", (640, 400))
    yield from wait(3)
    key("ESC")
    yield from wait(10)
    after = {n: os.path.getmtime(os.path.join(d, n)) for n in os.listdir(d)}
    check(not material_ui.PENDING and before == after, "Esc in the popup: plan dropped, nothing written")
    check(material_ui.REPORT == [material_ui.CANCEL_TEXT], f"Esc in the popup: said in the panel {material_ui.REPORT}")
    shot("popup_cancelled")  # and in the status bar

    # 4. Overwrite with backup
    yield from start(d, maps="BAKE")
    yield from confirm_browser()
    shot("popup_again")
    yield from click(BACKUP[bpy.app.version[0]])
    shot("backup_chosen")
    yield from click(OK[bpy.app.version[0]])
    yield from until_done()
    check(os.path.isfile(os.path.join(d, "Wood.mtl.bak1")) and read(d, "Wood.mtl.bak1") == b"my own\n"
          and read(d, "Wood.mtl").startswith(b"#"), f"Overwrite with backup: {sorted(os.listdir(d))}")

    # 5. Esc during the bake: nothing written
    d2 = os.path.join(tempfile.mkdtemp(), "obj", "txt16")
    os.makedirs(d2)
    yield from start(d2, maps="BAKE")
    event("MOUSEMOVE", "NOTHING", (640, 300))
    yield from wait(2)
    key("RET")
    yield from wait(1)
    running = bool(material_ui.PENDING)  # else Esc would only close the file browser
    event("MOUSEMOVE", "NOTHING", (640, 400))
    key("ESC")
    yield from wait(10)
    yield from until_done(50)
    check(running and os.listdir(d2) == [] and not material_ui.PENDING,
          f"Esc during the bake: nothing written {os.listdir(d2)}")

    # 7. the same map with another extension: the popup names the old file, backup renames it
    with open(os.path.join(d, "Rough_s.dds"), "wb") as f:
        f.write(b"dds")
    yield from start(d, maps="BAKE")
    yield from confirm_browser()
    shot("other_extension")
    yield from click(BACKUP_WHY[bpy.app.version[0]])
    yield from click(OK_WHY[bpy.app.version[0]])
    yield from until_done()
    names = sorted(os.listdir(d))
    check("Rough_s.dds.bak1" in names and "Rough_s.dds" not in names and "Rough_s.png" in names,
          f"another extension: backup renames it: {names}")

    # 6. two materials, one texture, different needs: the warning shows in the popup
    image = bpy.data.images.new("shared.png", 4, 4)
    bpy.ops.mesh.primitive_plane_add(location=(4, 0, 0))
    plane = bpy.context.active_object
    for n, rough in (("A", 0.2), ("B", 0.8)):
        m = bpy.data.materials.new(n)
        if not m.node_tree:
            m.use_nodes = True
        tex = m.node_tree.nodes.new("ShaderNodeTexImage")
        tex.image = image
        bsdf = m.node_tree.nodes["Principled BSDF"]
        m.node_tree.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
        bsdf.inputs["Roughness"].default_value = rough
        plane.data.materials.append(m)
    bpy.ops.mesh.primitive_plane_add(location=(7, 0, 0))
    bpy.context.active_object.data.materials.append(bpy.data.materials["B"])
    plane.data.polygons[0].material_index = 0
    d3 = os.path.join(tempfile.mkdtemp(), "obj", "txt16")
    os.makedirs(d3)
    yield from start(d3, maps="IMAGES")
    yield from confirm_browser()
    shot("warning_popup")
    check(bool(material_ui.PENDING), "same texture, other needs: popup open")
    event("MOUSEMOVE", "NOTHING", (640, 400))
    yield from wait(3)
    key("ESC")
    yield from wait(5)
    check(os.listdir(d3) == [], "warning popup, Esc: nothing written")

    # 8. the report panel (N, tab Dark BIN): long lines are wrapped, not cut in the middle
    area3d = next(a for a in window().screen.areas if a.type == "VIEW_3D")
    area3d.spaces.active.show_region_ui = True
    yield from wait(4)
    sidebar = next(r for r in area3d.regions if r.type == "UI")
    if hasattr(sidebar, "active_panel_category"):
        sidebar.active_panel_category = "Dark BIN"
    yield from wait(4)
    shot("report_panel")
    area3d.spaces.active.show_region_ui = False

    # 9. two windows, a popup in each: the answer in one applies to its own folder only
    clear()
    many(1)
    x, y = folder(), folder()
    for f in (x, y):
        with open(os.path.join(f, "M00.mtl"), "wb") as h:
            h.write(b"mine\n")
    begin(x)
    yield from wait(8)
    with bpy.context.temp_override(window=window()):
        bpy.ops.wm.window_new_main()
    yield from wait(10)
    event("MOUSEMOVE", "NOTHING", w=1)
    yield from wait(3)
    begin(y, w=1)
    yield from wait(8)
    shot("second_window_popup", 1)
    yield from click(BACKUP[bpy.app.version[0]])
    shot("first_window_backup")
    yield from click(OK[bpy.app.version[0]])
    yield from wait(10)
    check("M00.mtl.bak1" in os.listdir(x) and read(y, "M00.mtl") == b"mine\n"
          and not [n for n in os.listdir(y) if ".bak" in n] and len(material_ui.PENDING) == 1,
          f"two windows: backup in the first folder only, the second still asks: {os.listdir(x)} {os.listdir(y)}")
    event("MOUSEMOVE", "NOTHING", w=1)
    yield from wait(3)
    key("RET", w=1)
    yield from until_done()
    check(read(y, "M00.mtl") == b"mine\n" and not material_ui.PENDING, "two windows: the second popup keeps its file")
    with bpy.context.temp_override(window=window(1)):
        bpy.ops.wm.window_close()
    yield from wait(6)

    # 10. input during a run waits: Tab does not switch to Edit Mode, the run goes on
    clear()
    many(40)
    x = folder()
    begin(x)
    yield from wait(3)
    running = bool(material_ui.PENDING)
    event("MOUSEMOVE", "NOTHING", (640, 400))
    key("TAB")
    yield from wait(2)
    yield from until_done()
    check(running and bpy.context.object.mode == "OBJECT" and len(os.listdir(x)) == 40,
          f"input during a run waits: mode {bpy.context.object.mode}, {len(os.listdir(x))} files")

    # 11. an error inside a run: one line, nothing left running, the next export works
    x = folder()
    real = mf.map_files

    def broken(m, *args):
        if m.name == "M02":
            raise KeyError("test")
        return real(m, *args)

    mf.map_files = broken
    try:
        begin(x)
        yield from until_done(60)
    finally:
        mf.map_files = real
    stuck = bool(material_ui.PENDING)
    shot("error_in_run")
    begin(x)
    yield from until_done()
    check(not stuck and len(os.listdir(x)) == 40,
          f"error in a run: stopped cleanly, next export writes {len(os.listdir(x))}")

    # 12. many files that are not ours: one choice for all, OK in view
    clear()
    many(30)
    x = folder()
    for i in range(30):
        with open(os.path.join(x, f"M{i:02d}.mtl"), "wb") as h:
            h.write(b"mine\n")
    begin(x)
    yield from wait(8)
    shot("many_files")
    yield from click(ALL_BACKUP[bpy.app.version[0]])
    yield from click(MANY_OK[bpy.app.version[0]])
    yield from until_done()
    baks = [n for n in os.listdir(x) if n.endswith(".bak1")]
    check(len(baks) == 30, f"many files: Overwrite for all makes {len(baks)} backups")

    # 13. a file loaded during a run ends it: nothing left running, the next export works
    clear()
    many(40)
    x = folder()
    blend = os.path.join(os.path.dirname(x), "a.blend")
    bpy.ops.wm.save_as_mainfile(filepath=blend)
    begin(x)
    yield from wait(3)
    running = bool(material_ui.PENDING)
    with bpy.context.temp_override(window=window()):
        bpy.ops.wm.open_mainfile(filepath=blend)
    yield from wait(10)
    left = bool(material_ui.PENDING)
    shot("after_file_load")
    x2 = folder()
    begin(x2)
    yield from until_done()
    check(running and not left and len(os.listdir(x2)) == 40,
          f"file loaded during a run: run ended, next export writes {len(os.listdir(x2))}")

    # 14. our own export, imported to look at it and deleted: the popup names the reason of each file
    clear()
    m = many(1).data.materials[0]
    for name, socket in (("oak.png", "Base Color"), ("shine.png", "Roughness")):
        image = bpy.data.images.new(name, 8, 8, is_data=socket != "Base Color")
        image.pixels.foreach_set([0.1, 0.4, 0.7, 1.0] * 64)
        tex = m.node_tree.nodes.new("ShaderNodeTexImage")
        tex.image = image
        m.node_tree.links.new(tex.outputs["Color"], m.node_tree.nodes["Principled BSDF"].inputs[socket])
    x = folder()
    image = bpy.data.images["oak.png"]
    image.filepath_raw, image.file_format = os.path.join(x, "oak.png"), "PNG"
    image.save()
    begin(x)
    yield from until_done()
    path = os.path.join(x, "..", "oak.bin")
    a = next(a for a in window().screen.areas if a.type == "VIEW_3D")
    with bpy.context.temp_override(window=window(), area=a):
        bpy.ops.export_scene.dark_bin(filepath=path, sorting="none")
        mine = set(bpy.data.objects)
        bpy.ops.import_scene.dark_bin(filepath=path)
    for o in set(bpy.data.objects) - mine:
        bpy.data.objects.remove(o)  # Blender keeps its material, which still shows the map
    with open(os.path.join(x, "oak.mtl"), "ab") as h:
        h.write(b"uv_clamp\n")
    before = read(x, "oak_s.png")
    begin(x)
    yield from wait(8)
    shot("imported_maps")
    job = next(iter(material_ui.PENDING.values()), None)
    why = {f.name: f.why for f in material_ui.foreign(job["plan"])} if job else {}
    check(set(why) == {"oak_s.png", "oak.mtl"} and "used by material oak.png" in why["oak_s.png"], f"a map in use and a changed .mtl: asked {why}")
    event("MOUSEMOVE", "NOTHING", (640, 400))
    yield from wait(3)
    key("RET")
    yield from until_done()
    check(read(x, "oak_s.png") == before and not [n for n in os.listdir(x) if ".bak" in n], f"Keep: both stay {sorted(os.listdir(x))}")

    # 15. many maps in use: no line for each, but the window says what overwriting does
    clear()
    o = many(5)
    x = folder()
    for i, m in enumerate(o.data.materials):
        m.name = f"Used{i}"
        for kind, socket in (("n", "Normal"), ("s", "Roughness")):
            image = bpy.data.images.new(f"{m.name}_{kind}.png", 8, 8, is_data=True)
            image.pixels.foreach_set([0.1 * i, 0.4, 0.7, 1.0] * 64)
            image.filepath_raw, image.file_format = os.path.join(x, image.name), "PNG"
            image.save()
            tex = m.node_tree.nodes.new("ShaderNodeTexImage")
            tex.image = image
            out, bsdf = tex.outputs["Color"], m.node_tree.nodes["Principled BSDF"]
            if kind == "n":
                bump = m.node_tree.nodes.new("ShaderNodeNormalMap")
                m.node_tree.links.new(out, bump.inputs["Color"])
                out = bump.outputs[0]
            m.node_tree.links.new(out, bsdf.inputs[socket])
    before = {n: read(x, n) for n in os.listdir(x)}
    begin(x, green="DOWN")
    yield from wait(8)
    shot("many_in_use")
    job = next(iter(material_ui.PENDING.values()), None)
    n = sum(f.why.startswith(mf.IN_USE) for f in material_ui.foreign(job["plan"])) if job else 0
    event("MOUSEMOVE", "NOTHING", (640, 400))
    yield from wait(3)
    key("RET")
    yield from until_done()
    check(n == 10 and before == {n: read(x, n) for n in os.listdir(x)}, f"many maps in use, Keep: nothing changes {n}")


def folder():
    f = os.path.join(tempfile.mkdtemp(), "obj", "txt16")
    os.makedirs(f)
    return f


def clear():
    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o)


def many(n):
    """A grid with n materials M00 ...: quick to write, n steps in a run."""
    bpy.ops.mesh.primitive_grid_add(x_subdivisions=n, y_subdivisions=1)
    o = bpy.context.active_object
    for i in range(n):
        m = bpy.data.materials.new(f"M{i:02d}")
        if not m.node_tree:
            m.use_nodes = True
        o.data.materials.append(m)
        o.data.polygons[i].material_index = i
    return o


def begin(d, w=0, **options):
    """As if the file browser had been confirmed in window w."""
    a = next(a for a in window(w).screen.areas if a.type == "VIEW_3D")
    with bpy.context.temp_override(window=window(w), area=a):
        bpy.ops.export_scene.dark_mtl('EXEC_DEFAULT', directory=d, ask=True, **options)


def tick(run=steps()):
    try:
        next(run)
        return 0.1
    except StopIteration:
        pass
    except Exception:
        traceback.print_exc()
        failures.append("exception")
    print(f"gui_material_ui (blender {bpy.app.version_string}): {len(failures)} failed", flush=True)
    with open(os.path.join(OUT, "result.txt"), "w") as f:
        f.write(str(len(failures)))
    bpy.ops.wm.quit_blender()


bpy.app.timers.register(tick, first_interval=1.0, persistent=True)  # survives the file load
