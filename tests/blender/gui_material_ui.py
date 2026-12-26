"""The .mtl export's file browser, popup and progress in a real window (Blender 4.5 / 5.3):

    blender --factory-startup --enable-event-simulate --window-geometry 60 40 1280 800 \
        --python tests/blender/gui_material_ui.py -- OUTDIR

Use a throwaway BLENDER_USER_RESOURCES. Saves OUTDIR/gui_NN.png and prints PASS/FAIL lines; the last line is
"gui_material_ui: N failed", and OUTDIR/result.txt holds N (Blender itself exits 0).
Runs: bake into an empty folder (progress), a file that is not ours (popup, Keep), Esc in the popup, Overwrite
with backup (clicks), Esc during the bake.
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
from dark_bin import material_ui  # noqa: E402

OUT = sys.argv[sys.argv.index("--") + 1]
os.makedirs(OUT, exist_ok=True)
failures, shots = [], [0]
# popup rows at ui_scale 0.62 in a 1280 x 800 window, measured on the screenshots
BACKUP, OK = {4: (920, 436), 5: (794, 312)}, {4: (541, 523), 5: (577, 399)}  # by major version


def check(cond, msg):
    print(("PASS " if cond else "FAIL ") + msg, flush=True)
    if not cond:
        failures.append(msg)


def window():
    return bpy.context.window_manager.windows[0]


def event(kind, value, at=(640, 400)):
    window().event_simulate(kind, value, x=at[0], y=window().height - at[1])


def wait(ticks):
    for _ in range(ticks):
        yield


def key(k):
    event(k, "PRESS")
    event(k, "RELEASE")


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
    check(material_ui.PENDING.get("plan") is not None, "popup open, plan waiting")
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
    running = material_ui.PENDING.get("plan") is not None  # else Esc would only close the file browser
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
    yield from click(BACKUP[bpy.app.version[0]])
    yield from click(OK[bpy.app.version[0]])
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
    check(material_ui.PENDING.get("plan") is not None, "same texture, other needs: popup open")
    event("MOUSEMOVE", "NOTHING", (640, 400))
    yield from wait(3)
    key("ESC")
    yield from wait(5)
    check(os.listdir(d3) == [], "warning popup, Esc: nothing written")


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


bpy.app.timers.register(tick, first_interval=1.0)
