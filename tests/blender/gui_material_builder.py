"""The .mtl builder's panel in a real window, with simulated input (Blender 4.5 / 5.3; 4.5 needs --gpu-backend vulkan):

    blender --factory-startup --enable-event-simulate --window-geometry 60 40 1280 800 \
        --python tests/blender/gui_material_builder.py -- OUTDIR

Use a throwaway BLENDER_USER_RESOURCES. Saves OUTDIR/builder_NN.png and prints PASS/FAIL lines; OUTDIR/result.txt
holds the number of failures (Blender itself exits 0). Checks what only a window shows: a drag of a slider is one step
of undo, small pictures appear, the menu adds a line, typing is followed, a mirror ball looks like Viewer2's, speed.
"""

import os
import sys
import tempfile
import time
import traceback

import bpy

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "..", "addon"), os.path.join(HERE, "..", "..", "core", "python")]
import dark_bin  # noqa: E402

dark_bin.register()
from dark_bin import full_speed, material_builder as mb, material_files as mf, material_preview as mp, material_text as mt  # noqa: E402

OUT = os.path.abspath(sys.argv[sys.argv.index("--") + 1])
os.makedirs(OUT, exist_ok=True)
failures, shots = [], [0]


def check(cond, msg):
    print(("PASS " if cond else "FAIL ") + msg, flush=True)
    if not cond:
        failures.append(msg)


def window():
    return bpy.context.window_manager.windows[0]


def event(kind, value, at, **kw):
    window().event_simulate(kind, value, x=int(at[0]), y=int(window().height - at[1]), **kw)


def wait(ticks):
    for _ in range(ticks):
        yield


def shot():
    shots[0] += 1
    bpy.ops.screen.screenshot(filepath=os.path.join(OUT, f"builder_{shots[0]:02}.png"))


def picture(path, pixel, size=32):
    planes = [bytes(int(pixel(x / size, y / size)[c] * 255) for y in range(size) for x in range(size)) for c in range(4)]
    with open(path, "wb") as f:
        f.write(mf.png(size, size, planes))


def click(at):
    event("MOUSEMOVE", "NOTHING", at)
    yield from wait(3)
    event("LEFTMOUSE", "PRESS", at)
    event("LEFTMOUSE", "RELEASE", at)
    yield from wait(5)


def steps():
    prefs = bpy.context.preferences.view
    prefs.show_splash, prefs.show_tooltips, prefs.ui_scale = False, False, 0.62
    yield from wait(15)
    event("ESC", "PRESS", (300, 300))
    event("ESC", "RELEASE", (300, 300))
    for n in dir(bpy.types):  # only our panels, so that the places below stay where they are
        c = getattr(bpy.types, n, None)
        if "_PT_" in n and getattr(c, "bl_context", "") == "material" and "DARKBIN" not in n and "context" not in n:
            c.poll = classmethod(lambda cls, context: False)
    d = os.path.join(tempfile.mkdtemp(), "obj", "txt16")
    os.makedirs(d)
    picture(os.path.join(d, "oak.png"), lambda x, y: (0.6, 0.4, 0.2, 1))
    picture(os.path.join(d, "oak_s.png"), lambda x, y: (x, y, 1 - x, 0))
    picture(os.path.join(d, "ball.png"), lambda x, y: (x, y, 0, 1))
    m = bpy.data.materials["Material"]
    m.name = "Oak"
    node = m.node_tree.nodes.new("ShaderNodeTexImage")
    node.image = bpy.data.images.load(os.path.join(d, "oak.png"))
    m.node_tree.links.new(node.outputs[0], m.node_tree.nodes["Principled BSDF"].inputs["Base Color"])
    areas = window().screen.areas
    view, side = next(a for a in areas if a.type == "VIEW_3D"), next(a for a in areas if a.type == "PROPERTIES")
    view.type, side.type = "PROPERTIES", "VIEW_3D"
    yield from wait(5)
    view.spaces.active.context = "MATERIAL"
    region = next(r for r in view.regions if r.type == "WINDOW")
    text = mt.new("oak.mtl", "shader gloss 0.2 0\n")
    m.dark_mtl_text = text
    text.dark_mtl.part = "ALL"
    m.dark_mtl_preview = True
    with bpy.context.temp_override(window=window()):
        bpy.ops.ed.undo_push(message="start")
    yield from wait(10)
    shot()

    # a drag is one step of undo. Places measured on the first picture
    at = GLOSS
    event("MOUSEMOVE", "NOTHING", at)
    yield from wait(5)
    yield from click((900, 760))  # a fresh window swallows the first click
    event("MOUSEMOVE", "NOTHING", at)
    yield from wait(3)
    event("LEFTMOUSE", "PRESS", at)
    for i in range(1, 9):
        event("MOUSEMOVE", "NOTHING", (at[0] + 20 * i, at[1]))
        yield from wait(2)
    event("LEFTMOUSE", "RELEASE", (at[0] + 160, at[1]))
    yield from wait(5)
    shot()
    moved = bpy.data.texts["oak.mtl"].as_string()
    m = bpy.data.materials["Oak"]
    group = m.node_tree.nodes[f"{mp.MARK} group"]
    check(moved.startswith("shader gloss 0.") and moved != "shader gloss 0.2 0\n", f"a drag writes the text: {moved!r}")
    check(f"{group.inputs['Gloss'].default_value:.3f}" == f"{float(moved.split()[2]):.3f}", "and moves the preview")
    with bpy.context.temp_override(window=window()):
        bpy.ops.ed.undo()
    yield from wait(5)
    check(bpy.data.texts["oak.mtl"].as_string() == "shader gloss 0.2 0\n", f"one undo takes the drag back: {bpy.data.texts['oak.mtl'].as_string()!r}")
    m = bpy.data.materials["Oak"]
    check(abs(m.node_tree.nodes[f"{mp.MARK} group"].inputs["Gloss"].default_value - 0.2) < 1e-6, "with the preview")

    # small pictures, read by a timer
    text = bpy.data.texts["oak.mtl"]
    mb.change(text, "shader map specular obj/txt16/oak_s\nshader specular 1 1 0\n")
    images = len(bpy.data.images)
    yield from wait(12)
    shot()
    file = mt.picture(bpy.data.materials["Oak"], text, "obj/txt16/oak_s")
    icons = [mb.thumb(file, c) for c in range(4)]
    check(all(icons) and len(set(icons)) == 4, f"a picture for each channel {icons}")
    red = next(p for n, p in mb.THUMBS.items() if n.split("|")[1] == "0")
    px = red.image_pixels_float[:]
    check(px[0] < 0.1 and px[4 * 31] > 0.9, "red is seen although alpha is 0")
    check(len(bpy.data.images) == images, "and no image stays in the file")

    # typing in the Text Editor
    text.from_string("shader gloss 0.9 0\n")
    yield from wait(15)
    m = bpy.data.materials["Oak"]
    check(abs(m.node_tree.nodes[f"{mp.MARK} group"].inputs["Gloss"].default_value - 0.9) < 1e-6, "the timer follows typing")

    # the menu belongs to its tab: a line from Without HWTL goes into .else
    text.dark_mtl.part = "OTHER"
    yield from wait(5)
    yield from click(ADD_EMPTY)
    yield from wait(5)
    shot()
    for key in ("DOWN_ARROW", "RET"):
        event(key, "PRESS", ADD_EMPTY)
        event(key, "RELEASE", ADD_EMPTY)
        yield from wait(5)
    check(".ifdef HWTL\n.else\n" in bpy.data.texts["oak.mtl"].as_string(), f"the menu adds a line: {bpy.data.texts['oak.mtl'].as_string()!r}")
    shot()

    # the Text Editor in a window of its own
    with bpy.context.temp_override(window=window(), area=view, region=region, material=m):
        bpy.ops.dark_bin.mtl_show_text(line=1)
    yield from wait(5)
    check(any(a.type == "TEXT_EDITOR" and a.spaces.active.text == bpy.data.texts["oak.mtl"]
              for w in bpy.context.window_manager.windows for a in w.screen.areas), "opens in a Text Editor")
    if len(bpy.context.window_manager.windows) > 1:
        with bpy.context.temp_override(window=bpy.context.window_manager.windows[-1]):
            bpy.ops.wm.window_close()
    yield from wait(5)

    # how long one drawing of a long .mtl takes
    long = "".join(f"render_pass\n{{\n    texture obj/txt16/ball\n    alpha 0.{i}\n    uv_mod scroll 0.1 0\n    blend ONE ONE\n}}\n" for i in range(1, 6))
    mb.change(bpy.data.texts["oak.mtl"], long + "shader environment 0.5 0 0 1\n" * 20)
    yield from wait(5)
    real, took = mb.Builder.build, []

    def build(self, *args):
        start = time.perf_counter()
        real(self, *args)
        took.append((time.perf_counter() - start) * 1000)
    mb.Builder.build = build
    full_speed.off()
    for _ in range(10):
        view.tag_redraw()
        yield from wait(2)
    full_speed.restore()
    mb.Builder.build = real
    took.sort()
    check(took and took[len(took) // 2] < 50, f"the panel with 45 lines is laid out in {took[len(took) // 2] if took else 0:.1f} ms ({len(took)} times)")

    # a mirror ball: the middle of a sphere, seen from the front, shows the middle of the picture; its upper part the upper
    mb.change(bpy.data.texts["oak.mtl"], "env_map 1 1 obj/txt16/ball\n")
    m = bpy.data.materials["Oak"]
    n = m.node_tree.nodes
    emit, out = n.new("ShaderNodeEmission"), mp.output(m)
    tex = n[f"{mp.MARK} Reflection picture"]
    tex.image.colorspace_settings.name = "Non-Color"
    m.node_tree.links.new(tex.outputs[0], emit.inputs[0])
    m.node_tree.links.new(emit.outputs[0], out.inputs[0])
    scene = bpy.context.scene
    bpy.ops.mesh.primitive_uv_sphere_add(segments=64, ring_count=32, radius=1, location=(0, 0, 20))
    ball = bpy.context.object or bpy.context.view_layer.objects.active
    for p in ball.data.polygons:
        p.use_smooth = True
    ball.data.materials.append(m)
    cam = scene.camera
    cam.data.type, cam.data.ortho_scale = "ORTHO", 2.0
    cam.location, cam.rotation_euler = (0, -10, 20), (1.5707963, 0, 0)
    scene.render.resolution_x = scene.render.resolution_y = 100
    scene.view_settings.view_transform = "Raw"
    scene.render.filepath = os.path.join(OUT, "ball.png")
    for engine in ("CYCLES", "BLENDER_EEVEE" if bpy.app.version >= (5, 0) else "BLENDER_EEVEE_NEXT"):
        scene.render.engine = engine
        if engine == "CYCLES":
            scene.cycles.samples = 4
        bpy.ops.render.render(write_still=True)
        image = bpy.data.images.load(scene.render.filepath)
        image.colorspace_settings.name = "Non-Color"
        px = image.pixels[:]
        bpy.data.images.remove(image)

        def seen(x, y):
            return px[4 * (100 * y + x):][:2]
        # at height h of the ball its normal is n = (0, h, sqrt(1 - h^2)), and a mirrored ball shows the point (n.xy + 1) / 2
        got = {k: seen(*k) for k in ((50, 50), (50, 75), (75, 50), (30, 50))}
        want = {(x, y): (x / 100, y / 100) for x, y in got}
        off = max(abs(a - b) for k in got for a, b in zip(got[k], want[k]))
        check(off < 0.05, f"{engine}: mirror ball as in Viewer2, off by {off:.3f} {got}")


GLOSS, ADD_EMPTY = (400, 632), (250, 620)
G = steps()


def tick():
    try:
        next(G)
        return 0.05
    except StopIteration:
        pass
    except Exception:
        traceback.print_exc()
        failures.append("exception")
    print(f"gui_material_builder ({bpy.app.version_string}): {len(failures)} failed", flush=True)
    with open(os.path.join(OUT, "result.txt"), "w") as f:
        f.write(str(len(failures)))
    bpy.ops.wm.quit_blender()
    return None


bpy.app.timers.register(tick, first_interval=1.0)
