"""The screenshots of docs/guide/material-builder.md, from a real Blender window (command: docs/dev/docs-media.md).

    blender --factory-startup --enable-event-simulate --no-window-focus --window-geometry 60 40 1280 800 \
        --python tools/docs_media/builder_pictures.py -- OUTDIR

Writes OUTDIR/mtl_builder_*.png with a copy of the example chest in C:/Users/Public/dark_bin_demo (nothing is saved
there). Needs the native core in core/python and a throwaway BLENDER_USER_RESOURCES. Blender 5.3.
shortcut: ADD, the place of "Add a line", is in pixels of a 1280 x 800 window at ui_scale 0.62 on a 200 % display;
measure again in mtl_builder_hwtl.png when that changes.
"""
import os
import shutil
import sys
import traceback

import bpy
from mathutils import Euler

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path[:0] = [os.path.join(REPO, "addon"), os.path.join(REPO, "core", "python"), os.path.dirname(os.path.abspath(__file__))]
OUT = os.path.abspath(sys.argv[sys.argv.index("--") + 1])
DEMO = "C:/Users/Public/dark_bin_demo/mtl_builder"
ADD = (960, 719)
PANEL = 470  # width of the panel's area in the window
SCROLL, CUT = 420, 180  # pixels the panel is scrolled; cut off the left of the 3D view


def window():
    return bpy.context.window_manager.windows[0]


def areas(kind):
    return [a for a in window().screen.areas if a.type == kind]


def event(kind, value, at):
    window().event_simulate(kind, value, x=at[0], y=window().height - at[1])


def wait(ticks=30):
    for _ in range(ticks):
        yield


def close(area):
    with bpy.context.temp_override(window=window(), area=area):
        bpy.ops.screen.area_close()


def split(area, factor, kind):
    """Splits an area left and right; returns (left, right), the right one of this kind."""
    before = set(window().screen.areas)
    with bpy.context.temp_override(window=window(), area=area):
        bpy.ops.screen.area_split(direction='VERTICAL', factor=factor)
    left, right = sorted([area, next(a for a in window().screen.areas if a not in before)], key=lambda a: a.x)
    right.type = kind
    return left, right


def scroll(pixels):
    """Scrolls the panel up, so that the builder starts higher."""
    side = areas("PROPERTIES")[0]
    with bpy.context.temp_override(window=window(), area=side, region=next(r for r in side.regions if r.type == "WINDOW")):
        bpy.ops.view2d.pan(deltay=-pixels)


def shot(name, left=0):
    from simulate import pixels, write_png
    path = os.path.join(OUT, f"mtl_builder_{name}.png")
    with bpy.context.temp_override(window=window()):
        bpy.ops.screen.screenshot(filepath=path, check_existing=False)
    write_png(path, pixels(path)[32:-28, left:])  # without the top and status bars
    print("shot", path, flush=True)


def look(view):
    space = view.spaces.active
    space.shading.type = "MATERIAL"
    space.show_region_toolbar = space.show_region_header = space.show_region_tool_header = False
    space.overlay.show_overlays = False
    space.show_gizmo = False
    r = space.region_3d
    r.view_perspective, r.view_location, r.view_distance = "PERSP", (0, 0, 0.36), 2.4
    r.view_rotation = Euler((1.15, 0, 0.6)).to_quaternion()


def show(name):
    """Makes a material of the chest the active one."""
    chest = bpy.data.objects["chest"]
    bpy.context.view_layer.objects.active = chest
    chest.active_material_index = chest.data.materials.find(name)
    return bpy.data.materials[name]


def steps():
    from dark_bin import material_builder as mb, material_preview as mp, material_text as mt
    assert mt.rules(), "no darkbsp core in core/python: the panel would only say so"
    view = bpy.context.preferences.view
    view.show_splash, view.show_tooltips, view.ui_scale = False, False, 0.62
    yield from wait(15)
    event("ESC", "PRESS", (300, 300))
    event("ESC", "RELEASE", (300, 300))
    for n in dir(bpy.types):  # only our material panels, so that the builder is high up
        c = getattr(bpy.types, n, None)
        if "_PT_" in n and getattr(c, "bl_context", "") == "material" and "DARKBIN" not in n and "context" not in n:
            c.poll = classmethod(lambda cls, context: False)
    for kind in ("OUTLINER", "PROPERTIES", "DOPESHEET_EDITOR"):  # the 3D view alone, then split for a full-height panel
        close(areas(kind)[0])
        yield from wait(3)
    big = areas("VIEW_3D")[0]
    split(big, 1 - PANEL / big.width, "PROPERTIES")
    yield from wait(5)
    print("areas", [(a.type, a.x, a.width, a.height) for a in window().screen.areas], flush=True)
    show("oak")
    yield from wait(3)
    side = areas("PROPERTIES")[0]
    side.spaces.active.context = "MATERIAL"
    main = areas("VIEW_3D")[0]
    look(main)
    region = next(r for r in side.regions if r.type == "WINDOW")
    print("panel width", region.width, region.width / bpy.context.preferences.system.ui_scale, flush=True)

    # no text yet
    oak = show("oak")
    yield from wait(60)
    shot("start", CUT)

    # the chest's own oak.mtl: two maps with their channels
    text = mt.open_file(os.path.join(DEMO, "chest", "txt16", "oak.mtl"))
    mb.give(oak, text)
    oak.dark_mtl_preview = True
    yield from wait(10)
    scroll(SCROLL)
    yield from wait(80)
    shot("hwtl", CUT)

    # the add menu
    scroll(110)
    yield from wait(10)
    for at in ((500, 200), ADD):  # a fresh window swallows the first click: give it one on the empty 3D view
        event("MOUSEMOVE", "NOTHING", at)
        yield from wait(5)
        event("LEFTMOUSE", "PRESS", at)
        event("LEFTMOUSE", "RELEASE", at)
        yield from wait(20)
    shot("add", CUT)
    event("ESC", "PRESS", ADD)
    event("ESC", "RELEASE", ADD)
    yield from wait(5)

    # problems at their lines: a picture that is not there, a word that is no number
    good = text.as_string()
    mb.change(text, good.replace("oak_s\n", "oak_spec\n").replace("shader gloss 1 1", "shader gloss 1 x"))
    yield from wait(40)
    shot("problem", CUT)
    mb.change(text, good)

    # without HWTL: a reflection and a glow layer on the iron
    iron = show("iron")
    layers = mt.open_file(os.path.join(DEMO, "chest", "txt16", "iron.mtl"))
    mb.give(iron, layers)
    metal = next(i for i, p in enumerate(mt.rules().TABLE["presets"]) if p["name"] == "reflecting metal")
    mb.change(layers, mt.rules().preset(layers.as_string(), metal, mt.own_name(iron, layers)))
    layers.dark_mtl.part = "OTHER"
    iron.dark_mtl_preview = True
    yield from wait(80)
    shot("layers", CUT)
    iron.dark_mtl_preview = False

    # the Shader Editor's sidebar, with the nodes of the preview
    oak = show("oak")
    main = areas("VIEW_3D")[0]
    main.type = "NODE_EDITOR"
    main.ui_type = "ShaderNodeTree"
    main.spaces.active.show_region_ui = True
    close(areas("PROPERTIES")[0])
    yield from wait(10)
    node = areas("NODE_EDITOR")[0]
    ui = next(r for r in node.regions if r.type == "UI")
    ui.active_panel_category = "Dark BIN"
    yield from wait(5)
    with bpy.context.temp_override(window=window(), area=node, region=next(r for r in node.regions if r.type == "WINDOW")):
        for n in oak.node_tree.nodes:  # close to the preview's nodes, not to the whole tree
            n.select = "dark_mtl" in n.keys() or mp.MARK in n.keys()
        bpy.ops.node.view_selected()
        yield from wait(10)
    with bpy.context.temp_override(window=window(), area=node, region=next(r for r in node.regions if r.type == "WINDOW")):
        bpy.ops.view2d.pan(deltax=130)  # the sidebar lies over the right end of the view
    yield from wait(40)
    shot("nodes")

    # the Text Editor beside the panel
    node.type = "TEXT_EDITOR"
    node.spaces.active.text = text
    text.cursor_set(0)
    node.spaces.active.top = 0
    node.spaces.active.show_line_numbers = True
    node.spaces.active.show_syntax_highlight = False
    _, side = split(node, 0.62, "PROPERTIES")
    yield from wait(5)
    side.spaces.active.context = "MATERIAL"
    yield from wait(40)
    shot("text")


def tick():
    try:
        next(G)
        return 0.05
    except StopIteration:
        print("builder_pictures: done", flush=True)
    except Exception:
        traceback.print_exc()
    bpy.ops.wm.quit_blender()
    return None


try:
    shutil.copytree(os.path.join(REPO, "docs", "guide", "examples", "chest"), os.path.join(DEMO, "chest"), dirs_exist_ok=True)
    os.makedirs(OUT, exist_ok=True)
    bpy.ops.wm.open_mainfile(filepath=os.path.join(DEMO, "chest", "chest.blend"), load_ui=False)
    import dark_bin
    dark_bin.register()
    G = steps()
    bpy.app.timers.register(tick, first_interval=1.0)
except Exception:
    traceback.print_exc()
    bpy.ops.wm.quit_blender()
