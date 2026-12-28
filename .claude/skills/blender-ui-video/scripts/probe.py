"""Click through Blender's UI and save a screenshot after each step, to find click positions.

    blender --enable-event-simulate --window-geometry 60 40 1280 800 FILE.blend \
        --python probe.py -- OUTDIR '[[x, y], [x, y, "m"]]'

[x, y] clicks, [x, y, "m"] only moves; pixels from the top left, a negative y from the bottom.
Uses the same view settings as ui_capture.py's install scenario, so positions carry over.
"""
import json
import os
import sys
import traceback

import bpy

OUT, STEPS = sys.argv[sys.argv.index("--") + 1], json.loads(sys.argv[sys.argv.index("--") + 2])


def window():
    return bpy.context.window_manager.windows[0]


def event(kind, value, at):
    window().event_simulate(kind, value, x=at[0], y=window().height - at[1] % window().height)


def wait(ticks):
    for _ in range(ticks):
        yield


def click(at):
    event("MOUSEMOVE", "NOTHING", at)
    yield from wait(3)
    event("LEFTMOUSE", "PRESS", at)
    event("LEFTMOUSE", "RELEASE", at)
    yield from wait(6)


def shot(number):
    with bpy.context.temp_override(window=window()):
        bpy.ops.screen.screenshot(filepath=os.path.join(OUT, f"probe_{number:02d}.png"), check_existing=False)


def steps():
    view = bpy.context.preferences.view
    view.ui_scale, view.show_tooltips = 0.62, False
    view.filebrowser_display_type = view.preferences_display_type = "SCREEN"
    yield from wait(12)
    for at in [(750, 600), (750, 600)] + [s[:2] for s in STEPS[:1] if len(s) == 2]:  # swallowed by a new window
        yield from click(at)
    shot(0)
    for number, step in enumerate(STEPS, 1):
        if len(step) == 2:
            yield from click(step)
        else:
            event("MOUSEMOVE", "NOTHING", step[:2])
            yield from wait(6)
        for a in window().screen.areas:  # keep the file browser from showing the user's folders
            if a.type == "FILE_BROWSER":
                a.spaces.active.show_region_toolbar = False
        yield from wait(4)
        shot(number)


def tick(run=steps()):
    try:
        next(run)
        return 0.25
    except StopIteration:
        print("[probe] done")
    except Exception:
        traceback.print_exc()
    bpy.ops.wm.quit_blender()


os.makedirs(OUT, exist_ok=True)
bpy.app.timers.register(tick, first_interval=1.0)
