"""The .bin export without blocking Blender: a modal operator runs the steps of
export_bin.tree_steps, one per finished tree. The trees are built by darkbsp.start on a thread of the
Rust core; all Python stays on Blender's main thread, because Blender does not support others.

Input waits while it runs, so the scene cannot change under the export. Esc cancels, nothing is written.
"""

import os
import textwrap
import time
import traceback

import bpy

from . import bsp_adapter, export_bin

RUN = {}  # the running export: steps, path, finish, start, job; empty if there is none
TICK = 0.1  # seconds between two looks at the job


def available():
    """False with the stub, or with a core from before darkbsp.start."""
    bsp = bsp_adapter.load()
    return bool(bsp) and bsp.BACKEND == "native" and hasattr(bsp, "start")


def begin(op, options):
    """Called by the export operator: reads the scene, then hands over to the modal operator."""
    export_bin.clear_report()
    steps = export_bin.tree_steps(op.filepath, options)
    try:
        first = next(steps)
    except StopIteration as e:  # refused before any tree
        return op.finish(op, op.filepath, *e.value)
    RUN.update(steps=steps, path=op.filepath, finish=op.finish, start=time.perf_counter(),
               job=bsp_adapter.load().start(*first), cancelled=False)
    try:
        bpy.ops.dark_bin.export_run('INVOKE_DEFAULT')
    except Exception:
        RUN.clear()  # drops the job, which cancels it
        raise
    return {'FINISHED'}


def status():
    share = RUN["job"].share()
    search = f", search {share * 100:.0f} %" if share else ""
    return f"{export_bin.STEPS[-1]}{search}, {time.perf_counter() - RUN['start']:.0f} s"


def draw(layout, width, scale):
    """The report panel while an export runs."""
    chars = max(20, int((width - 60 * scale) / (7.5 * scale)))
    layout.label(text=f"Exporting {os.path.basename(RUN['path'])}", icon='EXPORT')
    share = RUN["job"].share()
    layout.progress(factor=share, text=f"Search {share * 100:.0f} %" if share else "Building the tree")
    layout.label(text=f"{time.perf_counter() - RUN['start']:.0f} s. Esc cancels")
    for step in export_bin.STEPS:
        for part in textwrap.wrap(step, chars, subsequent_indent="  "):
            layout.label(text=part)


class DARKBIN_OT_export_run(bpy.types.Operator):
    '''Wait for the trees of a .bin export, then write it'''
    bl_idname = "dark_bin.export_run"
    bl_label = "Export BIN"
    bl_options = {'INTERNAL'}

    timer = None

    def invoke(self, context, event):
        if not RUN:
            return {'CANCELLED'}
        wm = context.window_manager
        self.timer = wm.event_timer_add(TICK, window=context.window)
        wm.modal_handler_add(self)
        self.show(context)
        return {'RUNNING_MODAL'}

    def modal(self, context, event):
        if event.type == 'ESC' and event.value == 'PRESS':
            RUN["job"].cancel()
            RUN["cancelled"] = True
        elif event.type != 'TIMER':
            return {'RUNNING_MODAL'}
        if not RUN["job"].done():
            self.show(context)
            return {'RUNNING_MODAL'}
        if RUN["cancelled"]:
            self.end(context)
            export_bin.LAST_REPORT["lines"] = ["Export cancelled. No file was written."]
            self.report({'WARNING'}, "Export cancelled. No file was written.")
            return {'CANCELLED'}
        try:
            RUN["job"] = bsp_adapter.load().start(*RUN["steps"].send(RUN["job"].result()))
        except StopIteration as e:
            path, finish = RUN["path"], RUN["finish"]
            self.end(context)
            return finish(self, path, *e.value)
        except Exception as e:  # a bug, or a file that cannot be written: leave nothing running
            traceback.print_exc()
            self.end(context)
            self.report({'ERROR'}, f"Export stopped by an error: {type(e).__name__}: {e}")
            return {'CANCELLED'}
        self.show(context)
        return {'RUNNING_MODAL'}

    def cancel(self, context):  # Blender ends the run, e.g. a file is loaded
        self.end(context)

    def show(self, context):
        what = "Cancelling the export" if RUN["cancelled"] else f"Exporting {os.path.basename(RUN['path'])}: {status()}. Esc cancels"
        context.workspace.status_text_set(what)
        self.redraw(context)

    def redraw(self, context):
        for window in context.window_manager.windows:
            for area in window.screen.areas:
                if area.type == 'VIEW_3D':
                    area.tag_redraw()

    def end(self, context):
        RUN.clear()  # drops the job, which cancels it if it still runs
        if self.timer is None:
            return
        context.window_manager.event_timer_remove(self.timer)
        self.timer = None
        if context.workspace:
            context.workspace.status_text_set(None)
        self.redraw(context)
