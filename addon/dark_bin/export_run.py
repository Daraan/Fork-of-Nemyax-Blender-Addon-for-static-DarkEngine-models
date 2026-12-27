"""The .bin export without blocking Blender: a modal operator runs export_bin.export_steps, one step per
finished tree. The trees are built by darkbsp.start on a thread of the Rust core; all Python stays on
Blender's main thread, because Blender does not support others.

Input waits while it runs, in every window, so the scene cannot change under the export. Esc cancels, nothing
is written.
"""

import time
import traceback

import bpy

from . import bsp_adapter, export_bin, full_speed

BACKGROUND = True  # False: every export blocks Blender until it is done, and the option is not shown
RUN = {}  # the running export: steps, finish, start, job, cancelled, timer; empty if there is none
TICK = 0.1  # seconds between two looks at the job
CANCELLED = "Export cancelled. No file was written."


def available():
    """False also with the stub, or with a core from before darkbsp.start."""
    bsp = bsp_adapter.load()
    return BACKGROUND and bool(bsp) and bsp.BACKEND == "native" and hasattr(bsp, "start")


def start_job(steps, job):
    """The job of the next tree. One that cannot start fails inside the steps: a batch goes on."""
    while True:
        try:
            return bsp_adapter.load().start(*job)
        except Exception as error:
            job = steps.throw(error)


def begin(op, steps):
    """Called by the export operator with export_steps or batch_steps: reads the scene, then hands over to
    the modal operator."""
    full_speed.off()
    try:
        export_bin.WRITTEN.clear()
        first = next(steps)
        RUN.update(steps=steps, finish=op.finish, start=time.perf_counter(), job=start_job(steps, first),
                   cancelled=False, timer=None)
        bpy.ops.dark_bin.export_run('INVOKE_DEFAULT')
    except StopIteration as e:  # refused before any tree
        stop()
        return op.finish(op, *e.value)
    except BaseException:
        stop()
        raise
    return {'FINISHED'}


def stop(context=None):
    """The one way out of a run, however it ends; harmless without a run."""
    timer = RUN.get("timer")
    RUN.clear()  # drops the job, which cancels it if it still runs
    full_speed.restore()
    if timer is None:
        return
    context = context or bpy.context
    context.window_manager.event_timer_remove(timer)
    if context.workspace:
        context.workspace.status_text_set(None)
    redraw(context)


def cancel_job():
    RUN["job"].cancel()
    RUN["cancelled"] = True


def redraw(context):
    for window in context.window_manager.windows:
        for area in window.screen.areas:
            if area.type == 'VIEW_3D':
                area.tag_redraw()


def draw(layout, wrap):
    """The report panel while an export runs. wrap: a line cut into a list that fits the panel."""
    layout.label(text=f"Exporting {export_bin.CURRENT['name']}", icon='EXPORT')
    share = RUN["job"].share()
    layout.progress(factor=share, text=f"Search {share * 100:.0f} %" if share else "Building the tree")
    layout.label(text=f"{time.perf_counter() - RUN['start']:.0f} s. Esc cancels")
    for step in export_bin.STEPS:
        for part in wrap(step):
            layout.label(text=part)


class DARKBIN_OT_export_run(bpy.types.Operator):
    '''Wait for the trees of a .bin export, then write it'''
    bl_idname = "dark_bin.export_run"
    bl_label = "Export BIN"
    bl_options = {'INTERNAL'}

    def invoke(self, context, event):
        if not RUN:
            return {'CANCELLED'}
        RUN["timer"] = context.window_manager.event_timer_add(TICK, window=context.window)
        self.show(context)
        context.window_manager.modal_handler_add(self)
        for other in context.window_manager.windows:  # a modal handler only holds its own window's input
            if other != context.window:
                with context.temp_override(window=other):
                    bpy.ops.dark_bin.export_block('INVOKE_DEFAULT')
        return {'RUNNING_MODAL'}

    def modal(self, context, event):
        try:
            return self.look(context, event)
        except BaseException as e:  # a bug: leave nothing running
            traceback.print_exc()
            stop(context)
            written = f". Written before: {', '.join(export_bin.WRITTEN)}" if export_bin.WRITTEN else ""
            return self.ended('ERROR', f"Export stopped by an error: {type(e).__name__}: {e}{written}")

    def look(self, context, event):
        if event.type == 'ESC' and event.value == 'PRESS':
            cancel_job()
        elif event.type != 'TIMER':
            return {'RUNNING_MODAL'}
        if RUN["job"].done():
            if RUN["cancelled"]:
                stop(context)
                written = export_bin.WRITTEN  # a batch: the models before this one
                return self.ended('WARNING', CANCELLED if not written else
                                  f"Export cancelled. Written before: {', '.join(written)}.")
            try:
                steps = RUN["steps"]
                try:
                    built = RUN["job"].result()
                except Exception as error:
                    job = steps.throw(error)
                else:
                    job = steps.send(built)
                RUN["job"] = start_job(steps, job)
            except StopIteration as e:
                finish = RUN["finish"]
                stop(context)
                return finish(self, *e.value)
        self.show(context)
        return {'RUNNING_MODAL'}

    def cancel(self, context):  # Blender ends the run, e.g. a file is loaded
        stop(context)

    def ended(self, level, text):
        export_bin.LAST_REPORT.update(lines=[], messages=[], result=(level, text))
        self.report({level}, text)
        return {'CANCELLED'}

    def show(self, context):
        share = RUN["job"].share()
        context.workspace.status_text_set(
            "Cancelling the export" if RUN["cancelled"] else
            f"Exporting {export_bin.CURRENT['name']}: {export_bin.STEPS[-1]}" + (f", search {share * 100:.0f} %" if share else "")
            + f", {time.perf_counter() - RUN['start']:.0f} s. Esc cancels")
        redraw(context)


class DARKBIN_OT_export_block(bpy.types.Operator):
    '''Let another window's input wait while an export runs'''
    bl_idname = "dark_bin.export_block"
    bl_label = "Export BIN"
    bl_options = {'INTERNAL'}

    def invoke(self, context, event):
        context.window_manager.modal_handler_add(self)
        return {'RUNNING_MODAL'}

    def modal(self, context, event):
        if not RUN:  # the first event after the export: it goes on to Blender
            return {'FINISHED', 'PASS_THROUGH'}
        if event.type == 'ESC' and event.value == 'PRESS':
            cancel_job()
        return {'RUNNING_MODAL'}
