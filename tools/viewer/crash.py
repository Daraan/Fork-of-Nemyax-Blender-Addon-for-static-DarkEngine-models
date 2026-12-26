"""Where does View.exe crash on a .bin?

    python -I tools/viewer/crash.py --viewer PATH/View.exe MODEL.bin [MODEL.bin ...]

Loads each model in textured mode with placeholder textures, under a minimal debugger, and turns it through
six views. Prints the function that faulted and the callers found on its stack, and whether the file names a
texture slot without a material record. Exit code 1 if a model crashed or was not checked.
Opens viewer windows. Windows, 64-bit Python, stdlib only. See docs/dev/viewer.md.
"""

import argparse
import bisect
import ctypes
import ctypes.wintypes as wt
import hashlib
import os
import shutil
import struct
import sys
import tempfile
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.dont_write_bytecode = True  # no __pycache__ in the repository
import disasm
import shots

VIEWS = [(25, 20), (115, 20), (205, 20), (295, 20), (25, -60), (205, 60)]
DEBUG_ONLY_THIS_PROCESS = 2
ACCESS_VIOLATION, BREAKPOINTS = 0xC0000005, (0x80000003, 0x4000001F)


def fault(api, folder, file, model):
    """(address, parameters, stack words) of the first access violation, or None."""
    viewer = shots.Viewer(api, folder, file, flags=DEBUG_ONLY_THIS_PROCESS)
    kernel = viewer.kernel
    event = ctypes.create_string_buffer(512)  # DEBUG_EVENT of a 64-bit debugger: the union starts at 16
    views, turn, end = list(VIEWS), None, time.time() + 20
    try:
        while time.time() < end:
            if not kernel.WaitForDebugEvent(event, 100):
                if any(c == "#32770" for _, c in viewer.windows()):
                    raise RuntimeError("the viewer opened a dialog")
                if viewer.window is None:
                    viewer.window = next((h for h, c in viewer.windows() if c.startswith(shots.WINDOW_CLASS)), None)
                    turn = time.time() + 0.7  # the model loads after the window opens
                elif time.time() > turn:
                    if not views:
                        return None
                    viewer.look(model, *views.pop(0), 2.0)
                    turn = time.time() + 0.4
                continue
            code, pid, tid = struct.unpack_from("<III", event.raw)
            handled = 0x10002  # DBG_CONTINUE
            if code == 1:  # an exception
                what, address = struct.unpack_from("<I", event.raw, 16)[0], struct.unpack_from("<Q", event.raw, 32)[0]
                if what == ACCESS_VIOLATION:
                    params = struct.unpack_from("<2Q", event.raw, 48)
                    return address, params, stack(kernel, int(viewer.process._handle), tid)
                if what not in BREAKPOINTS:
                    handled = 0x80010001  # DBG_EXCEPTION_NOT_HANDLED
            elif code == 5:  # the process ended
                raise RuntimeError("the viewer ended without an access violation")
            kernel.ContinueDebugEvent(pid, tid, handled)
        raise RuntimeError("no result within 20 seconds")
    finally:
        viewer.process.terminate()
        kernel.DebugActiveProcessStop(viewer.process.pid)
        viewer.process.wait(5)


def stack(kernel, process, tid):
    kernel.OpenThread.restype = wt.HANDLE
    kernel.Wow64GetThreadContext.argtypes = [wt.HANDLE, ctypes.c_void_p]
    thread = kernel.OpenThread(0x1FFFFF, False, tid)
    context, words = ctypes.create_string_buffer(716), ctypes.create_string_buffer(1024)
    struct.pack_into("<I", context, 0, 0x10001)  # WOW64 context, control registers
    kernel.Wow64GetThreadContext(thread, context)
    kernel.ReadProcessMemory(process, struct.unpack_from("<I", context, 196)[0], words, len(words), None)  # esp
    kernel.CloseHandle(wt.HANDLE(thread))
    return struct.unpack("<256I", words.raw)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("models", nargs="+", metavar="MODEL.bin")
    ap.add_argument("--viewer", required=True, help="path of View.exe")
    args = ap.parse_args()
    assert ctypes.sizeof(ctypes.c_void_p) == 8, "needs a 64-bit Python"
    with open(args.viewer, "rb") as f:
        exe = f.read()
    if hashlib.sha256(exe).hexdigest() != shots.SHA256:
        ap.error("not the known build of View.exe")
    sections = disasm.sections(exe)
    symbols = disasm.symbols(exe, sections)
    addresses, (start, size, _) = sorted(symbols), sections[0]

    def name(address):
        if not start <= address < start + size:
            return None
        at = addresses[bisect.bisect_right(addresses, address) - 1]
        return f"{symbols[at]}+{address - at:x}"

    api, crashed, failed = shots.windows_api(), False, False
    for path in args.models:
        try:
            with tempfile.TemporaryDirectory(prefix="view_exe_") as folder:
                shutil.copyfile(args.viewer, os.path.join(folder, "View.exe"))
                names = {}
                with open(path, "rb") as f:
                    data, model = shots.patched(f.read(), names)
                with open(os.path.join(folder, "m.bin"), "wb") as f:
                    f.write(data)
                for texture, file in names.items():
                    shots.write_texture(os.path.join(folder, file), texture)
                found = fault(api, folder, "m.bin", model)
        except (RuntimeError, OSError, ValueError, KeyError, IndexError, struct.error) as error:
            print(f"{path}: FAILED, {error}")
            failed = True
            continue
        slots = shots.missing_slots(model)
        note = f" (faces name texture slot {slots} without a material record)" if slots else ""
        if not found:
            print(f"{path}: no crash in {len(VIEWS)} views{note}")
            continue
        crashed = True
        address, (write, target), words = found
        callers = [n for n in map(name, words) if n][:8]
        print(f"{path}: access violation in {name(address) or hex(address)}, {'write' if write else 'read'} of {target:#x}{note}")
        print(f"  on the stack: {', '.join(callers)}")
    return int(crashed or failed)


if __name__ == "__main__":
    sys.exit(main())
