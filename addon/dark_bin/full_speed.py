"""Windows slows down a program whose window is not in front (power throttling, "efficiency mode"): an
export then takes many times as long. off() asks Windows not to do that to Blender, restore() gives back
what was set before. Does nothing on other systems.

If the slowdown is off already, somebody chose that: nothing is changed, and nothing is given back.
The same if somebody changes the setting between off() and restore().
"""

import ctypes
import sys

SPEED, TIMER = 1, 4  # PROCESS_POWER_THROTTLING_EXECUTION_SPEED, _IGNORE_TIMER_RESOLUTION
CHANGED = {}  # before, ours: (control mask, state mask); empty if this module has changed nothing


def setting(new=None):
    """This process's (control mask, state mask), after setting it to `new`. None if Windows refuses. A
    control bit that is 0 leaves the choice to Windows; 1 means the state bit decides: 1 slow, 0 not."""
    if sys.platform != "win32":
        return None
    kernel = ctypes.WinDLL("kernel32")
    kernel.GetCurrentProcess.restype = ctypes.c_void_p
    call = kernel.SetProcessInformation if new else kernel.GetProcessInformation
    call.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_ulong]
    data = (ctypes.c_ulong * 3)(1, *(new or (0, 0)))  # PROCESS_POWER_THROTTLING_STATE, version 1
    ok = call(kernel.GetCurrentProcess(), 4, data, ctypes.sizeof(data))  # 4: ProcessPowerThrottling
    return (data[1], data[2]) if ok else None


def off():
    before = setting()
    if CHANGED or before is None or (before[0] & SPEED and not before[1] & SPEED):
        return
    # The timer bit marks the setting as ours: another script that switches the slowdown off sets SPEED
    # alone. Side effect: Windows also honours Blender's requests for precise timers while its window is
    # hidden; exports took the same time with and without the bit.
    # shortcut: a script that sets exactly the same bits, or a Windows without the timer bit (before
    # Windows 11), cannot be told apart; if that ever matters, leave the slowdown off for the session.
    for bits in (SPEED | TIMER, SPEED):
        ours = setting((before[0] | bits, before[1] & ~SPEED))
        if ours:
            CHANGED.update(before=before, ours=ours)
            return


def restore():
    if CHANGED and setting() == CHANGED["ours"]:
        setting(CHANGED["before"])
    CHANGED.clear()
