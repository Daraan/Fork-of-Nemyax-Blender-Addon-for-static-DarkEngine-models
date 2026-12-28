# Run inside Blender: blender -b --python-exit-code 1 --python smoke_test.py
import array
import math
import os
import sys

import addon_utils
import bpy

MOD = "bl_ext.user_default.wheel_smoke_ext"

loaded_default, loaded_state = addon_utils.check(MOD)
print(f"[smoke] blender {bpy.app.version_string}, python {sys.version.split()[0]}")
print(f"[smoke] extension enabled from prefs: {loaded_state}")
if not loaded_state:
    addon_utils.enable(MOD, default_set=True, handle_error=None)

import wheel_smoke  # noqa: E402

print(f"[smoke] wheel_smoke {wheel_smoke.version()} from {wheel_smoke.__file__}")
ext_root = bpy.utils.user_resource("EXTENSIONS")
print(f"[smoke] user extensions dir: {ext_root}")
assert os.path.normcase(wheel_smoke.__file__).startswith(os.path.normcase(ext_root)), "module not from extension"

mesh = bpy.data.objects["Cube"].data
n = len(mesh.vertices) * 3
co = array.array("f", [0.0]) * n
mesh.vertices.foreach_get("co", co)
# default cube coords sum to 0, so also check a shifted buffer
shifted = array.array("f", [v + 1.5 for v in co])


def check(label, buf, expected):
    got = wheel_smoke.sum_f32(buf)
    ok = math.isclose(got, expected, abs_tol=1e-4)
    print(f"[smoke] {label}: sum_f32={got} expected={expected} {'OK' if ok else 'FAIL'}")
    assert ok, label


check("array.array cube co", co, math.fsum(co))
check("array.array cube co+1.5", shifted, math.fsum(shifted))
check("bytes cube co+1.5", shifted.tobytes(), math.fsum(shifted))

import numpy as np  # noqa: E402

nco = np.empty(n, dtype=np.float32)
mesh.vertices.foreach_get("co", nco)
nshift = nco + np.float32(1.5)
print(f"[smoke] numpy {np.__version__}")
check("numpy float32 cube co", nco, float(nco.sum(dtype=np.float64)))
check("numpy float32 cube co+1.5", nshift, float(nshift.sum(dtype=np.float64)))
check("numpy non-contiguous [::2]", nshift[::2], float(nshift[::2].sum(dtype=np.float64)))

print("[smoke] ALL OK")
