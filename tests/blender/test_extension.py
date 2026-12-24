"""Smoke test of the installed extension's operators (run inside Blender, after
`extension install-file -r user_default -e`; see tests/README.md).

Exports three cases through bpy.ops.export_scene.dark_bin and compares them with the fixtures,
checks that an over-limit model is cancelled cleanly, then imports a fixture with
bpy.ops.import_scene.dark_bin.
"""

import os
import sys
import tempfile

import addon_utils
import bpy

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cases  # noqa: E402
import load_model  # noqa: E402

MODULE = "bl_ext.user_default.dark_bin"
loaded, enabled = addon_utils.check(MODULE)
assert enabled, f"{MODULE} is not enabled"
mod = sys.modules[MODULE]
assert mod.__file__.startswith(bpy.utils.user_resource("EXTENSIONS")), mod.__file__
print(f"[ext] {MODULE} enabled from {os.path.dirname(mod.__file__)}")

out_dir = tempfile.mkdtemp()
by_name = {name: (setup, overrides) for name, setup, overrides in cases.cases()}
for name, sorting in [("cube_opaque", "vgs"), ("subobjects_joints", "bsp"), ("mixed_vgroups", "vgs")]:
    setup, overrides = by_name[name]
    setup()
    path = os.path.join(out_dir, f"{name}.{sorting}.bin")
    result = bpy.ops.export_scene.dark_bin(filepath=path, **cases.options(sorting, overrides))
    assert result == {"FINISHED"}, result
    with open(path, "rb") as f, open(os.path.join(cases.FIXTURES_DIR, f"{name}.{sorting}.bin"), "rb") as g:
        assert f.read() == g.read(), f"{name}.{sorting}: operator output differs from fixture"
    print(f"[ext] export {name}.{sorting}: identical to fixture")

by_name["big_over_offset"][0]()
try:
    result = bpy.ops.export_scene.dark_bin(filepath=os.path.join(out_dir, "over.bin"),
                                           **cases.options("none"))
except RuntimeError as e:  # operator reports {'ERROR'} -> RuntimeError in background mode
    result = str(e).strip().splitlines()[0]
assert not os.path.exists(os.path.join(out_dir, "over.bin")), "over-limit model was written"
print(f"[ext] export big_over_offset: cancelled ({result})")

load_model.clear_scene()  # factory settings would also drop the enabled extension
result = bpy.ops.import_scene.dark_bin(filepath=os.path.join(cases.FIXTURES_DIR, "subobjects.vgs.bin"))
assert result == {"FINISHED"}, result
meshes = sorted(o.name for o in bpy.data.objects if o.type == "MESH" and o.name != "bbox")
polys = sum(len(o.data.polygons) for o in bpy.data.objects if o.type == "MESH" and o.name != "bbox")
assert len(meshes) == 7 and polys == 42, (meshes, polys)
print(f"[ext] import subobjects.vgs.bin: {len(meshes)} meshes, {polys} polygons")
print("[ext] ALL OK")
