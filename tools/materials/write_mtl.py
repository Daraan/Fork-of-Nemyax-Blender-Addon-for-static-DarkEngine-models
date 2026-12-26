"""EXPERIMENTAL: write NewDark material files (.mtl) and their maps for the materials of a .blend.

    blender -b MODEL.blend --python-exit-code 1 --python tools/materials/write_mtl.py -- \
        --out PATH/obj/txt16 [--write [--backup wood.mtl]] [--set maps=BAKE] [--set green=DOWN] ...

Without --write it only prints what it would write. Files that are not ours, or that somebody edited,
are kept; --backup NAME (or all) renames them to .bak1 and writes new ones. Options of --set: OPTIONS in
addon/dark_bin/material_files.py. The .blend is not saved. See docs/dev/material-files.md.
"""

import argparse
import os
import sys

import bpy

sys.dont_write_bytecode = True  # no __pycache__ in the repository
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "addon"))
import dark_bin  # noqa: E402
from dark_bin import export_bin, material_files, material_ui  # noqa: E402

if not hasattr(bpy.types.Material, "dark_mtl_alpha"):  # a setting of the materials, stored in the .blend
    dark_bin.register()

ap = argparse.ArgumentParser(prog="write_mtl.py", description=__doc__.split("\n\n")[0])
ap.add_argument("--out", required=True, help="folder of the textures, it must exist")
ap.add_argument("--write", action="store_true", help="write the files")
ap.add_argument("--backup", action="append", default=[], metavar="NAME",
                help="replace this file although it is not ours; the old one becomes .bak1. all: every such file")
ap.add_argument("--objects", choices=("visible", "selected", "all"), default="visible")
ap.add_argument("--set", action="append", default=[], metavar="OPTION=VALUE")
args = ap.parse_args(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])

options = {}
for item in args.set:
    key, _, value = item.partition("=")
    if key not in material_files.OPTIONS:
        ap.error(f"unknown option {key}. Known: {', '.join(material_files.OPTIONS)}")
    default = material_files.OPTIONS[key][0]
    options[key] = value in ("1", "True", "true") if isinstance(default, bool) else type(default)(value)

objs = export_bin.get_objs_toexport(args.objects)
materials, _ = export_bin.gather_materials(objs)
plan = material_files.plan(args.out, materials, objs, per_material=material_ui.per_material(materials), **options)
for done, total, name in material_files.make(plan):
    print(f"[{done + 1}/{total}] {name}", flush=True)
for t in plan.textures:
    print(f"{t.material}: " + (t.error or t.skipped or t.notes[0] if not t.files else ", ".join(f"{f.name} {f.state}" + (f" ({f.why})" if f.why else "")
                                                    for f in t.files)))
    for note in t.notes:
        print("  note:", note)
if plan.error or not args.write:
    print(f"error: {plan.error}" if plan.error else "Nothing written (no --write).")
    sys.exit(bool(plan.error))
names = [f.name for t in plan.textures for f in t.files] if "all" in args.backup else args.backup
lines = material_files.write(plan, names)
print("\n".join(lines))
sys.exit(any(line.startswith("error: ") for line in lines))
