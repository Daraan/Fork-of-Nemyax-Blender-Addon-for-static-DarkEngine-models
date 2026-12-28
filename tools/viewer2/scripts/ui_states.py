"""Shoot Viewer2's UI states as PNGs, to compare before and after a UI change (no window takes focus).

Usage: python tools/viewer2/scripts/ui_states.py --viewer2 PATH/viewer2.exe --out DIR

Not covered: the empty start window and the load-error line (--shot needs a model and stops on a bad file).
"""
import argparse
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
CHEST = ROOT / "docs/guide/examples/chest/chest.bin"
DOORS = ROOT / "docs/guide/examples/doors/doors.bin"
FIX = ROOT / "tests/fixtures"
SMALL = ["--size", "800x600"]


def states(long_name):
    joints = ["--info", "1", "--joints", "file", "--joint-pos", "0.7", "--panel", DOORS]
    missing = FIX / "subobjects_joints.bsp.bin"
    tabs = [CHEST, DOORS, missing, long_name]
    more = [FIX / f"{n}.bsp.bin" for n in ("features", "mixed", "big_over_total", "cube_opaque")]
    yield "chest", [CHEST]
    yield "chest_800", [*SMALL, CHEST]
    yield "doors_joints_panel", joints
    yield "doors_joints_panel_800", [*SMALL, *joints]
    yield "missing", [missing]
    yield "missing_panel_800", ["--panel", *SMALL, missing]
    yield "keys", ["--keys", CHEST]
    yield "keys_800", ["--keys", *SMALL, CHEST]
    for mode in ("solid", "sub", "material", "wire"):
        yield f"mode_{mode}", ["--mode", mode, DOORS]
    for i in "1234":
        yield f"info{i}_chest", ["--info", i, CHEST]
        yield f"info{i}_doors", ["--info", i, DOORS]
    yield "dark_all_toggles", ["--back", "30,30,34", "--reverse", "--depth", "--no-cull", "--opaque",
                               "--joints", "fixed", "--joint-pos", "0.5", "--info", "1", DOORS]
    yield "white_back", ["--back", "255,255,255", "--info", "1", DOORS]
    yield "hwtl", ["--hwtl", CHEST]
    yield "hwtl_normal", ["--hwtl", "--channel", "normal", CHEST]
    yield "hwtl_800", ["--hwtl", *SMALL, CHEST]
    yield "tabs", tabs
    yield "tabs_many_800", [*SMALL, *tabs, *more]
    yield "long_name_800", [*SMALL, long_name]
    yield "over_limit", [FIX / "big_over_total.bsp.bin"]
    yield "materials_800", ["--panel", *SMALL, FIX / "features.bsp.bin"]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--viewer2", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    # a copy without textures beside it: long tab name and missing textures at once
    long_name = args.out / "thief_mansion_grand_entrance_double_door_left_variant_final_v3.bin"
    shutil.copy(DOORS, long_name)
    failed = []
    for name, options in states(long_name):
        out = args.out / f"{name}.png"
        out.unlink(missing_ok=True)
        run = subprocess.run([args.viewer2, "--shot", out, "--ui", *options], capture_output=True, timeout=60)
        if run.returncode or not out.is_file():
            failed.append(name)
            print(name, run.stderr.decode(errors="replace"), file=sys.stderr)
        else:
            print(out)
    sys.exit(f"failed: {', '.join(failed)}" if failed else 0)


if __name__ == "__main__":
    main()
