"""Capture .bin fixtures with the minimally fixed main exporter (run inside Blender).

    blender -b --factory-startup --python-exit-code 1 --python tests/blender/capture_fixtures.py -- <out_dir>

Writes <out_dir>/<case>.<sorting>.bin and <out_dir>/expected.txt, one line per case and sorting:
"<case>.<sorting> <bytes>" or "<case>.<sorting> REJECT" (the exporter refused it, no .bin).
See tests/fixtures/README.md.
"""

import importlib.util
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cases  # noqa: E402

EXPORTER = os.path.join(cases.FIXTURES_DIR, "main_fixed", "io_scene_dark_bin.py")


def load_exporter():
    spec = importlib.util.spec_from_file_location("main_fixed_dark_bin", EXPORTER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    out_dir = sys.argv[sys.argv.index("--") + 1]
    os.makedirs(out_dir, exist_ok=True)
    exporter = load_exporter()
    expected = []
    for name, setup, overrides in cases.cases():
        if name in cases.FEATURE_CASES:
            continue  # main has no such features: capture_features.py
        for sorting in cases.SORTINGS:
            setup()
            path = os.path.join(out_dir, f"{name}.{sorting}.bin")
            if os.path.exists(path):  # of an earlier run: a REJECT must leave no .bin
                os.remove(path)
            try:
                msg, result = exporter.do_export(path, cases.options(sorting, overrides))
            except Exception as e:  # main raises struct.error outside its try block
                msg, result = f"{type(e).__name__}: {e}", {"CANCELLED"}
            if result == {"FINISHED"}:
                print(f"WROTE {name}.{sorting}.bin {os.path.getsize(path)}")
                expected.append(f"{name}.{sorting} {os.path.getsize(path)}")
            else:
                print(f"REJECT {name}.{sorting} {msg.strip()}")
                expected.append(f"{name}.{sorting} REJECT")
    with open(os.path.join(out_dir, "expected.txt"), "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(expected) + "\n")


main()
