"""Capture .bin fixtures with the minimally fixed main exporter (run inside Blender).

    blender -b --factory-startup --python-exit-code 1 --python tests/blender/capture_fixtures.py -- <out_dir>

Writes <out_dir>/<case>.<sorting>.bin. A case the exporter rejects writes no file and prints
"REJECT". See tests/fixtures/README.md.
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
    for name, setup in cases.cases():
        for sorting in cases.SORTINGS:
            setup()
            path = os.path.join(out_dir, f"{name}.{sorting}.bin")
            try:
                msg, result = exporter.do_export(path, cases.options(sorting))
            except Exception as e:  # main raises struct.error outside its try block
                msg, result = f"{type(e).__name__}: {e}", {"CANCELLED"}
            if result == {"FINISHED"}:
                print(f"WROTE {name}.{sorting}.bin {os.path.getsize(path)}")
            else:
                print(f"REJECT {name}.{sorting} {msg.strip()}")


main()
