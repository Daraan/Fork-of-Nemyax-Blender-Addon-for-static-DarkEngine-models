"""Capture the feature fixtures (cases.FEATURE_CASES) with this repo's exporter (run inside Blender).

    blender -b --factory-startup --python-exit-code 1 --python tests/blender/capture_features.py -- <out_dir>

Writes <out_dir>/<case>.<sorting>.bin and <out_dir>/expected.txt (same format as
capture_fixtures.py). Run it in every supported Blender version and compare the outputs before
copying them into tests/fixtures; tests/wrapper/test_features.py checks their structure.
"""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(HERE)), "addon"))
import cases  # noqa: E402
from dark_bin import export_bin  # noqa: E402


def main():
    out_dir = sys.argv[sys.argv.index("--") + 1]
    os.makedirs(out_dir, exist_ok=True)
    expected = []
    for name, setup, overrides in cases.cases():
        if name not in cases.FEATURE_CASES:
            continue
        for sorting in cases.SORTINGS:
            setup()
            path = os.path.join(out_dir, f"{name}.{sorting}.bin")
            msg, result = export_bin.do_export(path, cases.options(sorting, overrides))
            assert result == {"FINISHED"}, msg
            print(f"WROTE {name}.{sorting}.bin {os.path.getsize(path)}")
            expected.append(f"{name}.{sorting} {os.path.getsize(path)}")
    with open(os.path.join(out_dir, "expected.txt"), "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(expected) + "\n")


main()
