"""Writer on the raw JSON test models, without Blender (stdlib only):

    python tests/test_json_models.py

testmodel.to_ir(model) -> writer.build_bin -> binreader. Structural check, not byte identity:
the summary (polygon bytes, counts, node types, depth, ...) must equal the summary of the
model's `<name>.none.bin` fixture; models listed as REJECT must raise BinLimitError.
"""

import glob
import json
import os
import sys

TESTS = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(TESTS), "addon", "dark_bin"))
import binreader  # noqa: E402
import testmodel  # noqa: E402
import writer  # noqa: E402


def main():
    with open(os.path.join(TESTS, "fixtures", "expected.txt"), encoding="utf-8") as f:
        expected = dict(line.split() for line in f)
    failed = 0
    paths = sorted(glob.glob(os.path.join(TESTS, "models", "*.json")))
    for path in paths:
        name = os.path.basename(path)[:-5]
        with open(path, encoding="utf-8") as f:
            ir, _ = writer.double_sided(testmodel.to_ir(json.load(f)))
        want = expected[f"{name}.none"]
        try:
            data = writer.build_bin(ir)
        except writer.BinLimitError as e:
            ok = want == "REJECT"
            print(f"{'PASS' if ok else 'FAIL'} {name}: rejected ({e})")
            failed += not ok
            continue
        got = binreader.summary(binreader.read_bin(data))
        with open(os.path.join(TESTS, "fixtures", f"{name}.none.bin"), "rb") as f:
            ref = binreader.summary(binreader.read_bin(f.read()))
        diff = {k: (got[k], ref[k]) for k in ref if got[k] != ref[k]}
        print(f"{'FAIL' if diff else 'PASS'} {name}: {len(data)} bytes, polygon_bytes={got['polygon_bytes']}"
              + (f"  differs: {diff}" if diff else ""))
        failed += bool(diff)
    print(f"test_json_models: {len(paths) - failed} passed, {failed} failed")
    if failed or not paths:
        raise SystemExit(1)


main()
