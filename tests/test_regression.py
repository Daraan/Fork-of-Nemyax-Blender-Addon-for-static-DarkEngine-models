"""Byte regression test of the restructured exporter against tests/fixtures.

Inside Blender (scene -> IR -> writer -> bytes, for every case in tests/blender/cases.py):
    blender -b --factory-startup --python-exit-code 1 --python tests/test_regression.py [-- --dump-ir]
--dump-ir rewrites tests/fixtures/ir/*.json.gz from the extracted IR instead of checking it.

Without Blender (stored IR -> writer -> bytes, stdlib only):
    python tests/test_regression.py

Both modes compare against tests/fixtures/expected.txt: every listed case must give exactly the
fixture bytes, or be rejected (BinLimitError) when listed as REJECT; no fixture may be unlisted.
Inside Blender a child whose name has no number gets joint 0 where main's fixtures and the stored
IR have -1: both are compared after cases.joint_default.
"""

import glob
import gzip
import io
import json
import os
import sys

TESTS = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(TESTS)
FIXTURES = os.path.join(TESTS, "fixtures")
IR_DIR = os.path.join(FIXTURES, "ir")

try:
    import bpy  # noqa: F401
    IN_BLENDER = True
except ImportError:
    IN_BLENDER = False

if IN_BLENDER:
    sys.path.insert(0, os.path.join(TESTS, "blender"))
    sys.path.insert(0, os.path.join(REPO, "addon"))
    import cases
    from dark_bin import export_bin, writer
else:
    sys.path.insert(0, os.path.join(REPO, "addon", "dark_bin"))
    import writer


def load_expected():
    expected = {}
    with open(os.path.join(FIXTURES, "expected.txt"), encoding="utf-8") as f:
        for line in f:
            key, value = line.split()
            expected[key] = value
    on_disk = {os.path.basename(p)[:-4] for p in glob.glob(os.path.join(FIXTURES, "*.bin"))}
    listed = {k for k, v in expected.items() if v != "REJECT"}
    assert on_disk == listed, f"fixtures not matching expected.txt: {sorted(on_disk ^ listed)}"
    return expected


def ir_path(key):
    return os.path.join(IR_DIR, key + ".json.gz")


def dump_ir(key, ir):
    os.makedirs(IR_DIR, exist_ok=True)
    raw = json.dumps(ir, separators=(",", ":")).encode("utf-8")
    buf = io.BytesIO()
    with gzip.GzipFile(filename="", mode="wb", fileobj=buf, mtime=0) as g:
        g.write(raw)
    with open(ir_path(key), "wb") as f:
        f.write(buf.getvalue())


def load_ir(key):
    with gzip.open(ir_path(key), "rb") as g:
        return json.loads(g.read())


def check(key, want, ir, fixture=None):
    try:
        got = writer.build_bin(ir)
    except writer.BinLimitError as e:
        return "PASS" if want == "REJECT" else f"FAIL rejected: {e}"
    if want == "REJECT":
        return f"FAIL expected a reject, wrote {len(got)} bytes"
    if fixture is None:
        with open(os.path.join(FIXTURES, key + ".bin"), "rb") as f:
            fixture = f.read()
    if got == fixture:
        return "PASS"
    first = next((i for i, (a, b) in enumerate(zip(got, fixture)) if a != b), min(len(got), len(fixture)))
    return f"FAIL {len(got)} vs {len(fixture)} bytes, first difference at {first}"


def run_blender(dump):
    expected = load_expected()
    seen = set()
    results = []
    for name, setup, overrides in cases.cases():
        for sorting in cases.SORTINGS:
            key = f"{name}.{sorting}"
            seen.add(key)
            setup()
            ir, msg = export_bin.extract_ir(cases.options(sorting, overrides))
            assert ir is not None, msg
            ir = json.loads(json.dumps(ir))  # same types as the stored IR (tuples -> lists)
            want = expected.get(key, "MISSING")
            # children without a number: joint 0, main's fixtures have -1 (cases.joint_default)
            status = check(key, want, ir, None if want in ("REJECT", "MISSING") or dump
                           else cases.fixture_bin(key, writer))
            if dump:
                dump_ir(key, ir)
            elif status == "PASS" and ir != cases.joint_default(load_ir(key)):
                status = "FAIL bytes match but the IR differs from tests/fixtures/ir"
            results.append((key, status))
    results += [(k, "FAIL listed in expected.txt but not a case") for k in expected if k not in seen]
    return results


def run_pure():
    expected = load_expected()
    return [(key, check(key, want, load_ir(key))) for key, want in expected.items()]


def main():
    dump = "--dump-ir" in sys.argv
    mode = "blender " + bpy.app.version_string if IN_BLENDER else "python " + sys.version.split()[0]
    results = run_blender(dump) if IN_BLENDER else run_pure()
    for key, status in results:
        print(f"{status[:4]} {key}{'' if status == 'PASS' else '  ' + status[5:]}")
    failed = [k for k, s in results if s != "PASS"]
    print(f"test_regression ({mode}): {len(results) - len(failed)} passed, {len(failed)} failed")
    if failed:
        raise SystemExit(1)


main()
