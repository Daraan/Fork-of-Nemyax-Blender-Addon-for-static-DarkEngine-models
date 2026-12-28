"""Reader round trip over every fixture (stdlib only):

    python tests/test_binreader.py

For each tests/fixtures/*.bin: write_bin(read_bin(b)) == b, header counts match the parsed
sections, every polygon is referenced by exactly one node slot, and every node link resolves.
Prints one summary line per fixture (polygon-chunk bytes, polygons, vertices, nodes, depth).
"""

import glob
import os
import sys

TESTS = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(TESTS), "addon", "dark_bin"))
import binreader  # noqa: E402


def check(data):
    m = binreader.read_bin(data)
    h = m["header"]
    assert binreader.write_bin(m) == data, "rebuilt bytes differ"
    assert h["pgons"] == len(m["polygons"]), "header pgons"
    assert h["verts"] == len(m["vertices"]), "header verts"
    assert h["subobjs"] == len(m["subobjects"]), "header subobjs"
    assert [p["index"] for p in m["polygons"]] == list(range(len(m["polygons"]))), "indices"
    refs = sorted(r for n in m["nodes"] for r in n.get("polys", []))
    assert refs == [p["offset"] for p in m["polygons"]], "each polygon referenced once"
    s = binreader.summary(m)  # tree_depth() raises on a dangling or looping link
    assert s["polygon_bytes"] == h["node_off"] - h["pgon_off"], "polygon chunk size"
    return s


def main():
    paths = sorted(glob.glob(os.path.join(TESTS, "fixtures", "*.bin")))
    failed = 0
    for path in paths:
        name = os.path.basename(path)[:-4]
        with open(path, "rb") as f:
            data = f.read()
        try:
            s = check(data)
            print("PASS " + binreader.format_summary(name, s))
        except Exception as e:  # report every fixture, then fail
            failed += 1
            print(f"FAIL {name}: {type(e).__name__}: {e}")
    print(f"test_binreader: {len(paths) - failed} passed, {failed} failed")
    if failed or not paths:
        raise SystemExit(1)


main()
