"""What would the export option "Merge faces" merge, and what would it save? Changes nothing.

    python -I tools/nonplanar/merge_report.py [--tree] [--flat-shading] [FILE ...]

FILE: a test model (.json), an IR (.json, .json.gz) or a .bin. Without files: bench/models,
tests/models, the DTrees IR and the solids of solids.py, each also triangulated.
It calls the add-on's own code (addon/dark_bin/merge_faces.py). Columns:

  faces, bytes   polygons and their bytes (13 + 6 per corner) before any tree
  flat           after the export's level "Flat": the light normal is one value or changes
                 linearly over a merged face
  same, corners  light rules the export does not offer, for comparison: one light normal over
                 the whole face; equal light normals at the shared corners only
  idle           vertices no face uses after "Flat" (12 bytes each; the export drops them)

--tree also builds the tree as the export does (Search effort Normal) and prints faces, polygon
bytes, node bytes and file bytes of what the export would write with "Merge faces" Off, Flat and
Folded (12 degrees), and the seconds. It needs the native darkbsp in core/python
(bash core/build_wheel.sh).
--flat-shading gives every face its own normal as light normal, as the export option Shading:
Flat does. Without it a model keeps its light normals; test models have one per vertex (smooth).
"""

import gzip
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path[:0] = [HERE, os.path.join(ROOT, "addon", "dark_bin"), os.path.join(ROOT, "core", "python")]
import bin_to_ir  # noqa: E402
import binreader  # noqa: E402
import merge_faces  # noqa: E402
import solids  # noqa: E402
import testmodel  # noqa: E402
import writer  # noqa: E402

ARGS = (None, "auto", None)  # the export's defaults: mode, strategy, work limit


def load(path):
    if path.endswith(".bin"):
        with open(path, "rb") as f:
            return bin_to_ir.to_ir(binreader.read_bin(f.read()))
    with (gzip.open if path.endswith(".gz") else open)(path, "rt", encoding="utf-8") as f:
        data = json.load(f)
    if str(data.get("schema", "")).startswith("dark-bin-ir"):
        return data
    return writer.double_sided(testmodel.to_ir(data))[0]


def solid(model):
    """IR of a solids.py model."""
    one = [[float(i == j) for j in range(4)] for i in range(4)]
    count = 1 + max(p["mat"] for p in model["polygons"])  # a record for every material used (caps: 1)
    return testmodel.to_ir({
        "materials": [{"name": "m" if i == 0 else f"m{i}", "transparent": False, "alpha": 1.0}
                      for i in range(count)],
        "subobjects": [dict(model, parent=None, matrix=one, motion={"type": "none", "min": 0.0, "max": 0.0},
                            vhots=[])]})


def triangulated(ir):
    subs = []
    for s in ir["subobjects"]:
        polys = []
        for p in s["polygons"]:
            for t in ((0, k, k + 1) for k in range(1, len(p["v"]) - 1)):
                q = {"v": [p["v"][i] for i in t], "uv": [p["uv"][i] for i in t], "mat": p["mat"],
                     "normal": [writer._f32(c) for c in testmodel.face_normal([s["vertices"][p["v"][i]] for i in t])]}
                if "ln" in p:
                    q["ln"] = [p["ln"][i] for i in t]
                polys.append(q)
        subs.append(dict(s, polygons=polys))
    return dict(ir, subobjects=subs)


def flat_shaded(ir):
    return dict(ir, subobjects=[dict(s, polygons=[dict(p, ln=[list(p["normal"])] * len(p["v"]))
                                                  for p in s["polygons"]]) for s in ir["subobjects"]])


def size(ir):
    polys = [p for s in ir["subobjects"] for p in s["polygons"]]
    return len(polys), sum(13 + 6 * len(p["v"]) for p in polys)


def used(ir):
    return sum(len({writer.pack("<3f", *s["vertices"][i]) for p in s["polygons"] for i in p["v"]})
               for s in ir["subobjects"])


def row(name, ir, tree):
    faces, nbytes = size(ir)
    cells = [f"{name[:34]:<34}", f"{faces:>6}", f"{nbytes:>7}"]
    for light in ("fit", "same", "corners"):
        small, _ = merge_faces.flat(ir, light=light)
        f, b = size(small)
        cells += [f"{f:>6}", f"{b:>7}", f"{100 * (1 - b / nbytes):>4.0f}%"]
        if light == "fit":
            cells.append(f"{used(ir) - used(small):>5}")
    print(" ".join(cells))
    if tree:
        import bsp_adapter
        t0 = time.perf_counter()
        plain = bsp_adapter.fit(ir, *ARGS)
        t1 = time.perf_counter()
        (_, cand, _), line = merge_faces.better(ir, plain, ARGS)
        t2 = time.perf_counter()
        fold = merge_faces.Fold()
        (_, folded, _), _ = merge_faces.better(ir, bsp_adapter.fit(ir, *ARGS, fold=fold), ARGS, fold)
        t3 = time.perf_counter()
        for label, c in (("without", plain), ("flat", cand), ("folded", folded)):
            s = binreader.summary(binreader.read_bin(c[2])) if c[2] else {}
            b = c[1].get("budgets", {})
            print(f"    tree {label:<7}: faces {s.get('polygons', c[1].get('counts', {}).get('polys_out', '?')):>5},"
                  f" polygon bytes {s.get('polygon_bytes', b.get('pgon_bytes', '?')):>6}, node bytes"
                  f" {s.get('node_bytes', b.get('node_bytes', '?')):>6}, file"
                  f" {len(c[2]) if c[2] else 'not written':>7}, relaxed steps {len(c[4])}")
        print(f"    {line}; {folded[1].get('fold', 'fold: no tree')}")
        print(f"    seconds: build {t1 - t0:.2f}, flat with its second build {t2 - t1:.2f}, folded with both builds {t3 - t2:.2f}")


def models():
    for folder in ("bench/models", "tests/models"):
        for f in sorted(os.listdir(os.path.join(ROOT, folder))):
            if f.endswith(".json") and not f.startswith("big_"):
                yield f"{folder}/{f[:-5]}", load(os.path.join(ROOT, folder, f))
    yield "DTrees (IR fixture)", load(os.path.join(ROOT, "tests", "fixtures", "ir", "dtrees_3b_lod.none.json.gz"))
    for make in solids.ALL:
        model = make()
        yield "solid " + model["name"], solid(model)


def main():
    flags = {a for a in sys.argv[1:] if a.startswith("--")}
    files = [a for a in sys.argv[1:] if not a.startswith("--")]
    unknown = flags - {"--tree", "--flat-shading"}
    if unknown:
        sys.exit(f"unknown option {sorted(unknown)}\n{__doc__}")
    items = [(os.path.basename(f), load(f)) for f in files] if files else list(models())
    if not files:
        items += [(name + ", triangulated", triangulated(ir)) for name, ir in items]
    print(f"{'model':<34} {'faces':>6} {'bytes':>7} | flat: {'faces':>4} {'bytes':>7} saved {'idle':>4}"
          f" | same: {'faces':>4} {'bytes':>7} saved | corners: {'faces':>1} {'bytes':>5} saved")
    for name, ir in items:
        row(name, flat_shaded(ir) if "--flat-shading" in flags else ir, "--tree" in flags)


if __name__ == "__main__":
    main()
