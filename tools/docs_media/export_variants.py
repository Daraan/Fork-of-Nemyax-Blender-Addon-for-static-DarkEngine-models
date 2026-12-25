"""Export test models with several sort settings, for the comparison pictures of docs/dev.

    blender -b --factory-startup --python-exit-code 1 --python tools/docs_media/export_variants.py -- OUTDIR

Uses the add-on of this repository and darkbsp from core/python (core/build_wheel.sh first).
Writes OUTDIR/<model>.<variant>.bin and OUTDIR/reports.json (the export report lines).
"""
import json
import os
import sys

import bpy

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path[:0] = [os.path.join(REPO, "addon"), os.path.join(REPO, "core", "python"),
                os.path.join(REPO, "tests", "blender")]
import dark_bin  # noqa: E402
from dark_bin import bsp_adapter, bsp_encode, export_bin  # noqa: E402
import cases  # noqa: E402
import load_model  # noqa: E402

TREE = {"sorting": "tree"}
VARIANTS = {
    "unsorted": {"sorting": "none"},
    "old_bsp": {"sorting": "bsp"},
    "partial": dict(TREE, bsp_mode="partial"),
    "full": dict(TREE, bsp_mode="full"),
    "free": dict(TREE, bsp_mode="full", bsp_free_planes=True),
    "greedy": dict(TREE, bsp_mode="full", bsp_strategy="greedy"),
    "lookahead": dict(TREE, bsp_mode="full", bsp_strategy="lookahead"),
    "qbsp": dict(TREE, bsp_mode="full", bsp_strategy="baseline_qbsp"),
}
MODELS = {
    "tests/models/mixed.json": ("unsorted", "old_bsp", "partial", "full"),
    "tests/models/foliage_cluster.json": ("old_bsp", "qbsp", "greedy", "lookahead", "relaxed0", "relaxed5"),
    "bench/models/tree_tiers.json": ("full", "relaxed0"),
    "bench/models/shrub.json": ("unsorted", "old_bsp", "qbsp", "greedy", "lookahead"),
    "bench/models/lantern.json": ("unsorted", "partial", "full"),
    "bench/models/potted_plant.json": ("unsorted", "old_bsp", "partial", "full"),
    "bench/models/bottles_in_crate.json": ("full", "free"),
    "bench/models/twin_doors.json": ("unsorted", "partial", "full"),
}


def relaxed(path, step):
    """One step of the relaxed-order fallback. The operator only takes it when a tree is too big."""
    ir, _ = export_bin.extract_ir(dict(cases.options("none"), fix_zero_normals=True))
    res, report = bsp_adapter.build(ir, relaxed=bsp_adapter.RELAXED_STEPS[step])
    with open(path, "wb") as f:
        f.write(bsp_encode.encode(ir, res))
    return bsp_adapter.report_lines(report) + [bsp_adapter.relaxed_line(report)]


def main():
    out = os.path.abspath(sys.argv[sys.argv.index("--") + 1])
    os.makedirs(out, exist_ok=True)
    dark_bin.register()
    reports = {}
    for model, variants in MODELS.items():
        load_model.build_scene(os.path.join(REPO, model))
        name = os.path.splitext(os.path.basename(model))[0]
        for variant in variants:
            key = f"{name}.{variant}"
            if variant.startswith("relaxed"):
                reports[key] = relaxed(os.path.join(out, key + ".bin"), 0 if variant == "relaxed0" else 1)
                continue
            result = bpy.ops.export_scene.dark_bin(filepath=os.path.join(out, key + ".bin"), **VARIANTS[variant])
            assert result == {"FINISHED"}, (key, result)
            reports[key] = list(dark_bin.export_bin.LAST_REPORT["lines"])
    with open(os.path.join(out, "reports.json"), "w", encoding="utf-8") as f:
        json.dump(reports, f, indent=1)


main()
