"""Write one model with several draw orders and measure each file: time, cuts, bytes, wrong pixels.

    python -I tools/order_check/compare.py OUT MASKS ORDERS MODEL [MODEL ...]

MODEL    A .bin (its cuts are undone first), a JSON test model (tests/models, bench/models) or a
         stored IR (tests/fixtures/ir/*.json.gz, or the same as plain .json).
ORDERS   Comma separated: none (unsorted), fast, normal, thorough, maximum (the add-on's Search effort, with everything
         it does for a model that is too big), visible, relaxed (the relaxed order with min part 5 %,
         without search, also where the exact order fits).
MASKS    Folder that masks.py wrote: the holes of the textures.
OUT      Gets NAME.ORDER.bin and one line per file in NAME.jsonl.

Needs the native core (core/python/darkbsp) and target/release/order_check. The wrong pixels are
those of `order_check --look`: in the finished file, from views that the builder does not use.
"""
import gzip
import json
import os
import re
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path[:0] = [HERE, os.path.join(REPO, "addon", "dark_bin"), os.path.join(REPO, "core", "python")]
import bin2json  # noqa: E402
import bin_to_ir  # noqa: E402
import binreader  # noqa: E402
import bsp_adapter  # noqa: E402
import testmodel  # noqa: E402
import unsplit  # noqa: E402
import writer  # noqa: E402

CHECKER = os.path.join(REPO, "tools", "order_check", "target", "release", "order_check")
# the arguments of bsp_adapter.fit after the IR, as export_bin._tree_steps passes them
ORDERS = {"none": "none", "fast": "greedy", "normal": "auto", "thorough": "auto", "maximum": "auto", "visible": "visible", "relaxed": "greedy"}


def load(path):
    if path.endswith(".json.gz"):
        with gzip.open(path, "rb") as f:
            return json.loads(f.read())
    if path.endswith(".json"):
        with open(path, encoding="utf-8") as f:
            model = json.load(f)
        # both have subobjects; the schema tells a stored IR from a test model
        return model if model.get("schema", "").startswith("dark-bin-ir/") else writer.double_sided(testmodel.to_ir(model))[0]
    with open(path, "rb") as f:
        m = binreader.read_bin(f.read())
    return bin_to_ir.to_ir(m, unsplit.undo_cuts(m)[0])


def triangulated(ir, bad):
    """The IR with the polygons `bad` cut into fans, as Repair bad faces does in the export."""
    ir, n = json.loads(json.dumps(ir)), 0
    for sub in ir["subobjects"]:
        out = []
        for p in sub["polygons"]:
            if n in bad:
                per_corner = [k for k in p if isinstance(p[k], list) and len(p[k]) == len(p["v"]) and k != "normal"]
                for i in range(1, len(p["v"]) - 1):
                    q = dict(p, **{k: [p[k][0], p[k][i], p[k][i + 1]] for k in per_corner})
                    a, b, c = (sub["vertices"][v] for v in q["v"])
                    u, w = [y - x for x, y in zip(a, b)], [y - x for x, y in zip(a, c)]
                    cross = [u[1] * w[2] - u[2] * w[1], u[2] * w[0] - u[0] * w[2], u[0] * w[1] - u[1] * w[0]]
                    size = sum(x * x for x in cross) ** 0.5
                    if size > 1e-12:
                        out.append(dict(q, normal=[x / size for x in cross]))
            else:
                out.append(p)
            n += 1
        sub["polygons"] = out
    return ir


def checker(*args):
    done = subprocess.run([CHECKER, *args], capture_output=True, text=True)
    if done.returncode == 2:
        raise SystemExit(done.stderr)
    return done.stdout


def measure(path, masks):
    with open(path, "rb") as f:
        data = f.read()
    text = path[:-4] + ".tmp.json"
    with open(text, "w", encoding="utf-8") as f:
        json.dump(bin2json.add_look(bin2json.convert(data), data, masks), f)
    try:
        views = json.loads(checker(text, "--look"))
        check = checker(text)
    finally:
        os.remove(text)
    return views, {k: int(re.search(k + r" (\d+)", check)[1]) for k in ("structure", "wrong pairs")}


def main(argv):
    if len(argv) < 5:
        print(__doc__)
        return 2
    out, masks, orders, models = argv[1], argv[2], argv[3].split(","), argv[4:]
    if getattr(bsp_adapter.load(), "BACKEND", None) != "native":
        raise SystemExit("no native core in core/python/darkbsp (bash core/build_wheel.sh)")  # the stub does not sort
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(masks, "masks.json"), encoding="utf-8") as f:
        holes = json.load(f)
    for model in models:
        name = re.sub(r"\.(json\.gz|json|bin)$", "", os.path.basename(model), flags=re.I)  # a.bsp.json.gz is not a.none.json.gz
        ir = load(model)
        for m in ir["materials"]:
            if m["name"].rsplit(".", 1)[0].lower() in holes:
                m["holes"] = True
        rows = []
        for order in orders:
            effort = {"work_limit": bsp_adapter.EFFORTS.get(order, bsp_adapter.EFFORTS["normal"])}
            args = (None, ORDERS[order], effort["work_limit"], "H0", 0.01, True, 1, None, order in bsp_adapter.PORTFOLIO_EFFORTS)
            rule = {"relaxed": bsp_adapter.RELAXED_STEPS[-1]} if order == "relaxed" else {}
            t0 = time.perf_counter()
            built = bsp_adapter.build(ir, *args, **rule)
            bad = bsp_adapter.repairable_polys(built[1])
            use = ir
            if bad:
                use = triangulated(ir, set(bad))
                built = bsp_adapter.build(use, *args, **rule)
            # over the size limit the relaxed order must not turn into an allowed overhang: at its maximum fit skips it
            _, report, data, err, tried = bsp_adapter.fit(use, *args, *([bsp_adapter.MAX_GRAZE] if rule else []), built=built)
            row = {"model": name, "order": order, "seconds": round(time.perf_counter() - t0, 2), "repaired": len(bad),
                   "faces": report["counts"]["polys_in"], "cuts": report["counts"]["cuts"],
                   "planes": report["counts"]["split_nodes"], "polygons": report["budgets"]["pgon_bytes"] / 655.35,
                   "nodes": report["budgets"]["node_bytes"] / 655.35, "effort_raised": report.get("effort_raised", False),
                   "overhang": round(100 * report.get("overhang", {}).get("share", 0), 3), "relaxed": len(tried),
                   "warnings": [w["code"] for w in report.get("warnings", [])],
                   "errors": [e["code"] for e in report.get("errors", [])] + ([str(err)] if err else []),
                   "estimate": report.get("visible"), "written": bool(data)}
            if data:
                path = os.path.join(out, f"{name}.{order}.bin")
                with open(path, "wb") as f:
                    f.write(data)
                row["views"], check = measure(path, masks)
                row.update(check)
            rows.append(row)
            with open(os.path.join(out, name + ".jsonl"), "w", encoding="utf-8") as f:
                f.writelines(json.dumps(r) + "\n" for r in rows)
            print(name, order, row["seconds"], "s", "written" if data else row["errors"], flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
