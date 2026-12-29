"""The search is counted, not timed: the same model gives the same .bin bytes in every run.

    python tests/wrapper/test_determinism.py    # needs the native darkbsp (core/build_wheel.sh)

tests/models/foliage_cluster.json (a model where the search beats both greedy builds) is built
with the default `auto`, once with the whole search and once stopped by a small work limit, each in two fresh
processes; one of them runs while other processes keep every CPU busy, so a timed search would
stop at a different point there.

The other strategies, split planes, cut rules and the merge step are built from fixed input in two
more processes. A sphere with its vertices moved at random (fixed seed) has the warped faces.

"The same model" means the same faces in the same order: that order breaks ties. Blender's own
`primitive_uv_sphere_add` gives another face order at every call (seen in 4.5.18 and 5.3.1), so two
new spheres are two models here. Compare exports of one saved .blend, or of a mesh made in code.
"""

import hashlib
import json
import os
import random
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path[:0] = [os.path.join(REPO, "addon", "dark_bin"), os.path.join(REPO, "core", "python")]
sys.path.append(os.path.join(REPO, "tools", "nonplanar"))
import bsp_adapter  # noqa: E402
import bsp_encode  # noqa: E402
import darkbsp  # noqa: E402
import merge_faces  # noqa: E402
import merge_report  # noqa: E402
import solids  # noqa: E402
import testmodel  # noqa: E402

MODEL = os.path.join(REPO, "tests", "models", "foliage_cluster.json")
PARTIAL = 1_500_000  # a quarter of the whole search (about 5.5M units): a different tree


def child(work_limit):
    """One build in this process; prints the .bin hash and the report's search block."""
    ir = testmodel.to_ir(json.load(open(MODEL, encoding="utf-8")))
    res, rep = bsp_adapter.build(ir, work_limit=work_limit)
    data = bsp_encode.encode(ir, res)
    print(json.dumps({"sha": hashlib.sha256(data).hexdigest(), "used": rep["strategy_used"],
                      "search": rep["search"]}))


def options_child():
    """Prints {"model: case": hash}; every other case of a model has to differ from its "auto"."""
    sphere, rng = solids.uv_sphere(), random.Random(3)
    for v in sphere["vertices"]:
        k = 1 + rng.uniform(-0.02, 0.02)
        v[:] = [k * c for c in v]
    crate = os.path.join(REPO, "bench", "models", "bottles_in_crate.json")
    out = {}
    for model, ir, cases in [
            ("rough sphere", merge_report.solid(sphere), {
                "auto": {}, "greedy": {"strategy": "greedy"}, "restarts": {"strategy": "restarts"},
                "sweep planes": {"sweep_planes": 2}, "warp_band 0": {"warp_band": 0.0},
                "cut rule 1": {"relaxed": bsp_adapter.RELAXED_STEPS[0]}}),
            ("crate", testmodel.to_ir(json.load(open(crate, encoding="utf-8"))), {
                "auto": {}, "free planes": {"free_planes": True}})]:
        for case, kw in cases.items():
            res, _ = bsp_adapter.build(ir, work_limit=3_000_000, planar_tol=0.1, **kw)
            out[f"{model}: {case}"] = bsp_encode.encode(ir, res)
    ir = merge_report.triangulated(merge_report.solid(solids.cylinder()))
    fold = merge_faces.Fold(merge_faces.FOLD_ANGLE)
    out["cylinder: auto"] = bsp_adapter.fit(ir)[2]
    for case, f in (("merge flat", None), ("merge folded", fold)):
        (_, cand, _), _ = merge_faces.better(ir, bsp_adapter.fit(ir, fold=f), (), f)
        out["cylinder: " + case] = cand[2]
    print(json.dumps({k: hashlib.sha256(v).hexdigest() for k, v in out.items()}))


def options_check():
    kids = [subprocess.Popen([sys.executable, __file__, "--options"], text=True,
                             stdout=subprocess.PIPE, env=dict(os.environ, PYTHONHASHSEED=seed))
            for seed in "12"]
    a, b = [json.loads(k.communicate()[0].strip().splitlines()[-1]) for k in kids]
    failures = 0
    for case, sha in a.items():
        default = case.split(":")[0] + ": auto"
        ok = sha == b[case] and (case == default or sha != a[default])
        failures += not ok
        print(("PASS " if ok else "FAIL ") + case + ": same bytes in 2 processes"
              + ("" if case == default else ", not the default's"))
    return failures


def run(work_limit, busy):
    # the build holds the GIL, so the load is other processes, two per CPU
    hogs = [subprocess.Popen([sys.executable, "-c", "while True: pass"])
            for _ in range(2 * (os.cpu_count() or 2) if busy else 0)]
    try:
        p = subprocess.run([sys.executable, __file__, "--child", str(work_limit)],
                           capture_output=True, text=True, check=True)
    finally:
        for h in hogs:
            h.kill()
            h.wait()
    return json.loads(p.stdout.strip().splitlines()[-1])


def main():
    if darkbsp.BACKEND != "native":
        print("SKIP test_determinism: needs the native darkbsp")
        return 0
    failures = 0
    for limit, reached in [(darkbsp.DEFAULT_WORK_LIMIT, False), (PARTIAL, True)]:
        a, b, c = run(limit, False), run(limit, False), run(limit, True)
        ok = (a["sha"] == b["sha"] == c["sha"]
              and a["search"]["work_limit_reached"] is reached
              and a["search"] == b["search"] == c["search"])
        failures += not ok
        print(("PASS" if ok else "FAIL") + f" work_limit {limit}: same bytes in 3 processes, one"
              f" busy ({a['used']}, work {a['search']['work']}, limit reached {reached})"
              + ("" if ok else f": {a} {b} {c}"))
    full, partial = run(darkbsp.DEFAULT_WORK_LIMIT, False), run(PARTIAL, False)
    ok = full["used"] == "lookahead" and full["sha"] != partial["sha"]
    failures += not ok
    print(("PASS" if ok else "FAIL") + " the limit changes the result: the test is not trivial"
          + ("" if ok else f": {full} {partial}"))
    failures += options_check()
    print(f"test_determinism: {failures} failed")
    return 1 if failures else 0


if __name__ == "__main__":
    if sys.argv[1:2] == ["--child"]:
        child(int(sys.argv[2]))
    elif sys.argv[1:2] == ["--options"]:
        options_child()
    else:
        sys.exit(main())
