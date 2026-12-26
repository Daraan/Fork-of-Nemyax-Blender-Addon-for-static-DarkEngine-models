"""The search is counted, not timed: the same model gives the same .bin bytes in every run.

    python tests/wrapper/test_determinism.py    # needs the native darkbsp (core/build_wheel.sh)

bench/models/shrub.json (the model where the search beats greedy) is built with the default
`auto`, once with the whole search and once stopped by a small work limit, each in two fresh
processes; one of them runs while other processes keep every CPU busy, so a timed search would
stop at a different point there.
"""

import hashlib
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path[:0] = [os.path.join(REPO, "addon", "dark_bin"), os.path.join(REPO, "core", "python")]
import bsp_adapter  # noqa: E402
import bsp_encode  # noqa: E402
import darkbsp  # noqa: E402
import testmodel  # noqa: E402

MODEL = os.path.join(REPO, "bench", "models", "shrub.json")
PARTIAL = 10_000  # an eighth of the whole search of shrub (about 80k units): a different tree


def child(work_limit):
    """One build in this process; prints the .bin hash and the report's search block."""
    ir = testmodel.to_ir(json.load(open(MODEL, encoding="utf-8")))
    res, rep = bsp_adapter.build(ir, work_limit=work_limit)
    data = bsp_encode.encode(ir, res)
    print(json.dumps({"sha": hashlib.sha256(data).hexdigest(), "used": rep["strategy_used"],
                      "search": rep["search"]}))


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
    print(f"test_determinism: {failures} failed")
    return 1 if failures else 0


if __name__ == "__main__":
    if sys.argv[1:2] == ["--child"]:
        child(int(sys.argv[2]))
    else:
        sys.exit(main())
