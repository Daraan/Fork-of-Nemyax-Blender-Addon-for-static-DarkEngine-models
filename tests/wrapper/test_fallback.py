"""A model that does not fit in exact order: which way fit_steps takes, and what the report says.

    python tests/wrapper/test_fallback.py

The builds are made up here (size and rating per kind of build), so it needs no core and takes no time.
tests/wrapper/test_operator.py runs real ones, and test_greedy.py does with DARK_BIN_BIG_IR.
"""
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO, "addon", "dark_bin"))
import bsp_adapter as adapter  # noqa: E402
import bsp_encode  # noqa: E402
import merge_faces  # noqa: E402

failed = 0


def check(ok, text):
    global failed
    failed += not ok
    print(("PASS " if ok else "FAIL ") + text)


def fit(least, quick=2.0, searched=1.5, seen=1.0, worst=9.0, relaxed_fits=True, strategy="auto", graze=0.0):
    """fit() where an overhang from `least` on fits. quick, searched, seen: % of the picture that is wrong in the tree
    without and with search and in the order by what is seen (None: that one does not fit, an Exception: it fails).
    worst: its worst view; that of the quick tree is 9, of the searched one 8."""
    calls = []

    def build_steps(ir, mode=None, strategy="auto", work_limit=None, preset="H0", planar_tol=0.01, free_planes=False,
                    sweep_planes=0, warp_band=None, portfolio=False, graze=0.0, relaxed=None, progress=False, rate=False):
        if False:
            yield
        kind = "seen" if strategy == adapter.VISIBLE else "relaxed" if relaxed else ("quick" if work_limit == 0 else "search") if graze else "exact"
        calls.append(kind)
        if kind == "seen" and isinstance(seen, Exception):
            raise seen
        # the search fits a smaller overhang
        fits = {"seen": seen is not None, "relaxed": relaxed_fits, "exact": False, "quick": graze >= least,
                "search": graze >= 0.8 * least}[kind]
        report = {"ok": fits, "built": True, "graze": graze, "counts": {"cuts": 5}, "budgets": {}, "warnings": [],
                  "errors": [] if fits else [{"code": "PGON_BUDGET", "msg": "70000/65535 bytes"}], "cut_rule": (relaxed or {}).get("cut_rule", 0.0)}
        if graze:
            report["overhang"] = {"share": graze, "units": graze}
            report["warnings"].append({"code": "ORDER_GRAZED", "pairs": 3, "polys": [1], "msg": "x"})
        if rate:
            report["rating"] = {"wrong": {"quick": quick, "search": searched}[kind], "worst": {"quick": 9.0, "search": 8.0}[kind]}
        if kind == "seen":
            report["visible"] = {"wrong": seen, "worst": worst, "planes": 7}
        return {"kind": kind}, report
    real = adapter.build_steps, bsp_encode.encode
    adapter.build_steps, bsp_encode.encode = build_steps, lambda ir, res, fold=None: res["kind"].encode()
    try:
        res, report, data, err, tried = adapter.fit({}, None, strategy, None, "H0", 0.01, False, 0, None, False, graze)
    finally:
        adapter.build_steps, bsp_encode.encode = real
    check(len(calls) <= adapter.most_builds(strategy, graze),
          f"  no more builds than announced: {len(calls)} of {adapter.most_builds(strategy, graze)}")
    return data and data.decode(), report, calls, tried


def text(report):
    return " ".join(m["text"] for m in adapter.messages(report))


kind, rep, calls, _ = fit(0.005)
check(kind == "search" and "seen" not in calls and rep["overhang_raised"], f"a small overhang: as before {calls}")

kind, rep, calls, _ = fit(0.03, quick=2.0, seen=0.8)
check(kind == "seen" and calls[-1] == "seen" and "search" not in calls, f"far less wrong than the quick tree: no search {calls}")
check(rep["instead"]["wrong"] == 2.0 and "overhang_raised" not in rep, f"the report has the other one {rep['instead']}")
check("does not fit in exact order, so it has the order by what is seen (5 cuts)" in text(rep) and "About 0.8 %" in text(rep)
      and "it would be about 2.0 %, 9.0 % from the worst side" in text(rep), text(rep))

kind, rep, calls, _ = fit(0.03, quick=2.0, searched=1.5, seen=1.0, worst=8.0)
check(kind == "seen" and calls[-1] == "search" and rep["instead"]["wrong"] == 1.5, f"clearly less wrong than the search's tree {calls}")

kind, rep, calls, _ = fit(0.03, quick=2.0, searched=1.5, seen=1.2)
check(kind == "search" and rep["seen_too"]["wrong"] == 1.2 and rep["overhang_raised"], f"not clearly less: the overhang stays {calls}")
check("About 1.5 % of its picture shows the wrong face, 8.0 % from the worst side" in text(rep)
      and "the order by what is seen would show 1.2 and 9.0 %" in text(rep), text(rep))

# far less wrong, but one view is worse than any of the tree it is compared with
kind, rep, calls, _ = fit(0.03, quick=2.0, searched=1.5, seen=0.5, worst=9.1)
check(kind == "search" and rep["seen_too"] == {"wrong": 0.5, "worst": 9.1}, f"a worse worst view than both: the overhang stays {calls}")
kind, rep, calls, _ = fit(0.03, quick=2.0, searched=1.5, seen=1.0, worst=8.5)
check(kind == "search" and calls[-1] == "search", f"a worse worst view than the searched tree: the same {calls}")
kind, rep, calls, _ = fit(1.0, seen=9.0, worst=99.0)
check(kind == "seen", f"but where no overhang fits, it is written however bad its worst view is {calls}")

kind, rep, calls, tried = fit(1.0, seen=1.2)
check(kind == "seen" and rep["instead"] == {} and not tried and "relaxed" not in calls, f"no overhang fits {calls}")
check("also not with an allowed overhang" in text(rep), text(rep))

kind, rep, calls, tried = fit(1.0, seen=None)
check(kind == "relaxed" and len(tried) == 1 and rep["overhang_failed"], f"nor what is seen: the relaxed order {calls}")
check(fit(1.0, seen=None, relaxed_fits=False)[0] is None, "nothing fits")

for seen in (None, RuntimeError("made up")):
    kind, rep, calls, _ = fit(0.03, seen=seen)
    check(kind == "search" and "seen_too" not in rep, f"what is seen does not fit or fails ({seen}): the overhang {calls}")

kind, rep, calls, _ = fit(0.03, seen=0.8, graze=adapter.MAX_GRAZE)
check(kind == "search" and len(calls) == 1, f"an overhang set by the user that fits is used {calls}")
kind, rep, calls, _ = fit(1.0, seen=0.8, graze=adapter.MAX_GRAZE)
check(kind == "seen" and "quick" not in calls, f"and one that does not {calls}")

kind, rep, calls, _ = fit(0.03, seen=0.8, strategy=adapter.VISIBLE)
check(calls == ["seen"] and "instead" not in rep and text(rep).startswith("Order by what is seen: 5 cuts, 7 split planes"),
      f"the draw order By what is seen has no other ways {text(rep)}")

# merging faces: of two results the one that shows less wrong
cand = lambda report, data=b"x": ({}, {"counts": {}, **report}, data, None, [])
key = merge_faces.key
over, seen = cand({"graze": 0.02, "rating": {"wrong": 1.3}}), cand({"visible": {"wrong": 0.8}})
check(key(cand({})) < key(seen) < key(over), "exact, then less wrong")
check(key(cand({"graze": 0.02, "rating": {"wrong": 0.5}})) < key(seen), "whatever made it")

print(f"test_fallback: {failed} failed")
sys.exit(bool(failed))
