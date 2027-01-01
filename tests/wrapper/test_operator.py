"""Headless operator test of the BSP-tree export path (run inside Blender 4.5 / 5.3):

    blender -b --factory-startup --python-exit-code 1 --python tests/wrapper/test_operator.py
    blender -b --python-exit-code 1 --python tests/wrapper/test_operator.py -- --installed

Default: registers addon/dark_bin from the repo. --installed: uses the installed extension
(bl_ext.user_default.dark_bin, see tests/README.md) and checks that its operators are registered.
`darkbsp` is the extension's (--installed) or core/python's (native if built, else the stub), so
"tree" export with strategy "none" must equal the `.none.bin` fixtures byte for byte.
The features cases cover the WIP material switches (DBL copies go through the core; operator
switches off); material_ir is checked on linked-emission and custom-property materials. Also: report fields, over-budget refusal, relaxed-order fallback (darkbsp.build wrapped; DTrees end to end with the real core and
order_check), non-planar repair (on / off), face selection by
polygon id, the allowed overhang (option, automatic raise for a model that is too big, report texts),
and a clean refusal when darkbsp is missing.
"""

import json
import math
import os
import re
import subprocess
import sys
import tempfile
import time

import addon_utils
import bmesh
import bpy

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(REPO, "tests", "blender"))
import cases  # noqa: E402
import load_model  # noqa: E402

INSTALLED = "--installed" in sys.argv
if INSTALLED:
    MODULE = "bl_ext.user_default.dark_bin"
    assert addon_utils.check(MODULE)[1], f"{MODULE} is not enabled"
    dark_bin = sys.modules[MODULE]
else:
    sys.path.insert(0, os.path.join(REPO, "addon"))
    import dark_bin
    dark_bin.register()
assert hasattr(bpy.ops.export_scene, "dark_bin") and hasattr(bpy.ops.dark_bin, "select_polys")
export_bin = dark_bin.export_bin

try:
    import darkbsp
except ImportError:
    assert not INSTALLED, "the installed extension brought no darkbsp"
    sys.path.insert(0, os.path.join(REPO, "core", "python"))
    import darkbsp
print(f"[op] blender {bpy.app.version_string}, darkbsp backend {darkbsp.BACKEND} from {darkbsp.__file__}")

failures = []
out_dir = tempfile.mkdtemp()
by_name = {name: (setup, overrides) for name, setup, overrides in cases.cases()}


def check(cond, msg):
    print(("[op] PASS " if cond else "[op] FAIL ") + msg)
    if not cond:
        failures.append(msg)


def export(name, setup=True, **props):
    if setup:
        by_name[name][0]()
    path = os.path.join(out_dir, name + ".bin")
    if os.path.exists(path):
        os.remove(path)
    opts = dict(cases.options("tree", by_name[name][1]), **{"bsp_strategy": "none", **props})
    try:
        result = bpy.ops.export_scene.dark_bin(filepath=path, **opts)
    except RuntimeError as e:  # {'ERROR'} reports raise in background mode
        result = {"CANCELLED", str(e).strip().splitlines()[0]}
    return result, path


def report():
    return export_bin.LAST_REPORT


# 1. tree path, strategy none == legacy fixtures; report filled
for name in ("cube_opaque", "mixed", "crossing_planes", "nested_glass_boxes", "subobjects",
             "subobjects_joints", "dtrees_3b_lod", "features", "features_off"):
    result, path = export(name)
    with open(path, "rb") as f:  # main's fixture with joint 0 for unnumbered children
        same = f.read() == cases.fixture_bin(name + ".none", export_bin.writer)
    lines = report()["lines"]
    text = "\n".join(lines)
    check(result == {"FINISHED"} and same, f"{name}: tree/none == {name}.none.bin")
    check(all(k in text for k in ("backend: " + darkbsp.BACKEND, "polygon bytes: ", "/ 65535",
                                  "node bytes: ", "faces: ", "vertices: ", "cuts: ", "tree depth: ",
                                  "runtime: ")), f"{name}: report fields: {lines}")

# 1b. "Free split planes" reaches the core: bottles_in_crate needs no cut with it (4 without)
load_model.build_scene(os.path.join(REPO, "bench", "models", "bottles_in_crate.json"))
for free, cuts in ((False, 4), (True, 0)):
    bpy.ops.export_scene.dark_bin(filepath=os.path.join(out_dir, f"bottles_{free}.bin"),
                                  **dict(cases.options("tree"), bsp_strategy="greedy", bsp_free_planes=free,
                                         bsp_sweep_planes=0))
    text = "\n".join(report()["lines"])
    check(f"cuts: {cuts}," in text and ("free split planes" in text) == free,
          f"bottles_in_crate free planes {free}: {report()['lines'][3:]}")
# "Sweep planes": level 1 needs no cut on bottles_in_crate either. Defaults: free planes on, sweep 1
sweep = bpy.ops.export_scene.dark_bin.get_rna_type().properties["bsp_sweep_planes"]
free = bpy.ops.export_scene.dark_bin.get_rna_type().properties["bsp_free_planes"]
result = bpy.ops.export_scene.dark_bin(filepath=os.path.join(out_dir, "bottles_sweep1.bin"),
                                       **dict(cases.options("tree"), bsp_strategy="greedy", bsp_sweep_planes=1,
                                              bsp_free_planes=False))
text = "\n".join(report()["lines"])
check(free.default is True and sweep.default == 1 and sweep.hard_max == 2 and result == {"FINISHED"} and "cuts: 0," in text
      and "sweep planes 1" in text, f"bottles_in_crate sweep planes 1 (default {sweep.default}): "
                                    f"{result} {report()['lines'][3:]}")
# only see-through faces: the default stays all faces
mode = bpy.ops.export_scene.dark_bin.get_rna_type().properties["bsp_mode"]
bpy.ops.export_scene.dark_bin(filepath=os.path.join(out_dir, "bottles_partial.bin"),
                              **dict(cases.options("tree"), bsp_strategy="greedy", bsp_mode="partial"))
text = "\n".join(report()["lines"])
check(mode.default == "full" and "see-through" in mode.enum_items["partial"].name
      and "mode partial (only see-through faces sorted" in text, f"partial labelled (default {mode.default}): {report()['lines'][3:]}")
# file names: DromEd takes at most 15 characters without extension; longer is written with a warning
by_name["cube_opaque"][0]()
for name, warned in (("a" * 15, False), ("b" * 16, True)):
    path = os.path.join(out_dir, name + ".bin")
    result = bpy.ops.export_scene.dark_bin(filepath=path, **cases.options("none"))
    text = "\n".join(report()["lines"])
    check(result == {"FINISHED"} and os.path.exists(path) and ("DromEd accepts at most 15" in text) == warned
          and (f"has {len(name)} characters" in text) == warned,
          f"{len(name)}-character file name: written, warning {warned}: {report()['lines'][-1:]}")
# child joints reach the core: arm and lever sweep into the base, the knob runs through the door
result, _ = export("subobjects_joints", bsp_strategy="greedy")
text = "\n".join(report()["lines"])
check(result == {"FINISHED"} and "SUBOBJECT_MOTION" in text and "(subobjects @s06arm, @s01lever)" in text
      and "SUBOBJECT_UNORDERED" in text and "(subobjects @s02knob)" in text,
      f"subobjects_joints greedy: report names the subobjects: {report()['lines'][3:]}")

# 1c. -0.0 fix on by default (writer.FIX_ZERO_NORMALS): no -0.0 normal, nested_glass_boxes 7 -> 6
default = bpy.ops.export_scene.dark_bin.get_rna_type().properties["fix_zero_normals"].default
by_name["nested_glass_boxes"][0]()
opts = cases.options("none", by_name["nested_glass_boxes"][1])
del opts["fix_zero_normals"]  # the exporter's default path
path = os.path.join(out_dir, "negzero_default.bin")
export_bin.do_export(path, opts)
with open(path, "rb") as f:
    normals = export_bin.binreader.read_bin(f.read())["normals"]
check(default is True and len(normals) == 6
      and not any(math.copysign(1, c) < 0 and c == 0 for n in normals for c in n),
      f"-0.0 fix default on (property {default}): {len(normals)} normals, no -0.0")

# 1d. relaxed order fallback (user 2026-12-25): a tree over the size limits is retried with
# params cut_rule 1, min_part 0, then min_part 0.05; any other failure is not retried.
# darkbsp.build is wrapped: real result, report edited per call, options.params recorded
# (ladder.kept: the other options per call, which must not change).
class Edited:
    def __init__(self, res, rep):
        self._res, self.report = res, rep

    def __getattr__(self, key):
        return getattr(self._res, key)


def ladder(name, plan, encode_errors=(), setup=True, seen=None, **props):
    """Export `name` with plan[i](report) applied to the report of build call i and
    encode_errors[i] (an exception or None) raised by encode call i. Returns result, path, params.
    The order by what is seen, built by itself, is not one of these calls: it does not fit, or `seen`(report) is applied;
    ladder.seen has the number of calls made before each of them."""
    real_build, real_encode, calls, encodes = darkbsp.build, export_bin.bsp_adapter.bsp_encode.encode, [], []

    def build(mesh, options):
        if options.strategy == "visible" and props.get("bsp_strategy") != "visible":
            ladder.seen.append(len(calls))
            res = real_build(mesh, options)
            rep = dict(res.report)
            (seen or over)(rep)
            return Edited(res, rep)
        ladder.work.append(options.work_limit)
        t0 = time.perf_counter()
        res = real_build(mesh, options)
        ladder.seconds.append(time.perf_counter() - t0)
        rep = dict(res.report)
        if len(calls) < len(plan) and plan[len(calls)]:
            plan[len(calls)](rep)
        ladder.progress.append(options.params.get("progress"))  # terminal progress, every build
        ladder.warp.append(rep.get("warp_band"))  # the rule for warped faces the core used
        ladder.reach.append((options.params.get("search_reach"), rep.get("search", {}).get("out_of_reach")))
        ladder.planes.append((options.params.get("free_planes"), options.params.get("sweep_planes")))
        calls.append({k: v for k, v in options.params.items()
                      if k not in ("progress", "search_reach", "free_planes", "sweep_planes", "visible_rate")})
        ladder.kept.append((options.strategy, str(options.mode), options.work_limit,
                            options.planar_tol, options.traversal.name,
                            sorted((k, v) for k, v in options.params.items() if k not in STEP3 and k not in ("progress", "search_reach", "visible_rate"))))
        return Edited(res, rep)

    def encode(ir, res, fold=None):
        err = encode_errors[len(encodes)] if len(encodes) < len(encode_errors) else None
        encodes.append(1)
        if err:
            raise err
        return real_encode(ir, res, fold)

    ladder.kept, ladder.seconds, ladder.progress, ladder.reach, ladder.warp = [], [], [], [], []
    ladder.planes, ladder.work, ladder.seen = [], [], []
    darkbsp.build, export_bin.bsp_adapter.bsp_encode.encode = build, encode
    try:
        result, path = export(name, setup, **props)
    finally:
        darkbsp.build, export_bin.bsp_adapter.bsp_encode.encode = real_build, real_encode
    return result, path, calls


def over(rep):
    rep.update(ok=False, errors=[{"code": "PGON_BUDGET", "polys": [], "msg": "70000/65535 bytes"}])


def over_echo(rep):  # a core that applied the relaxed rule and is still over
    over(rep)
    rep["cut_rule"] = 1.0


def relaxed(pairs=None, echo=True):
    def edit(rep):
        if echo:
            rep["cut_rule"] = 1.0
        if pairs is not None:
            rep["warnings"] = list(rep.get("warnings", [])) + [
                {"code": "ORDER_RELAXED", "msg": "faces left whole across a split plane",
                 "pairs": pairs, "polys": [0, 1]}]
    return edit


STEP2, STEP3 = {"cut_rule": 1.0, "min_part": 0.0}, {"cut_rule": 1.0, "min_part": 0.05}
MAXG = {"graze": 0.05}  # the first build of the overhang search; strategy none has no such search
result, path, calls = ladder("cube_opaque", [over, relaxed(7)])
s = report()
line = ("warning: Order relaxed to fit the size limit: 7 face pairs may be drawn in the wrong order"
        " (cut rule: crossing only, min part 0 %)")
check(result == {"FINISHED"} and os.path.exists(path) and calls == [{}, STEP2] and line in s["lines"]
      and s["relaxed"] == line[len("warning: "):] and ("ORDER_RELAXED", [0, 1]) in s["items"]
      and any(ln.startswith("polygon bytes: ") for ln in s["lines"]),
      f"relaxed step 2 fits: written, warning: {calls} {s['lines'][-2:]}")
result, path, calls = ladder("cube_opaque", [over, over_echo, relaxed(3)])
check(result == {"FINISHED"} and calls == [{}, STEP2, STEP3]
      and "3 face pairs may be drawn in the wrong order (cut rule: crossing only, min part 5 %)" in report()["relaxed"],
      f"relaxed step 3 fits: {calls} {report()['relaxed']}")
result, path, calls = ladder("cube_opaque", [over, over_echo, over_echo])
note = "Relaxed order tried too (cut rule: crossing only, min part 0 % and 5 %)."
check("CANCELLED" in result and not os.path.exists(path) and calls == [{}, STEP2, STEP3]
      and any("relaxed drawing order did not fit either" in r for r in result) and note in report()["lines"]
      and report()["relaxed"] is None
      and any("PGON_BUDGET" in ln for ln in report()["lines"]),
      f"still over after step 3: cancelled, relaxed rule named: {result} {report()['lines'][-2:]}")
result, path, calls = ladder("cube_opaque", [over, over])  # strategy none: the real core echoes 0
check("CANCELLED" in result and calls == [{}, STEP2] and "Relaxed order requested too (cut rule: crossing only,"
      " min part 0 %), but this core did not confirm it." in report()["lines"],
      f"still over, no cut_rule echo: ladder stops, not claimed as tried: {calls} {report()['lines'][-1:]}")
def over_input(rep):
    over(rep)
    rep["budgets"] = dict(rep["budgets"], over_before_cuts=True)
result, path, calls = ladder("cube_opaque", [over_input])
check("CANCELLED" in result and calls == [{}] and any("faces alone need" in r for r in result)
      and any("no cut rule can help" in ln for ln in report()["lines"]),
      f"over before any cut: not retried, said so: {calls} {report()['lines'][-1:]}")
result, path, calls = ladder("cube_opaque", [over, relaxed(0)])
check(result == {"FINISHED"} and "found no face pair drawn in the wrong order" in report()["relaxed"]
      and "may be drawn" not in report()["relaxed"], f"0 pairs: not worded as wrong: {report()['relaxed']}")
check(any(ln.startswith("info: Order relaxed") for ln in report()["lines"])
      and not any(ln.startswith("warning: Order relaxed") for ln in report()["lines"])
      and all(m["level"] == "INFO" for m in report()["messages"] if "wrong order" in m["text"]),
      f"0 pairs: INFO, not a warning {report()['lines'][-3:]}")
lv, adapter = export_bin.bsp_adapter.level, export_bin.bsp_adapter
check([lv({"code": c, "polys": [1]}, "warnings", {}) for c in ("T_JUNCTION", "SLIVER", "OFF_PLANE", "REPAIRED",
                                                               "WORK_LIMIT_REACHED")] == ["INFO"] * 5
      and lv({"code": "EPSILON_BAND", "polys": []}, "warnings", {}) == "INFO"
      and lv({"code": "EPSILON_BAND", "polys": [3]}, "warnings", {}) == "WARNING"
      and lv({"code": "ORDER_RELAXED", "pairs": 0}, "warnings", {}) == "INFO"
      and lv({"code": "ORDER_RELAXED", "pairs": 4}, "warnings", {}) == "WARNING"
      and lv({"code": "ORDER_RELAXED"}, "warnings", {}) == "WARNING"
      and lv({"code": "SUBOBJECT_MOTION", "polys": []}, "warnings", {}) == "WARNING"
      and lv({"code": "DEPTH_MODE_MISMATCH"}, "warnings", {}) == "WARNING"
      and lv({"code": "T_JUNCTION"}, "errors", {}) == "ERROR", "levels: usually harmless entries are INFO, by the entry")
msgs = adapter.messages({"warnings": [{"code": "SLIVER", "polys": [1], "msg": "1 fragment"},
                                      {"code": "SUBOBJECT_ORDER", "polys": [2], "msg": "a child"}]})
check([m["level"] for m in msgs] == ["WARNING", "INFO"] and msgs[1]["button"] == "Select thin pieces (1)",
      f"INFO after the warnings, still with a Select button: {msgs}")
msgs = adapter.messages({"warp_band": 1.0, "warnings": [
    {"code": "SUBOBJECT_MOTION", "polys": [4], "subobjects": [1, 2], "names": ["@s01lever", "@s06arm"],
     "msg": "subobject(s) [1, 2]: the joint's sweep runs into a face of the parent"},
    {"code": "EPSILON_BAND", "polys": [5, 6], "msg": "13995 pair(s) of faces may be drawn in the wrong order,"
     " seen from some side: warped faces were kept, and the order is right only up to their warp"},
    {"code": "SUBOBJECT_ORDER", "polys": [], "msg": "1 pair(s) of faces in two subobjects are drawn wrong"}]})
check([m["text"] for m in msgs] == [
    "Subobjects @s01lever, @s06arm: the joint's sweep runs into a face of the parent",
    "13995 face pairs may be drawn in the wrong order next to warped faces. To reduce: Not quite flat faces"
    " > Better order", "1 pair of faces in two subobjects are drawn wrong"]
      and [m["button"] for m in msgs[:2]] == ["Select these faces (1)", "Select these faces (2)"],
      f"plain words: names, not numbers or codes; no (s): {msgs}")
text = adapter.messages({"errors": [{"code": "ORDER_VIOLATION", "msg": "1 ordering violation(s), 3 structure error(s)"
                                     " under traversal H0"}]})[0]["text"]
check(text == "1 ordering violation, 3 structure errors under traversal H0", f"each count its own number: {text}")


def panics():
    class PanicException(BaseException):  # as pyo3's
        pass

    def steps():
        try:
            yield ()
        except Exception as e:
            return str(e)
    real = adapter.load
    adapter.load = lambda: type("Core", (), {"build": lambda self: (_ for _ in ()).throw(PanicException("boom"))})()
    try:
        return adapter.drive(steps())
    finally:
        adapter.load = real


check(panics() == "darkbsp: the build panicked: boom", f"a panic of the core is an Exception in the steps: {panics()}")
result, path, calls = ladder("cube_opaque", [lambda rep: rep.update(ok=False, errors=[
    {"code": "NODE_BUDGET", "polys": [], "msg": "70000/65535 bytes"}]), relaxed(2)])
check(result == {"FINISHED"} and calls == [{}, STEP2], f"NODE_BUDGET: retried {calls}")
result, path, calls = ladder("mixed", [over, over, over_echo, relaxed(4)], bsp_strategy="greedy",
                             bsp_mode="partial", bsp_free_planes=True, bsp_sweep_planes=1, bsp_effort="custom",
                             bsp_work_millions=3)
kept = ladder.kept
strict = [k[:5] + ([p for p in k[5] if p[0] != "graze"],) for k in kept]
check(result == {"FINISHED"} and calls == [{}, MAXG, STEP2, STEP3] and ladder.work == [3_000_000, 0, 3_000_000, 3_000_000]
      and strict[0] == strict[2] == strict[3] and strict[1][:2] + strict[1][3:] == strict[0][:2] + strict[0][3:]
      and kept[0][0] == "greedy" and "partial" in kept[0][1].lower()
      and kept[0][5] == [("free_planes", 1.0), ("sweep_planes", 1.0)],
      f"other options kept on every step: {calls} {ladder.work} {kept}")
check(ladder.progress == [1.0] * 4, f"every build prints its progress: {ladder.progress}")
check(any(ln == "allowed overhang: even 5 % of the model's size did not fit; the relaxed order is used without overhang"
          for ln in report()["lines"]), f"5 % did not fit, said so: {report()['lines']}")
# Search effort: Fast is greedy, the others auto with their work limit; Normal by default
for effort, want in [(None, ("auto", 250_000_000)), ("fast", ("greedy", 0)),
                     ("thorough", ("auto", 700_000_000)), ("maximum", ("auto", 5_000_000_000))]:
    _, _, calls = ladder("cube_opaque", [], bsp_strategy="auto", **({"bsp_effort": effort} if effort else {}))
    portfolio = {"portfolio": 1.0} if effort in ("thorough", "maximum") else {}
    check([k[0] for k in ladder.kept] == [want[0]] and (want[1] == 0 or ladder.kept[0][2] == want[1])
          and calls == [portfolio],
          f"Search effort {effort or 'default'}: {want}, {portfolio}, got {calls} {ladder.kept}")
    check(ladder.planes == [(1.0, 1.0)], f"free split planes and sweep planes 1 by default: {ladder.planes}")
result, path, calls = ladder("cube_opaque", [over, relaxed()])
check(result == {"FINISHED"} and "an unknown number of face pairs" in report()["relaxed"],
      f"no ORDER_RELAXED warning: pairs unknown: {report()['relaxed']}")
result, path, calls = ladder("cube_opaque", [over, relaxed(5, echo=False)])
check(result == {"FINISHED"} and "did not confirm" in report()["relaxed"],
      f"no cut_rule echo: not confirmed: {report()['relaxed']}")
result, path, calls = ladder("cube_opaque", [], [export_bin.writer.BudgetError("over budget: node bytes")])
check(result == {"FINISHED"} and calls == [{}, STEP2], f"encoder over a limit: retried {calls}")
result, path, calls = ladder("cube_opaque", [], [export_bin.writer.BinLimitError("ubyte format requires 0 <= number <= 255")])
check("CANCELLED" in result and calls == [{}], f"encoder field overflow (not a budget): not retried {calls}")
result, path, calls = ladder("cube_opaque", [None, relaxed(), relaxed()],
                             [export_bin.writer.BudgetError("over budget: node bytes")] * 3)
check("CANCELLED" in result and not os.path.exists(path) and calls == [{}, STEP2, STEP3]
      and any("node bytes). Nothing written" in r and "did not fit either" in r for r in result)
      and any(ln.startswith("error: WRITER") for ln in report()["lines"]),
      f"encoder over a limit on every step: cancelled {result}")
result, path, calls = ladder("cube_opaque", [], [export_bin.bsp_adapter.bsp_encode.EncodeError("bad node")])
check("CANCELLED" in result and calls == [{}], f"encoder inconsistency: not retried {calls}")
for codes in (["DEGENERATE"], ["PGON_BUDGET", "NON_FINITE"]):  # a size error among others too
    def fail(rep, codes=codes):
        rep.update(ok=False, errors=[{"code": c, "polys": [0], "msg": ""} for c in codes])
    result, path, calls = ladder("cube_opaque", [fail])
    check("CANCELLED" in result and calls == [{}] and report()["relaxed"] is None
          and not any("Relaxed order" in ln for ln in report()["lines"]), f"{codes}: not retried {calls}")
(obj,) = load_model.build_scene(os.path.join(cases.MODELS_DIR, "cube_opaque.json"))
obj.data.vertices[0].co *= 0.7  # non-planar: repair first, then the ladder on the repaired copy
result, path, calls = ladder("cube_opaque", [None, over, relaxed(1)], setup=False)
check(result == {"FINISHED"} and calls == [{}, {}, STEP2]
      and any(c == "REPAIRED" for c, _ in report()["items"]) and "1 face pairs" in report()["relaxed"],
      f"repair, then relaxed: REPAIRED kept {calls} {report()['items']}")
export("cube_opaque")
check(report()["relaxed"] is None, "next export: relaxed warning reset")

# 1d2. "Allowed overhang" (params.graze): the option in percent, the core takes a share
def overhang_messages():
    return [m for m in report()["messages"] if "llowed overhang" in m["text"]]


result, path, calls = ladder("cube_opaque", [], bsp_strategy="greedy")
check(result == {"FINISHED"} and calls == [{}] and not overhang_messages()
      and not any("overhang" in ln for ln in report()["lines"]),
      f"a model that fits gets no overhang: {calls} {report()['lines']}")
result, path, calls = ladder("cube_opaque", [], bsp_strategy="greedy", bsp_graze=0.5)
msgs = overhang_messages()
check(result == {"FINISHED"} and calls == [{"graze": 0.005}] and len(msgs) == 1 and msgs[0]["level"] == "INFO"
      and "no larger than a square of 0.5 % of the model's size (" in msgs[0]["text"]
      and "info: " + msgs[0]["text"] in report()["lines"],
      f"Allowed overhang 0.5 %: graze 0.005, named in the report: {calls} {msgs}")
# too big: 5 % fits, then bisection down to the user's value, then the user's effort
result, path, calls = ladder("cube_opaque", [over], bsp_strategy="greedy", bsp_graze=1.0)
shares, msgs = [c.get("graze") for c in calls], overhang_messages()
check(result == {"FINISHED"} and len(calls) == 9 and shares[:2] == [0.01, 0.05] and min(shares[2:]) > 0.01
      and shares[2:8] == sorted(shares[2:8], reverse=True) and shares[8] == shares[7]
      and ladder.work[1:8] == [0] * 7 and ladder.work[8] == ladder.work[0],
      f"the user's value is the lower end: {shares} {ladder.work}")
check(len(msgs) == 1 and msgs[0]["text"].startswith("The model only fits with an allowed overhang: a face was not cut")
      and f"a square of {shares[8] * 100:.3g} % of" in msgs[0]["text"] and report()["relaxed"] is None
      and any(ln.startswith("faces: ") for ln in report()["lines"]), f"raised overhang named: {msgs}")
result, path, calls = ladder("cube_opaque", [over], bsp_strategy="greedy", bsp_graze=5.0)
check(result == {"FINISHED"} and calls == [MAXG, STEP2], f"at the option's maximum: no search, relaxed: {calls}")
own = {"bsp_strategy": "auto", "bsp_effort": "custom", "bsp_work_millions": 3}  # an effort that is not raised
result, path, calls = ladder("cube_opaque", [over, over], **own)
check(result == {"FINISHED"} and calls == [{}, MAXG, STEP2] and ladder.work[1] == 0
      and (report()["relaxed"] or "").startswith("Order relaxed") and not overhang_messages(),
      f"nothing fits at 5 %: the relaxed steps as before, without overhang: {calls} {ladder.work}")
# the builds with the user's effort fail (three: the two smallest shares are both the lower end): the tree without search is written
for what, fail in (("over", over), ("raising", lambda rep: (_ for _ in ()).throw(RuntimeError("boom")))):
    result, path, calls = ladder("cube_opaque", [over] + [None] * 7 + [fail] * 3, **own)
    shares = [c.get("graze") for c in calls]
    check(result == {"FINISHED"} and os.path.exists(path) and ladder.work[1:8] == [0] * 7
          and ladder.work[8:] == [ladder.work[0]] * (3 if what == "over" else 1)
          and f"a square of {min(shares[1:8]) * 100:.3g} % of" in overhang_messages()[0]["text"],
          f"user effort {what}: the fitting tree without search is kept: {result} {shares} {ladder.work}")
# no bisection step fits: the user's effort at 0.76 of the limit
result, path, calls = ladder("cube_opaque", [over, None] + [over] * 6, **own)
check(result == {"FINISHED"} and len(calls) == 9 and abs(calls[8]["graze"] - 0.76 * 0.05) < 1e-12,
      f"user effort at 0.76 of the limit found: {[c.get('graze') for c in calls]}")
# 0.76 of it is too little: the next larger share that fits, not the limit itself
result, path, calls = ladder("cube_opaque", [over, None] + [over] * 7, **own)
check(result == {"FINISHED"} and len(calls) == 10 and abs(calls[9]["graze"] - 0.84 * 0.05) < 1e-12,
      f"then 0.84 of it: {[c.get('graze') for c in calls]}")
# Maximum searches the exact order with its own work limit, the overhang builds with Thorough's
result, path, calls = ladder("cube_opaque", [over], bsp_strategy="auto", bsp_effort="maximum")
check(result == {"FINISHED"} and ladder.work[0] == 5_000_000_000 and ladder.work[8:] == [700_000_000],
      f"Maximum, too big: {ladder.work}")
# Normal goes on as Thorough: first the exact order, then the overhang
RAISED = "search effort: raised to Thorough, the model did not fit in exact order with Normal"
result, path, calls = ladder("cube_opaque", [over], bsp_strategy="auto")
check(result == {"FINISHED"} and calls == [{}, {"portfolio": 1.0}] and ladder.work == [250_000_000, 700_000_000]
      and RAISED in report()["lines"] and not overhang_messages(),
      f"Normal, too big: Thorough fits in exact order: {calls} {ladder.work} {report()['lines']}")
result, path, calls = ladder("cube_opaque", [over, over], bsp_strategy="auto")
check(result == {"FINISHED"} and len(calls) == 10 and all(c.get("portfolio") == 1.0 for c in calls[1:])
      and calls[2]["graze"] == 0.05 and ladder.work[2:] == [0] * 7 + [700_000_000] and RAISED in report()["lines"],
      f"Normal, too big for Thorough too: the overhang builds search as Thorough: {calls} {ladder.work}")
result, path, calls = ladder("cube_opaque", [over] * 14, bsp_strategy="auto", bsp_graze=0.001)
check(len(calls) <= adapter.most_builds("auto", 0.00001), f"no more builds than announced: {len(calls)}")
check(adapter.most_builds("auto") == 16 and adapter.most_builds("auto", work_limit=3) == 15
      and adapter.most_builds("auto", work_limit=700_000_000, portfolio=True) == 15, "most builds, with and without the raise")


def far_over(rep):
    over(rep)
    rep["search"] = dict(rep.get("search") or {}, out_of_reach=True)


result, path, calls = ladder("cube_opaque", [far_over], bsp_strategy="auto")
check(calls[:2] == [{}, {"portfolio": 1.0, "graze": 0.05}], f"out of reach of any search: no second exact build: {calls}")
result, path, calls = ladder("cube_opaque", [], bsp_strategy="auto")
check(calls == [{}] and RAISED not in report()["lines"], f"a model that fits stays at Normal: {calls}")
# the order by what is seen, tried by itself (which one is taken: test_fallback.py)


def rated(wrong):
    def edit(rep):
        if rep.get("rating"):
            rep["rating"] = {"wrong": wrong, "worst": 9.0}
    return edit


def seen_wrong(wrong):
    return lambda rep: rep.update(visible=dict(rep["visible"], wrong=wrong, worst=9.0))


def seen_messages():
    return [m["text"] for m in report()["messages"] if "order by what is seen" in m["text"]]


tight = [over, over, rated(3.0)] + [over] * 6  # only 5 % fits
result, path, calls = ladder("cube_opaque", tight, seen=seen_wrong(1.0), bsp_strategy="auto")
check(result == {"FINISHED"} and os.path.exists(path) and ladder.seen == [9] and len(calls) == 9 and not overhang_messages()[1:]
      and "it would be about 3.0 %" in seen_messages()[0], f"far less wrong: taken without the long search: {calls} {report()['messages']}")
result, path, calls = ladder("cube_opaque", tight + [rated(3.0)], seen=seen_wrong(2.5), bsp_strategy="auto")
check(result == {"FINISHED"} and ladder.seen == [9] and len(calls) == 10
      and "the order by what is seen would show 2.5 and 9.0 %" in seen_messages()[0], f"hardly less wrong: the overhang stays: {calls} {report()['messages']}")
result, path, calls = ladder("cube_opaque", [over, over], seen=seen_wrong(2.0), **own)
check(result == {"FINISHED"} and calls == [{}, MAXG] and ladder.seen == [2] and report()["relaxed"] is None
      and "also not with an allowed overhang" in seen_messages()[0], f"no overhang fits: before the relaxed order: {calls}")
# report texts and counting
grazed = {"built": True, "overhang": {"share": 0.01, "units": 0.25}, "overhang_raised": True,
          "warnings": [{"code": "ORDER_GRAZED", "pairs": 4, "polys": [2, 3], "msg": "x"}]}
msgs = adapter.messages(grazed)
check(msgs == [{"level": "WARNING", "polys": [2, 3], "button": "Select these faces (2)", "text":
                "The model only fits with an allowed overhang: a face was not cut if its piece across a split"
                " plane is no larger than a square of 1 % of the model's size (0.25 units) a side; such pieces may be drawn in the wrong order."
                " Fewer faces give a clean result, Search effort Thorough often a smaller overhang. If parts run into"
                " each other, Expert options > Leave out hidden faces may save enough"}], f"overhang message: {msgs}")
grazed["warnings"] = []
check(adapter.messages(grazed)[0]["level"] == "INFO" and "found no face" in adapter.messages(grazed)[0]["text"],
      "an overhang without a wrong pair is no warning")
big = {**grazed, "warnings": [{"code": "ORDER_GRAZED", "pairs": 4, "polys": [2], "msg": "x"}]}
texts = [adapter.messages({**big, "portfolio": True, "overhang": {"share": s, "units": 1}})[0]["text"] for s in (0.02, 0.021)]
check("easy to see" not in texts[0] and "Over 2 % the errors can be easy to see near the player" in texts[1]
      and not any("Thorough" in t for t in texts), f"stronger warning over 2 %, no Thorough hint after Thorough: {texts}")
both = {"relaxed": STEP2, "cut_rule": 1.0, "counts": {"polys_out": 10},
        "warnings": [{"code": "ORDER_RELAXED", "pairs": 0}, {"code": "ORDER_GRAZED", "pairs": 3}]}
check(not adapter.relaxed_clean(both) and adapter.relaxed_line(both).startswith(
      "Order relaxed to fit the size limit: 3 face pairs may be drawn")
      and "face pairs (3) may be drawn" in adapter.relaxed_plain(both),
      f"ORDER_GRAZED pairs count as wrong: {adapter.relaxed_line(both)}")

# 1e. end to end, real core, no report edits: DTrees (full mode, auto, near Normal) is over the
# budget in exact order and fits with an allowed overhang. The written file through order_check with
# the same limit: no broken structure, nothing across subobjects, nothing wrong beyond the limit.
t0 = time.perf_counter()
own["bsp_work_millions"] = 240  # near Normal, but not raised to Thorough: that takes three times as long
result, path, calls = ladder("dtrees_3b_lod", [], **own)
total = time.perf_counter() - t0
shares = [c.get("graze") for c in calls]
msgs = overhang_messages()
m = re.search(r"square of ([\d.]+) % of the model's size", msgs[0]["text"] if msgs else "")
share = next((s for s in shares if m and s and f"{s * 100:.3g}" == m[1]), 0)
print(f"[op] dtrees overhang: {shares}, seconds per build {[round(t, 2) for t in ladder.seconds]}, total {total:.2f}")
check(result == {"FINISHED"} and shares[:2] == [None, 0.05] and 0 < share < 0.05 and report()["relaxed"] is None
      and not any("cut_rule" in c for c in calls) and ladder.work[1:8] == [0] * 7
      and msgs[0]["polys"] and "may be drawn in the wrong order" in msgs[0]["text"],
      f"dtrees_3b_lod fits with an overhang: {result} {shares} {msgs and msgs[0]['text']}")
# full mode is 2.6 times over the polygon budget: that build is not searched
check(ladder.reach[0] == (1.5, True), f"dtrees search skipped where out of reach: {ladder.reach}")
ORDER_CHECK = os.path.join(REPO, "tools", "order_check", "target", "release",
                           "order_check.exe" if os.name == "nt" else "order_check")


def check_order(path, *args):
    sys.path.insert(0, os.path.join(REPO, "tools", "order_check"))
    import bin2json
    with open(path, "rb") as f:
        model = bin2json.convert(f.read())
    with open(path + ".json", "w", encoding="utf-8") as f:
        json.dump(model, f)
    p = subprocess.run([ORDER_CHECK, path + ".json", *args], capture_output=True, text=True)
    line = next((ln for ln in p.stdout.splitlines() if " : hard " in ln), "")
    return p.returncode, line, dict(re.findall(r"(hard|structure|across subobjects|wrong pairs) (\d+)", line))


if share and os.path.exists(ORDER_CHECK):
    code, line, got = check_order(path, "--graze", repr(share))
    check(code == 0 and got.get("hard") == got.get("structure") == got.get("across subobjects") == "0",
          f"dtrees order_check --graze {share}: {line.strip()}")
    code, line, got = check_order(path)
    check(code == 1 and got.get("structure") == "0", f"dtrees order_check without the limit: {line.strip()}")
# the relaxed order end to end, DTrees with the overhang build reported as over: its wrong-pair count in
# the file is the report's
result, path, calls = ladder("dtrees_3b_lod", [None, over], **own)
m = re.search(r"Order relaxed to fit the size limit: (\d+) face pairs may be drawn in the wrong order"
              r" \(cut rule: crossing only, min part 0 %\)", report()["relaxed"] or "")
check(result == {"FINISHED"} and calls == [{}, MAXG, STEP2] and m and os.path.exists(path),
      f"dtrees_3b_lod fits at min part 0 %: {result} {calls} {report()['relaxed']}")
check(ladder.reach == [(1.5, True), (1.5, False), (1.5, False)], f"dtrees relaxed builds searched: {ladder.reach}")
band = [ln for ln in report()["lines"] if "EPSILON_BAND" in ln]
check(band and "Not quite flat faces > Better order" in band[0] and "Planarity tolerance" in band[0],
      f"dtrees EPSILON_BAND names both levers: {band}")
if m and os.path.exists(ORDER_CHECK):
    code, line, got = check_order(path)
    # exit 1: faces left whole across split planes count as hard violations (expected here)
    check(code == 1 and "painter" in line and got.get("structure") == "0"
          and got.get("across subobjects") == "0" and got.get("wrong pairs") == m.group(1),
          f"dtrees order_check: wrong pairs = report pairs {m.group(1)}: {line.strip()}")
else:
    print("[op] SKIP dtrees order_check (not built: cargo build --release in tools/order_check)")

# 1f. joint numbers from the names: two parts may share one (they move together, e.g. a crane);
# a moving part without a number gets 0, the root keeps -1. Written as such, not renumbered.
objs = {o.name: o for o in load_model.build_scene(os.path.join(cases.MODELS_DIR, "subobjects.json"))}
objs["arm"].name, objs["lever"].name = "@s03arm", "@s03lever"
ir, msg = export_bin.extract_ir(cases.options("none"))
joints = {s["name"]: s["joint"] for s in ir["subobjects"]} if ir else msg
path = os.path.join(out_dir, "joints.bin")
result = bpy.ops.export_scene.dark_bin(filepath=path, **cases.options("none"))
with open(path, "rb") as f:
    parms = [s["parm"] for s in export_bin.binreader.read_bin(f.read())["subobjects"]]
check(joints == {"base": -1, "@s03arm": 3, "arma": 0, "armb": 0, "door": 0, "knob": 0, "@s03lever": 3}
      and result == {"FINISHED"} and parms == [s["joint"] for s in ir["subobjects"]],
      f"joints: shared number 3 kept, unnumbered parts 0, root -1: {joints}, file {parms}")
# the importer's dark_joint property wins over the name (and over the default 0)
objs["arm"]["dark_joint"], objs["door"]["dark_joint"] = 7, 5  # arm is @s03arm now
ir, msg = export_bin.extract_ir(cases.options("none"))
joints = {s["name"]: s["joint"] for s in ir["subobjects"]} if ir else msg
check(joints == {"base": -1, "@s03arm": 7, "arma": 0, "armb": 0, "door": 5, "knob": 0, "@s03lever": 3},
      f"joints: dark_joint property wins over the name: {joints}")

# 2. legacy sort still reports
by_name["cube_opaque"][0]()
bpy.ops.export_scene.dark_bin(filepath=os.path.join(out_dir, "legacy.bin"), **cases.options("vgs"))
check(report()["lines"][0].startswith("backend: none (legacy sort)"), f"legacy report: {report()['lines']}")

# 3. over budget: refused, numbers reported
result, path = export("big_over_total")
check("CANCELLED" in result and not os.path.exists(path)  # over before any cut: no relaxed retry
      and any("no cut rule can help (relaxed order not tried)" in ln for ln in report()["lines"]),
      f"big_over_total refused, over before any cut, no retry ({result})")
check(any("polygon bytes: 65564 / 65535  OVER" in ln for ln in report()["lines"]),
      f"big_over_total report: {report()['lines'][:3]}")


# 4. non-planar faces: repair on (default) and off; select by polygon id
def bent_cube():
    (obj,) = load_model.build_scene(os.path.join(cases.MODELS_DIR, "cube_opaque.json"))
    obj.data.vertices[0].co *= 0.7  # off the plane of all three of its faces
    bent = sorted(p.index for p in obj.data.polygons if 0 in p.vertices)
    return obj, bent


# real model: DTrees has quads up to 0.008 off-plane, within the default planar_tol (core.md 8.1)
result, path = export("dtrees_3b_lod")
s = report()
check(result == {"FINISHED"} and any(c == "OFF_PLANE" for c, _ in s["items"])
      and any(ln.startswith("largest face warp") for ln in s["lines"]),
      f"dtrees_3b_lod: warped faces kept, OFF_PLANE and warp shown: {s['lines'][4:6]}")
result, path = export("dtrees_3b_lod", bsp_planar_tol=0.0, bsp_repair=False)
check("CANCELLED" in result and any(c == "NOT_PLANAR" for c, _ in report()["items"])
      and any("raise Planarity tolerance" in ln for ln in report()["lines"]),
      "dtrees_3b_lod, planar_tol 0, no repair: refused with NOT_PLANAR and the hint")

by_name["bent_cube"] = (bent_cube, {})
obj, bent = bent_cube()
n_faces = len(obj.data.polygons)
result, path = export("bent_cube", setup=False)
s = report()
check(result == {"FINISHED"}, f"bent cube with repair: {result}")
check(any(c == "REPAIRED" and len(p) == 2 * len(bent) for c, p in s["items"]),
      f"bent cube: {len(bent)} faces triangulated, report items {s['items']}")
check(len(obj.data.polygons) == n_faces, "bent cube: the scene mesh is not changed")
check(f"faces: {n_faces + len(bent)}" in "\n".join(s["lines"]), "bent cube: face count after repair")

result, path = export("bent_cube", setup=False, bsp_repair=False)
s = report()
ids = [p for c, p in s["items"] if c == "NOT_PLANAR"]
check("CANCELLED" in result and ids and sorted(ids[0]) == bent, f"bent cube, no repair: refused, NOT_PLANAR {ids}")
msgs = [m for m in s["messages"] if m["polys"] == ids[0]]
check(any(f"{len(bent)} faces are not flat. Nothing written. Turn on Expert options > Repair bad faces" in r
          for r in result) and s["result"][0] == "ERROR"
      and msgs and msgs[0]["button"] == f"Select faces that are not flat ({len(bent)})",
      f"bent cube, no repair: plain message and its button {result} {msgs}")
bpy.ops.dark_bin.select_polys(ids=",".join(map(str, ids[0])))
bm = bmesh.from_edit_mesh(obj.data)
selected = sorted(f.index for f in bm.faces if f.select)
bpy.ops.object.mode_set(mode="OBJECT")
check(selected == bent, f"select_polys selects faces {selected}")
for coll in list(obj.users_collection):  # outside the view layer (export filter "all"): refused, no error
    coll.objects.unlink(obj)
try:
    sel = bpy.ops.dark_bin.select_polys(ids=",".join(map(str, ids[0])))
except RuntimeError as e:  # a WARNING report does not raise; an exception would
    sel = {"RAISED", str(e).splitlines()[0]}
check(sel == {"CANCELLED"}, f"select_polys on an object outside the view layer: cancelled ({sel})")
bpy.context.scene.collection.objects.link(obj)
# a hidden object cannot enter edit mode: left out, no error
obj.hide_set(True)
try:
    sel = bpy.ops.dark_bin.select_polys(ids=",".join(map(str, ids[0])))
except RuntimeError as e:
    sel = {"RAISED", str(e).splitlines()[0]}
check(sel == {"CANCELLED"}, f"select_polys on a hidden object: cancelled ({sel})")
obj.hide_set(False)
second = bpy.data.objects.new("second", obj.data.copy())
bpy.context.scene.collection.objects.link(second)
second.hide_set(True)
keep_ids = report()["face_ids"]
report()["face_ids"] = [(obj.name, 0), (second.name, 0)]
try:
    sel = bpy.ops.dark_bin.select_polys(ids="0,1")
except RuntimeError as e:
    sel = {"RAISED", str(e).splitlines()[0]}
check(sel == {"FINISHED"}, f"select_polys on a visible and a hidden object: the visible one ({sel})")
if bpy.context.object.mode != 'OBJECT':
    bpy.ops.object.mode_set(mode="OBJECT")
report()["face_ids"] = keep_ids

# planar but concave L-shaped hexagon: NOT_CONVEX, repaired into 4 triangles
def concave():
    load_model.clear_scene()
    me = bpy.data.meshes.new("L")
    me.from_pydata([(0, 0, 0), (2, 0, 0), (2, 1, 0), (1, 1, 0), (1, 2, 0), (0, 2, 0)], [],
                   [(0, 1, 2, 3, 4, 5)])
    me.materials.append(bpy.data.materials.new("plain"))  # a model without any material is refused
    bpy.context.collection.objects.link(bpy.data.objects.new("L", me))


by_name["concave"] = (concave, {})
result, path = export("concave")
check(result == {"FINISHED"} and any(c == "REPAIRED" and len(p) == 4 for c, p in report()["items"]),
      f"concave hexagon repaired into 4 triangles: {report()['items']}")
result, path = export("concave", bsp_repair=False)
check("CANCELLED" in result and ("NOT_CONVEX", [0]) in report()["items"],
      f"concave hexagon, no repair: NOT_CONVEX {report()['items']}")

# a disc with 128 corners crashes DromEd: over 64 it is triangulated, 64 stay whole
def disc(n):
    def setup():
        load_model.clear_scene()
        me = bpy.data.meshes.new("disc")
        me.from_pydata([(math.cos(math.tau * k / n), math.sin(math.tau * k / n), 0) for k in range(n)], [], [range(n)])
        me.materials.append(bpy.data.materials.new("plain"))
        bpy.context.collection.objects.link(bpy.data.objects.new("disc", me))
    return setup


for n, faces in ((64, 1), (65, 63), (128, 126)):
    by_name[f"disc{n}"] = (disc(n), {})
    result, path = export(f"disc{n}")
    with open(path, "rb") as f:
        polys = export_bin.binreader.read_bin(f.read())["polygons"]
    check(result == {"FINISHED"} and len(polys) == faces and ("REPAIRED" in dict(report()["items"])) == (n > 64),
          f"disc with {n} corners: {len(polys)} faces {report()['items']}")
result, path = export("disc65", bsp_repair=False)
check("CANCELLED" in result and ("TOO_MANY_CORNERS", [0]) in report()["items"],
      f"disc with 65 corners, no repair: refused {report()['items']}")

# warped quads in child subobjects (gen2 "arm", gen3 "arma"), whose meshes are not combined with
# the root's: the repair must work there too, and the triangles must carry their own planes
def bent_children():
    objs = load_model.build_scene(os.path.join(cases.MODELS_DIR, "subobjects.json"))
    for o in objs[1:3]:
        o.data.vertices[0].co *= 0.7


by_name["bent_children"] = (bent_children, {})
result, path = export("bent_children", bsp_repair=False)
check("CANCELLED" in result and any(c == "NOT_PLANAR" for c, _ in report()["items"]),
      f"bent children, no repair: NOT_PLANAR {report()['items']}")
# strict tolerance: the triangles must carry their own planes, not the warped quad's
result, path = export("bent_children", bsp_planar_tol=0.0)
s = report()
check(result == {"FINISHED"} and any(c == "REPAIRED" for c, _ in s["items"]),
      f"bent children repaired (planar_tol 0): {result} {s['lines'][-2:]}")

# degenerate quad (two corners at one position): not repairable, refused once, selectable
def degenerate():
    load_model.clear_scene()
    me = bpy.data.meshes.new("D")
    me.from_pydata([(0, 0, 0), (1, 0, 0), (1, 1, 0), (1, 1, 0), (0, 1, 0)], [],
                   [(0, 1, 2, 3), (0, 1, 2, 4)])
    me.materials.append(bpy.data.materials.new("plain"))  # a model without any material is refused
    bpy.context.collection.objects.link(bpy.data.objects.new("D", me))


by_name["degenerate"] = (degenerate, {})
result, path = export("degenerate")
s = report()
check("CANCELLED" in result and ("DEGENERATE", [0]) in s["items"]
      and not any(c == "REPAIRED" for c, _ in s["items"])
      and any("dissolve or delete" in ln for ln in s["lines"]),
      f"degenerate face: refused without repair attempt: {s['items']}")

# warped double-sided card: report ids are IR polygons; the copy maps to the same scene face
def bent_card():
    objs = load_model.build_scene(os.path.join(cases.MODELS_DIR, "features.json"))
    objs[0].data.vertices[4].co.y = 0.3  # card (root face 1) off its plane y = 0
    return objs[0]


by_name["bent_card"] = (bent_card, {})
result, path = export("bent_card")
s = report()
check(result == {"FINISHED"} and any(c == "REPAIRED" and len(p) == 4 for c, p in s["items"])
      and "faces: 9 " in "\n".join(s["lines"]),
      f"bent DBL card repaired: 2 triangles, each copied (9 faces): {s['items']} {s['lines'][3:4]}")
result, path = export("bent_card", bsp_repair=False)
ids = [p for c, p in report()["items"] if c == "NOT_PLANAR"]
check("CANCELLED" in result and ids and sorted(ids[0]) == [1, 2],
      f"bent DBL card, no repair: NOT_PLANAR on the card and its copy {ids}")
bpy.ops.dark_bin.select_polys(ids=",".join(map(str, ids[0])))
obj = bpy.context.view_layer.objects.active
bm = bmesh.from_edit_mesh(obj.data)
selected = sorted(f.index for f in bm.faces if f.select)
bpy.ops.object.mode_set(mode="OBJECT")
check(selected == [1], f"select_polys with a repeated id selects face {selected}")

# material sources (export_bin.material_ir): emission and alpha paths the features model lacks
def material(name, principled=True):
    m = bpy.data.materials.new(name)
    if m.node_tree is None:
        m.use_nodes = True
    if not principled:
        m.node_tree.nodes.remove(m.node_tree.nodes["Principled BSDF"])
    return m


def mat_ir(m, **overrides):
    return export_bin.material_ir(m, cases.options("none", overrides))


def close(a, b):
    return abs(a - b) < 1e-6


load_model.clear_scene()
m = material("linked_strength")  # Emission -> Shader to RGB -> Emission Color (the WIP importer)
nodes, links = m.node_tree.nodes, m.node_tree.links
em, rgb = nodes.new("ShaderNodeEmission"), nodes.new("ShaderNodeShaderToRGB")
em.inputs["Strength"].default_value = 0.7
links.new(em.outputs[0], rgb.inputs["Shader"])
links.new(rgb.outputs["Color"], nodes["Principled BSDF"].inputs["Emission Color"])
ir = mat_ir(m)
check(close(ir["emission"], 0.7) and ir["alpha"] == 1.0, f"linked Emission via Shader to RGB: {ir}")

m = material("linked_texture")  # a colour linked: strength from the Emission Strength socket
nodes = m.node_tree.nodes
m.node_tree.links.new(nodes.new("ShaderNodeTexImage").outputs["Color"],
                      nodes["Principled BSDF"].inputs["Emission Color"])
nodes["Principled BSDF"].inputs["Emission Strength"].default_value = 0.3
check(close(mat_ir(m)["emission"], 0.3), f"linked texture: Emission Strength {mat_ir(m)}")

m = material("emission_shader", principled=False)  # other shader on the output: custom props
nodes = m.node_tree.nodes
m.node_tree.links.new(nodes.new("ShaderNodeEmission").outputs[0],
                      m.node_tree.get_output_node("ALL").inputs["Surface"])
m["TRANSP"], m["ILLUM"], m["DBL"], m["bright"] = 0.5, 0.25, 0, 1
ir = mat_ir(m)
check(ir == {"name": "emission_shader", "alpha": 0.5, "emission": 0.25, "transparent": True,
             "bright": True}, f"Emission shader on the output: TRANSP / ILLUM, DBL 0 off: {ir}")
for value, alpha in ((0, 0.0), (0.3, 0.3), (1, 1.0), (2, 0.02), (30, 0.3), (99, 0.99), (100, 1.0)):  # over 1: BSP.exe's scale
    m["TRANSP"] = value
    ir = mat_ir(m)
    check(close(ir["alpha"], alpha) and ir["transparent"] == (0 < alpha < 1), f"TRANSP {value}: alpha {alpha}: {ir}")
m["TRANSP"] = 0.5
ir = mat_ir(m, custom_props=False, bright_faces=False)
check(ir["alpha"] == 1.0 and ir["emission"] == 0.0 and "bright" not in ir,
      f"custom_props / bright_faces off: {ir}")

# a material name as texture name: without the number Blender adds to a copy, but only behind an
# image extension
for principled in (True, False):
    for name, want in (("wood.gif", "wood.gif"), ("wood.gif.001", "wood.gif"), ("Wood.PNG.1000", "Wood.PNG"),
                       ("wood.001", "wood.001"), ("wood.old.001", "wood.old.001"), ("a.gif.b", "a.gif.b")):
        m = material(name, principled)
        got = [mat_ir(m, node_texture=n)["name"] for n in (True, False)]
        check(m.name == name and got == [want] * 2, f"material {name}, Principled {principled}: texture name {got}")
        bpy.data.materials.remove(m)

# the same for image names; two different pictures of one name: a warning, and the user can fix it
def image_material(name, img):
    m = material(name)
    tex = m.node_tree.nodes.new("ShaderNodeTexImage")
    tex.image = img
    m.node_tree.links.new(tex.outputs["Color"], m.node_tree.nodes["Principled BSDF"].inputs["Base Color"])
    return m


def two_images():
    load_model.clear_scene()
    for img in list(bpy.data.images):
        bpy.data.images.remove(img)
    me = bpy.data.meshes.new("T")
    me.from_pydata([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (2, 0, 0), (2, 1, 0)], [],
                   [(0, 1, 2, 3), (1, 4, 5, 2)])
    for i, name in enumerate(("left.png", "right.png")):
        img = bpy.data.images.new("wood.gif", 4, 4)
        img.source, img.filepath = "FILE", os.path.join(out_dir, name)
        me.materials.append(image_material(name, img))
        me.polygons[i].material_index = i
    bpy.context.collection.objects.link(bpy.data.objects.new("T", me))


by_name["two_images"] = (two_images, {})


def game_has(*textures):
    """Puts these textures beside the exported files, as a mission folder that has them: no missing texture."""
    os.makedirs(os.path.join(out_dir, "txt16"), exist_ok=True)
    for name in textures:
        with open(os.path.join(out_dir, "txt16", name + ".png"), "wb") as f:
            f.write(b"there")


def names_written(**props):
    """(texture names in the file, warnings about them), the same with and without the tree."""
    got = []
    for sorting in ("tree", "none"):
        path = os.path.join(out_dir, "two_images.bin")
        bpy.ops.export_scene.dark_bin(filepath=path, **dict(cases.options(sorting), **props))
        with open(path, "rb") as f:
            m = export_bin.binreader.read_bin(f.read())
        got.append(([bytes(r[0]).split(b"\0")[0].decode() for r in m["materials"]],
                    [ln for ln in report()["lines"] if ln.startswith("warning: ") and "wood.gif" in ln]))
    check(got[0] == got[1], f"texture names, tree and no sort alike: {got}")
    return got[0]


two_images()
game_has("wood", "oak")
check(sorted(i.name for i in bpy.data.images) == ["wood.gif", "wood.gif.001"], "two images, the second numbered")
names, warnings = names_written()
check(names == ["wood.gif"] and len(warnings) == 1 and warnings[0].startswith("warning: ")
      and "wood.gif.001" in warnings[0], f"two pictures called wood.gif: one shared slot, one warning {names} {warnings}")
names, warnings = names_written(node_texture=False)
check(names == ["left.png", "right.png"] and not warnings, f"fix 1, own material names: {names} {warnings}")
bpy.data.images["wood.gif.001"].name = "oak.gif"
names, warnings = names_written()
check(names == ["wood.gif", "oak.gif"] and not warnings, f"fix 2, image renamed: {names} {warnings}")
bpy.data.images["oak.gif"].name = "wood.gif.001"
bpy.data.images["wood.gif.001"].filepath = bpy.data.images["wood.gif"].filepath
names, warnings = names_written()
check(names == ["wood.gif"] and not warnings, f"the same picture twice: no warning {names} {warnings}")

m = bpy.data.materials.new("no_tree")
if m.node_tree is None:  # 4.5 only; 5.x always creates a node tree
    m["ILLUM"] = 0.4
    ir = mat_ir(m)
    check(ir["alpha"] == 1.0 and close(ir["emission"], 0.4), f"material without node tree: {ir}")
else:
    print("[op] SKIP material without node tree (this Blender always creates one)")

# a face in an empty material slot: refused by every sort, not written with a material number
# that the file does not have
def empty_slot():
    load_model.clear_scene()
    me = bpy.data.meshes.new("E")
    me.from_pydata([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (2, 0, 0), (2, 1, 0)], [],
                   [(0, 1, 2, 3), (1, 4, 5, 2)])
    me.materials.append(material("wood"))
    me.materials.append(None)
    me.polygons[1].material_index = 1
    bpy.context.collection.objects.link(bpy.data.objects.new("E", me))


by_name["empty_slot"] = (empty_slot, {})
result, path = export("empty_slot")
check("CANCELLED" in result and not os.path.exists(path), f"empty material slot, tree: refused {result}")
path = os.path.join(out_dir, "empty_slot_legacy.bin")
try:
    result = bpy.ops.export_scene.dark_bin(filepath=path, **cases.options("none"))
except RuntimeError as e:  # an operator's error report
    result = {"CANCELLED", str(e).strip().splitlines()[0]}
check("CANCELLED" in result and not os.path.exists(path), f"empty material slot, no sort: refused {result}")


def plane_mesh(name, mats, face_mats):
    me = bpy.data.meshes.new(name)
    me.from_pydata([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (2, 0, 0), (2, 1, 0)], [],
                   [(0, 1, 2, 3), (1, 4, 5, 2)])
    for m in mats:
        me.materials.append(m)
    for p, i in zip(me.polygons, face_mats):
        p.material_index = i
    obj = bpy.data.objects.new(name, me)
    bpy.context.collection.objects.link(obj)
    return obj


def refused(names):
    """Export with no sort; returns (result, path)."""
    path = os.path.join(out_dir, names + ".bin")
    try:
        result = bpy.ops.export_scene.dark_bin(filepath=path, **cases.options("none"))
    except RuntimeError as e:
        result = {"CANCELLED", str(e).strip().splitlines()[0]}
    return result, path


# slots [empty, wood]: the face in the empty slot has no material, although slot number 0 exists
# in the file's material list; refused, naming the object
load_model.clear_scene()
plane_mesh("EmptyFirst", [None, material("wood2")], [0, 1])
result, path = refused("empty_first")
check("CANCELLED" in result and not os.path.exists(path) and any("EmptyFirst" in r for r in result),
      f"slots [empty, wood], face in the empty slot: refused naming the object {result}")
# an object without any slot next to one with a material: refused too
load_model.clear_scene()
plane_mesh("Wooden", [material("wood3")], [0, 0])
bare = plane_mesh("Bare", [], [0, 0])
bare.location.x = 3
result, path = refused("bare")
check("CANCELLED" in result and any("Bare" in r for r in result) and not any("Wooden" in r for r in result),
      f"object without material next to one with: refused naming it {result}")
# a material only modifier faces use (Solidify rim, material offset 1) is collected and written
load_model.clear_scene()
obj = plane_mesh("Rim", [material("stone"), material("rimwood")], [0, 0])
mod = obj.modifiers.new("solid", "SOLIDIFY")
mod.thickness, mod.material_offset_rim = 0.2, 1
ir, msg = export_bin.extract_ir(cases.options("none"))
names = [m["name"] for m in ir["materials"]] if ir else []
rim = sum(p["mat"] == names.index("rimwood") for p in ir["subobjects"][0]["polygons"]) if "rimwood" in names else 0
check(ir is not None and names == ["stone", "rimwood"] and rim == 6,
      f"Solidify rim material collected: {msg} {names}, {rim} rim faces")
result, path = refused("rim")
check(result == {"FINISHED"} and os.path.exists(path), f"Solidify rim material: written {result}")
# a scene without any material: refused like a partly missing one (the game would have no texture)
load_model.clear_scene()
plane_mesh("NoMats", [], [0, 0])
result, path = refused("no_mats")
check("CANCELLED" in result and not os.path.exists(path) and any("Faces of NoMats have no material" in r for r in result),
      f"scene without materials: refused naming the object {result}")

# 4d. "Merge faces" (merge_faces.py): off by default; flat merges what looks the same
def tri_cube():
    (obj,) = load_model.build_scene(os.path.join(cases.MODELS_DIR, "cube_opaque.json"))
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bmesh.ops.triangulate(bm, faces=bm.faces[:])
    bm.to_mesh(obj.data)
    bm.free()


def written(path):
    with open(path, "rb") as f:
        return [p["num"] for p in export_bin.binreader.read_bin(f.read())["polygons"]]


by_name["tri_cube"] = (tri_cube, {"vertex_normals": False})
prop = bpy.ops.export_scene.dark_bin.get_rna_type().properties["bsp_merge"]
check(prop.default == "OFF" and [i.identifier for i in prop.enum_items] == ["OFF", "FLAT", "FOLDED"],
      "Merge faces: Off by default")
result, path = export("tri_cube", shading="FLAT")
check(result == {"FINISHED"} and written(path) == [3] * 12 and not any("merge" in ln for ln in report()["lines"]),
      "triangulated cube, merge off: 12 triangles, no merge line")
result, path = export("tri_cube", shading="FLAT", bsp_merge="FLAT")
check(result == {"FINISHED"} and written(path) == [4] * 6, f"triangulated cube, merge flat: {written(path)}")
check("merge (flat): 12 faces with 36 corners into 6 with 24" in report()["lines"], f"merge line: {report()['lines']}")
result, path = export("tri_cube", shading="SMOOTH", bsp_merge="FLAT")
check(result == {"FINISHED"} and written(path) == [4] * 6,
      f"triangulated cube, smooth shading: the light normals change linearly over a side, it merges ({written(path)})")
# after a repair: the 4 triangles of the concave hexagon merge into convex faces; ids stay input ids
result, path = export("concave", vertex_normals=False, shading="FLAT", bsp_merge="FLAT")
s = report()
check(result == {"FINISHED"} and len(written(path)) < 4 and any(c == "REPAIRED" and len(p) == 4 for c, p in s["items"])
      and all(i < len(s["face_ids"]) for _, p in s["items"] for i in p),
      f"concave hexagon, repair then merge: {written(path)}, {s['items']}")
result, path = export("dtrees_3b_lod", bsp_strategy="greedy", bsp_merge="FLAT")
s = report()
check(result == {"FINISHED"} and any(ln.startswith("merge (flat): ") for ln in s["lines"])
      and all(i < len(s["face_ids"]) for _, p in s["items"] for i in p),
      f"dtrees_3b_lod, merge flat: {[ln for ln in s['lines'] if ln.startswith('merge')]}")

# 4d2. "Not quite flat faces" (params.warp_band, core.md 8.1): Smaller file sends nothing, so the core keeps
# its rule 1 and the default output does not change; Better order sends 0 to every strict build
# (also the merged one, with any Search effort), and the relaxed steps fall back to rule 1
props = bpy.ops.export_scene.dark_bin.get_rna_type().properties
check(props["sorting"].default == "tree" and props["bsp_mode"].default == "full"
      and [i.identifier for i in props["bsp_mode"].enum_items] == ["full", "partial"],
      "dialog defaults: Draw order Automatic (BSP tree), Mode Full (no separate 'core default')")
prop = props["bsp_warp"]
check(prop.default == "SMALL" and [i.identifier for i in prop.enum_items] == ["SMALL", "ACCURATE"],
      "Not quite flat faces: Smaller file by default")
result, path, calls = ladder("tri_cube", [], shading="FLAT", bsp_strategy="greedy")
with open(path, "rb") as f:
    small = f.read()
check(result == {"FINISHED"} and calls == [{}] and ladder.warp == [1.0],
      f"Not quite flat faces, Smaller file: no key, the core's rule 1: {calls} {ladder.warp}")
result, path, calls = ladder("tri_cube", [], shading="FLAT", bsp_strategy="greedy", bsp_warp="ACCURATE")
with open(path, "rb") as f:
    same = f.read() == small
check(result == {"FINISHED"} and calls == [{"warp_band": 0.0}] and ladder.warp == [0.0] and same,
      f"Not quite flat faces, Better order: 0 reaches the core; no warped face, same file: {calls} {ladder.warp} {same}")
for effort in ("fast", "normal"):
    result, path, calls = ladder("tri_cube", [], shading="FLAT", bsp_strategy="auto", bsp_effort=effort,
                                 bsp_merge="FLAT", bsp_warp="ACCURATE")
    check(result == {"FINISHED"} and written(path) == [4] * 6 and len(calls) == 2
          and all(c.get("warp_band") == 0.0 for c in calls) and ladder.warp == [0.0, 0.0],
          f"Not quite flat faces, Better order with Merge faces Flat, Search effort {effort}: {calls} {ladder.warp}")
result, path, calls = ladder("cube_opaque", [over, over, relaxed(7)], bsp_strategy="greedy", bsp_warp="ACCURATE")
fallback = [ln for ln in report()["lines"] if ln.startswith("not quite flat faces:")]
check(result == {"FINISHED"} and calls == [{"warp_band": 0.0}, dict(MAXG, warp_band=0.0), STEP2]
      and ladder.warp == [0.0, 0.0, 1.0]
      and fallback and "Smaller file rule" in fallback[0],
      f"Not quite flat faces, Better order, over the size limit: relaxed step with rule 1, said so: {calls} {ladder.warp} {fallback}")
result, path, calls = ladder("cube_opaque", [over, over, relaxed(7)], bsp_strategy="greedy")
check(report()["relaxed"] and not any(ln.startswith("not quite flat faces:") for ln in report()["lines"]),
      "Not quite flat faces, Smaller file, relaxed: no fallback line")



# 4e. "Merge faces", Folded: a smooth cylinder folds, a flat-shaded one does not; the file imports
def cylinder():
    load_model.clear_scene()
    bpy.ops.mesh.primitive_cylinder_add(vertices=16, radius=1.0, depth=2.0)
    obj = bpy.context.object
    obj.data.materials.append(bpy.data.materials.new("stone"))
    for p in obj.data.polygons:
        p.use_smooth = True


by_name["cylinder"] = (cylinder, {"vertex_normals": False})
result, path = export("cylinder", shading="SMOOTH", bsp_strategy="greedy")
plain = written(path)
result, path = export("cylinder", shading="SMOOTH", bsp_strategy="greedy", bsp_merge="FOLDED")
folded = written(path)
lines = report()["lines"]
check(result == {"FINISHED"} and len(plain) == 18 and len(folded) < 14 and max(folded) <= 27,
      f"cylinder, folded: {len(plain)} faces become {len(folded)} ({sorted(folded)})")
check(any(ln.startswith("fold (12 degrees): 18 faces into") for ln in lines)
      and any(ln.startswith(f"faces: {len(folded)} ") for ln in lines), f"cylinder, folded: report {lines}")
result, path = export("cylinder", shading="SMOOTH", bsp_strategy="greedy", bsp_merge="FOLDED", bsp_fold_angle=5.0)
check(result == {"FINISHED"} and written(path) == plain and "fold (5 degrees): nothing to fold" in report()["lines"],
      "cylinder, fold angle 5: nothing folds (the sides are 22.5 degrees apart)")
result, path = export("cylinder", shading="FLAT", bsp_strategy="greedy", bsp_merge="FOLDED")
check(result == {"FINISHED"} and written(path) == plain, "cylinder, flat shading: nothing folds")
result, path = export("cylinder", shading="SMOOTH", bsp_strategy="greedy", bsp_merge="FOLDED")
load_model.clear_scene()
try:
    back = bpy.ops.import_scene.dark_bin(filepath=path)
except RuntimeError as e:
    back = {"RAISED", str(e).splitlines()[0]}
faces = sorted(len(p.vertices) for o in bpy.data.objects if o.type == 'MESH' for p in o.data.polygons)
check(back == {"FINISHED"} and len(faces) == len(folded), f"the folded file imports: {back}, faces {faces}")

# 4c. the window texts: one result sentence; Nothing written per filter; warnings that do not stop the export
by_name["cube_opaque"][0]()
game_has(*(os.path.splitext(m.name)[0] for m in bpy.data.materials))
result, path = export("cube_opaque", setup=False)
check(report()["result"] == ("INFO", "Exported cube_opaque.bin: 6 faces, 0 cuts, 1 % of the size limit."),
      f"result sentence: {report()['result']}")
load_model.clear_scene()
for flt, words in (("selected", "no mesh object is selected"), ("visible", "no mesh object is visible"),
                   ("collection", "the active collection has no mesh object"), ("all", "the file has no mesh")):
    result, path = export("cube_opaque", setup=False, export_filter=flt)
    check("CANCELLED" in result and any(f"Nothing written: {words}" in r for r in result)
          and not os.path.exists(path), f"nothing to export, filter {flt}: {result}")
bpy.ops.mesh.primitive_plane_add()
plane = bpy.context.object
plane.data.uv_layers.remove(plane.data.uv_layers[0])
plane.data.materials.append(bpy.data.materials.new("a_very_long_texture"))
result, path = export("cube_opaque", setup=False, export_filter="all", node_texture=False)
texts = [m["text"] for m in report()["messages"]]
check(result == {"FINISHED"} and report()["result"][0] == "WARNING" and report()["result"][1].endswith(", 3 warnings.")
      and f"{plane.name} has no UV map: its texture will not show correctly. Unwrap it (Edit Mode > U)" in texts
      and any(t.startswith("Texture name too long: a_very_long_texture was cut to a_very_long_text.") for t in texts)
      and any(t.startswith("No texture file for a_very_long_texture:") for t in texts),
      f"no UV map, long texture name: warned, written {result} {report()['result']} {texts}")

# 4c'. the check boxes of Material > Dark BIN are the custom properties DBL and bright
m = plane.data.materials[0]
check(not m.dark_dbl and not m.dark_bright and "DBL" not in m, "check boxes off by default, no property set")
plane.data.uv_layers.new()
m["DBL"] = 1.0  # an older file: the property set by hand
check(m.dark_dbl, "DBL set by hand: the check box shows it")
result, path = export("cube_opaque", setup=False, export_filter="all")
with open(path, "rb") as f:
    by_hand = f.read()
m.dark_dbl = False
check("DBL" not in m, "check box off: the property is removed")
m.dark_dbl, m.dark_bright = True, True
check(m["DBL"] == 1 and m["bright"] == 1, f"check boxes on: DBL and bright set {dict(m.items())}")
del m["bright"]
result2, path = export("cube_opaque", setup=False, export_filter="all")
with open(path, "rb") as f:
    by_box = f.read()
check(result == result2 == {"FINISHED"} and by_hand == by_box, "Double-sided by check box: the same file as DBL by hand")
del m["DBL"]

# 4d. Edit Mode: changes not yet in the mesh (a vertex and the UVs moved) are exported, as after leaving it
load_model.clear_scene()
bpy.ops.mesh.primitive_cube_add()
cube = bpy.context.object
cube.data.materials.append(bpy.data.materials.new("box"))
result, path = export("cube_opaque", setup=False, export_filter="all")
with open(path, "rb") as f:
    before = f.read()
bpy.ops.object.mode_set(mode="EDIT")
bm = bmesh.from_edit_mesh(cube.data)
bm.verts.ensure_lookup_table()
bm.verts[0].co.x += 0.5
uv = bm.loops.layers.uv.active
for face in bm.faces:
    for loop in face.loops:
        loop[uv].uv.x += 0.25
bmesh.update_edit_mesh(cube.data)
result, path = export("cube_opaque", setup=False, export_filter="all")
with open(path, "rb") as f:
    in_edit = f.read()
bpy.ops.object.mode_set(mode="OBJECT")
result2, path = export("cube_opaque", setup=False, export_filter="all")
with open(path, "rb") as f:
    after = f.read()
check(result == result2 == {"FINISHED"} and in_edit == after != before,
      f"Edit Mode: the moved vertex and UVs are exported, the same bytes as in Object Mode {result} {result2}")

# 4e. Expert options: the ones that differ from their defaults, shown while the box is closed
rna = bpy.ops.export_scene.dark_bin.get_rna_type()
defaults = {p: rna.properties[p].default for p in dark_bin.EXPERT}


class Op:
    class properties:
        bl_rna = rna


op = Op()
op.__dict__.update(defaults)
check(dark_bin.expert_changed(op) == [], f"expert options at their defaults: nothing changed {dark_bin.expert_changed(op)}")
op.bsp_mode, op.bsp_repair, op.bsp_planar_tol = "partial", False, defaults["bsp_planar_tol"] + 0.01
check(dark_bin.expert_changed(op) == ["Faces to sort: Only see-through faces", "Repair bad faces: off",
                                      f"Planarity tolerance: {op.bsp_planar_tol:g}"],
      f"expert options changed: listed {dark_bin.expert_changed(op)}")

# 5. darkbsp missing: clean refusal
saved = sys.modules.get("darkbsp")
sys.modules["darkbsp"] = None  # import darkbsp -> ImportError
result, path = export("cube_opaque")
sys.modules["darkbsp"] = saved
check("CANCELLED" in result and "darkbsp missing" in report()["lines"][0], f"darkbsp missing: {result}")

print(f"[op] test_operator ({bpy.app.version_string}): {len(failures)} failed")
if failures:
    raise SystemExit(1)
