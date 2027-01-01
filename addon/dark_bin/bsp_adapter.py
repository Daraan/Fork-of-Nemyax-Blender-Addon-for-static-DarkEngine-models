"""The one module that talks to the `darkbsp` core (docs/design/core.md section 3). bpy-free.

The core's interface is not frozen yet; every name from it is used here and nowhere else.
`darkbsp` comes from the wheel bundled in the extension (native, falling back to its own stub)
or from the pure-Python stub wheel of a stub-only build (tools/build_zip.py). It is imported at
call time, so the add-on registers and the legacy sorts work without it.
"""

import inspect
import math
import re
import time
import traceback
from array import array
from struct import unpack

try:
    from . import bsp_encode, writer
    from .bsp_encode import poly_plane_d
except ImportError:  # plain-Python tests
    import bsp_encode
    import writer
    from bsp_encode import poly_plane_d

STRATEGIES = ("auto", "none", "greedy", "lookahead", "restarts", "baseline_old", "baseline_qbsp", "visible")
# The order by what is seen (core.md 5.6). It has no search effort and no fallbacks
VISIBLE = "visible"
# Traversal presets (core.md section 2). H0 is the core default; the own_lists variants are the
# fallbacks core.md risk 2 names. Field values beyond these are the core's business.
PRESETS = {
    "H0": {},
    "H0-before-only": {"own_lists": "before_only"},
    "H0-untrusted": {"own_lists": "untrusted"},
}
# Search effort: the core's lookahead work limit (Options.work_limit), counted, so the same
# model gives the same file on any PC. "fast" is plain greedy. Whole exports of dtrees_3b_lod
# (2026-12-29, allowed overhang included): fast 9 s (1.56 %), normal without the raise 19 s
# (0.73 %), thorough and maximum 41 s (0.73 %), up to three times that on a busy PC. The small
# models finish their whole search far under normal. Tuned on DTrees alone.
EFFORTS = {"fast": 0, "normal": 250_000_000, "thorough": 700_000_000, "maximum": 5_000_000_000}
DEFAULT_EFFORT = "normal"
# params.portfolio (core.md 5.3): five different searches side by side, each with the whole work
# limit; the best tree is kept
PORTFOLIO_EFFORTS = ("thorough", "maximum")
# Normal goes on as Thorough if the model does not fit in exact order (user, 2026-12-29): less wrong
# area on 8 of 11 such models, more on one (simulated)
RAISED_EFFORT = {"work_limit": EFFORTS["thorough"], "portfolio": True}
# no search if the quick tree is over a size limit by more than this factor: the best gain
# measured is -27 %, so the export would raise the overhang anyway
SEARCH_REACH = 1.5
# Options.planar_tol (core.md 8.1): allowed warp, off-plane distance / face diameter. The core's
# test decides; the wrapper runs no planarity test of its own.
DEFAULT_PLANAR_TOL = 0.01
MAX_PLANAR_TOL = 0.1
# params.free_planes (core.md 5.3): also split on planes that are no polygon's plane and cut
# nothing. Default of the export option.
DEFAULT_FREE_PLANES = True
# params.sweep_planes: cut-free planes along 13 fixed directions (1), also along the node's face
# normals (2, slower). 0 = off; the core has no level above MAX_SWEEP_PLANES.
DEFAULT_SWEEP_PLANES = 1
MAX_SWEEP_PLANES = 2
# params.graze (core.md 8.1): a face is not cut if its piece across the split plane is no larger
# than a square with this share of its subobject's largest side. A model over the size limits gets
# the smallest share found that fits, from GRAZE_LOW (or the export option) to MAX_GRAZE:
# GRAZE_STEPS builds without search, then with search at each of GRAZE_MARGINS times the share
# found, until one fits (a searched tree usually fits with less). These use at most Thorough's work
# limit: Maximum took 3.6 times as long on skelc2 for the same file (2026-12-29).
MAX_GRAZE = 0.05  # also the export option's maximum
VISIBLE_GRAZE = 0.02  # above it the report warns more strongly; plane-choice.md 4 (user, 2026-12-29)
GRAZE_LOW = 0.0001
GRAZE_STEPS = 7
GRAZE_MARGINS = (0.76, 0.84, 0.92, 1.0)
GRAZE_STRATEGIES = ("auto", "greedy", "lookahead", "restarts")  # the others ignore graze
# Over this overhang the order by what is seen is built too, and may replace the tree. docs/dev/results.md, Automatic fallback.
SEEN_FROM = 0.01
# It must show less than this share of what the tree with the overhang shows, and its worst view must not be worse
# than that tree's (user, 2026-12-31: many small errors are less of an issue than a broken chimney). The estimate flatters it on some trees (DLeaves3b: 1.02 against 1.24 %, measured 1.48 against 1.22 %).
SEEN_BETTER = 0.7
# It is taken without the long search for a smaller overhang if it shows less than this share of what
# the quick tree shows.
SEEN_SURE = 0.5
# Automatic fallback when the tree is over the size budgets (user, 2026-12-25): retry with
# params.cut_rule 1 (cut a face only where it really crosses another one; a face lying across a
# split plane stays whole), then also min_part (no cut leaving a piece under this area share).
# export option Not quite flat faces -> params.warp_band (core.md 8.1); None leaves the core's rule 1,
# so the default output does not change
WARP_BANDS = {"SMALL": None, "ACCURATE": 0.0}
RELAXED_STEPS = ({"cut_rule": 1.0, "min_part": 0.0}, {"cut_rule": 1.0, "min_part": 0.05})
SIZE_CODES = ("PGON_BUDGET", "NODE_BUDGET")
RESULT_FIELDS = (
    "new_vertices", "new_vert_src", "new_vert_t", "new_vert_subobject",
    "poly_loop_start", "loop_vertex", "loop_corner", "poly_source", "poly_offset",
    "corner_src", "corner_t",
    "node_type", "node_offset", "node_a", "node_b", "node_plane", "node_plane_poly",
    "node_sphere", "node_list_start", "node_list", "node_before", "subobj_node")
# report error codes the wrapper repairs by triangulating the faces (core.md 3.3 "Codes")
REPAIRABLE = ("NOT_CONVEX", "NOT_PLANAR", "TOO_MANY_CORNERS")
HINTS = {
    "NOT_CONVEX": "triangulate (Repair bad faces)",
    "NOT_PLANAR": "triangulate (Repair bad faces), or raise Planarity tolerance",
    "DEGENERATE": "dissolve or delete these faces; triangulating does not help",
    "NON_FINITE": "NaN or infinite coordinates",
    "PLANE_MISMATCH": "bug in the exporter, please report it",
    # the cut pieces of these faces would overlap or leave a hole in the file
    "PIECES_MISMATCH": ("bug in the exporter, please report it; until it is fixed, triangulate"
                        " or flatten these faces by hand"),
    "TOO_MANY_CORNERS": "triangulate (Repair bad faces); the game crashes on faces with very many corners",
    "MODE_UNSUPPORTED": "partial mode needs a traversal other than H0-untrusted",
    "SOLID_OVERLAP": "they can flicker in the game: move one a little away, or sort all faces",
    "PGON_BUDGET": "too many polygon bytes: fewer or merged faces",
    "NODE_BUDGET": "too many node bytes",
    # a warning: pairs ordered only up to a face's warp
    "EPSILON_BAND": ("to reduce: Not quite flat faces > Better order, or a lower Planarity tolerance"
                     " (0 = exact; Expert options)"),
}


def load():
    """The darkbsp module, or None if it is not installed."""
    try:
        import darkbsp
    except ImportError:
        return None
    return darkbsp


def default_mode():
    bsp = load()
    return bsp.DEFAULT_MODE if bsp else "full"


def mesh_buffers(ir, flag_translucent, flag_no_cover=4, labels=None):
    """darkbsp.Mesh fields from the IR: subobjects concatenated in index order, planes = the
    values the writer writes, sphere = the node sphere the writer writes, placement and joint =
    the matrix and motion the writer writes to the subobject record (root: identity, fixed).
    labels: a list to fill with where each split plane comes from, for the report."""
    b = {k: array(t) for k, t in (("vertices", "f"), ("poly_loop_start", "I"),
                                  ("loop_vertex", "I"), ("poly_flags", "B"),
                                  ("poly_subobject", "I"), ("subobj_parent", "i"),
                                  ("subobj_sphere", "f"), ("subobj_anchor", "f"),
                                  ("poly_planes", "f"), ("subobj_basis", "f"),
                                  ("subobj_motion", "B"), ("subobj_range", "f"))}
    b["poly_loop_start"].append(0)
    split, split_of = array("f"), array("I")  # planes set by hand (writer.split_off, "split": "keep")
    labels = [] if labels is None else labels
    mats = ir["materials"]
    base = 0
    for s, sub in enumerate(ir["subobjects"]):
        vs = sub["vertices"]
        for v in vs:
            b["vertices"].extend(v)
        for p in sub["polygons"]:
            b["loop_vertex"].extend(base + i for i in p["v"])
            b["poly_loop_start"].append(len(b["loop_vertex"]))
            m = mats[p["mat"]] if p["mat"] < len(mats) else {}
            b["poly_flags"].append((flag_translucent if see_through(m) else 0) | (flag_no_cover if m.get("holes") else 0))
            b["poly_subobject"].append(s)
            b["poly_planes"].extend(list(p["normal"]) + [poly_plane_d(p, vs)])
            # a face without area has no normal; the core reports it as DEGENERATE
            if m.get("split") == "keep" and abs(math.hypot(*p["normal"]) - 1.0) <= 1e-3:
                split.extend(list(p["normal"]) + [poly_plane_d(p, vs)])
                split_of.append(s)
                labels.append("material " + m["name"])
        for plane, who in zip(sub.get("split_planes", ()), sub.get("split_from", ())):
            split.extend(plane)
            split_of.append(s)
            labels.append(who)
        b["subobj_parent"].append(-1 if sub["parent"] is None else sub["parent"])
        b["subobj_sphere"].extend(unpack("<4f", writer.encode_sphere(*writer._local_bbox(vs))))
        m = sub["matrix"]
        b["subobj_anchor"].extend([0.0] * 3 if s == 0 else [m[0][3], m[1][3], m[2][3]])
        b["subobj_basis"].extend([float(i == j) for i in range(3) for j in range(3)] if s == 0
                                 else [m[i][j] for i in range(3) for j in range(3)])
        motion = sub.get("motion") or {"type": "none", "min": 0.0, "max": 0.0}  # as writer.py
        b["subobj_motion"].append(0 if s == 0 else writer.MOTION_TYPES[motion["type"]])
        b["subobj_range"].extend([0.0, 0.0] if s == 0 else [motion["min"], motion["max"]])
        base += len(vs)
    if split_of:  # keys omitted without: default input unchanged
        b["split_planes"], b["split_subobject"] = split, split_of
    return b


def see_through(material):
    """Why faces of this material need an order in any object, or None. DromEd, NewDark 1.27, 2026-12-29:
    opacity below 1, or one texel with alpha 1 to 254."""
    return material.get("see_through") or ("opacity" if material.get("transparent") else None)


def solid_overlaps(ir):
    """Polygon ids of solid faces of two materials that overlap in one plane, facing the same way. Without
    an order between them they can flicker (mode partial)."""
    out, first = set(), 0
    for sub in ir["subobjects"]:
        planes = {}
        vs = sub["vertices"]
        size = max((max(c) - min(c) for c in zip(*vs)), default=0.0)
        for i, p in enumerate(sub["polygons"], first):
            if not see_through(ir["materials"][p["mat"]]):
                n, pts = p["normal"], [vs[v] for v in p["v"]]
                k = max(range(3), key=lambda a: abs(n[a]))
                flat = [[q[a] for a in range(3) if a != k] for q in pts]
                planes.setdefault(tuple(round(x, 3) for x in n), []).append(
                    (i, p["mat"], n, pts, flat, [f(c) for c in zip(*flat) for f in (min, max)]))
        first += len(sub["polygons"])
        for faces in planes.values():
            for x, (i, mat, n, pts, flat, box) in enumerate(faces):
                d = sum(a * b for a, b in zip(n, pts[0]))
                for j, mat2, _, pts2, flat2, box2 in faces[x + 1:]:
                    if (mat != mat2 and all(box[a] < box2[a + 1] and box2[a] < box[a + 1] for a in (0, 2))
                            and all(abs(sum(a * b for a, b in zip(n, q)) - d) <= 1e-5 * size for q in pts2)
                            and shared_area(flat, flat2) > 1e-6 * size * size):
                        out |= {i, j}
    return sorted(out)


def shared_area(p, q):
    """The area two convex polygons in a plane have in common."""
    def area(o):
        return sum(o[i - 1][0] * o[i][1] - o[i][0] * o[i - 1][1] for i in range(len(o))) / 2
    if area(q) < 0:
        q = q[::-1]
    for (x0, y0), (x1, y1) in zip([q[-1], *q], q):
        side = [(x1 - x0) * (y - y0) - (y1 - y0) * (x - x0) for x, y in p]
        out = []
        for i in range(len(p)):
            (a, b), u, v = (p[i - 1], p[i]), side[i - 1], side[i]
            if (u >= 0) != (v >= 0):
                out.append([a[k] + u / (u - v) * (b[k] - a[k]) for k in (0, 1)])
            if v >= 0:
                out.append(b)
        p = out
        if len(p) < 3:
            return 0.0
    return abs(area(p))


def drive(steps):
    """Runs a generator that yields (mesh, options) for each tree it needs, one after the other,
    and returns its value. export_run.py does the same without blocking Blender."""
    try:
        job = next(steps)
        while True:
            try:
                built = load().build(*job)
            except BaseException as error:  # raised inside the steps: a batch goes on with the next model
                if type(error).__name__ == "PanicException":  # a panic of the core is no Exception
                    error = RuntimeError(f"darkbsp: the build panicked: {error}")
                elif not isinstance(error, Exception):
                    raise
                job = steps.throw(error)
            else:
                job = steps.send(built)
    except StopIteration as e:
        return e.value


def build(ir, *args, **kw):
    """build_steps at once."""
    return drive(build_steps(ir, *args, **kw))


def fit(ir, *args, **kw):
    """fit_steps at once."""
    return drive(fit_steps(ir, *args, **kw))


def build_steps(ir, mode=None, strategy="auto", work_limit=None, preset="H0",
                planar_tol=DEFAULT_PLANAR_TOL, free_planes=False, sweep_planes=0, warp_band=None,
                portfolio=False, graze=0.0, relaxed=None, progress=False, rate=False):
    """Steps for `drive`: run darkbsp.build on the IR. Returns (result as a dict of lists, report dict).
    `relaxed`: one of RELAXED_STEPS, or None for today's cut rule. `work_limit`: the search's
    counted work (Options.work_limit), None for the core's default. `progress`: the core prints
    its search progress to the terminal (stderr); the tree does not change. `warp_band`: None
    for the core's rule for warped faces (1, smaller files), 0 to order flat faces exactly
    (WARP_BANDS); a relaxed step always uses the core's rule (on DTrees 0 made it worse).
    `portfolio`: PORTFOLIO_EFFORTS. `graze`: the allowed overhang as a share (0 = exact order);
    with it the report has "overhang": {share, units}.
    `rate`: the report gets "rating", how much of the picture shows the wrong face (0.1 to 0.3 s).
    `free_planes`, `sweep_planes`: off here as in the core; the export passes its options
    (default DEFAULT_FREE_PLANES, DEFAULT_SWEEP_PLANES). Raises ImportError if darkbsp is missing."""
    bsp = load()
    if bsp is None:
        raise ImportError("darkbsp is not installed (extension built without the core)")
    params = {"free_planes": 1.0} if free_planes else {}
    if sweep_planes:  # key omitted at 0: default output unchanged
        params["sweep_planes"] = float(sweep_planes)
    if portfolio:
        params["portfolio"] = 1.0
    if graze:
        params["graze"] = float(graze)
    if ir.get("leave_out_hidden"):
        params["hidden"] = 1.0
    # moving parts with see-through faces: not tested in DromEd, so everything is sorted (user, 2026-12-29)
    used = {p["mat"] for sub in ir["subobjects"] for p in sub["polygons"]}
    see = {ir["materials"][i]["name"]: see_through(ir["materials"][i]) for i in sorted(used) if see_through(ir["materials"][i])}
    all_anyway = mode == "partial" and len(ir["subobjects"]) > 1 and see
    if all_anyway:
        mode = "full"
    params.update(relaxed or {})  # keys omitted on the first build: default output unchanged
    if warp_band is not None and not (relaxed or {}).get("cut_rule"):
        params["warp_band"] = float(warp_band)
    if progress:
        params["progress"] = 1.0
    if rate:
        params["visible_rate"] = 1.0
    if strategy == "auto":  # no search where only relaxed order can help (core.md 5.3)
        params["search_reach"] = SEARCH_REACH
    options = bsp.Options(mode=mode or bsp.DEFAULT_MODE, strategy=strategy,
                          work_limit=bsp.DEFAULT_WORK_LIMIT if work_limit is None else int(work_limit),
                          # Blender's float32 0.1 is a little over the core's limit
                          planar_tol=min(float(planar_tol), MAX_PLANAR_TOL),
                          traversal=bsp.Traversal(name=preset, **PRESETS[preset]),
                          params=params)
    labels = []
    mesh = bsp.Mesh(**mesh_buffers(ir, bsp.FLAG_TRANSLUCENT, bsp.FLAG_NO_COVER, labels))
    t0 = time.perf_counter()
    res = yield mesh, options
    wall_ms = (time.perf_counter() - t0) * 1000.0
    out = {k: getattr(res, k).tolist() for k in RESULT_FIELDS}
    report = dict(res.report)
    report.setdefault("backend", bsp.BACKEND)
    report["wall_ms"] = wall_ms
    if report.get("hidden"):
        report["hidden"]["no_cover"] = [m["name"] for i, m in enumerate(ir["materials"]) if i in used and (see_through(m) or m.get("holes"))]
    if mode == "partial":
        report["see_through"] = see
        flicker = solid_overlaps(ir)
        if flicker:
            report.setdefault("warnings", []).append({
                "code": "SOLID_OVERLAP", "polys": flicker, "msg": f"{len(flicker)} solid faces of different materials"
                " overlap in one plane"})
    if all_anyway:
        report.setdefault("warnings", []).append({
            "code": "SORTED_ALL", "polys": [], "msg": "all faces were sorted: the model has moving parts and"
            " see-through faces, which is not tested in the game with Only see-through faces"})
    report["portfolio"] = bool(portfolio)
    report["free_planes"] = bool(free_planes)
    report["sweep_planes"] = int(sweep_planes)
    if relaxed:
        report["relaxed"] = dict(relaxed)
    if ir.get("split"):
        report["split_faces"] = ir["split"]
    if report.get("split_planes"):
        planes = report["split_planes"] = dict(report["split_planes"])
        planes["idle_from"] = sorted({labels[i] for i in planes.get("idle", ())})
    if float(report.get("graze") or 0.0) > 0:  # the core's echo: what was applied
        report["overhang"] = {"share": report["graze"], "units": report["graze"] * largest_side(ir)}
    for w in report.get("warnings", []):  # SUBOBJECT_MOTION / _UNORDERED / _BASIS name them
        if "subobjects" in w:
            w["names"] = [ir["subobjects"][s]["name"] for s in w["subobjects"]]
    return out, report


def largest_side(ir):
    """The longest side of any subobject's bounding box: graze is a share of its subobject's."""
    return max((max(c) - min(c) for sub in ir["subobjects"]
                for c in zip(*(sub["vertices"][i] for p in sub["polygons"] for i in p["v"]))), default=0.0)


def raises_effort(strategy="auto", work_limit=None, portfolio=False):
    """True for Search effort Normal (or Custom with the same limit): see RAISED_EFFORT."""
    return strategy == "auto" and not portfolio and work_limit in (None, EFFORTS["normal"])


def most_builds(strategy="auto", graze=0.0, work_limit=None, portfolio=False):
    """The most tree builds fit_steps can need."""
    if strategy == VISIBLE:
        return 1
    overhang = strategy in GRAZE_STRATEGIES and max(graze, GRAZE_LOW) < MAX_GRAZE
    return (1 + raises_effort(strategy, work_limit, portfolio) + len(RELAXED_STEPS)
            + overhang * (GRAZE_STEPS + len(GRAZE_MARGINS)) + (strategy in GRAZE_STRATEGIES))


def fit_steps(ir, *args, built=None, fold=None, say=None):
    """Steps for `drive`: build(), encode, and while the result is over a size limit: go on with
    RAISED_EFFORT if the effort is Normal, raise the allowed overhang (graze) until it fits. Over SEEN_FROM, or if
    MAX_GRAZE does not fit, also build the order by what is seen, and keep it if it shows clearly less wrong. If that does
    not fit either, the relaxed steps without overhang. built: (result, report) of a build already made with these arguments.
    fold: merge_faces.Fold, applied to every tree before it is written. Sizes count after it,
    so a tree the core calls too big is written if it fits once folded.
    say: called with a line before each build made here; those builds print their progress.
    Returns (result, report, .bin bytes or None, writer / encode error or None, relaxed steps tried)."""
    opts = inspect.signature(build_steps).bind_partial(ir, *args).arguments
    strategy, graze = opts.get("strategy", "auto"), opts.get("graze", 0.0)
    effort = strategy, opts.get("work_limit"), opts.get("portfolio", False)
    raisable, raised = raises_effort(*effort), False
    most, made = most_builds(strategy, graze, *effort[1:]), 1 if built else 0

    def run(why="", **kw):
        nonlocal made
        made += 1
        if say:
            say(f"build {made} of up to {most}{why}")
        return (yield from build_steps(**{**opts, **kw}, progress=bool(say)))

    def encoded(res, report):
        bin_bytes = err = None
        if raised:
            report["effort_raised"] = True
        if report.get("ok") or fold and report.get("built") and size_failed(report):
            try:
                bin_bytes = bsp_encode.encode(ir, res, fold)
            except (writer.BinLimitError, bsp_encode.EncodeError) as e:
                err = e
            if bin_bytes and fold:
                report.update(ok=True, errors=[], fold=fold.line)  # only size errors were there
                report["counts"]["polys_written"] = fold.faces
        return res, report, bin_bytes, err

    def by_sight():
        """encoded() of the order by what is seen; None if it does not fit."""
        try:
            cand = encoded(*(yield from run(": over the size limit, order by what is seen", strategy=VISIBLE, graze=0.0)))
        except Exception:  # the other ways to make it fit are still there
            traceback.print_exc()
            return None
        if not cand[2]:
            return None
        cand[1]["instead"] = {}  # chosen here, not by the user
        return cand

    def overhang():
        """encoded() of the tree that fits with the smallest overhang found, or of the order by what is
        seen if that shows clearly less wrong; None if nothing fits."""
        low = max(graze, GRAZE_LOW)

        def attempt(share, note="", **kw):
            why = f": over the size limit, allowed overhang {share * 100:.3g} %{note}"
            # rated where the order by what is seen may be the better choice
            cand = encoded(*(yield from run(why, graze=share, rate=share > SEEN_FROM or seen is not None, **kw)))
            return cand if cand[2] else None

        def choose(cand):
            """cand or the order by what is seen, each with the numbers of the other in its report."""
            if not seen:
                return cand
            mine, other = cand[1], seen[1]
            if not shows_less(other, mine, SEEN_BETTER):
                mine["seen_too"] = {k: rating(other)[k] for k in ("wrong", "worst")}
                return cand
            other["instead"] = {"overhang": mine["graze"], **{k: rating(mine)[k] for k in ("wrong", "worst")}}
            return seen
        seen = None
        if low >= MAX_GRAZE:
            return (yield from by_sight())
        less_work = {"work_limit": EFFORTS["thorough"]} if opts.get("portfolio") else {}
        best = yield from attempt(MAX_GRAZE, ", no search", work_limit=0)
        if not best:
            return (yield from by_sight())
        lo, hi = low, MAX_GRAZE
        for _ in range(GRAZE_STEPS - 1):  # bisection in log space
            mid = math.sqrt(lo * hi)
            cand = yield from attempt(mid, ", no search", work_limit=0)
            if cand:
                hi, best = mid, cand
            else:
                lo = mid
        if hi > SEEN_FROM and shown_wrong(best[1]) is not None:
            seen = yield from by_sight()
            if seen and shows_less(seen[1], best[1], SEEN_SURE):
                return choose(best)
        for share in dict.fromkeys(max(m * hi, low) for m in GRAZE_MARGINS):
            if share <= graze:  # the first build, which did not fit
                continue
            try:
                cand = yield from attempt(share, **less_work)
            except Exception:  # a tree that fits is in hand: write that one
                traceback.print_exc()
                break
            if cand:
                return choose(cand)
        return choose(best)
    res, report = built or (yield from run())
    strict_warp = opts.get("warp_band")
    tried = []  # relaxed steps run because the tree was over a size limit
    no_overhang = False  # even MAX_GRAZE did not fit
    while True:
        res, report, bin_bytes, err = encoded(res, report)
        # only the chunk budgets: other overflows (over 255 materials, vhots or subobjects) do
        # not shrink with fewer cuts
        too_big = size_failed(report) or isinstance(err, writer.BudgetError)
        if (not too_big or strategy == VISIBLE or len(tried) == len(RELAXED_STEPS)
                or report.get("budgets", {}).get("over_before_cuts")  # no cut rule can help
                # the core did not apply the last step (no echo; strategy none or a baseline)
                or tried and float(report.get("cut_rule", 0.0)) != tried[-1]["cut_rule"]):
            if tried and strict_warp is not None and float(report.get("warp_band", 1.0)) != strict_warp:
                report["warp_fallback"] = strict_warp  # the relaxed steps used the core's rule
            if no_overhang:
                report["overhang_failed"] = MAX_GRAZE
            return res, report, bin_bytes, err, tried
        if raisable and not raised:
            raised = True
            opts.update(RAISED_EFFORT)
            if not (report.get("search") or {}).get("out_of_reach"):  # else the same tree again
                res, report = yield from run(": over the size limit, Search effort Thorough")
                continue
        if not tried and strategy in GRAZE_STRATEGIES:
            fitted = yield from overhang()
            if fitted:
                if fitted[1].get("overhang"):
                    fitted[1]["overhang_raised"] = True
                return (*fitted, tried)
            no_overhang = True
        tried.append(RELAXED_STEPS[len(tried)])
        res, report = yield from run(f": over the size limit, relaxed order, min part"
                                     f" {tried[-1]['min_part'] * 100:g} %", relaxed=tried[-1], graze=0.0)


def size_failed(report):
    """True if the build failed on the size budgets alone (then the relaxed cut rule may help)."""
    codes = {e.get("code") for e in report.get("errors", [])}
    return not report.get("ok") and bool(codes) and codes <= set(SIZE_CODES)


def warning(report, code):
    return next((w for w in report.get("warnings", []) if w.get("code") == code), {})


def rating(report):
    """How much of the picture shows the wrong face, in % (estimated by the core): {wrong: mean, worst: worst view}; {} if
    it was not rated."""
    return report.get("rating") or report.get("visible") or {}


def shown_wrong(report):
    return rating(report).get("wrong")


def shows_less(seen, tree, share):
    """The order by what is seen shows less than `share` of the wrong pixels of the tree, and its worst view is no worse."""
    return shown_wrong(seen) < share * shown_wrong(tree) and rating(seen)["worst"] <= rating(tree)["worst"]


def grazed_pairs(report):
    """Face pairs that may be drawn in the wrong order because of the allowed overhang."""
    return warning(report, "ORDER_GRAZED").get("pairs", 0)


def hidden_hint(report):
    """For a model that is too big: the option that may help, unless it is on."""
    return "" if report.get("hidden") else (". If parts run into each other, Expert options > Leave out hidden faces may save"
                                            " enough")


def _faces(n):
    return f"{n} face{'s' * (n != 1)}"


def split_line(report):
    """The report line about split planes set by hand, else None."""
    planes, faces = report.get("split_planes"), report.get("split_faces")
    parts = []
    if planes:
        parts.append(f"split planes: {planes['given']} given, {planes['used']} used ({planes['cuts']} cuts),"
                     f" {planes['given'] - planes['used']} had no effect")
    if faces and faces["dropped"]:
        parts.append(f"{_faces(faces['dropped'])} with BSP split and drop not exported")
    return "; ".join(parts) or None


MANY_PLANES = 32  # more split planes than this: most likely set on a whole model


def split_lost(faces):
    """The warning for objects that lose some of their faces; faces: report["split_faces"]."""
    lost = (faces or {}).get("lost")
    if not lost:
        return None
    listed = ", ".join(f"{o}: {_faces(n)} ({m})" for o, m, n in lost[:6]) + (", ..." if len(lost) > 6 else "")
    return (f"Not exported, as the material has BSP split and drop: {listed}. For a split plane only, use a"
            " separate object")


def split_warnings(report):
    planes = report.get("split_planes")
    out = [split_lost(report.get("split_faces"))]
    if planes and planes["given"] > MANY_PLANES:
        out.append(f"{planes['given']} split planes: they are taken before better ones, which costs cuts and"
                   " time. Set BSP split only on the faces that should split")
    return [t for t in out if t]


def split_plain(report):
    """The split planes in plain words, as a panel message; None without any."""
    planes, faces = report.get("split_planes"), report.get("split_faces")
    text = []
    if planes:
        idle = planes["given"] - planes["used"]
        line = f"Split planes: {planes['used']} used"
        if idle:
            names = planes.get("idle_from", [])
            line += (f", {idle} had no effect: {', '.join(names[:6])}{', ...' if len(names) > 6 else ''}. A split"
                     " plane is a preference, not a forced cut: it is used only in its own model part, where faces"
                     " have to be cut apart and lie on both sides of it. A plane of the model that cuts nothing goes"
                     " first, and the relaxed order takes none that cuts")
            if report.get("mode") == "partial":
                line += ". With Only see-through faces, only those count"
        text.append(line + ".")
    if faces and faces["dropped"]:
        n = faces["dropped"]
        text.append(f"{_faces(n)} with BSP split and drop {'was' if n == 1 else 'were'} not exported.")
    if faces and faces["degenerate"]:
        n = faces["degenerate"]
        text.append(f"{n} of them {'has' if n == 1 else 'have'} no area and gave no plane.")
    return " ".join(text) or None


def split_hint(report):
    """For a model that is too big: what the split planes cost."""
    cuts = (report.get("split_planes") or {}).get("cuts")
    return (f". The split planes cost {cuts} cut{'s' * (cuts != 1)}; without them the file may get smaller"
            if cuts else "")


def overhang_plain(report):
    """The allowed overhang in plain words, as a panel message; None for a tree built without."""
    o = report.get("overhang")
    if not o or not report.get("built", True):
        return None
    pairs, polys = grazed_pairs(report), list(warning(report, "ORDER_GRAZED").get("polys", []))
    # no count of faces: near the size limit it is nearly all of them, however small the errors are
    wrong = ("such pieces may be drawn in the wrong order" if pairs else
             "the self-check found no face drawn in the wrong order because of it")
    raised = report.get("overhang_raised")
    head = "The model only fits with an allowed overhang" if raised else "Allowed overhang"
    text = (f"{head}: a face was not cut if its piece across a split plane is no larger than a square of"
            f" {o['share'] * 100:.3g} % of the model's size ({o['units']:.3g} units) a side; {wrong}")
    if pairs and o["share"] > VISIBLE_GRAZE:
        text += (f". Over {VISIBLE_GRAZE * 100:g} % the errors can be easy to see near the player, most of all on plain"
                 " walls and roofs: check the model in the game")
    if raised and pairs:
        text += ". Fewer faces give a clean result"
        if not report.get("portfolio"):
            text += ", Search effort Thorough often a smaller overhang"
        text += hidden_hint(report)
    if raised:
        text += split_hint(report)
    if report.get("seen_too") is not None:
        mine, other = rating(report), report["seen_too"]
        text += (f". About {mine['wrong']:.1f} % of its picture shows the wrong face, {mine['worst']:.1f} % from the worst side"
                 f" (estimated); the order by what is seen would show {other['wrong']:.1f} and {other['worst']:.1f} %")
    return {"level": "WARNING" if pairs else "INFO", "text": text, "polys": polys,
            "button": f"Select these faces ({len(polys)})"}


def visible_plain(report):
    """The visible order in plain words, as a panel message; None for the other strategies."""
    v = report.get("visible")
    if not v or report.get("errors"):  # no file: how it would look does not matter
        return None
    cuts = report.get("counts", {}).get("cuts", 0)
    text = f"Order by what is seen: {cuts or 'no'} {'cut' if cuts == 1 else 'cuts'}, {v['planes']} split planes"
    instead = report.get("instead")
    if instead is not None:  # the fallback of fit_steps
        text = ("The model does not fit in exact order" + ("" if instead else ", also not with an allowed overhang")
                + f", so it has the order by what is seen ({cuts} cut{'s' * (cuts != 1)})")
    if not v["worst"]:
        return {"level": "INFO", "text": text + ". No wrong order was found", "polys": []}
    text += (f". About {v['wrong']:.1f} % of the model's picture shows the wrong face, {v['worst']:.1f} % from the worst"
             " side (estimated). On leaves this hardly shows, on plain walls and roofs it does: check the model in the game")
    if instead:
        text += (f". With an allowed overhang ({instead['overhang'] * 100:.3g} % of the model's size) it would be about"
                 f" {instead['wrong']:.1f} %, {instead['worst']:.1f} % from the worst side")
    if instead is not None:
        text += ". Fewer faces give a clean result" + hidden_hint(report) + split_hint(report)
    return {"level": "WARNING", "text": text, "polys": []}


def relaxed_rule(step):
    return f"cut rule: crossing only, min part {step['min_part'] * 100:g} %"


def relaxed_line(report):
    """The report line for a file written with a relaxed step, else None."""
    step = report.get("relaxed")
    if not step:
        return None
    if float(report.get("cut_rule", 0.0)) != step["cut_rule"]:  # core without the echo
        return ("Order relaxed to fit the size limit, but the core did not confirm the relaxed"
                f" cut rule: face pairs drawn in the wrong order unknown ({relaxed_rule(step)})")
    pairs = warning(report, "ORDER_RELAXED").get("pairs")
    pairs = "an unknown number of" if pairs is None else pairs + grazed_pairs(report)
    if pairs == 0:  # ORDER_RELAXED comes on every cut_rule 1 report
        return ("Order relaxed to fit the size limit: the self-check found no face pair drawn in"
                f" the wrong order ({relaxed_rule(step)})")
    return (f"Order relaxed to fit the size limit: {pairs} face pairs may be drawn in the wrong"
            f" order ({relaxed_rule(step)})")


# plain words for the panel: code -> (text with {n} = the first number of the core's message, the faces
# a Select button selects). Other codes show the core's message.
PLAIN = {
    "NOT_PLANAR": ("{n} faces are not flat", "faces that are not flat"),
    "NOT_CONVEX": ("{n} faces are not convex", "faces that are not convex"),
    "DEGENERATE": ("{n} faces have no area. Dissolve or delete them", "faces without area"),
    "NON_FINITE": ("{n} faces have invalid coordinates (NaN or infinite)", "faces with invalid coordinates"),
    "TOO_MANY_CORNERS": ("{n} faces have over 64 edges", "faces with too many edges"),
    "OFF_PLANE": ("{n} slightly warped faces were kept whole", "warped faces"),
    "SLIVER": ("{n} pieces left by cuts are very thin (under 1 % of their face)", "thin pieces"),
    "T_JUNCTION": ("{n} corners made by cuts lie inside an edge of another face", "T-junctions"),
    "REPAIRED": ("{n} warped, non-convex or many-edged faces were split into triangles on a copy (your mesh is not"
                 " changed)", "repaired faces"),
}

ONE = [("faces are", "face is"), ("faces have", "face has"), ("faces were", "face was"), ("pieces", "piece"),
       ("cuts are", "cuts is"), ("corners", "corner"), ("cuts lie", "cuts lies"), ("them", "it"),
       ("their face", "its face")]


def counted(text, n):
    """text with {n} filled in, in the singular for one."""
    text = text.format(n=n)
    if int(n) == 1:
        for many, one in ONE:
            text = text.replace(many, one)
    return text


# usually harmless: INFO in the report, after the warnings, still with their Select buttons (user decision)
INFO_CODES = {"T_JUNCTION", "SLIVER", "OFF_PLANE", "REPAIRED", "WORK_LIMIT_REACHED"}


def relaxed_clean(report):
    """True if the relaxed order was confirmed by the core and its self-check found no wrong pair."""
    step = report.get("relaxed")
    return (bool(step) and float(report.get("cut_rule", 0.0)) == step["cut_rule"]
            and warning(report, "ORDER_RELAXED").get("pairs") == 0 and not grazed_pairs(report))


def level(e, kind, report):
    """ERROR, WARNING or INFO for one entry of the core's report. By the entry, not only its code."""
    code = e.get("code")
    if kind == "errors":
        return "ERROR"
    if (code in INFO_CODES or code == "EPSILON_BAND" and not e.get("polys")
            or code == "ORDER_RELAXED" and e.get("pairs") == 0 and (relaxed_clean(report) or not report.get("relaxed"))):
        return "INFO"
    return "WARNING"


def relaxed_plain(report):
    """The relaxed order in plain words, with the share of face pairs; None if not relaxed."""
    step = report.get("relaxed")
    if not step:
        return None
    w = warning(report, "ORDER_RELAXED")
    faces = report.get("counts", {}).get("polys_out") or 0
    if not w or float(report.get("cut_rule", 0.0)) != step["cut_rule"] or faces < 2:
        return ("The model only just fits. To save space, some face pairs may be drawn in the wrong order"
                " (how many is unknown). Fewer faces give a clean result" + hidden_hint(report) + split_hint(report))
    pairs = (w.get("pairs") or 0) + grazed_pairs(report)
    if not pairs:
        return ("The model only just fits. To save space, a relaxed order was used; the self-check found no"
                " face pair in the wrong order")
    share = 100 * pairs / (faces * (faces - 1) / 2)
    return (f"The model only just fits. To save space, {share:.2g} % of its face pairs ({pairs}) may be"
            " drawn in the wrong order. Fewer faces give a clean result" + hidden_hint(report) + split_hint(report))


def messages(report):
    """The core's entries in plain words: [{level, text, polys, button}], errors, then warnings, then INFO."""
    out = []
    for kind in ("errors", "warnings"):
        for e in report.get(kind, []):
            code, msg, polys = e.get("code"), e.get("msg", ""), list(e.get("polys", []))
            if code == "ORDER_GRAZED" and report.get("overhang") or code == "ORDER_VISIBLE":
                continue  # overhang_plain, visible_plain say it
            text, noun = PLAIN.get(code, (None, None))
            n = re.search(r"\d+", msg)
            if e.get("names"):  # "subobject(s) [1, 2]: ..." from the core: the names, not the numbers
                msg = (f"subobject{'s' if len(e['names']) > 1 else ''} {', '.join(e['names'])}:"
                       + msg.partition(":")[2])
            elif code == "EPSILON_BAND" and re.match(r"\d+ pair\(s\) of faces may be drawn", msg):
                msg = f"{n[0]} face pairs may be drawn in the wrong order next to warped faces"
            msg = re.sub(r"\b(\w+)\(s\)",  # by the last number before the word
                         lambda m: m[1] + "s" * (re.findall(r"\d+", m.string[:m.start()])[-1:] != ["1"]), msg)
            if code == "ORDER_RELAXED":
                text = relaxed_plain(report) or msg
            elif text:
                text = counted(text, n[0] if n else len(polys))
            else:
                text = (msg[:1].upper() + msg[1:]) if msg else code
                hint = HINTS.get(code)
                if code == "EPSILON_BAND":
                    hint = ("to reduce: a lower Planarity tolerance (Expert options)" if report.get("warp_band") == 0.0
                            else "to reduce: Not quite flat faces > Better order")
                text += f". {hint[:1].upper() + hint[1:]}" if hint else ""
            out.append({"level": level(e, kind, report), "text": text, "polys": polys,
                        "button": f"Select {noun or 'these faces'} ({len(polys)})"})
    overhang = overhang_plain(report)
    if overhang:
        out.append(overhang)
    if visible_plain(report):
        out.append(visible_plain(report))
    split = split_plain(report)
    if split:
        out.append({"level": "INFO", "text": split, "polys": []})
    out += [{"level": "WARNING", "text": t, "polys": []} for t in split_warnings(report)]
    return sorted(out, key=lambda m: ("ERROR", "WARNING", "INFO").index(m["level"]))


def failure(first, report, repair):
    """The status bar line for a tree that could not be written; first: the first core error."""
    code, msg = first.get("code"), first.get("msg", "")
    b, faces = report.get("budgets", {}), report.get("counts", {}).get("polys_in")
    n = re.search(r"\d+", msg)
    n = int(n[0]) if n else len(first.get("polys", ()))
    if code in ("PGON_BUDGET", "NODE_BUDGET"):
        ratio = re.search(r"(\d+)\s*/\s*(\d+)", msg)
        used = b.get("pgon_bytes" if code == "PGON_BUDGET" else "node_bytes")
        share = (int(ratio[1]) / int(ratio[2]) if ratio and int(ratio[2]) else
                 used / 65535 if used else None)
        # ceil: 100.1 % must not read as 100 %; a mocked or odd report under 1 says no number
        space = (f"{math.ceil(share * 100)} % of the space a .bin has" if share and share > 1
                 else "more space than a .bin has")
        what = ("its tree needs" if code == "NODE_BUDGET" else
                (f"its {faces} faces alone need" if faces else "its faces alone need")
                if b.get("over_before_cuts") else "after the cuts its faces need")
        return (f"Model too big: {what} {space}. Nothing written. Reduce the faces (Decimate, lower"
                " Subdivision level) or split the model" + hidden_hint(report) + split_hint(report) + ".")
    bad = {"NOT_PLANAR": "are not flat", "NOT_CONVEX": "are not convex", "TOO_MANY_CORNERS": "have over 64 edges"}.get(code)
    if bad:
        cure = ("They could not be repaired: triangulate them by hand." if repair
                else "Turn on Expert options > Repair bad faces, or triangulate them.")
        if n == 1:
            cure = cure.replace("They", "It")
        return counted(f"{{n}} faces {bad}. Nothing written. {cure} The panel can select them.", n)
    if code == "DEGENERATE":
        return counted("{n} faces have no area. Nothing written. Dissolve or delete them (Mesh > Clean Up)."
                       " The panel can select them.", n)
    hint = HINTS.get(code)
    return f"Nothing written: {code} {msg}" + (f" ({hint})." if hint else ".")


def repairable_polys(report):
    return sorted({p for e in report.get("errors", []) if e.get("code") in REPAIRABLE
                   for p in e.get("polys", [])})


def report_lines(report, summary=None):
    """Human-readable export report. `report`: core report (or {} for the legacy sorts);
    `summary`: binreader.summary() of the written file, if one was written."""
    lines = []
    backend = report.get("backend", "none (legacy sort)")
    if backend != "native" and report:
        backend += "  (NOT the native core: no real BSP sorting)"
    lines.append(f"backend: {backend}")
    b = report.get("budgets", {})
    pgon = summary["polygon_bytes"] if summary else b.get("pgon_bytes")
    node = summary["node_bytes"] if summary else b.get("node_bytes")
    if pgon is not None:
        lines.append(f"polygon bytes: {pgon} / 65535" + ("  OVER" if pgon > 65535 else ""))
    if node is not None:
        lines.append(f"node bytes: {node} / 65535" + ("  OVER" if node > 65535 else ""))
    c = report.get("counts", {})
    faces = summary["polygons"] if summary else c.get("polys_out")
    faces_in = c.get("polys_in")
    lines.append(f"faces: {faces}" + (f" (in {faces_in})" if faces_in is not None else "")
                 + f", vertices: {summary['vertices'] if summary else b.get('verts')}"
                 + f", cuts: {c.get('cuts', 0)}"
                 + f", tree depth: {c.get('depth_max', summary['tree_depth'] if summary else '?')}")
    if c.get("max_off_plane"):
        lines.append(f"largest face warp (off-plane distance): {c['max_off_plane']:.4g}")
    for key in ("merge", "fold"):  # merge_faces
        if report.get(key):
            lines.append(report[key])
    if split_line(report):
        lines.append(split_line(report))
    lines += ["warning: " + t for t in split_warnings(report)]
    if report and not report.get("built", True):
        lines.append("not built: fix the errors in this report")
    if "wall_ms" in report:
        lines.append(f"runtime: {report['wall_ms']:.0f} ms (strategy {report.get('strategy_used', '?')},"
                     f" mode {report.get('mode', '?')}"
                     + (" (only see-through faces sorted: not for objects with the Transparency (alpha) property)"
                        if report.get("mode") == "partial" else "")
                     + f", traversal {report.get('traversal', {}).get('name', '?')}"
                     + (", free split planes" if report.get("free_planes") else "")
                     + (f", sweep planes {report['sweep_planes']}" if report.get("sweep_planes") else "") + ")")
    if report.get("mode") == "partial":
        lines.append("see-through materials: " + (", ".join(f"{n} ({why})" for n, why in report.get("see_through", {}).items()) or "none"))
    if report.get("hidden"):
        h = report["hidden"]
        lines.append(f"hidden faces: {h['faces']} left out completely, others in part ({h['solids']} closed solid parts found)")
        if h.get("no_cover"):
            lines.append("materials that hide nothing (glass, holes in the texture, or a texture that Blender cannot read): "
                         + ", ".join(h["no_cover"]))
    search = report.get("search") or {}
    if search.get("work_limit_reached"):
        lines.append("search: stopped at the Search effort limit; a higher level may give a smaller file")
    elif search.get("time_limit_reached"):
        lines.append("search: stopped by the time limit; the file may differ between PCs or runs")
    elif search.get("out_of_reach"):
        lines.append("search: skipped, the quick tree is too far over the size limit for it to help")
    if report.get("warp_fallback") is not None:
        lines.append("not quite flat faces: Better order applies to the strict tree only; it did not fit,"
                     " so the relaxed order used the Smaller file rule")
    if report.get("effort_raised"):
        lines.append("search effort: raised to Thorough, the model did not fit in exact order with Normal")
    overhang = overhang_plain(report)
    if overhang:
        lines.append(f"{overhang['level'].lower()}: {overhang['text']}")
    if report.get("overhang_failed"):
        lines.append(f"allowed overhang: even {report['overhang_failed'] * 100:g} % of the model's size did not fit"
                     + ("; the relaxed order is used without overhang" if report.get("relaxed") else ""))
    for kind in ("errors", "warnings"):
        for e in report.get(kind, []):
            polys = e.get("polys", [])
            hint = f" -> {HINTS[e.get('code')]}" if e.get("code") in HINTS else ""
            if e.get("code") == "EPSILON_BAND" and report.get("warp_band") == 0.0:  # Better order is on
                hint = " -> to reduce: a lower Planarity tolerance (0 = exact; Expert options)"
            lines.append(f"{level(e, kind, report).lower()}: {e.get('code')} {e.get('msg', '')}{hint}"
                         + (f" (subobjects {', '.join(e['names'])})" if e.get("names") else "")
                         + (f" (polygons {', '.join(map(str, polys[:10]))}"
                            f"{'...' if len(polys) > 10 else ''})" if polys else ""))
    return lines
