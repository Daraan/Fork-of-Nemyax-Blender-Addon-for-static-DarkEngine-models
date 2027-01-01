"""Pure-Python stand-in for the native core (docs/design/core.md 3.6).

It implements strategy "none" only: one list per subobject in input order, no cuts, the legacy
node layout, a correct budget report and the same input validation as the native core. Any other
strategy falls back to "none" with a warning. It is also the parity reference: native "none"
must return identical buffers (core/tests/test_darkbsp.py).
"""

import math
import struct
import time

from . import _types as T

VERSION = "0.1.0"
NODE_SIZE = {0: 19, 1: 31, 2: 23, 4: 3}
# order of the report entries; the native core uses the same
ERROR_ORDER = ("NON_FINITE", "DEGENERATE", "TOO_MANY_CORNERS", "NOT_PLANAR", "PLANE_MISMATCH",
               "NOT_CONVEX")


def _f32(x):
    return struct.unpack("<f", struct.pack("<f", x))[0]


def _sub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _len(a):
    return math.sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2])


def check_indices(v):
    """ValueError for indices out of range (core.md 3.4). `v`: _types.mesh_views()."""
    V, L = len(v["vertices"]) // 3, len(v["loop_vertex"])
    S = len(v["subobj_parent"])
    ls = v["poly_loop_start"]
    if ls[0] != 0 or ls[-1] != L or any(ls[i] > ls[i + 1] for i in range(len(ls) - 1)):
        raise ValueError("darkbsp mesh: poly_loop_start must rise from 0 to the loop count")
    if any(i >= V for i in v["loop_vertex"]):
        raise ValueError("darkbsp mesh: loop_vertex index out of range")
    if any(s >= S for s in v["poly_subobject"]):
        raise ValueError("darkbsp mesh: poly_subobject index out of range")
    for s, p in enumerate(v["subobj_parent"]):
        if not -1 <= p < s:
            raise ValueError(f"darkbsp mesh: subobject {s} has parent {p}; a parent must come first")


def _poly_check(pts, plane, eps, planar_tol):
    """(error code or None, off-plane distance, plane used). The rules of core.md 3.3 and 8.1.
    The native core does the same arithmetic in the same order."""
    n = len(pts)
    if n < 3:
        return "DEGENERATE", 0.0, None
    if n > 64:  # MAX_CORNERS of the core's validate.rs
        return "TOO_MANY_CORNERS", 0.0, None
    if not all(math.isfinite(c) for p in pts for c in p) or (
            plane is not None and not all(math.isfinite(c) for c in plane)):
        return "NON_FINITE", 0.0, None
    if len(set(pts)) < 3 or any(pts[i - 1] == pts[i] for i in range(n)):
        return "DEGENERATE", 0.0, None
    nx = ny = nz = 0.0
    cx = cy = cz = 0.0
    for i in range(n):
        a, b = pts[i], pts[(i + 1) % n]
        nx += (a[1] - b[1]) * (a[2] + b[2])
        ny += (a[2] - b[2]) * (a[0] + b[0])
        nz += (a[0] - b[0]) * (a[1] + b[1])
        cx += a[0]
        cy += a[1]
        cz += a[2]
    ln = _len((nx, ny, nz))
    diam = 0.0
    for i in range(n):
        for j in range(i):
            diam = max(diam, _len(_sub(pts[i], pts[j])))
    if ln <= 1e-6 * diam * diam:
        return "DEGENERATE", 0.0, None
    un = (nx / ln, ny / ln, nz / ln)
    c = (cx / n, cy / n, cz / n)
    own_dev = max(abs(_dot(un, _sub(p, c))) for p in pts)
    if plane is None:
        pl = (_f32(un[0]), _f32(un[1]), _f32(un[2]), _f32(-_dot(un, c)))
    else:
        pl = tuple(plane)
        if abs(_len(pl) - 1.0) > 1e-3 or _dot(pl, un) <= 0.0:
            return "PLANE_MISMATCH", 0.0, None
    dev = max(abs(_dot(pl, p) + pl[3]) for p in pts)
    tol = max(eps, planar_tol * diam)
    if dev > tol:
        return ("PLANE_MISMATCH" if plane is not None and own_dev <= tol else "NOT_PLANAR"), 0.0, None
    ec = max(eps, 1e-6 * diam)
    for i in range(n):
        a = pts[i]
        e = _sub(pts[(i + 1) % n], a)
        lim = -ec * _len(e)
        for q in pts:
            w = _sub(q, a)
            cr = ((e[1] * w[2] - e[2] * w[1]) * pl[0] + (e[2] * w[0] - e[0] * w[2]) * pl[1]
                  + (e[0] * w[1] - e[1] * w[0]) * pl[2])
            if cr < lim:
                return "NOT_CONVEX", 0.0, None
    return None, dev, pl


def subobject_eps(v, by_sub, epsilon):
    """Thick-plane half-width per subobject (core.md section 8): the option if set, else
    max(1e-5 * bounding radius, 4 f32 ulps at the largest coordinate)."""
    co, ls, lv = v["vertices"], v["poly_loop_start"], v["loop_vertex"]
    out = []
    for polys in by_sub:
        lo, hi, big = [math.inf] * 3, [-math.inf] * 3, 0.0
        for p in polys:
            for i in range(ls[p], ls[p + 1]):
                for k in range(3):
                    x = co[3 * lv[i] + k]
                    if math.isfinite(x):
                        lo[k] = min(lo[k], x)
                        hi[k] = max(hi[k], x)
                        big = max(big, abs(x))
        if epsilon > 0.0:
            out.append(max(epsilon, 4.8e-7 * big))  # as the core: no thinner than 4 f32 ulps
        elif big == 0.0 and lo[0] > hi[0]:
            out.append(0.0)
        else:
            r = 0.5 * _len(tuple(max(hi[k] - lo[k], 0.0) for k in range(3)))
            out.append(max(1e-5 * r, 4.8e-7 * big))
    return out


def validate(v, by_sub, options):
    """(errors, off_plane polygon ids, largest tolerated off-plane distance)."""
    co, ls, lv, planes = v["vertices"], v["poly_loop_start"], v["loop_vertex"], v["poly_planes"]
    eps = subobject_eps(v, by_sub, options.epsilon)
    found = {c: [] for c in ERROR_ORDER}
    off_plane, max_dev = [], 0.0
    for s, polys in enumerate(by_sub):
        for p in polys:
            pts = [tuple(co[3 * lv[i]:3 * lv[i] + 3]) for i in range(ls[p], ls[p + 1])]
            plane = None if planes is None else tuple(planes[4 * p:4 * p + 4])
            code, dev, _ = _poly_check(pts, plane, eps[s], options.planar_tol)
            if code:
                found[code].append(p)
            elif dev > eps[s]:
                off_plane.append(p)
                max_dev = max(max_dev, dev)
    errors = [{"code": c, "polys": sorted(ps), "msg": f"{len(ps)} polygon(s)"}
              for c, ps in found.items() if ps]
    return errors, sorted(off_plane), max_dev


def _empty_counts(P, max_dev):
    return {"polys_in": P, "polys_out": 0, "cuts": 0, "verts_new": 0, "split_nodes": 0,
            "fork_nodes": 0, "raw_nodes": 0, "call_nodes": 0, "depth_max": 0, "depth_mean": 0.0,
            "conflict_edges": 0, "cyclic_sccs": 0, "slivers": 0, "t_junctions": 0,
            "max_off_plane": max_dev}


def split_planes_distinct(v, eps):
    """The input index of one plane per distinct split plane, counted as the native core does."""
    if v["split_planes"] is None:
        return []
    kept, first = {}, []
    for k, s in enumerate(v["split_subobject"]):
        p = tuple(v["split_planes"][4 * k:4 * k + 4])
        mine = kept.setdefault(s, [])
        if not any(all(abs(a - math.copysign(1.0, _dot(p, q)) * b) <= t for a, b, t in
                       zip(p, q, (1e-5, 1e-5, 1e-5, eps[s]))) for q in mine):
            mine.append(p)
            first.append(k)
    return first


def build(mesh, options=None):
    t0 = time.perf_counter()
    o = options if options is not None else T.Options()
    T.check_options(o)
    v = T.mesh_views(mesh)
    check_indices(v)
    P, S, V = len(v["poly_flags"]), len(v["subobj_parent"]), len(v["vertices"]) // 3
    ls, flags = v["poly_loop_start"], v["poly_flags"]

    def rec_size(p):
        return 13 + (4 if flags[p] & T.FLAG_UNTEXTURED else 6) * (ls[p + 1] - ls[p])

    warnings = [{"code": "STUB_BACKEND", "polys": [],
                 "msg": "pure-Python stub: no BSP sorting, input order is kept"}]
    if o.strategy != "none":
        warnings.append({"code": "STRATEGY_FALLBACK", "polys": [],
                         "msg": f"strategy {o.strategy!r} is not in the stub, used 'none'"})
    want_depth = "zbuffer_opaque" if o.mode == "partial" else "painter"
    if o.traversal.depth not in ("auto", want_depth):
        warnings.append({"code": "DEPTH_MODE_MISMATCH", "polys": [],
                         "msg": f"mode {o.mode!r} is checked as {o.traversal.depth!r}"})
    if o.time_budget_ms > T.MAX_TIME_BUDGET_MS:
        warnings.append({"code": "TIME_BUDGET_CLAMPED", "polys": [],
                         "msg": f"time_budget_ms {o.time_budget_ms} clamped to {T.MAX_TIME_BUDGET_MS}"})

    by_sub = [[] for _ in range(S)]
    for p in range(P):
        by_sub[v["poly_subobject"][p]].append(p)
    errors, off_plane, max_dev = validate(v, by_sub, o)
    if o.mode == "partial" and o.traversal.own_lists == "untrusted":
        errors.append({"code": "MODE_UNSUPPORTED", "polys": [],
                       "msg": "partial mode needs split-node lists; own_lists is 'untrusted'"})
    if off_plane:
        warnings.append({"code": "OFF_PLANE", "polys": off_plane,
                         "msg": f"{len(off_plane)} warped face(s) kept, worst {max_dev:.4g}"})
    b = v["subobj_basis"] or ()
    skewed = [s for s in range(len(b) // 9) if v["subobj_parent"][s] >= 0 and any(
        abs(sum(b[9 * s + 3 * i + k] * b[9 * s + 3 * j + k] for k in range(3)) - (i == j)) > 1e-3
        for i in range(3) for j in range(3))]
    if skewed:
        warnings.append({"code": "SUBOBJECT_BASIS", "polys": [], "subobjects": skewed,
                         "msg": f"subobject(s) {skewed}: the basis is not a rotation; it is used as given"})
    input_bytes = sum(rec_size(p) for p in range(P))
    report = {
        "ok": False, "built": False, "backend": "stub", "version": VERSION, "mode": o.mode,
        "strategy_used": "none", "seed": o.seed, "restarts_done": 0,
        "cut_rule": 0.0,  # input order is kept: params.cut_rule is not applied
        "traversal": {f: getattr(o.traversal, f) for f in T.Traversal.__dataclass_fields__},
        "budgets": {"pgon_bytes": input_bytes, "pgon_limit": o.pgon_limit, "node_bytes": 0,
                    "node_limit": o.node_limit, "verts": V, "vert_limit": 65535, "fits": False,
                    "over_before_cuts": input_bytes > o.pgon_limit},
        "counts": _empty_counts(P, max_dev), "per_subobject": [],
        "timing_ms": {}, "self_check": None, "warnings": warnings, "errors": errors,
    }
    if errors:  # no build, every array empty (core.md 3.3)
        report["timing_ms"] = {"total": (time.perf_counter() - t0) * 1000.0}
        return T.make_result(report=report)

    # draw order per subobject: input order; partial mode draws the opaque polygons first
    reverse = o.traversal.list_order == "reverse"
    draw = []
    for polys in by_sub:
        if o.mode == "partial":
            polys = ([p for p in polys if not flags[p] & T.FLAG_TRANSLUCENT]
                     + [p for p in polys if flags[p] & T.FLAG_TRANSLUCENT])
        draw.append(polys[::-1] if reverse else polys)

    # polygon chunk: grouped by subobject, in the order of the node lists
    order = [p for polys in draw for p in polys]
    out_id = {p: q for q, p in enumerate(order)}
    pls, lvo, lco, offs = [0], [], [], []
    off = 0
    sub_pgon = [0] * S
    for p in order:
        a, b = ls[p], ls[p + 1]
        lvo += v["loop_vertex"][a:b]
        lco += range(a, b)
        pls.append(len(lvo))
        offs.append(off)
        off += rec_size(p)
        sub_pgon[v["poly_subobject"][p]] += rec_size(p)
    pgon_bytes = off

    children = [[] for _ in range(S)]
    for c, par in enumerate(v["subobj_parent"]):
        if par >= 0:
            children[par].append(c)
    rows = []  # (type, a, b, list, subobject); a/b: -1, ("sub", s) or ("row", i)
    sub_row = []
    for s in range(S):
        sub_row.append(len(rows))
        rows.append((4, s, -1, [], s))
        lst = [out_id[p] for p in draw[s]]
        kids = children[s]
        if not kids:
            rows.append((0, -1, -1, lst, s))
        elif len(kids) == 1:
            rows.append((2, ("sub", kids[0]), -1, lst, s))
        else:  # fork chain (core.md 3.3): behind = child i, front = next fork or the last child
            for i, k in enumerate(kids[:-1]):
                nxt = ("sub", kids[-1]) if i == len(kids) - 2 else ("row", len(rows) + 1)
                rows.append((1, ("sub", k), nxt, lst if i == 0 else [], s))

    def ref(r):
        if isinstance(r, int):
            return r
        return sub_row[r[1]] if r[0] == "sub" else r[1]

    n = dict(node_type=[], node_offset=[], node_a=[], node_b=[], node_plane=[],
             node_plane_poly=[], node_sphere=[], node_list_start=[0], node_list=[], node_before=[])
    noff = 0
    sub_node = [0] * S
    for t, a, b, lst, s in rows:
        size = NODE_SIZE[t] + 2 * len(lst)
        n["node_type"].append(t)
        n["node_offset"].append(noff)
        noff += size
        sub_node[s] += size
        n["node_a"].append(ref(a))
        n["node_b"].append(ref(b))
        n["node_plane"] += [0.0] * 4
        n["node_plane_poly"].append(-1)
        n["node_sphere"] += v["subobj_sphere"][4 * s:4 * s + 4]
        n["node_list"] += lst
        n["node_list_start"].append(len(n["node_list"]))
        n["node_before"].append(len(lst))
    node_bytes = noff

    if pgon_bytes > o.pgon_limit:
        errors.append({"code": "PGON_BUDGET", "polys": [],
                       "msg": f"{pgon_bytes}/{o.pgon_limit} bytes, over before any cut"})
    if node_bytes > o.node_limit:
        errors.append({"code": "NODE_BUDGET", "polys": [], "msg": f"{node_bytes}/{o.node_limit} bytes"})
    if P > 65535:
        errors.append({"code": "TOO_MANY_POLYS", "polys": [], "msg": f"{P} polygons"})
    if V > 65535:
        errors.append({"code": "TOO_MANY_VERTS", "polys": [], "msg": f"{V} vertices"})
    types = n["node_type"]
    counts = _empty_counts(P, max_dev)
    counts.update(polys_out=P, fork_nodes=types.count(1), raw_nodes=types.count(0),
                  call_nodes=types.count(2), depth_max=1 if S else 0, depth_mean=1.0 if S else 0.0)
    report.update(ok=not errors, built=True)
    idle = split_planes_distinct(v, subobject_eps(v, by_sub, o.epsilon))
    if idle:  # no tree here, so none is used
        report["split_planes"] = {"given": len(idle), "used": 0, "cuts": 0, "idle": idle}
    report["budgets"].update(pgon_bytes=pgon_bytes, node_bytes=node_bytes, fits=not errors)
    report["counts"] = counts
    report["per_subobject"] = [
        {"budgets": {"pgon_bytes": sub_pgon[s], "node_bytes": sub_node[s]},
         "counts": {"polys_in": len(by_sub[s]), "polys_out": len(by_sub[s]), "cuts": 0,
                    "split_nodes": 0, "depth_max": 1}} for s in range(S)]
    report["timing_ms"] = {"total": (time.perf_counter() - t0) * 1000.0}
    return T.make_result(report=report, poly_loop_start=pls, loop_vertex=lvo, loop_corner=lco,
                         poly_source=order, poly_offset=offs, subobj_node=sub_row, **n)
