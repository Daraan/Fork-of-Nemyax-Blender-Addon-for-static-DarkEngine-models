"""Test-only fake of the `darkbsp` package (docs/design/core.md section 3, branch core/bsp).

shortcut: replace with core/python/darkbsp when M0 lands. This fake covers only
- strategy "none": one list per subobject in input order, legacy node layout (core.md 5.4);
  any other strategy falls back to "none" with a warning, as the planned stub does;
- budgets, counts and a planarity / convexity check that reports NOT_PLANAR / NOT_CONVEX
  (codes assumed; core.md names only NOT_CONVEX);
- `make_result()`, so tests can hand-build Results with split nodes and cut fragments.
It never cuts and never builds a tree. Stdlib only, importable as `darkbsp`.
"""

import time
from array import array
from dataclasses import dataclass, field

BACKEND = "fake"
FLAG_TRANSLUCENT = 1
FLAG_UNTEXTURED = 2
DEFAULT_MODE = "full"


def version():
    return "0.0.0-fake"


@dataclass(frozen=True, slots=True)
class Mesh:
    vertices: object
    poly_loop_start: object
    loop_vertex: object
    poly_flags: object
    poly_subobject: object
    subobj_parent: object
    subobj_sphere: object
    subobj_anchor: object
    poly_planes: object = None


@dataclass(frozen=True, slots=True)
class Traversal:
    name: str = "H0"
    plane_d_sign: int = 1
    eye_front_first: str = "behind"
    list_order: str = "forward"
    own_lists: str = "before_children_after"
    on_plane: str = "facing_child"
    empty_child: str = "raw0"
    backface_cull: bool = True
    depth: str = "auto"


@dataclass(frozen=True, slots=True)
class Options:
    mode: str = DEFAULT_MODE
    strategy: str = "auto"
    seed: int = 0
    time_budget_ms: int = 5000
    threads: int = 0
    epsilon: float = 0.0
    pgon_limit: int = 65535
    node_limit: int = 65535
    self_check: bool = True
    traversal: Traversal = Traversal()
    params: dict = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class Result:
    new_vertices: memoryview
    new_vert_src: memoryview
    new_vert_t: memoryview
    new_vert_subobject: memoryview
    poly_loop_start: memoryview
    loop_vertex: memoryview
    loop_corner: memoryview
    poly_source: memoryview
    poly_offset: memoryview
    corner_src: memoryview
    corner_t: memoryview
    node_type: memoryview
    node_offset: memoryview
    node_a: memoryview
    node_b: memoryview
    node_plane: memoryview
    node_plane_poly: memoryview
    node_sphere: memoryview
    node_list_start: memoryview
    node_list: memoryview
    node_before: memoryview
    subobj_node: memoryview
    report: dict


_TYPES = {"new_vertices": "f", "new_vert_src": "I", "new_vert_t": "f", "new_vert_subobject": "I",
          "poly_loop_start": "I", "loop_vertex": "I", "loop_corner": "I", "poly_source": "I",
          "poly_offset": "I", "corner_src": "I", "corner_t": "f", "node_type": "B",
          "node_offset": "I", "node_a": "i", "node_b": "i", "node_plane": "f",
          "node_plane_poly": "i", "node_sphere": "f", "node_list_start": "I", "node_list": "I",
          "node_before": "I", "subobj_node": "I"}


def make_result(report=None, **lists):
    """Result from plain lists (missing fields are empty), as typed memoryviews."""
    return Result(report=report or {"ok": True, "backend": BACKEND, "warnings": [], "errors": []},
                  **{k: memoryview(array(t, lists.get(k, []))) for k, t in _TYPES.items()})


NODE_SIZE = {0: 19, 1: 31, 2: 23, 4: 3}


def _check_polys(m, P):
    """NOT_PLANAR / NOT_CONVEX against poly_planes (fake-only check, tolerance 1e-4)."""
    errors = {"NOT_PLANAR": [], "NOT_CONVEX": []}
    v = m.vertices
    for p in range(P):
        a, b = m.poly_loop_start[p], m.poly_loop_start[p + 1]
        pts = [tuple(v[3 * m.loop_vertex[i] + k] for k in range(3)) for i in range(a, b)]
        n = [m.poly_planes[4 * p + k] for k in range(3)]
        d = m.poly_planes[4 * p + 3]
        if any(abs(sum(n[k] * q[k] for k in range(3)) + d) > 1e-4 for q in pts):
            errors["NOT_PLANAR"].append(p)
            continue
        for i in range(len(pts)):
            q0, q1, q2 = pts[i - 2], pts[i - 1], pts[i]
            e1 = [q1[k] - q0[k] for k in range(3)]
            e2 = [q2[k] - q1[k] for k in range(3)]
            c = [e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2],
                 e1[0] * e2[1] - e1[1] * e2[0]]
            if sum(c[k] * n[k] for k in range(3)) < -1e-9:
                errors["NOT_CONVEX"].append(p)
                break
    return [{"code": c, "polys": ps, "msg": f"{len(ps)} polygon(s)"} for c, ps in errors.items() if ps]


def build(mesh, options=Options()):
    t0 = time.perf_counter()
    m = mesh
    P = len(m.poly_flags)
    S = len(m.subobj_parent)
    if len(m.poly_loop_start) != P + 1 or len(m.poly_subobject) != P:
        raise ValueError("buffer lengths do not match")
    warnings = [{"code": "STUB_BACKEND", "polys": [], "msg": "fake darkbsp (tests only), no sorting"}]
    if options.strategy != "none":
        warnings.append({"code": "STRATEGY_FALLBACK", "polys": [],
                         "msg": f"strategy {options.strategy!r} not in the fake, used 'none'"})
    errors = _check_polys(m, P) if m.poly_planes is not None else []

    by_sub = [[p for p in range(P) if m.poly_subobject[p] == s] for s in range(S)]
    order = [p for s in range(S) for p in by_sub[s]]
    pls, lv, lc, offs = [0], [], [], []
    off = 0
    for p in order:
        a, b = m.poly_loop_start[p], m.poly_loop_start[p + 1]
        lv += m.loop_vertex[a:b]
        lc += range(a, b)
        pls.append(len(lv))
        offs.append(off)
        off += 13 + (4 if m.poly_flags[p] & FLAG_UNTEXTURED else 6) * (b - a)
    pgon_bytes = off
    out_id = {p: i for i, p in enumerate(order)}

    children = [[c for c in range(S) if m.subobj_parent[c] == s] for s in range(S)]
    rows = []  # (type, a, b, list, sub) with a/b as ("sub", i) / ("row", i) refs
    sub_row = []
    for s in range(S):
        sub_row.append(len(rows))
        rows.append((4, s, -1, [], s))
        lst = [out_id[p] for p in by_sub[s]]
        kids = children[s]
        if not kids:
            rows.append((0, -1, -1, lst, s))
        elif len(kids) == 1:
            rows.append((2, ("sub", kids[0]), -1, lst, s))
        else:  # dummy-split chain: behind = child, front = next split (last: last child)
            for i, k in enumerate(kids[:-1]):
                nxt = ("sub", kids[-1]) if i == len(kids) - 2 else ("row", len(rows) + 1)
                rows.append((1, ("sub", k), nxt, lst if i == 0 else [], s))

    def ref(r):
        if r == -1 or isinstance(r, int):
            return r
        return sub_row[r[1]] if r[0] == "sub" else r[1]

    lists = dict(node_type=[], node_offset=[], node_a=[], node_b=[], node_plane=[],
                 node_plane_poly=[], node_sphere=[], node_list_start=[0], node_list=[],
                 node_before=[])
    noff = 0
    for t, a, b, lst, s in rows:
        lists["node_type"].append(t)
        lists["node_offset"].append(noff)
        noff += NODE_SIZE[t] + (2 * len(lst) if t != 4 else 0)
        lists["node_a"].append(ref(a))
        lists["node_b"].append(ref(b))
        lists["node_plane"] += [0.0] * 4
        lists["node_plane_poly"].append(-1)
        lists["node_sphere"] += m.subobj_sphere[4 * s:4 * s + 4]
        lists["node_list"] += lst
        lists["node_list_start"].append(len(lists["node_list"]))
        lists["node_before"].append(len(lst))
    node_bytes = noff
    V = len(m.vertices) // 3
    fits = pgon_bytes <= options.pgon_limit and node_bytes <= options.node_limit and V <= 65535
    if not fits:
        errors.append({"code": "OVER_BUDGET", "polys": [],
                       "msg": f"pgon {pgon_bytes}/{options.pgon_limit}, node {node_bytes}/{options.node_limit}"})
    n_types = lists["node_type"]
    report = {
        "ok": not errors, "backend": BACKEND, "version": version(), "mode": options.mode,
        "strategy_used": "none", "seed": options.seed, "restarts_done": 0,
        "traversal": {f: getattr(options.traversal, f) for f in Traversal.__dataclass_fields__},
        "budgets": {"pgon_bytes": pgon_bytes, "pgon_limit": options.pgon_limit,
                    "node_bytes": node_bytes, "node_limit": options.node_limit,
                    "verts": V, "vert_limit": 65535, "fits": fits},
        "counts": {"polys_in": P, "polys_out": P, "cuts": 0, "verts_new": 0,
                   "split_nodes": 0, "raw_nodes": n_types.count(0), "call_nodes": n_types.count(2),
                   "depth_max": 1, "depth_mean": 1.0},
        "timing_ms": {"build": (time.perf_counter() - t0) * 1000.0},
        "warnings": warnings, "errors": errors,
    }
    return make_result(report=report, poly_loop_start=pls, loop_vertex=lv, loop_corner=lc,
                       poly_source=order, poly_offset=offs,
                       subobj_node=sub_row, **lists)
