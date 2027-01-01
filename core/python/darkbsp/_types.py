"""Types shared by the native module and the stub (docs/design/core.md section 3). Stdlib only."""

import json
import math
from array import array
from dataclasses import asdict, dataclass, field

FLAG_TRANSLUCENT = 1   # order-sensitive in partial mode
FLAG_UNTEXTURED = 2    # polygon record is 13 + 4n bytes instead of 13 + 6n
FLAG_NO_COVER = 4      # hides nothing behind it: its texture has holes (params.hidden)

# NewDark does not depth-test the faces of an object with the property Transparency (alpha) (DromEd,
# 2026-12-29; core.md section 2), so only full mode is right for every object.
DEFAULT_MODE = "full"

MODES = ("full", "partial")
STRATEGIES = ("auto", "none", "greedy", "lookahead", "restarts", "baseline_old", "baseline_qbsp",
              "visible")
MAX_TIME_BUDGET_MS = 120000
DEFAULT_WORK_LIMIT = 250_000_000  # lookahead work limit, as the core's DEFAULT_WORK_LIMIT
MAX_PLANAR_TOL = 0.1
_TRAVERSAL_VALUES = {
    "plane_d_sign": (1, -1),
    "eye_front_first": ("behind", "front"),
    "list_order": ("forward", "reverse"),
    "own_lists": ("before_children_after", "before_only", "untrusted"),
    "on_plane": ("facing_child", "node_before", "node_after"),
    "empty_child": ("raw0", "offset0", "offsetFFFF"),
    "backface_cull": (True, False),
    "depth": ("auto", "painter", "zbuffer_opaque"),
}


@dataclass(frozen=True, slots=True)
class Mesh:
    vertices: object         # f32[3V]  subobject-local coordinates, the f32 values written to the file
    poly_loop_start: object  # u32[P+1] first loop of each polygon, plus L at the end
    loop_vertex: object      # u32[L]   vertex index per corner; counter-clockwise = front
    poly_flags: object       # u8[P]    FLAG_* bits
    poly_subobject: object   # u32[P]
    subobj_parent: object    # i32[S]   -1 = root; a parent comes before its children
    subobj_sphere: object    # f32[4S]  centre + radius; copied into every node of that subobject
    subobj_anchor: object    # f32[3S]  joint origin in the parent's space
    poly_planes: object = None   # f32[4P] (nx, ny, nz, d) with n.p + d = 0, the values Python writes
    # Where each subobject sits in its parent and how its joint moves (core.md 3.2). All three
    # or none; without them every subobject is unturned and fixed.
    subobj_basis: object = None  # f32[9S]  row-major 3x3 B: p_parent = B * p + subobj_anchor
    subobj_motion: object = None  # u8[S]   0 none, 1 rotate about local x, 2 slide along local x
    subobj_range: object = None  # f32[2S]  joint min, max as in the file: radians / model units
    # Split planes set by hand (K of them; both or neither). A tree node that has to split takes
    # one before the planes the builder finds (core.md 5.3a).
    split_planes: object = None     # f32[4K] (nx, ny, nz, d), unit normal, in its subobject's space
    split_subobject: object = None  # u32[K]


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
    time_budget_ms: int = 0  # wall-clock cap on the search, 0 = off (then the result is reproducible)
    work_limit: int = DEFAULT_WORK_LIMIT  # counted lookahead work; 0 = auto does not search
    threads: int = 0
    epsilon: float = 0.0
    planar_tol: float = 0.01
    pgon_limit: int = 65535
    node_limit: int = 65535
    self_check: bool = True
    traversal: Traversal = Traversal()
    params: dict = field(default_factory=dict)


RESULT_TYPES = {
    "new_vertices": "f", "new_vert_src": "I", "new_vert_t": "f", "new_vert_subobject": "I",
    "poly_loop_start": "I", "loop_vertex": "I", "loop_corner": "I", "poly_source": "I",
    "poly_offset": "I", "corner_src": "I", "corner_t": "f", "node_type": "B",
    "node_offset": "I", "node_a": "i", "node_b": "i", "node_plane": "f",
    "node_plane_poly": "i", "node_sphere": "f", "node_list_start": "I", "node_list": "I",
    "node_before": "I", "subobj_node": "I",
}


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


def make_result(report=None, **lists):
    """Result from plain lists (missing fields are empty), as typed memoryviews."""
    return Result(report=report if report is not None else {"ok": True, "warnings": [], "errors": []},
                  **{k: memoryview(array(t, lists.get(k, []))) for k, t in RESULT_TYPES.items()})


def result_from_bytes(raw, report):
    """Result from the native module's dict of little-endian bytes."""
    return Result(report=report,
                  **{k: memoryview(raw[k]).cast(t) for k, t in RESULT_TYPES.items()})


def check_options(o):
    """ValueError for an option value outside the documented set (core.md 3.4)."""
    def bad(what):
        raise ValueError(f"darkbsp options: {what}")
    if o.mode not in MODES:
        bad(f"mode {o.mode!r}")
    if o.strategy not in STRATEGIES:
        bad(f"strategy {o.strategy!r}")
    if not (isinstance(o.planar_tol, (int, float)) and 0.0 <= o.planar_tol <= MAX_PLANAR_TOL):
        bad(f"planar_tol {o.planar_tol!r} (0 to {MAX_PLANAR_TOL})")
    if not (isinstance(o.epsilon, (int, float)) and math.isfinite(o.epsilon) and o.epsilon >= 0.0):
        bad(f"epsilon {o.epsilon!r}")
    for name in ("seed", "time_budget_ms", "work_limit", "threads", "pgon_limit", "node_limit"):
        v = getattr(o, name)
        if not isinstance(v, int) or isinstance(v, bool) or v < 0:
            bad(f"{name} {v!r}")
    for name, allowed in _TRAVERSAL_VALUES.items():
        v = getattr(o.traversal, name)
        if v not in allowed or (isinstance(v, bool) != isinstance(allowed[0], bool)):
            bad(f"traversal.{name} {v!r}")
    if o.traversal.on_plane != "facing_child":
        bad(f"traversal.on_plane {o.traversal.on_plane!r} is only read by the checker; the builder needs 'facing_child'")


def options_json(o):
    d = asdict(o)
    d["params"] = {str(k): float(v) for k, v in o.params.items()}
    return json.dumps(d)


_KINDS = {"vertices": "f", "poly_loop_start": "I", "loop_vertex": "I", "poly_flags": "B",
          "poly_subobject": "I", "subobj_parent": "i", "subobj_sphere": "f", "subobj_anchor": "f",
          "poly_planes": "f", "subobj_basis": "f", "subobj_motion": "B", "subobj_range": "f",
          "split_planes": "f", "split_subobject": "I"}
_JOINT = ("subobj_basis", "subobj_motion", "subobj_range")


def _view(name, buf, kind):
    try:
        mv = memoryview(buf)
    except TypeError:
        raise ValueError(f"darkbsp mesh: {name} is not a buffer") from None
    size = 1 if kind == "B" else 4
    fmt = mv.format.lstrip("@=<")
    if size == 4 and mv.itemsize == 1 and fmt in ("B", "b", "c"):
        if mv.nbytes % 4:
            raise ValueError(f"darkbsp mesh: {name}: {mv.nbytes} bytes is not a multiple of 4")
        return memoryview(mv.tobytes()).cast(kind)  # raw bytes are little-endian
    ok = ("f",) if kind == "f" else ("B", "b") if kind == "B" else ("I", "i", "L", "l")
    if mv.itemsize != size or fmt not in ok:
        raise ValueError(f"darkbsp mesh: {name}: buffer format {mv.format!r}, item size "
                         f"{mv.itemsize}; expected {'float32' if kind == 'f' else f'{size * 8}-bit integers'}")
    if not mv.c_contiguous:
        return memoryview(mv.tobytes()).cast(kind)  # copies; non-contiguous input is rare
    return mv.cast("B").cast(kind)


def mesh_views(mesh):
    """The mesh buffers as typed memoryviews, with the length checks. Index checks are the
    backend's. Raises ValueError."""
    v = {name: (None if getattr(mesh, name) is None else _view(name, getattr(mesh, name), kind))
         for name, kind in _KINDS.items()}
    P, S = len(v["poly_flags"]), len(v["subobj_parent"])

    def need(name, n, what):
        if len(v[name]) != n:
            raise ValueError(f"darkbsp mesh: {name} has {len(v[name])} items, expected {n} ({what})")
    if len(v["vertices"]) % 3:
        raise ValueError("darkbsp mesh: vertices is not a multiple of 3 floats")
    need("poly_loop_start", P + 1, "P + 1")
    need("poly_subobject", P, "P")
    need("subobj_sphere", 4 * S, "4 S")
    need("subobj_anchor", 3 * S, "3 S")
    if v["poly_planes"] is not None:
        need("poly_planes", 4 * P, "4 P")
    if (v["split_planes"] is None) != (v["split_subobject"] is None):
        raise ValueError("darkbsp mesh: split_planes and split_subobject come together")
    if v["split_planes"] is not None:
        need("split_planes", 4 * len(v["split_subobject"]), "4 per split_subobject")
        planes = v["split_planes"]
        if any(i >= S for i in v["split_subobject"]):
            raise ValueError("darkbsp mesh: split_subobject index out of range")
        if not all(abs(math.hypot(*planes[i:i + 3]) - 1.0) <= 1e-3 and math.isfinite(planes[i + 3])
                   for i in range(0, len(planes), 4)):
            raise ValueError("darkbsp mesh: split_planes: not a finite plane with a unit normal")
    given = [name for name in _JOINT if v[name] is not None]
    if given:
        if len(given) != len(_JOINT):
            raise ValueError(f"darkbsp mesh: {', '.join(_JOINT)} come together; only {', '.join(given)} given")
        need("subobj_basis", 9 * S, "9 S")
        need("subobj_motion", S, "S")
        need("subobj_range", 2 * S, "2 S")
        if any(t > 2 for t in v["subobj_motion"]):
            raise ValueError("darkbsp mesh: subobj_motion is 0 (none), 1 (rotate) or 2 (slide)")
        if not all(math.isfinite(x) for name in ("subobj_basis", "subobj_range") for x in v[name]):
            raise ValueError("darkbsp mesh: subobj_basis or subobj_range is not finite")
    return v
