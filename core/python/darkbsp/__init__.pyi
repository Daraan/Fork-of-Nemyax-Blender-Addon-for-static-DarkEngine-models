from collections.abc import Buffer, Mapping
from dataclasses import dataclass
from typing import Any, Literal

BACKEND: Literal["native", "stub"]
FLAG_TRANSLUCENT: int
FLAG_UNTEXTURED: int
DEFAULT_MODE: str
MODES: tuple[str, ...]
STRATEGIES: tuple[str, ...]
MAX_TIME_BUDGET_MS: int
MAX_PLANAR_TOL: float

@dataclass(frozen=True, slots=True)
class Mesh:
    vertices: Buffer
    poly_loop_start: Buffer
    loop_vertex: Buffer
    poly_flags: Buffer
    poly_subobject: Buffer
    subobj_parent: Buffer
    subobj_sphere: Buffer
    subobj_anchor: Buffer
    poly_planes: Buffer | None = None
    # Where each subobject sits in its parent, and its joint. All three or none (ValueError
    # otherwise, also for a wrong length, a non-finite value or a motion above 2). Without
    # them every subobject is unturned and fixed.
    # f32[9*S], row-major 3x3 B, column vectors: p_parent = B * p_child + subobj_anchor. The
    # rotation part of the child's matrix (Blender matrix_basis, local to the parent). Root:
    # identity. A B that is not a rotation is used as given, with warning SUBOBJECT_BASIS.
    subobj_basis: Buffer | None = None
    # u8[S]: 0 none, 1 rotate, 2 slide. The axis is the subobject's own x axis, as the
    # exporter and the importer assume; not verified in the engine.
    subobj_motion: Buffer | None = None
    # f32[2*S]: min, max exactly as written to the file's subobject record: radians for
    # rotate (Blender's Limit Rotation min_x / max_x), model units for slide.
    subobj_range: Buffer | None = None
    # Split planes set by hand, both or neither: f32[4*K] (nx, ny, nz, d) with a unit normal,
    # in the space of subobject split_subobject[k] (u32[K]). A node that has to split takes one
    # before the builder's own planes; report["split_planes"] = {given, used, cuts, idle}.
    split_planes: Buffer | None = None
    split_subobject: Buffer | None = None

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
    mode: str = ...
    strategy: str = "auto"
    seed: int = 0
    time_budget_ms: int = 5000
    threads: int = 0
    epsilon: float = 0.0
    planar_tol: float = 0.01
    pgon_limit: int = 65535
    node_limit: int = 65535
    self_check: bool = True
    traversal: Traversal = ...
    params: Mapping[str, float] = ...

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
    report: dict[str, Any]

def build(mesh: Mesh, options: Options | None = None) -> Result: ...
class Job:
    def share(self) -> float: ...
    def done(self) -> bool: ...
    def cancel(self) -> None: ...
    def result(self) -> Result: ...
def start(mesh: Mesh, options: Options | None = None) -> Job: ...
def version() -> str: ...
def make_result(report: dict[str, Any] | None = None, **lists: list[Any]) -> Result: ...
