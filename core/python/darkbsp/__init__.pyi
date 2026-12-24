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
def version() -> str: ...
def make_result(report: dict[str, Any] | None = None, **lists: list[Any]) -> Result: ...
