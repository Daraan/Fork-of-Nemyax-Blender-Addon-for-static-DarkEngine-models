"""darkbsp: BSP ordering for Dark Engine .bin models (docs/design/core.md section 3).

`build(mesh, options)` runs the native core (`darkbsp._native`, Rust) if it can be imported, and
the pure-Python stub otherwise. `BACKEND` says which; the stub does no sorting.
Set DARKBSP_FORCE_STUB=1 to use the stub although the native module is present.
"""

import json
import os

from . import _stub
from ._types import (DEFAULT_MODE, FLAG_TRANSLUCENT, FLAG_UNTEXTURED, MAX_PLANAR_TOL,
                     MAX_TIME_BUDGET_MS, DEFAULT_WORK_LIMIT, MODES, STRATEGIES, Mesh, Options, Result, Traversal,
                     check_options, make_result, mesh_views, options_json, result_from_bytes)

try:
    if os.environ.get("DARKBSP_FORCE_STUB"):
        raise ImportError("stub forced")
    from . import _native
    BACKEND = "native"
except ImportError:
    _native = None
    BACKEND = "stub"

__all__ = ["BACKEND", "DEFAULT_MODE", "FLAG_TRANSLUCENT", "FLAG_UNTEXTURED", "MAX_PLANAR_TOL",
           "MAX_TIME_BUDGET_MS", "DEFAULT_WORK_LIMIT", "MODES", "STRATEGIES", "Mesh", "Options", "Result", "Traversal",
           "build", "make_result", "version"]

_ORDER = ("vertices", "poly_loop_start", "loop_vertex", "poly_flags", "poly_subobject",
          "subobj_parent", "subobj_sphere", "subobj_anchor", "poly_planes",
          "subobj_basis", "subobj_motion", "subobj_range")


def version():
    return _native.version() if _native else _stub.VERSION


def build(mesh, options=None):
    """Order the polygons of a whole model. Raises ValueError for malformed input; everything
    else is in `Result.report` (`ok`, `errors`, `warnings`)."""
    if _native is None:
        return _stub.build(mesh, options)
    o = options if options is not None else Options()
    check_options(o)
    v = mesh_views(mesh)
    raw = _native.build(*(None if v[k] is None else v[k].tobytes() for k in _ORDER), options_json(o))
    return result_from_bytes(raw, json.loads(raw["report"]))
