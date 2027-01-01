"""darkbsp: BSP ordering for Dark Engine .bin models (docs/design/core.md section 3).

`build(mesh, options)` runs the native core (`darkbsp._native`, Rust) if it can be imported, and
the pure-Python stub otherwise. `BACKEND` says which; the stub does no sorting.
Set DARKBSP_FORCE_STUB=1 to use the stub although the native module is present.
"""

import json
import os

from . import _stub
from ._types import (DEFAULT_MODE, FLAG_NO_COVER, FLAG_TRANSLUCENT, FLAG_UNTEXTURED, MAX_PLANAR_TOL,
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

__all__ = ["BACKEND", "DEFAULT_MODE", "FLAG_NO_COVER", "FLAG_TRANSLUCENT", "FLAG_UNTEXTURED", "MAX_PLANAR_TOL",
           "MAX_TIME_BUDGET_MS", "DEFAULT_WORK_LIMIT", "MODES", "STRATEGIES", "Mesh", "Options", "Result", "Traversal",
           "build", "make_result", "start", "version"]

_ORDER = ("vertices", "poly_loop_start", "loop_vertex", "poly_flags", "poly_subobject",
          "subobj_parent", "subobj_sphere", "subobj_anchor", "poly_planes",
          "subobj_basis", "subobj_motion", "subobj_range", "split_planes", "split_subobject")


def version():
    return _native.version() if _native else _stub.VERSION


def build(mesh, options=None):
    """Order the polygons of a whole model. Raises ValueError for malformed input; everything
    else is in `Result.report` (`ok`, `errors`, `warnings`)."""
    if _native is None:
        return _stub.build(mesh, options)
    raw = _native.build(*_arguments(mesh, options))
    return result_from_bytes(raw, json.loads(raw["report"]))


def _arguments(mesh, options):
    o = options if options is not None else Options()
    check_options(o)
    v = mesh_views(mesh)
    return *(None if v[k] is None else v[k].tobytes() for k in _ORDER), options_json(o)


class Job:
    """A build running on a native thread, from `start`. Dropping it cancels the build."""

    def __init__(self, job):
        self._job = job
        self.share = job.share  # () -> used share of the search's work limit, 0 to 1
        self.done = job.done  # () -> True once result() does not have to wait
        self.cancel = job.cancel  # (): stop soon; result() then raises RuntimeError

    def result(self):
        """The Result, as from `build`. Waits for it; once only."""
        raw = self._job.result()
        return result_from_bytes(raw, json.loads(raw["report"]))


def start(mesh, options=None):
    """`build` in the background: returns a Job at once. Native core only."""
    return Job(_native.start(*_arguments(mesh, options)))
