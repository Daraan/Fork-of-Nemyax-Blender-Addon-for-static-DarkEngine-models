"""Test model (tests/models, `dark-bin-test-model/1`) -> IR (`dark-bin-ir/1`), without Blender.

Fills what Blender would compute: face normals (Newell), vertex normals (normalised sum of the
adjacent face normals), the model bounding box (vertices through the parent matrices), the V
flip, and main's rule that a child without a joint is a rotating subobject. Stdlib only.

The values are close to, not equal to, Blender's float32 results, so writer output from this
IR matches the Blender fixtures in structure (counts, sizes, nodes), not byte for byte.
"""

import math

try:
    from . import writer
except ImportError:  # the plain Python tests put this folder on sys.path
    import writer


def _normalise(v):
    n = math.sqrt(sum(c * c for c in v))
    return [c / n for c in v] if n else [0.0, 0.0, 1.0]


def face_normal(pts):
    """Newell's method: robust for any planar (or nearly planar) polygon, CCW = front."""
    nx = ny = nz = 0.0
    for (x1, y1, z1), (x2, y2, z2) in zip(pts, pts[1:] + pts[:1]):
        nx += (y1 - y2) * (z1 + z2)
        ny += (z1 - z2) * (x1 + x2)
        nz += (x1 - x2) * (y1 + y2)
    return _normalise([nx, ny, nz])


def _matmul(a, b):
    return [[sum(a[i][k] * b[k][j] for k in range(4)) for j in range(4)] for i in range(4)]


def _apply(m, p):
    return [m[i][0] * p[0] + m[i][1] * p[1] + m[i][2] * p[2] + m[i][3] for i in range(3)]


def material_ir(m):
    """export_bin.material_ir with all switches on: custom properties ("props") DBL and bright;
    TRANSP / ILLUM only for a material without the Principled BSDF ("principled": false)."""
    props = m.get("props", {})
    if m.get("principled", True):
        alpha, emission = m["alpha"], 0.0
    else:
        alpha, emission = writer.transp_alpha(props.get("TRANSP", 1.0)), float(props.get("ILLUM", 0.0))
    ir = {"name": m["name"], "alpha": alpha, "emission": emission, "transparent": m["transparent"]}
    if props.get("DBL"):
        ir["double_sided"] = True
    if props.get("bright"):
        ir["bright"] = True
    split = m.get("split") or ("drop" if props.get("TRANSP") == 100 else None)  # export_bin.split_mode
    if split:
        ir["split"] = split
    return ir


def to_ir(model, use_trans=True, use_illum=True):
    """The IR before the IR transforms (writer.double_sided is the caller's step)."""
    subs = []
    world = []
    for s in model["subobjects"]:
        parent = s["parent"]
        world.append(s["matrix"] if parent is None else _matmul(world[parent], s["matrix"]))
        vs = s["vertices"]
        normals = [face_normal([vs[k] for k in p["v"]]) for p in s["polygons"]]
        acc = [[0.0, 0.0, 0.0] for _ in vs]
        for p, n in zip(s["polygons"], normals):
            for k in p["v"]:
                acc[k] = [a + b for a, b in zip(acc[k], n)]
        motion = dict(s["motion"])
        if parent is not None and motion["type"] == "none":
            motion["type"] = "rotate"  # main: a child without a constraint rotates (limits 0)
        subs.append({
            "name": s["name"], "parent": parent, "matrix": s["matrix"], "motion": motion,
            "joint": -1 if parent is None else 0, "vhots": s["vhots"], "vertices": vs,
            "normals": [_normalise(a) for a in acc],
            "polygons": [{"v": p["v"], "mat": p["mat"], "uv": [[u, 1.0 - v] for u, v in p["uv"]],
                          "normal": n} for p, n in zip(s["polygons"], normals)],
        })
    materials = [material_ir(m) for m in model["materials"]]
    pts = []  # without the vertices only split-and-drop faces use, as the exporter's bounding box
    for i, s in enumerate(model["subobjects"]):
        dropped = {k for p in s["polygons"] if materials[p["mat"]].get("split") == "drop" for k in p["v"]}
        dropped -= {k for p in s["polygons"] if materials[p["mat"]].get("split") != "drop" for k in p["v"]}
        pts += [_apply(world[i], v) for k, v in enumerate(s["vertices"]) if k not in dropped]
    pts = pts or [[0.0, 0.0, 0.0]]  # every face dropped: writer.split_off refuses the model
    return {
        "schema": "dark-bin-ir/1",
        "use_trans": use_trans,
        "use_illum": use_illum,
        "bbox": {"min": [min(p[i] for p in pts) for i in range(3)],
                 "max": [max(p[i] for p in pts) for i in range(3)]},
        "materials": materials,
        "subobjects": subs,
    }
