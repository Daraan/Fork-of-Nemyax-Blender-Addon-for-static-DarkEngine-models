"""Generate the synthetic test models as JSON (pure stdlib, no bpy).

Usage: python tests/models/gen_models.py
Writes tests/models/<name>.json. Output is deterministic; rerunning must not change any file.
Schema: tests/models/README.md.
"""

import json
import math
import random
from pathlib import Path

OUT_DIR = Path(__file__).resolve().parent
SCHEMA = "dark-bin-test-model/1"
IDENTITY = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]]

OPAQUE = {"name": "stone", "transparent": False, "alpha": 1.0}
GLASS = {"name": "glass", "transparent": True, "alpha": 0.5}
LEAF = {"name": "leaf", "transparent": True, "alpha": 0.8}
# WIP branch material switches (custom properties, see README.md)
CARD = {"name": "card", "transparent": True, "alpha": 0.8, "props": {"DBL": 1}}
LAMP = {"name": "lamp", "transparent": False, "alpha": 1.0, "props": {"bright": 1}}
GHOST = {"name": "ghost", "transparent": True, "alpha": 0.4, "principled": False,
         "props": {"TRANSP": 0.4, "ILLUM": 0.6}}


def r4(x):
    # Rounded coordinates keep the JSON short and exact in float32.
    return round(x, 4) + 0.0  # + 0.0 turns -0.0 into 0.0


class Mesh:
    """Accumulates vertices and polygons for one subobject."""

    def __init__(self):
        self.vertices = []
        self.polygons = []

    def poly(self, pts, mat, uvs=None):
        base = len(self.vertices)
        self.vertices.extend([[r4(c) for c in p] for p in pts])
        if uvs is None:
            uvs = default_uvs(len(pts))
        self.polygons.append({"v": list(range(base, base + len(pts))), "mat": mat,
                              "uv": [[r4(u), r4(v)] for u, v in uvs]})

    def box(self, center, size, mat):
        """Axis-aligned box, six quads, normals pointing outward, CCW seen from outside."""
        cx, cy, cz = center
        hx, hy, hz = (s / 2 for s in size)
        base = len(self.vertices)
        for sx, sy, sz in [(-1, -1, -1), (1, -1, -1), (1, 1, -1), (-1, 1, -1),
                           (-1, -1, 1), (1, -1, 1), (1, 1, 1), (-1, 1, 1)]:
            self.vertices.append([r4(cx + sx * hx), r4(cy + sy * hy), r4(cz + sz * hz)])
        quads = [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]
        for q in quads:
            self.polygons.append({"v": [base + i for i in q], "mat": mat, "uv": default_uvs(4)})

    def grid(self, origin, nx, ny, cell, mat):
        """Flat grid of nx*ny quads in the XY plane facing +Z, sharing vertices."""
        ox, oy, oz = origin
        base = len(self.vertices)
        for j in range(ny + 1):
            for i in range(nx + 1):
                self.vertices.append([r4(ox + i * cell), r4(oy + j * cell), r4(oz)])
        for j in range(ny):
            for i in range(nx):
                a = base + j * (nx + 1) + i
                self.polygons.append({"v": [a, a + 1, a + nx + 2, a + nx + 1], "mat": mat,
                                      "uv": default_uvs(4)})


def default_uvs(n):
    if n == 4:
        return [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]
    return [[r4(0.5 + 0.5 * math.cos(2 * math.pi * k / n)),
             r4(0.5 + 0.5 * math.sin(2 * math.pi * k / n))] for k in range(n)]


def sub(name, mesh, parent=None, matrix=None, motion="none", lo=0.0, hi=0.0, vhots=()):
    return {"name": name, "parent": parent, "matrix": matrix or IDENTITY,
            "motion": {"type": motion, "min": lo, "max": hi},
            "vhots": [{"id": i, "pos": list(p)} for i, p in vhots],
            "vertices": mesh.vertices, "polygons": mesh.polygons}


def translate(x, y, z):
    return [[1.0, 0.0, 0.0, x], [0.0, 1.0, 0.0, y], [0.0, 0.0, 1.0, z], [0.0, 0.0, 0.0, 1.0]]


def model(name, description, materials, subobjects):
    nbytes = sum(13 + 6 * len(p["v"]) for s in subobjects for p in s["polygons"])
    npolys = sum(len(s["polygons"]) for s in subobjects)
    return {"schema": SCHEMA, "name": name, "description": description,
            "info": {"polygons": npolys, "polygon_bytes": nbytes},
            "materials": materials, "subobjects": subobjects}


# --- models -----------------------------------------------------------------------------------

def cube_opaque():
    m = Mesh()
    m.box((0, 0, 0), (2, 2, 2), 0)
    return model("cube_opaque", "One opaque cube, 6 quads. Needs no ordering.",
                 [OPAQUE], [sub("cube", m)])


def nested_glass_boxes():
    m = Mesh()
    m.box((0, 0, 0), (4, 4, 4), 0)
    m.box((0, 0, 0), (2, 2, 2), 0)
    return model("nested_glass_boxes",
                 "A glass box inside a glass box. Inner box must be drawn between the far and "
                 "near walls of the outer box; no cut needed.",
                 [GLASS], [sub("boxes", m)])


def crossing_planes():
    m = Mesh()
    m.poly([(-2, 0, -2), (2, 0, -2), (2, 0, 2), (-2, 0, 2)], 0)   # faces -Y
    m.poly([(0, -2, -2), (0, 2, -2), (0, 2, 2), (0, -2, 2)], 0)   # faces +X
    return model("crossing_planes",
                 "Two transparent quads crossing in an X through each other. Needs a cut.",
                 [GLASS], [sub("cross", m)])


def cyclic_quads():
    """Three tilted sticks in a pinwheel; each lies above the next where they cross."""
    m = Mesh()
    r, half_len, half_w, slope = 1.0, 3.0, 0.25, 0.3
    for i in range(3):
        a = 2 * math.pi * i / 3
        d = (math.cos(a), math.sin(a))          # long axis
        n = (-d[1], d[0])                        # in-plane perpendicular
        o = (r * math.sin(a), -r * math.cos(a))  # (0, -r) rotated by a
        pts = []
        for t, s in [(-half_len, -1), (half_len, -1), (half_len, 1), (-half_len, 1)]:
            pts.append((o[0] + t * d[0] + s * half_w * n[0],
                        o[1] + t * d[1] + s * half_w * n[1],
                        slope * t))
        m.poly(pts, 0)
    return model("cyclic_quads",
                 "Three transparent quads overlapping cyclically (A over B over C over A) when "
                 "seen from above. No order without a cut.",
                 [GLASS], [sub("cycle", m)])


def foliage_cluster():
    """About 50 crossing alpha cards around a trunk axis, fixed seed."""
    rng = random.Random(292)
    m = Mesh()
    for _ in range(50):
        yaw = rng.uniform(0, math.pi)
        tilt = rng.uniform(-0.6, 0.6)
        cx, cy, cz = rng.uniform(-1, 1), rng.uniform(-1, 1), rng.uniform(0, 3)
        w, h = rng.uniform(0.6, 1.4), rng.uniform(0.6, 1.4)
        u = (math.cos(yaw), math.sin(yaw), 0.0)
        v = (-math.sin(yaw) * math.sin(tilt), math.cos(yaw) * math.sin(tilt), math.cos(tilt))
        pts = [(cx + su * w / 2 * u[0] + sv * h / 2 * v[0],
                cy + su * w / 2 * u[1] + sv * h / 2 * v[1],
                cz + su * w / 2 * u[2] + sv * h / 2 * v[2])
               for su, sv in [(-1, -1), (1, -1), (1, 1), (-1, 1)]]
        m.poly(pts, 0)
    return model("foliage_cluster",
                 "50 randomly placed, crossing transparent alpha cards (seed 292).",
                 [LEAF], [sub("leaves", m)])


def subobjects():
    """Root with 3 children (split chain > 2); child 'arm' with 2 children (split, 2);
    child 'door' with 1 child (call); leaves are raw nodes. Two vhots."""
    def boxmesh(size, mat):
        m = Mesh()
        m.box((0, 0, 0), size, mat)
        return m
    subs = [
        sub("base", boxmesh((4, 4, 1), 0), vhots=[(1, (0.0, 0.0, 0.5))]),
        sub("arm", boxmesh((0.5, 0.5, 2), 0), parent=0, matrix=translate(1.5, 0, 1.5),
            motion="rotate", lo=-0.5, hi=0.5),
        sub("arma", boxmesh((0.3, 0.3, 0.3), 1), parent=1, matrix=translate(0, 0, 1.2)),
        sub("armb", boxmesh((0.3, 0.3, 0.3), 1), parent=1, matrix=translate(0, 0.4, 1.2),
            vhots=[(2, (0.0, 0.0, 0.2))]),
        sub("door", boxmesh((1, 0.1, 1.5), 1), parent=0, matrix=translate(-1.5, 0, 1.25),
            motion="slide", lo=0.0, hi=1.0),
        sub("knob", boxmesh((0.1, 0.2, 0.1), 0), parent=4, matrix=translate(0.3, 0.1, 0)),
        sub("lever", boxmesh((0.2, 0.2, 0.8), 0), parent=0, matrix=translate(0, 1.5, 0.9),
            motion="rotate", lo=0.0, hi=1.0),
    ]
    return model("subobjects",
                 "Opaque and glass boxes in a subobject tree: root with 3 children, one child "
                 "with 2 children, one with 1 child. Rotate and slide joints, 2 vhots.",
                 [OPAQUE, GLASS], subs)


def mixed():
    m = Mesh()
    m.grid((-3, -3, 0), 3, 3, 2.0, 0)                                   # opaque floor
    m.box((0, 0, 1), (2, 2, 2), 0)                                      # opaque cube on it
    m.poly([(-3, -2, 0), (3, -2, 0), (3, -2, 3), (-3, -2, 3)], 1)      # glass pane in front
    m.poly([(-0.5, -3, 0.5), (-0.5, 3, 0.5), (-0.5, 3, 2.5), (-0.5, -3, 2.5)], 1)  # through cube
    return model("mixed",
                 "Opaque floor and cube with two glass panes; one pane cuts through the cube "
                 "and crosses the other pane.",
                 [OPAQUE, GLASS], [sub("mixed", m)])


def features():
    """One polygon per WIP material switch, plus a double-sided quad in a child subobject."""
    root = Mesh()
    root.poly([(-3, -3, 0), (3, -3, 0), (3, 3, 0), (-3, 3, 0)], 0)          # floor, plain
    root.poly([(-1, 0, 0.5), (1, 0, 0.5), (1, 0, 2.5), (-1, 0, 2.5)], 1)    # card, faces -Y
    root.poly([(2, 2, 3), (2.5, 2, 3), (2.5, 2.5, 3), (2, 2.5, 3)], 2)      # lamp, faces +Z
    root.poly([(-2, 1, 0.5), (-2, 2, 0.5), (-2, 2, 1.5), (-2, 1, 1.5)], 3)  # ghost, faces -X
    flap = Mesh()
    flap.poly([(0, -0.5, 0), (0, 0.5, 0), (0, 0.5, 1), (0, -0.5, 1)], 1)    # card, faces +X
    return model("features",
                 "WIP branch material switches: double-sided card (DBL) in the root and in a "
                 "child, unlit lamp (bright), nodeless ghost material (TRANSP 0.4, ILLUM 0.6).",
                 [OPAQUE, CARD, LAMP, GHOST],
                 [sub("root", root),
                  sub("flap", flap, parent=0, matrix=translate(2, -2, 0.5), motion="rotate",
                      lo=0.0, hi=1.0)])


def big(name, quads, description):
    """Opaque flat grid of 77x23 = 1771 quads (37 B each), plus extra loose quads."""
    m = Mesh()
    m.grid((0, 0, 0), 77, 23, 1.0, 0)
    for k in range(quads - 77 * 23):
        x = 2.0 * k
        m.poly([(x, 0, 5), (x + 1, 0, 5), (x + 1, 0, 6), (x, 0, 6)], 0)
    return model(name, description, [OPAQUE], [sub("sheet", m)])


MODELS = [
    cube_opaque(),
    nested_glass_boxes(),
    crossing_planes(),
    cyclic_quads(),
    foliage_cluster(),
    subobjects(),
    mixed(),
    features(),
    big("big_under", 1771, "1771 opaque quads = 65527 polygon bytes, just under 65535."),
    big("big_over_total", 1772,
        "1772 quads = 65564 polygon bytes: over the 65535 total budget, but the last polygon "
        "starts at 65527, so the u16 offsets still fit."),
    big("big_over_offset", 1773,
        "1773 quads = 65601 polygon bytes: the last polygon starts at 65564 > 65535, so its "
        "u16 node offset overflows."),
]


def dumps(m):
    """JSON with one vertex or polygon per line, so diffs stay readable."""
    def j(x):
        return json.dumps(x, separators=(", ", ": "))
    out = ["{"]
    for key in ["schema", "name", "description", "info", "materials"]:
        out.append(f'  "{key}": {j(m[key])},')
    out.append('  "subobjects": [')
    for si, s in enumerate(m["subobjects"]):
        out.append("    {")
        for key in ["name", "parent", "matrix", "motion", "vhots"]:
            out.append(f'      "{key}": {j(s[key])},')
        for key, last in [("vertices", False), ("polygons", True)]:
            items = s[key]
            out.append(f'      "{key}": [')
            out.extend(f"        {j(it)}{',' if k < len(items) - 1 else ''}"
                       for k, it in enumerate(items))
            out.append("      ]" + ("" if last else ","))
        out.append("    }" + ("," if si < len(m["subobjects"]) - 1 else ""))
    out.append("  ]")
    out.append("}")
    return "\n".join(out) + "\n"


def main():
    for m in MODELS:
        text = dumps(m)
        assert json.loads(text) == json.loads(json.dumps(m))  # formatter must not change data
        (OUT_DIR / f"{m['name']}.json").write_text(text, encoding="utf-8", newline="\n")
        print(f"{m['name']:18} {m['info']['polygons']:5} polygons {m['info']['polygon_bytes']:6} B")


if __name__ == "__main__":
    main()
