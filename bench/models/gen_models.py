"""Simple benchmark models as JSON, schema dark-bin-test-model/1 (tests/models/README.md).

Usage: python -I bench/models/gen_models.py            write bench/models/<name>.json
       python -I bench/models/gen_models.py --check    build every file with darkbsp, print a table
Stdlib only; rerunning must not change any file.
"""

import json
import math
import random
import sys
from array import array
from pathlib import Path

OUT_DIR = Path(__file__).resolve().parent

OPAQUE = {"name": "stone", "transparent": False, "alpha": 1.0}
GLASS = {"name": "glass", "transparent": True, "alpha": 0.5}
LEAF = {"name": "leaf", "transparent": True, "alpha": 0.8}
FLAME = {"name": "flame", "transparent": True, "alpha": 0.6}
IDENTITY = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]]
QUAD_UV = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]

# Polygon cuts a perfect tree needs, (full, partial). My own reasoning (README.md), not verified.
# For shrub the number is only a lower bound (computed below).
CLAIMS = {"potted_plant": (4, 4), "window": (0, 0), "lantern": (2, 2), "fence": (10, 10),
          "bottles_in_crate": (0, 0), "glass_table": (0, 0), "tree_tiers": (8, 6),
          "banners": (2, 2), "chandelier": (12, 12), "twin_doors": (4, 4)}


def r4(x):
    return round(x, 4) + 0.0  # + 0.0 turns -0.0 into 0.0


class Mesh:
    """Accumulates vertices and polygons for one subobject."""

    def __init__(self):
        self.vertices = []
        self.polygons = []

    def verts(self, pts):
        base = len(self.vertices)
        self.vertices.extend([[r4(c) for c in p] for p in pts])
        return base

    def face(self, idx, mat, uvs=None):
        n = len(idx)
        if uvs is None:
            uvs = QUAD_UV if n == 4 else [[r4(0.5 + 0.5 * math.cos(2 * math.pi * k / n)),
                                           r4(0.5 + 0.5 * math.sin(2 * math.pi * k / n))]
                                          for k in range(n)]
        self.polygons.append({"v": list(idx), "mat": mat, "uv": [list(t) for t in uvs]})

    def card(self, pts, mat):
        """Double-sided quad: two polygons with opposite winding. Each side has its own
        vertices: Blender's mesh.validate drops a second face on the same vertices."""
        pts = list(pts)
        b = self.verts(pts)
        self.face([b, b + 1, b + 2, b + 3], mat)
        b = self.verts(pts[::-1])
        self.face([b, b + 1, b + 2, b + 3], mat, QUAD_UV[::-1])

    def upright(self, a, b, z0, z1, mat):
        """Vertical double-sided card from xy point a to xy point b."""
        self.card([(*a, z0), (*b, z0), (*b, z1), (*a, z1)], mat)

    def prism(self, n, r, z0, z1, mat, cx=0.0, cy=0.0, turn=None):
        """Closed straight prism; by default a flat faces +X."""
        turn = math.pi / n if turn is None else turn
        ring = [(cx + r * math.cos(turn + 2 * math.pi * k / n - 2 * math.pi / n),
                 cy + r * math.sin(turn + 2 * math.pi * k / n - 2 * math.pi / n)) for k in range(n)]
        first = len(self.polygons)
        b = self.verts([(*p, z0) for p in ring] + [(*p, z1) for p in ring])
        for k in range(n):
            j = (k + 1) % n
            self.face([b + k, b + j, b + n + j, b + n + k], mat)
        self.face([b + n + k for k in range(n)], mat)
        self.face([b + k for k in reversed(range(n))], mat)
        self.check_outward(first)

    def box(self, x0, x1, y0, y1, z0, z1, mat, yaw=0.0):
        """Box with outward faces, optionally turned about the Z axis through the origin."""
        c, s = math.cos(yaw), math.sin(yaw)
        first = len(self.polygons)
        b = self.verts([(x * c - y * s, x * s + y * c, z) for z in (z0, z1)
                        for x, y in ((x0, y0), (x1, y0), (x1, y1), (x0, y1))])
        for q in ((0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)):
            self.face([b + i for i in q], mat)
        self.check_outward(first)

    def check_outward(self, first):
        """The builder accepts inside-out solids, so assert the winding here."""
        faces = [[self.vertices[i] for i in p["v"]] for p in self.polygons[first:]]
        mid = [sum(v[k] for f in faces for v in f) / sum(map(len, faces)) for k in range(3)]
        for f in faces:
            normal = [sum((a[(k + 1) % 3] - b[(k + 1) % 3]) * (a[(k + 2) % 3] + b[(k + 2) % 3])
                          for a, b in zip(f, f[1:] + f[:1])) for k in range(3)]  # Newell
            assert sum(normal[k] * (sum(v[k] for v in f) / len(f) - mid[k]) for k in range(3)) > 0


def sub(name, mesh, parent=None, matrix=None, motion="none", lo=0.0, hi=0.0):
    return {"name": name, "parent": parent, "matrix": matrix or IDENTITY,
            "motion": {"type": motion, "min": lo, "max": hi}, "vhots": [],
            "vertices": mesh.vertices, "polygons": mesh.polygons}


def translate(x, y, z):
    return [[1.0, 0.0, 0.0, x], [0.0, 1.0, 0.0, y], [0.0, 0.0, 1.0, z], [0.0, 0.0, 0.0, 1.0]]


def model(name, description, materials, subobjects):
    if isinstance(subobjects, Mesh):
        subobjects = [sub(name, subobjects)]
    polys = [p for s in subobjects for p in s["polygons"]]
    return {"schema": "dark-bin-test-model/1", "name": name, "description": description,
            "info": {"polygons": len(polys), "polygon_bytes": sum(13 + 6 * len(p["v"]) for p in polys)},
            "materials": materials, "subobjects": subobjects}


# --- models -----------------------------------------------------------------------------------

def potted_plant():
    m = Mesh()
    m.prism(8, 0.5, 0.0, 0.8, 0)
    for k in range(3):
        x, y = 0.8 * math.cos(k * math.pi / 3), 0.8 * math.sin(k * math.pi / 3)
        m.upright((-x, -y), (x, y), 0.8, 2.4, 1)
    return model("potted_plant", "8-sided pot with three leaf cards crossing on its axis, "
                 "60 degrees apart.", [OPAQUE, LEAF], m)


def window():
    m = Mesh()
    m.box(-1.0, -0.8, -0.1, 0.1, 0.0, 2.0, 0)
    m.box(0.8, 1.0, -0.1, 0.1, 0.0, 2.0, 0)
    m.box(-0.8, 0.8, -0.1, 0.1, 0.0, 0.2, 0)
    m.box(-0.8, 0.8, -0.1, 0.1, 1.8, 2.0, 0)
    m.upright((-0.8, 0.0), (0.8, 0.0), 0.2, 1.8, 1)
    return model("window", "Frame of four boxes with one glass pane spanning the opening.",
                 [OPAQUE, GLASS], m)


def lantern():
    m = Mesh()
    for x0, x1 in ((-0.6, -0.5), (0.5, 0.6)):
        for y0, y1 in ((-0.6, -0.5), (0.5, 0.6)):
            m.box(x0, x1, y0, y1, 0.0, 1.4, 0)
    m.box(-0.6, 0.6, -0.6, 0.6, -0.1, 0.0, 0)
    m.box(-0.6, 0.6, -0.6, 0.6, 1.4, 1.5, 0)
    for a, b in (((-0.5, -0.55), (0.5, -0.55)), ((0.55, -0.5), (0.55, 0.5)),
                 ((0.5, 0.55), (-0.5, 0.55)), ((-0.55, 0.5), (-0.55, -0.5))):
        m.upright(a, b, 0.0, 1.4, 1)
    m.upright((-0.15, -0.15), (0.15, 0.15), 0.1, 0.5, 2)
    m.upright((-0.15, 0.15), (0.15, -0.15), 0.1, 0.5, 2)
    return model("lantern", "Four posts, two plates, four glass walls, two crossing flame cards "
                 "inside.", [OPAQUE, GLASS, FLAME], m)


def fence():
    m = Mesh()
    for x in (-2.0, -1.0, 0.0, 1.0, 2.0):
        m.upright((x, -1.0), (x, 1.0), 0.0, 1.5, 0)
    m.upright((-2.5, 0.0), (2.5, 0.0), 0.0, 1.5, 0)
    return model("fence", "Five parallel glass panes, all crossed at right angles by one long "
                 "pane.", [GLASS], m)


def bottles_in_crate():
    m = Mesh()
    m.box(-1.0, 1.0, -1.0, 1.0, -0.1, 0.0, 0)
    for x0, x1 in ((-1.0, -0.9), (0.9, 1.0)):
        m.box(x0, x1, -1.0, 1.0, 0.0, 0.6, 0)
    for y0, y1 in ((-1.0, -0.9), (0.9, 1.0)):
        m.box(-0.9, 0.9, y0, y1, 0.0, 0.6, 0)
    for x in (-0.45, 0.45):
        for y in (-0.45, 0.45):
            m.prism(6, 0.25, 0.0, 1.2, 1, x, y)
    return model("bottles_in_crate", "Open crate (floor and four wall slabs) holding four closed "
                 "6-sided glass bottles.", [OPAQUE, GLASS], m)


def glass_table():
    m = Mesh()
    m.box(-1.2, 1.2, -0.8, 0.8, 1.0, 1.1, 1)
    for x0, x1 in ((-1.1, -0.95), (0.95, 1.1)):
        for y0, y1 in ((-0.7, -0.55), (0.55, 0.7)):
            m.box(x0, x1, y0, y1, 0.0, 1.0, 0)
    m.prism(6, 0.15, 1.1, 1.7, 1, 0.3, 0.2)
    return model("glass_table", "Glass table top (closed slab) on four legs with one glass "
                 "bottle on it.", [OPAQUE, GLASS], m)


def tree_tiers():
    m = Mesh()
    m.prism(6, 0.15, 0.0, 3.0, 0, turn=math.pi / 6)  # vertices at +-Y, flats at +-X
    for w, z0, z1 in ((1.2, 0.8, 1.3), (0.9, 1.6, 2.1), (0.6, 2.4, 2.9)):
        m.upright((-w, 0.0), (w, 0.0), z0, z1, 1)
        m.upright((0.0, -w), (0.0, w), z0, z1, 1)
    return model("tree_tiers", "6-sided trunk with three tiers of two crossing foliage cards "
                 "that run through it; all tiers share the planes x=0 and y=0.", [OPAQUE, LEAF], m)


def banners():
    m = Mesh()
    m.box(-0.1, 0.1, -0.1, 0.1, 0.0, 2.5, 0)
    m.upright((0.1, 0.0), (3.0, 0.0), 1.0, 2.0, 1)
    dx, dy = math.cos(math.pi / 6), math.sin(math.pi / 6)
    m.upright((2.0 - dx, -dy), (2.0 + 2 * dx, 2 * dy), 1.0, 2.0, 1)
    return model("banners", "Pole and two long banners crossing at 30 degrees, away from their "
                 "middles.", [OPAQUE, LEAF], m)


def chandelier():
    m = Mesh()
    # The hub is wide so that each of its side faces has the neighbouring arms behind it.
    m.prism(6, 1.0, 0.8, 1.0, 0)
    for k in range(6):
        a = k * math.pi / 3
        c, s = math.cos(a), math.sin(a)
        m.box(0.87, 1.6, -0.05, 0.05, 0.9, 1.0, 0, yaw=a)
        m.upright((1.4 * c, 1.4 * s), (1.6 * c, 1.6 * s), 1.0, 1.3, 1)          # radial
        m.upright((1.5 * c + 0.1 * s, 1.5 * s - 0.1 * c),
                  (1.5 * c - 0.1 * s, 1.5 * s + 0.1 * c), 1.0, 1.3, 1)          # tangential
    return model("chandelier", "6-sided hub, six arms, at each arm end a flame of two crossing "
                 "cards standing on the common top plane z=1.", [OPAQUE, FLAME], m)


def door_leaf():
    m = Mesh()
    m.box(0.0, 0.15, -0.1, 0.1, 0.0, 2.0, 0)
    m.box(0.85, 1.0, -0.1, 0.1, 0.0, 2.0, 0)
    m.box(0.15, 0.85, -0.1, 0.1, 0.0, 0.15, 0)
    m.box(0.15, 0.85, -0.1, 0.1, 1.85, 2.0, 0)
    m.upright((0.15, -0.1), (0.85, 0.1), 0.15, 1.85, 1)
    m.upright((0.15, 0.1), (0.85, -0.1), 0.15, 1.85, 1)
    return m


def twin_doors():
    frame = Mesh()
    frame.box(-1.2, -1.0, -0.1, 0.1, 0.0, 2.2, 0)
    frame.box(1.0, 1.2, -0.1, 0.1, 0.0, 2.2, 0)
    frame.box(-1.0, 1.0, -0.1, 0.1, 2.0, 2.2, 0)
    leaves = [sub(name, door_leaf(), parent=0, matrix=translate(x, 0.0, 0.0), motion="rotate",
                  lo=0.0, hi=1.5708) for name, x in (("leaf_left", -1.0), ("leaf_right", 0.0))]
    return model("twin_doors", "Door frame with two identical door leaves (child subobjects), each "
                 "with two glass panes crossing in an X inside its border.",
                 [OPAQUE, GLASS], [sub("frame", frame)] + leaves)


def crosses(a, b):
    """Do two upright cards (p, q, z0, z1) pass through each other?"""
    def side(p, q, r):
        return (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])
    return (min(a[3], b[3]) - max(a[2], b[2]) > 0.05
            and side(a[0], a[1], b[0]) * side(a[0], a[1], b[1]) < -1e-3
            and side(b[0], b[1], a[0]) * side(b[0], b[1], a[1]) < -1e-3)


def shrub_cards():
    """12 upright cards, random yaw and position (seed 7); each crosses one or two others."""
    rng = random.Random(7)
    cards, degree = [], []
    while len(cards) < 12:
        cx, cy, z0 = rng.uniform(-1.5, 1.5), rng.uniform(-1.5, 1.5), rng.uniform(0.0, 0.6)
        yaw, half = rng.uniform(0.0, math.pi), rng.uniform(0.35, 0.55)
        dx, dy = half * math.cos(yaw), half * math.sin(yaw)
        card = ((r4(cx - dx), r4(cy - dy)), (r4(cx + dx), r4(cy + dy)), r4(z0), r4(z0 + 0.9))
        hit = [i for i, other in enumerate(cards) if crosses(card, other)]
        if cards and not (1 <= len(hit) <= 2 and all(degree[i] < 2 for i in hit)):
            continue
        for i in hit:
            degree[i] += 1
        cards.append(card)
        degree.append(len(hit))
    assert all(1 <= d <= 2 for d in degree)
    return cards, sum(degree) // 2


def shrub():
    m = Mesh()
    cards, pairs = shrub_cards()
    for a, b, z0, z1 in cards:
        m.upright(a, b, z0, z1, 0)
    return model("shrub", f"12 upright leaf cards with random yaw (seed 7); {pairs} crossing "
                 "pairs, each card crosses one or two others.", [LEAF], m)


BUILDERS = (potted_plant, window, lantern, fence, bottles_in_crate, glass_table, tree_tiers,
            banners, chandelier, twin_doors, shrub)


def dumps(m):
    """JSON with one vertex or polygon per line, as tests/models/gen_models.py writes it."""
    def j(x):
        return json.dumps(x, separators=(", ", ": "))
    out = ["{"]
    out += [f'  "{k}": {j(m[k])},' for k in ["schema", "name", "description", "info", "materials"]]
    out.append('  "subobjects": [')
    for si, s in enumerate(m["subobjects"]):
        out.append("    {")
        out += [f'      "{k}": {j(s[k])},' for k in ["name", "parent", "matrix", "motion", "vhots"]]
        for key, tail in [("vertices", "],"), ("polygons", "]")]:
            out.append(f'      "{key}": [')
            out.append(",\n".join(f"        {j(it)}" for it in s[key]))
            out.append("      " + tail)
        out.append("    }" + ("," if si < len(m["subobjects"]) - 1 else ""))
    out += ["  ]", "}"]
    return "\n".join(out) + "\n"


def generate():
    for builder in BUILDERS:
        m = builder()
        assert 10 <= m["info"]["polygons"] <= 150
        for s in m["subobjects"]:  # Blender's mesh.validate drops a second face on the same vertices
            assert len({frozenset(p["v"]) for p in s["polygons"]}) == len(s["polygons"]), m["name"]
        text = dumps(m)
        assert json.loads(text) == json.loads(json.dumps(m))
        (OUT_DIR / f"{m['name']}.json").write_text(text, encoding="utf-8", newline="\n")
        clear = sum(m["materials"][p["mat"]]["transparent"]
                    for s in m["subobjects"] for p in s["polygons"])
        print(f"{m['name']:18} {m['info']['polygons']:4} polygons {clear:3} transparent")


# --- check ------------------------------------------------------------------------------------

def load_mesh(darkbsp, m):
    """Same mapping as load_model in core/tests/test_darkbsp.py."""
    b = dict(vertices=array("f"), poly_loop_start=array("I", [0]), loop_vertex=array("I"),
             poly_flags=array("B"), poly_subobject=array("I"), subobj_parent=array("i"),
             subobj_sphere=array("f"), subobj_anchor=array("f"))
    base = 0
    for s, part in enumerate(m["subobjects"]):
        vs = part["vertices"]
        for v in vs:
            b["vertices"].extend(v)
        for p in part["polygons"]:
            b["loop_vertex"].extend(base + i for i in p["v"])
            b["poly_loop_start"].append(len(b["loop_vertex"]))
            b["poly_flags"].append(darkbsp.FLAG_TRANSLUCENT
                                   if m["materials"][p["mat"]]["transparent"] else 0)
            b["poly_subobject"].append(s)
        b["subobj_parent"].append(-1 if part["parent"] is None else part["parent"])
        lo = [min(v[k] for v in vs) for k in range(3)]
        hi = [max(v[k] for v in vs) for k in range(3)]
        b["subobj_sphere"].extend([(lo[k] + hi[k]) / 2 for k in range(3)] + [math.dist(lo, hi) / 2])
        b["subobj_anchor"].extend(part["matrix"][k][3] for k in range(3))
        base += len(vs)
    return darkbsp.Mesh(**b)


def check():
    sys.dont_write_bytecode = True  # no __pycache__ in core/
    sys.path.insert(0, str(OUT_DIR.parents[1] / "core" / "python"))
    import darkbsp
    if darkbsp.BACKEND != "native":
        sys.exit(f"darkbsp backend is {darkbsp.BACKEND!r}, need 'native'")
    claims = dict(CLAIMS, shrub=(2 * shrub_cards()[1],) * 2)
    print(f"{'model':18}{'mode':9}{'in':>4}{'out':>5}{'cuts':>5}{'min':>4}{'claim':>6}  "
          f"{'ok':6}{'hard':>4}  errors / claim check")
    failed = False
    for path in sorted(OUT_DIR.glob("*.json")):
        m = json.loads(path.read_text(encoding="utf-8"))
        for k, mode in enumerate(("full", "partial")):
            rep = darkbsp.build(load_mesh(darkbsp, m),
                                darkbsp.Options(mode=mode, strategy="greedy")).report
            c, least = rep["counts"], rep["internal"]["min_cuts"]
            claim = claims[m["name"]][k]
            errors = [e["code"] for e in rep["errors"]]
            # A lower bound above a built, checked tree is a fault of the bound, not of the claim.
            notes = errors + (["min_cuts > cuts (bound wrong)"] if least > c["cuts"] else
                              ["min_cuts > claim"] if least > claim else []) \
                           + (["greedy < claim"] if c["cuts"] < claim else []) \
                           + ([f"greedy +{c['cuts'] - claim}"] if c["cuts"] > claim else [])
            failed |= not rep["built"] or bool(errors)
            print(f"{m['name']:18}{mode:9}{c['polys_in']:4}{c['polys_out']:5}{c['cuts']:5}"
                  f"{least:4}{claim:6}  {str(rep['ok']):6}{rep['self_check']['hard']:4}  "
                  f"{', '.join(notes) or '-'}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    check() if "--check" in sys.argv[1:] else generate()
