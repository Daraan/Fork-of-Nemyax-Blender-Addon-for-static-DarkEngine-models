"""Small closed polygon meshes for measuring the bytes saved by merging faces.

Each generator returns {"name", "vertices", "polygons": [{"v", "mat", "uv"}]}.
Run `python -I tools/nonplanar/solids.py` to check every model and print sizes.
"""
import math
import random
from functools import partial


def _model(name, vertices, polygons):
    vertices = [[round(c, 6) + 0.0 for c in p] for p in vertices]
    return {"name": name, "vertices": vertices, "polygons": polygons}


def _poly(v, uv, mat=0):
    return {"v": list(v), "mat": mat, "uv": [[round(a, 6) + 0.0, round(b, 6) + 0.0] for a, b in uv]}


def _revolution(name, profile, segments, caps=True):
    """Surface of revolution around z from (radius, z) points, bottom to top; radius 0 is a pole."""
    n = segments
    vertices, rows = [], []
    for radius, z in profile:
        first = len(vertices)
        count = n if radius > 0 else 1
        for i in range(count):
            a = 2 * math.pi * i / n
            vertices.append([radius * math.cos(a), radius * math.sin(a), z])
        rows.append([first + i % count for i in range(n)])
    polygons = []
    for k, (low, high) in enumerate(zip(rows, rows[1:])):
        r0, r1 = profile[k][0], profile[k + 1][0]
        va, vb = k / (len(profile) - 1), (k + 1) / (len(profile) - 1)
        for i in range(n):
            j = (i + 1) % n
            u0, u1 = 2 * i / n, 2 * (i + 1) / n
            # A pole is one shared vertex, so every triangle gives it the same uv.
            if r0 == 0:
                polygons.append(_poly([low[i], high[j], high[i]], [(1, va), (u1, vb), (u0, vb)]))
            elif r1 == 0:
                polygons.append(_poly([low[i], low[j], high[i]], [(u0, va), (u1, va), (1, vb)]))
            else:
                polygons.append(_poly([low[i], low[j], high[j], high[i]],
                                      [(u0, va), (u1, va), (u1, vb), (u0, vb)]))
    if caps:
        for ring in (rows[0][::-1], rows[-1]):
            polygons.append(_poly(ring, [(vertices[k][0] * 0.5, vertices[k][1] * 0.5) for k in ring], 1))
    return _model(name, vertices, polygons)


def cylinder(segments=16, radius=1.0, height=2.5):
    return _revolution("cylinder", [(radius, 0.0), (radius, height)], segments)


def barrel(segments=12, rings=6, radius=1.0, bulge=0.25, height=2.5):
    profile = [(radius + bulge * math.sin(math.pi * k / rings), height * k / rings) for k in range(rings + 1)]
    return _revolution("barrel", profile, segments)


def uv_sphere(segments=16, rings=8, radius=1.0):
    profile = [(radius * math.sin(math.pi * k / rings) if 0 < k < rings else 0,
                -radius * math.cos(math.pi * k / rings)) for k in range(rings + 1)]
    return _revolution("uv_sphere", profile, segments, caps=False)


def torus(major_segments=16, minor_segments=8, major_radius=1.5, minor_radius=0.5):
    m, n = major_segments, minor_segments
    vertices = []
    for i in range(m):
        a = 2 * math.pi * i / m
        for j in range(n):
            b = 2 * math.pi * j / n
            r = major_radius + minor_radius * math.cos(b)
            vertices.append([r * math.cos(a), r * math.sin(a), minor_radius * math.sin(b)])
    polygons = []
    for i in range(m):
        for j in range(n):
            corners = [(i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1)]
            polygons.append(_poly([(a % m) * n + b % n for a, b in corners],
                                  [(2 * a / m, b / n) for a, b in corners]))
    return _model("torus", vertices, polygons)


def _ico(subdivisions, scale):
    """Unit icosphere with vertex k moved to radius scale(k); returns (vertices, triangles)."""
    t = (1 + math.sqrt(5)) / 2
    points = [(-1, t, 0), (1, t, 0), (-1, -t, 0), (1, -t, 0), (0, -1, t), (0, 1, t),
              (0, -1, -t), (0, 1, -t), (t, 0, -1), (t, 0, 1), (-t, 0, -1), (-t, 0, 1)]
    points = [[c / math.hypot(*p) for c in p] for p in points]
    faces = [(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9), (5, 11, 4),
             (11, 10, 2), (10, 7, 6), (7, 1, 8), (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8),
             (3, 8, 9), (4, 9, 5), (2, 4, 11), (6, 2, 10), (8, 6, 7), (9, 8, 1)]
    for _ in range(subdivisions):
        cache = {}

        def mid(a, b):
            key = (min(a, b), max(a, b))
            if key not in cache:
                p = [x + y for x, y in zip(points[a], points[b])]
                cache[key] = len(points)
                points.append([c / math.hypot(*p) for c in p])
            return cache[key]

        split = []
        for a, b, c in faces:
            ab, bc, ca = mid(a, b), mid(b, c), mid(c, a)
            split += [(a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)]
        faces = split
    return [[c * r for c in p] for p, r in zip(points, map(scale, range(len(points))))], faces


def _triangle_model(name, vertices, faces):
    return _model(name, vertices, [_poly(f, [(vertices[k][0] * 0.5, vertices[k][2] * 0.5) for k in f])
                                   for f in faces])


def icosphere(subdivisions=2, radius=1.0):
    return _triangle_model("icosphere", *_ico(subdivisions, lambda k: radius))


def rock(subdivisions=2, radius=1.0, noise=0.18, seed=7):
    rng = random.Random(seed)  # _ico calls scale once per vertex, in vertex order
    return _triangle_model("rock", *_ico(subdivisions, lambda k: radius * (1 + noise * rng.uniform(-1, 1))))


def beveled_box(size=(2.0, 1.5, 1.0), bevel=0.15):
    half = [s / 2 for s in size]
    signs = [(x, y, z) for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]
    vertices, index = [], {}
    for s in signs:  # one vertex per box corner on each of its three faces
        for face in range(3):
            index[s, face] = len(vertices)
            vertices.append([s[a] * (half[a] - (0 if a == face else bevel)) for a in range(3)])

    def corner(values, face):
        return index[tuple(values[a] for a in range(3)), face]

    faces = [[index[s, f] for f in range(3)] for s in signs]  # corner triangles
    for a, b in ((0, 1), (1, 2), (2, 0)):
        c = 3 - a - b
        for s in (-1, 1):  # box face on axis c
            faces.append([corner({a: p, b: q, c: s}, c) for p, q in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
        for sa in (-1, 1):  # chamfer strips along axis c
            for sb in (-1, 1):
                faces.append([corner({a: sa, b: sb, c: sc}, f) for sc, f in ((-1, a), (-1, b), (1, b), (1, a))])
    polygons = []
    for f in faces:
        points = [vertices[k] for k in f]
        normal, centroid = _plane(points)
        if _dot(normal, centroid) < 0:  # the box is convex around the origin
            f, points, normal = f[::-1], points[::-1], [-c for c in normal]
        dominant = max(range(3), key=lambda a: round(abs(normal[a]), 6))
        polygons.append(_poly(f, [[p[a] * 0.5 for a in range(3) if a != dominant] for p in points]))
    return _model("beveled_box", vertices, polygons)


def column(segments=12, radius=0.5, height=4.0, flare=0.3):
    profile = [(radius + flare, 0.0), (radius, 0.4), (radius, height - 0.4), (radius + flare, height)]
    return _revolution("column", profile, segments)


ALL = [partial(f) for f in (cylinder, barrel, uv_sphere, torus, icosphere, rock, beveled_box, column)]


def triangulated(model):
    polygons = [{"v": [p["v"][k] for k in (0, i, i + 1)], "mat": p["mat"],
                 "uv": [list(p["uv"][k]) for k in (0, i, i + 1)]}
                for p in model["polygons"] for i in range(1, len(p["v"]) - 1)]
    return {"name": model["name"] + "_tri", "vertices": model["vertices"], "polygons": polygons}


def _sub(a, b):
    return [x - y for x, y in zip(a, b)]


def _dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def _cross(a, b):
    return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]


def _plane(points):
    """Unit Newell normal and corner centroid."""
    centroid = [sum(c) / len(points) for c in zip(*points)]
    local = [_sub(p, centroid) for p in points]
    normal = [sum(c) for c in zip(*(_cross(a, b) for a, b in zip(local, local[1:] + local[:1])))]
    length = math.hypot(*normal)
    assert length > 0, "degenerate polygon"
    return [c / length for c in normal], centroid


def check(model):
    name, vertices = model["name"], model["vertices"]
    assert len({tuple(p) for p in vertices}) == len(vertices), f"{name}: duplicate vertex positions"
    edges, volume = set(), 0.0
    for i, polygon in enumerate(model["polygons"]):
        v, where = polygon["v"], f"{name} polygon {i}"
        assert len(v) >= 3 and len(set(v)) == len(v), f"{where}: bad corner list {v}"
        assert len(polygon["uv"]) == len(v), f"{where}: uv count differs from corner count"
        for edge in zip(v, v[1:] + v[:1]):
            assert edge not in edges, f"{where}: directed edge {edge} used twice"
            edges.add(edge)
        points = [vertices[k] for k in v]
        for j in range(1, len(v) - 1):
            volume += _dot(points[0], _cross(points[j], points[j + 1])) / 6
        normal, centroid = _plane(points)
        diameter = max(math.dist(a, b) for a in points for b in points)
        off = max(abs(_dot(_sub(p, centroid), normal)) for p in points)
        assert off <= 1e-6 * diameter, f"{where}: not planar, off by {off:.2e} (diameter {diameter:.3f})"
        sides = [_sub(points[(j + 1) % len(v)], points[j]) for j in range(len(v))]
        turns = [_dot(_cross(a, b), normal) for a, b in zip(sides, sides[1:] + sides[:1])]
        assert min(turns) >= -1e-9 or max(turns) <= 1e-9, f"{where}: not convex"
    open_edges = [e for e in edges if e[::-1] not in edges]
    assert not open_edges, f"{name}: edges without an opposite: {open_edges[:5]}"
    assert volume > 0, f"{name}: faces point inward (volume {volume:.6f})"


def main():
    failed = False
    print(f"{'model':<18}{'vertices':>9}{'polygons':>9}{'bytes':>8}")
    for make in ALL:
        base = make()
        for model in (base, triangulated(base)):
            try:
                check(model)
            except AssertionError as error:
                failed = True
                print("FAIL", error)
            size = sum(13 + 6 * len(p["v"]) for p in model["polygons"])
            print(f"{model['name']:<18}{len(model['vertices']):>9}{len(model['polygons']):>9}{size:>8}")
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
