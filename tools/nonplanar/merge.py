"""Research tool: how many polygon bytes does merging same-material faces save?
(docs/research/nonplanar.md). Measurement only; nothing in the exporter uses it.

    python -I tools/nonplanar/merge.py            # tables for the generated solids and the repo models

A polygon record is 13 + 6n bytes, so one merge over one shared edge saves 13 + 12 = 25 bytes.
Faces merge only if they have the same material and, at every shared corner, the same UV and the
same light normal. Merge classes, each on top of the one before:

  coplanar   same plane, result convex, UVs fit one affine map: drawn exactly as before
  fan        faces that all touch one corner (the apex) and follow each other around it. A fan
             drawn from the apex is exactly the old faces, however strongly they are folded.
             `angle` limits how far a part may turn away from the merged polygon's normal.
             No two parts of one fan may be able to hide each other: their draw order is fixed
             by the corner list, and no tree can change it.
  loose      anything within `tol` (off-plane distance / diameter) and `angle`: the shape changes

`convex=False` also allows outlines that are not convex but are still a valid fan from one corner.
Stdlib only.
"""

import gzip
import heapq
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))


def sub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def unit(a):
    length = math.sqrt(dot(a, a))
    return (a[0] / length, a[1] / length, a[2] / length) if length > 1e-300 else (0.0, 0.0, 1.0)


def newell(pts):
    n = [0.0, 0.0, 0.0]
    for (x1, y1, z1), (x2, y2, z2) in zip(pts, pts[1:] + pts[:1]):
        n[0] += (y1 - y2) * (z1 + z2)
        n[1] += (z1 - z2) * (x1 + x2)
        n[2] += (x1 - x2) * (y1 + y2)
    return unit(n)


def hides(a, b, eps):
    """docs/design/core.md 5.1 for two flat faces given as corner lists: a can hide b."""
    na, nb = newell(a), newell(b)
    return any(dot(na, sub(p, a[0])) < -eps for p in b) and any(dot(nb, sub(p, b[0])) > eps for p in a)


def angle(a, b):
    return math.degrees(math.acos(max(-1.0, min(1.0, dot(a, b)))))


# --- mesh ------------------------------------------------------------------------------------

class Mesh:
    """One subobject. Vertices are merged by position, as the writer does. A region is a dict:
    loop (vertex ids, counter-clockwise), attr {vertex id: (uv, light normal)}, mat, parts (unit
    normals of the flat faces it is made of), verts (all vertex ids it ever had), apex (id or None),
    ids (indices of the input polygons it is made of), flats (loops of its flat parts)."""

    def __init__(self, sub_model, smooth=True):
        ids, self.pos = {}, []
        vid = []
        for p in sub_model["vertices"]:
            key = tuple(round(c, 6) + 0.0 for c in p)
            if key not in ids:
                ids[key] = len(self.pos)
                self.pos.append(key)
            vid.append(ids[key])
        polys = sub_model["polygons"]
        normals = [newell([self.pos[vid[i]] for i in p["v"]]) for p in polys]
        given = sub_model.get("normals")
        acc = [[0.0, 0.0, 0.0] for _ in self.pos]
        for p, n in zip(polys, normals):
            for i in p["v"]:
                acc[vid[i]] = [a + b for a, b in zip(acc[vid[i]], n)]

        def light(i, n):
            if not smooth:
                return n
            return tuple(given[i]) if given else unit(acc[vid[i]])

        self.regions = []
        for index, (p, n) in enumerate(zip(polys, normals)):
            loop = [vid[i] for i in p["v"]]
            if len(set(loop)) != len(loop):
                continue  # degenerate after merging positions
            attr = {vid[i]: (tuple(round(c, 5) for c in uv), tuple(round(c, 4) + 0.0 for c in light(i, n)))
                    for i, uv in zip(p["v"], p["uv"])}
            self.regions.append({"loop": loop, "attr": attr, "mat": p["mat"], "parts": [n],
                                 "verts": set(loop), "apex": None, "ids": [index], "flats": [loop]})
        self.eps = 1e-5 * max(math.dist(self.pos[0], p) for p in self.pos)

    def pts(self, loop):
        return [self.pos[i] for i in loop]

    def shape(self, r):
        """(normal, largest angle of a part to it, off-plane distance / diameter)"""
        pts = self.pts(r["loop"])
        n = newell(pts)
        allp = self.pts(sorted(r["verts"]))
        c = [sum(p[i] for p in pts) / len(pts) for i in range(3)]
        dev = max(abs(dot(n, sub(p, c))) for p in allp)
        diam = max(math.dist(a, b) for a in pts for b in pts)
        return n, max(angle(n, q) for q in r["parts"]), dev / diam

    def turns(self, loop, n):
        """Signed corner turns of the loop seen against n, scaled to the squared diameter."""
        pts = self.pts(loop)
        scale = max(math.dist(a, b) for a in pts for b in pts) ** 2
        return [dot(n, cross(sub(b, a), sub(c, b))) / scale
                for a, b, c in zip(pts[-1:] + pts[:-1], pts, pts[1:] + pts[:1])]

    def convex(self, loop, n):
        return min(self.turns(loop, n)) > -1e-9

    def fan_corners(self, loop, n):
        """Corners from which a fan covers the outline without a triangle turned over."""
        pts = self.pts(loop)
        scale = max(math.dist(a, b) for a in pts for b in pts) ** 2
        k = len(pts)
        return [loop[s] for s in range(k)
                if all(dot(n, cross(sub(pts[(s + i) % k], pts[s]), sub(pts[(s + i + 1) % k], pts[s]))) / scale
                       > -1e-9 for i in range(1, k - 1))]

    def affine_uv(self, r1, r2):
        """True if one affine map position -> uv fits all corners of both (flat) regions."""
        corners = [(self.pos[v], r["attr"][v][0]) for r in (r1, r2) for v in r["loop"]]
        (p0, t0), n = corners[0], r1["parts"][0]
        best = max(corners, key=lambda c: math.dist(c[0], p0))
        e1 = sub(best[0], p0)
        e2 = cross(n, e1)  # second axis in the plane
        third = max(corners, key=lambda c: abs(dot(sub(c[0], p0), e2)))
        a1, a2 = dot(e1, e1), dot(sub(third[0], p0), e1)
        b2 = dot(sub(third[0], p0), e2)
        if abs(b2) < 1e-12:
            return True
        for k in range(2):
            g1 = (best[1][k] - t0[k]) / a1
            g2 = (third[1][k] - t0[k] - g1 * a2) / b2
            for p, t in corners:
                d = sub(p, p0)
                if abs(t0[k] + g1 * dot(d, e1) + g2 * dot(d, e2) - t[k]) > 1e-3:
                    return False
        return True

    # --- pairwise merging (coplanar, loose) ---------------------------------------------------

    def join(self, r1, r2):
        """The two regions as one, or None: they must share one unbroken chain of edges, with
        equal material, UVs and light normals along it."""
        if r1["mat"] != r2["mat"]:
            return None
        l1, l2 = r1["loop"], r2["loop"]
        e2 = {(a, b) for a, b in zip(l2, l2[1:] + l2[:1])}
        k = len(l1)
        shared = [(l1[(i + 1) % k], l1[i]) in e2 for i in range(k)]  # edge i -> i+1 of r1
        count = sum(shared)
        if count == 0 or count == k:
            return None
        start = next(i for i in range(k) if shared[i] and not shared[i - 1])
        if not all(shared[(start + j) % k] for j in range(count)):
            return None  # two separate chains: the union would have a hole or a pinch
        chain = [l1[(start + j) % k] for j in range(count + 1)]
        if any(r1["attr"][v] != r2["attr"][v] for v in chain):
            return None
        rest1 = [l1[(start + count + j) % k] for j in range(k - count + 1)]  # chain end ... chain start
        at = l2.index(chain[0])
        rest2 = [l2[(at + j) % len(l2)] for j in range(1, len(l2) - count)]
        loop = rest1 + rest2
        if len(set(loop)) != len(loop) or len(loop) < 3:
            return None
        return {"loop": loop, "attr": {**r1["attr"], **r2["attr"]}, "mat": r1["mat"],
                "parts": r1["parts"] + r2["parts"], "verts": r1["verts"] | r2["verts"], "apex": None,
                "ids": r1["ids"] + r2["ids"], "flats": r1["flats"] + r2["flats"]}

    def merge_pairs(self, accept):
        """Greedy: join the pair with the lowest accept() cost until none is left."""
        regs = dict(enumerate(self.regions))
        owner = {}
        for i, r in regs.items():
            for e in zip(r["loop"], r["loop"][1:] + r["loop"][:1]):
                owner[e] = i
        heap, fresh = [], len(regs)

        def offer(i):
            r = regs[i]
            for a, b in zip(r["loop"], r["loop"][1:] + r["loop"][:1]):
                j = owner.get((b, a))
                if j is not None and j != i and j in regs:
                    m = self.join(r, regs[j])
                    cost = accept(m, r, regs[j]) if m else None
                    if cost is not None:
                        heapq.heappush(heap, (cost, min(i, j), max(i, j)))
        for i in list(regs):
            offer(i)
        while heap:
            cost, i, j = heapq.heappop(heap)
            if i not in regs or j not in regs:
                continue
            m = self.join(regs[i], regs[j])
            if m is None or accept(m, regs[i], regs[j]) is None:
                continue
            for k in (i, j):
                r = regs.pop(k)
                for e in zip(r["loop"], r["loop"][1:] + r["loop"][:1]):
                    if owner.get(e) == k:
                        del owner[e]
            regs[fresh] = m
            for e in zip(m["loop"], m["loop"][1:] + m["loop"][:1]):
                owner[e] = fresh
            offer(fresh)
            fresh += 1
        self.regions = list(regs.values())

    def coplanar(self, convex=True, max_corners=255, affine=True, tol=1e-6):
        """affine=False drops the one-affine-UV-map rule: equal UVs at the shared corners are
        enough. Then the texture inside a merged face can depend on the fan's start corner.
        tol: allowed off-plane distance / diameter (float32 cut pieces need about 1e-4)."""
        def accept(m, r1, r2):
            n = r1["parts"][0]
            if len(m["loop"]) > max_corners or angle(n, r2["parts"][0]) > 0.02:
                return None
            if self.shape(m)[2] > tol or (affine and not self.affine_uv(r1, r2)):
                return None
            if convex and not self.convex(m["loop"], n):
                return None
            if not convex:
                good = self.fan_corners(m["loop"], n)
                if not good:
                    return None
                m["apex"] = good[0]
            m["flats"] = [m["loop"]]
            return -len(m["loop"])
        self.merge_pairs(accept)

    def loose(self, tol, max_angle, convex=True, max_corners=255):
        def accept(m, r1, r2):
            n, worst, dev = self.shape(m)
            if len(m["loop"]) > max_corners or worst > max_angle or dev > tol:
                return None
            if convex and not self.convex(m["loop"], n):
                return None
            good = self.fan_corners(m["loop"], n)
            if not good:
                return None
            m["apex"] = good[0]
            return worst
        self.merge_pairs(accept)

    # --- fans: exact for any fold --------------------------------------------------------------

    def fans(self, max_angle, convex=True, max_corners=255, allow=None):
        """Largest fans first: for each size from big to small, every corner takes a run of
        that many still single regions around it, if the run passes the limits.
        allow(input polygon indices) -> bool: an extra test, for example on the draw order."""
        regs = self.regions
        owner = {}
        for i, r in enumerate(regs):
            for e in zip(r["loop"], r["loop"][1:] + r["loop"][:1]):
                owner[e] = i
        used, out = set(), []
        around = {}
        for i, r in enumerate(regs):
            for v in r["loop"]:
                around.setdefault(v, []).append(i)

        def run_from(a, i, size):
            """size regions around a, starting at i, each the neighbour across the last one's
            edge a -> next; or None."""
            run = [i]
            while len(run) < size:
                loop = regs[run[-1]]["loop"]
                q = loop[(loop.index(a) + 1) % len(loop)]
                j = owner.get((q, a))
                if j is None or j in used or j in run or regs[j]["mat"] != regs[i]["mat"]:
                    return None
                if regs[j]["attr"][a] != regs[i]["attr"][a] or regs[j]["attr"][q] != regs[run[-1]]["attr"][q]:
                    return None
                if regs[j]["apex"] is not None:
                    return None
                run.append(j)
            return run

        def fan(a, run):
            loop = [a]
            for n, i in enumerate(reversed(run)):
                rl = regs[i]["loop"]
                at = rl.index(a)
                turned = rl[at:] + rl[:at]
                loop += turned[1:] if n == 0 else turned[2:]
            if len(set(loop)) != len(loop) or len(loop) > max_corners:
                return None
            m = {"loop": loop, "attr": {}, "mat": regs[run[0]]["mat"], "parts": [], "verts": set(), "apex": a,
                 "ids": [], "flats": []}
            for i in run:
                m["attr"].update(regs[i]["attr"])
                m["parts"] += regs[i]["parts"]
                m["verts"] |= regs[i]["verts"]
                m["ids"] += regs[i]["ids"]
                m["flats"] += regs[i]["flats"]
            n, worst, _ = self.shape(m)
            if worst > max_angle or (convex and not self.convex(loop, n)):
                return None
            flats = [self.pts(f) for f in m["flats"]]
            if any(hides(a, b, self.eps) or hides(b, a, self.eps) for k, a in enumerate(flats) for b in flats[k + 1:]):
                return None  # two parts of one polygon must never need an order
            return m if allow is None or allow(m["ids"]) else None

        biggest = max(len(v) for v in around.values())
        for size in range(biggest, 1, -1):
            for a, ring in around.items():
                for i in ring:
                    if i in used or regs[i]["apex"] is not None:
                        continue
                    run = run_from(a, i, size)
                    m = fan(a, run) if run else None
                    if m:
                        used.update(run)
                        out.append(m)
        self.regions = out + [r for i, r in enumerate(regs) if i not in used]

    # --- results -------------------------------------------------------------------------------

    def straight_corners(self):
        """Corners that lie on a straight edge of their polygon (6 bytes each)."""
        return sum(sum(abs(t) < 1e-9 for t in self.turns(r["loop"], self.shape(r)[0])) for r in self.regions)

    def stats(self):
        polys = self.regions
        normals = {tuple(round(c, 5) for c in self.shape(r)[0]) for r in polys}
        return {"faces": len(polys), "bytes": sum(13 + 6 * len(r["loop"]) for r in polys),
                "normals": len(normals), "corners": max(len(r["loop"]) for r in polys),
                "angle": max(self.shape(r)[1] for r in polys)}

    def model(self):
        """Test-model style subobject plus what the probes need: per polygon the light normals
        and the corner to store first ("apex": index into "v", or None)."""
        polys = []
        for r in self.regions:
            loop = r["loop"]
            polys.append({"v": loop, "mat": r["mat"], "uv": [list(r["attr"][v][0]) for v in loop],
                          "ln": [list(r["attr"][v][1]) for v in loop], "normal": list(self.shape(r)[0]),
                          "apex": None if r["apex"] is None else loop.index(r["apex"])})
        return {"vertices": [list(p) for p in self.pos], "polygons": polys}


# --- measurement -------------------------------------------------------------------------------

VARIANTS = [
    ("coplanar convex", lambda m: m.coplanar()),
    ("fan 12 convex", lambda m: (m.coplanar(), m.fans(12.0))),
    ("fan 25 convex", lambda m: (m.coplanar(), m.fans(25.0))),
    ("fan 45 convex", lambda m: (m.coplanar(), m.fans(45.0))),
    ("fan 12 any", lambda m: (m.coplanar(), m.fans(12.0, convex=False))),
    ("fan 25 any", lambda m: (m.coplanar(), m.fans(25.0, convex=False))),
    ("fan 45 any", lambda m: (m.coplanar(), m.fans(45.0, convex=False))),
    ("fan 80 any", lambda m: (m.coplanar(), m.fans(80.0, convex=False))),
    ("loose 0.01 convex", lambda m: (m.coplanar(), m.loose(0.01, 25.0))),
    ("loose 0.03 any", lambda m: (m.coplanar(), m.loose(0.03, 25.0, convex=False))),
    ("loose 0.10 any", lambda m: (m.coplanar(), m.loose(0.10, 45.0, convex=False))),
]


def measure(name, subs, smooth=True, variants=VARIANTS):
    """Rows (variant, faces, polygon bytes, normals, most corners, largest angle), summed over subobjects."""
    rows = []
    for label, run in [("as is", lambda m: None)] + variants:
        total = {"faces": 0, "bytes": 0, "normals": 0, "corners": 0, "angle": 0.0}
        for s in subs:
            if not s["polygons"]:
                continue
            m = Mesh(s, smooth)
            run(m)
            st = m.stats()
            for k in ("faces", "bytes", "normals"):
                total[k] += st[k]
            total["corners"] = max(total["corners"], st["corners"])
            total["angle"] = max(total["angle"], st["angle"])
        rows.append((label, total))
    base = rows[0][1]["bytes"]
    print(f"\n{name}{'' if smooth else ' (flat shaded: every face has its own light normals)'}")
    print(f"  {'variant':<18} {'faces':>6} {'pgon bytes':>10} {'saved':>6} {'normals':>7} {'corners':>7} {'angle':>6}")
    for label, t in rows:
        print(f"  {label:<18} {t['faces']:>6} {t['bytes']:>10} {100 * (1 - t['bytes'] / base):>5.1f}%"
              f" {t['normals']:>7} {t['corners']:>7} {t['angle']:>6.1f}")
    return rows


def repo_models():
    for folder in ("bench/models", "tests/models"):
        for f in sorted(os.listdir(os.path.join(ROOT, folder))):
            if f.endswith(".json") and not f.startswith("big_"):
                with open(os.path.join(ROOT, folder, f), encoding="utf-8") as fh:
                    yield f"{folder}/{f[:-5]}", json.load(fh)["subobjects"]
    with gzip.open(os.path.join(ROOT, "tests/fixtures/ir/dtrees_3b_lod.none.json.gz"), "rt") as fh:
        yield "DTrees (IR fixture, Blender normals)", json.load(fh)["subobjects"]


def selfcheck():
    """Two squares of a folded strip and a flat pair: counts and bytes by hand."""
    v = [[0, 0, 0], [1, 0, 0], [2, 0, 1], [0, 1, 0], [1, 1, 0], [2, 1, 1], [-1, 0, 0], [-1, 1, 0]]
    uv = lambda i: [v[i][0] * 0.5, v[i][1] * 0.5]  # noqa: E731
    quads = [[6, 0, 3, 7], [0, 1, 4, 3], [1, 2, 5, 4]]
    s = {"vertices": v, "polygons": [{"v": q, "mat": 0, "uv": [uv(i) for i in q]} for q in quads]}
    m = Mesh(s)
    m.coplanar()
    assert m.stats()["faces"] == 2 and m.stats()["bytes"] == 37 + 13 + 6 * 6, m.stats()  # collinear corners stay
    m.fans(30.0)
    st = m.stats()
    assert st["faces"] == 1 and st["bytes"] == 13 + 6 * 8 and m.regions[0]["apex"] in (1, 4), st
    flat = Mesh(s, smooth=False)
    flat.coplanar()
    flat.fans(30.0)
    assert flat.stats()["faces"] == 2  # the fold has two light normals per corner: no merge


def main():
    selfcheck()
    import solids
    for make in solids.ALL:
        model = make()
        measure(model["name"], [model])
        tri = solids.triangulated(model)
        measure(tri["name"], [tri])
    measure("uv_sphere", [solids.uv_sphere()], smooth=False, variants=VARIANTS[:2])
    for name, subs in repo_models():
        measure(name, subs, variants=VARIANTS[:1] + VARIANTS[5:6] + VARIANTS[-1:])


if __name__ == "__main__":
    sys.path.insert(0, HERE)
    main()
