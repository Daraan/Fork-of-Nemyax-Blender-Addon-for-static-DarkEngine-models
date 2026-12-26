"""Undo the cuts of a BSP tree: join the pieces of a face again. Stdlib only, no bpy.

Every split node keeps its plane, so the tree can be walked from the deepest split up: the two
pieces of a cut face meet at an edge on that plane, one behind and one in front. Pieces of one
face have the same normal index, plane constant, material and type. Background and measurements:
docs/plans/bin-import.md, section 3.

Two rules decide which matching pairs are real cuts:
- "exact", for files of our exporter: it writes the vertices made by cuts after the original ones
  (docs/model_ir.md). A join that would remove an original vertex is an edge of the user's mesh.
  Exception: a cut can end at an existing vertex. Its pieces then keep a cut vertex at the other
  end of the edge, which no original face has, so _leftovers joins them.
- "loose", for other tools (BSP.exe): the vertex order says nothing there. A join counts if a
  corner lies on a straight line afterwards and the result is convex. Our files
  number the materials from 0, no other file we saw does (441 fan-mission models).
"""

import math
from struct import pack

try:
    from .bin_to_ir import subobject_polygons, subtree
    from .binreader import NODE_SPLIT
except ImportError:  # plain-Python tests import the module directly
    from bin_to_ir import subobject_polygons, subtree
    from binreader import NODE_SPLIT

STRAIGHT = 1e-5  # corner on a straight line: distance / model size
ON_PLANE = 4e-5  # cut edge on its split plane: distance / model size, plus the faces' warp
UV_EPS = 1e-3
CONVEX = 1e-4    # sine of the largest inward turn


def _sub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


class _Run:
    """One bottom-up pass. bounds: per subobject the first vertex a join may remove (exact rule)."""

    def __init__(self, m, polys, bounds=None, loose=False):
        self.m, self.V, self.bounds, self.loose = m, m["vertices"], bounds, loose
        size = max((max(c) - min(c) for c in zip(*self.V)), default=0.0)
        self.straight, self.on_plane = STRAIGHT * size, ON_PLANE * size
        self.polys = polys
        self.joins = 0
        self.corners, self.key, self.normal = {}, {}, {}
        warp_of_key, self.warp_of_plane = {}, {}
        for si, idx in enumerate(polys):
            for i in idx:
                p = m["polygons"][i]
                n = m["normals"][p["norm"]]
                self.corners[i] = list(zip(p["verts"], p.get("uvs") or [None] * p["num"], p["lights"]))
                self.key[i] = key = (si, p["norm"], pack("<f", p["d"]), p["data"], p["type"])
                self.normal[i] = n
                warp = max(abs(_dot(n, self.V[v]) + p["d"]) for v in p["verts"])
                plane = (*n, p["d"])
                # per face, not per piece: a piece may be flatter than its whole face
                warp_of_key[key] = max(warp_of_key.get(key, 0.0), warp)
                self.warp_of_plane[plane] = max(self.warp_of_plane.get(plane, 0.0), warp)
        self.warp = {i: warp_of_key[k] for i, k in self.key.items()}
        nodes = {n["offset"]: n for n in m["nodes"]}
        at = {p["offset"]: i for i, p in enumerate(m["polygons"])}
        for si, s in enumerate(m["subobjects"]):
            live = {}
            for n, kids in reversed(subtree(nodes, s["node_start"], si)):
                here = {at[o] for o in n.get("polys", ())}
                if n["type"] == NODE_SPLIT and live[kids[0]] and live[kids[1]]:
                    live[kids[1]] -= self._across(n, si, live[kids[0]], live[kids[1]])
                for k in kids:
                    big, small = sorted((here, live.pop(k)), key=len, reverse=True)
                    big |= small
                    here = big
                live[n["offset"]] = here

        if bounds:
            for si, idx in enumerate(polys):
                self._leftovers(si, bounds[si], idx)

    def _leftovers(self, si, bound, idx):
        self.bounds = None
        todo = [i for i in idx if i in self.corners and any(c[0] >= bound for c in self.corners[i])]
        again = True
        while again:
            again, edges = False, {}
            for j in todo:
                for a, b in self._edges(j):
                    edges[self.key[j], a, b] = j
            for i in list(todo):
                for a, b in self._edges(i) if i in self.corners else ():
                    j = edges.get((self.key[i], b, a))
                    if j is None or j == i or j not in self.corners or max(a, b) < bound:
                        continue
                    if (b, a) not in self._edges(j):  # j was joined in this pass: next pass
                        continue
                    corners = self._joined(i, j, a, b, si)
                    if corners:
                        self.corners[i] = corners
                        del self.corners[j]
                        todo.remove(j)
                        self.joins += 1
                        again = True
                        break

    def _edges(self, i):
        vs = [c[0] for c in self.corners[i]]
        return list(zip(vs, vs[1:] + vs[:1]))

    def _across(self, node, si, behind, front):
        """Join pieces behind the plane with pieces in front of it. Returns the used-up ones."""
        n, d = self.m["normals"][node["norm"]], node["d"]
        band = self.on_plane + self.warp_of_plane.get((*n, d), 0.0)
        far = {}

        def off(v):
            if v not in far:
                far[v] = abs(_dot(n, self.V[v]) + d)
            return far[v]

        edges, used = {}, set()
        for j in sorted(front):
            for a, b in self._edges(j):
                edges.setdefault((self.key[j], a, b), []).append(j)
        for i in sorted(behind):
            tol = band + self.warp[i]
            for a, b in self._edges(i):
                js = [j for j in edges.get((self.key[i], b, a), ()) if j not in used]
                if js and off(a) <= tol and off(b) <= tol:
                    corners = self._joined(i, js[0], a, b, si)
                    if corners:
                        self.corners[i] = corners
                        del self.corners[js[0]]
                        used.add(js[0])
                        self.joins += 1
                        break  # a plane cuts a convex face once
        return used

    def _same_uv(self, a, b):
        return a is None or math.dist(self.m["uvs"][a], self.m["uvs"][b]) <= UV_EPS

    def _is_straight(self, u, c, w):
        """Corner c lies on the line u-w, and its UV too (None: on the line, UV does not fit)."""
        V, uvs = self.V, self.m["uvs"]
        line = _sub(V[w[0]], V[u[0]])
        size = math.sqrt(_dot(line, line))
        if not size:
            return False
        rel = _sub(V[c[0]], V[u[0]])
        x = _cross(line, rel)
        t = _dot(line, rel) / (size * size)
        if math.sqrt(_dot(x, x)) / size > self.straight or not 0.0 < t < 1.0:
            return False
        if c[1] is None:
            return True
        fit = [p + t * (q - p) for p, q in zip(uvs[u[1]], uvs[w[1]])]
        return True if math.dist(fit, uvs[c[1]]) <= UV_EPS else None

    def _joined(self, i, j, a, b, si):
        """Corner list of piece i (edge a-b) joined with piece j (edge b-a), or None."""
        p, q = self.corners[i], self.corners[j]
        k = next(k for k, c in enumerate(p) if c[0] == a and p[(k + 1) % len(p)][0] == b)
        p = p[k + 1:] + p[:k + 1]  # b ... a
        k = next(k for k, c in enumerate(q) if c[0] == b and q[(k + 1) % len(q)][0] == a)
        q = q[k + 1:] + q[:k + 1]  # a ... b
        if not (self._same_uv(p[-1][1], q[0][1]) and self._same_uv(p[0][1], q[-1][1])):
            return None
        out = p + q[1:-1]
        if len({c[0] for c in out}) != len(out):
            return None
        removed = 0
        for v in (a, b):
            k = next(k for k, c in enumerate(out) if c[0] == v)
            if len(out) > 3:
                straight = self._is_straight(out[k - 1], out[k], out[(k + 1) % len(out)])
                if straight is None or straight and self.bounds and v < self.bounds[si]:
                    return None
                if straight:
                    del out[k]
                    removed += 1
        if self.loose and not (removed and self._is_convex(out, self.normal[i])):
            return None
        return out

    def _is_convex(self, corners, normal):
        P = [self.V[c[0]] for c in corners]
        for k in range(len(P)):
            e, f = _sub(P[k - 1], P[k - 2]), _sub(P[k], P[k - 1])
            if _dot(_cross(e, f), normal) > CONVEX * math.sqrt(_dot(e, e) * _dot(f, f)):
                return False  # the corners run clockwise in a .bin
        return True


def undo_cuts(m):
    """(polygons per subobject, stats) of a binreader model. The polygon dicts have the fields of
    binreader and fit bin_to_ir.to_ir(m, polygons). stats: before, after (polygons), kept
    (possible joins the rule refused), rule ("none": nothing to undo, "exact", "loose")."""
    polys, _ = subobject_polygons(m)
    ours = [r[2] for r in m["materials"]] == list(range(len(m["materials"])))
    run, kept = _Run(m, polys, loose=not ours), 0
    if ours and run.joins:
        # The highest vertex still used as a corner is the last original one of its subobject.
        bounds = [1 + max((c[0] for i in idx if i in run.corners for c in run.corners[i]), default=-1)
                  for idx in polys]
        kept = run.joins
        run = _Run(m, polys, bounds=bounds)
        kept -= run.joins
    rule = ("exact" if ours else "loose") if run.joins else "none"
    out = []
    for idx in polys:
        out.append([])
        for i in idx:
            if i in run.corners:
                p, corners = dict(m["polygons"][i]), run.corners[i]
                p["num"] = len(corners)
                p["verts"], p["lights"] = [c[0] for c in corners], [c[2] for c in corners]
                if "uvs" in p:
                    p["uvs"] = [c[1] for c in corners]
                out[-1].append(p)
    return out, {"before": sum(map(len, polys)), "after": sum(map(len, out)), "kept": kept,
                 "rule": rule}
