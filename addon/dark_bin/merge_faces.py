"""Merge faces before the BSP tree is built (export option "Merge faces"). bpy-free, stdlib only.

    ir --flat()--> ir with fewer, larger polygons --bsp_adapter.fit()--> tree, .bin bytes

Level "flat": faces of one subobject that lie in one plane become one polygon when nothing in
the file changes for any point of the face:
- same material, and both face the same way;
- every vertex lies in the plane that gets written (the first part's normal, d from the merged
  corners) within a tenth of the core's plane width: the parts were one plane up to float32
  rounding, and the tree treats the result as a flat face;
- the outline is convex (the core's test) and has at most `max_corners` corners;
- one linear map gives the UV of every corner, also of corners that vanish inside the face;
- the same for the light normal (`light="fit"`): it is one value, or changes linearly over the
  face. That is what a cut of the tree assumes too: a cut vertex gets the light normal between
  those of its edge. The other rules are for measuring (tools/nonplanar/merge_report.py): "same"
  asks for one light normal over the whole face, "corners" only for equal light normals at the
  shared corners.
Then corners on straight edges go: a corner is removed from every face that has it, and only if
it lies on a straight edge in each of them (so no face ends at the middle of another's edge), UV
and light normal of each are linear over the face, and the new edge still passes within the plane
width of every corner removed from it.
Vertices are matched by position, as the writer does. Vertices that no face uses any more are
taken out of the vertex list; nothing else in it changes.

better() builds the tree for the merged model too and keeps the better of the two.

Level "folded" does the same and then, after the tree is built, merges faces of one node's list
into folded polygons (Fold). A folded polygon is a fan: all its parts touch one corner, the
apex, which is stored first. Drawn as triangles from the first stored corner it is exactly its
parts. NOT CONFIRMED for NewDark: that it draws a polygon so, and that it culls each triangle
and not the whole polygon by the stored plane. View.exe showed gaps there
(docs/research/nonplanar-view.md).
"""

import heapq
import math
from struct import pack

try:
    from . import bsp_adapter, writer
    from .bsp_encode import NODE_HEAD
except ImportError:  # plain-Python tests import the module directly
    import bsp_adapter
    import writer
    from bsp_encode import NODE_HEAD

# View.exe crashes above 32 corners after clipping; 27 written corners is the calculated safe
# number (docs/dev/nonplanar.md). NewDark's limit is not known.
MAX_CORNERS = 27
# shortcut: a cut can add a corner, so merged faces stop this far below the limit; a piece that
# still ends over it rejects the whole merged tree (over_limit). Split such pieces instead if
# that ever happens on a real model.
CUT_ROOM = 3
UV_FIT = 1e-4   # largest distance of a corner's UV from the linear map
LN_FIT = 2e-3   # the same for light normals: half a step of the packed value
LEVELS = ("OFF", "FLAT", "FOLDED")
FOLD_ANGLE = 12.0  # degrees a part may turn away from the normal of its folded polygon


def _sub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def _linear(points, n, tol):
    """True if one linear map position -> value fits all (position, value) pairs of a flat face
    with normal n."""
    p0, t0 = points[0]
    far = max(points, key=lambda c: math.dist(c[0], p0))
    e1 = _sub(far[0], p0)
    e2 = _cross(n, e1)  # second axis in the plane
    third = max(points, key=lambda c: abs(_dot(_sub(c[0], p0), e2)))
    a1, a2, b2 = _dot(e1, e1), _dot(_sub(third[0], p0), e1), _dot(_sub(third[0], p0), e2)
    if a1 == 0.0 or abs(b2) < 1e-12 * a1:
        return True
    for k in range(len(t0)):
        g1 = (far[1][k] - t0[k]) / a1
        g2 = (third[1][k] - t0[k] - g1 * a2) / b2
        for p, t in points:
            d = _sub(p, p0)
            if abs(t0[k] + g1 * _dot(d, e1) + g2 * _dot(d, e2) - t[k]) > tol:
                return False
    return True


class _Sub:
    """One subobject. A region is a dict: loop (position ids, counter-clockwise), corner
    {position id: (vertex index, uv, light normal)} for the loop, seen {position id: (uv, light
    normal)} for every position it ever had, key {position id: packed uv and light}, n (normal),
    mat, ids (input polygons, local)."""

    def __init__(self, sub, max_corners, light):
        self.max_corners, self.light = max_corners, light
        V = sub["vertices"]
        index, self.pos, pid = {}, [], []
        for v in V:
            k = index.setdefault(pack("<3f", *v), len(index))
            if k == len(self.pos):
                self.pos.append(v)
            pid.append(k)
        used = [V[i] for p in sub["polygons"] for i in p["v"]]
        # A tenth of the core's plane width (docs/design/core.md section 8), not below its floor
        # of 4 float32 steps. Faces further apart are a fold, however small: merged they would
        # get the slack of a warped face in the tree's order.
        radius = 0.5 * math.dist(*([f(v[k] for v in used) for k in range(3)] for f in (min, max))) if used else 0.0
        floor = 4.8e-7 * max((abs(c) for v in used for c in v), default=0.0)
        self.eps, self.width = max(1e-6 * radius, floor), max(1e-5 * radius, floor)  # width: the core's
        self.regions, self.fixed, self.on = {}, set(), {}  # fixed: positions of faces that pass through
        for i, p in enumerate(sub["polygons"]):
            loop = [pid[v] for v in p["v"]]
            n = p["normal"]
            if len(set(loop)) != len(loop) or len(loop) < 3 or not self._in_plane(n, loop, loop):
                self.fixed.update(loop)
                continue  # passes through as it is
            ln = p.get("ln") or [sub["normals"][v] for v in p["v"]]
            corner = {q: (v, uv, l) for q, v, uv, l in zip(loop, p["v"], p["uv"], ln)}
            self.regions[i] = {
                "loop": loop, "corner": corner, "n": n, "mat": p["mat"], "ids": [i],
                "seen": {q: c[1:] for q, c in corner.items()},
                "key": {q: pack("<2f", *c[1]) + writer.pack_light(c[2]) for q, c in corner.items()}}

    def _in_plane(self, n, loop, positions):
        """Every position within the plane width of the plane the writer derives for the loop."""
        d = writer._f32(writer.find_d(n, [self.pos[q] for q in loop]))
        return all(abs(_dot(n, self.pos[q]) + d) <= self.eps for q in positions)

    def _convex(self, n, loop):
        """The core's test (validate.rs), at a tenth of its tolerance."""
        pts = [self.pos[q] for q in loop]
        ec = max(self.eps, 1e-7 * max(math.dist(a, b) for a in pts for b in pts))
        for a, b in zip(pts, pts[1:] + pts[:1]):
            e = _sub(b, a)
            x = _cross(n, e)  # points to the inside
            lim = -ec * math.sqrt(_dot(e, e))
            if any(_dot(x, _sub(q, a)) < lim for q in pts):
                return False
        return True

    def join(self, r1, r2):
        """The two regions as one, or None: they must share one unbroken chain of edges, with
        equal UV and light normal at its corners."""
        if r1["mat"] != r2["mat"]:
            return None
        l1, l2 = r1["loop"], r2["loop"]
        e2 = set(zip(l2, l2[1:] + l2[:1]))
        k = len(l1)
        shared = [(l1[(i + 1) % k], l1[i]) in e2 for i in range(k)]  # edge i -> i+1 of r1
        count = sum(shared)
        if count == 0 or count == k:
            return None
        start = next(i for i in range(k) if shared[i] and not shared[i - 1])
        if not all(shared[(start + j) % k] for j in range(count)):
            return None  # two separate chains: the union would have a hole or a pinch
        chain = [l1[(start + j) % k] for j in range(count + 1)]
        if any(r1["key"][q] != r2["key"][q] for q in chain):
            return None
        rest1 = [l1[(start + count + j) % k] for j in range(k - count + 1)]  # chain end ... chain start
        at = l2.index(chain[0])
        loop = rest1 + [l2[(at + j) % len(l2)] for j in range(1, len(l2) - count)]
        if len(set(loop)) != len(loop) or len(loop) > self.max_corners:
            return None
        n = r1["n"]
        seen = {**r2["seen"], **r1["seen"]}
        key = {**r2["key"], **r1["key"]}
        if _dot(n, r2["n"]) <= 0.0 or not self._in_plane(n, loop, seen) or not self._convex(n, loop):
            return None
        if not _linear([(self.pos[q], a[0]) for q, a in seen.items()], n, UV_FIT):
            return None
        if self.light == "same" and len({packed[8:] for packed in key.values()}) > 1:
            return None
        if self.light == "fit" and not _linear([(self.pos[q], a[1]) for q, a in seen.items()], n, LN_FIT):
            return None
        return {"loop": loop, "corner": {**r2["corner"], **r1["corner"]}, "n": n, "mat": r1["mat"],
                "ids": r1["ids"] + r2["ids"], "seen": seen, "key": key}

    def merge(self):
        """Greedy: join the pair that gives the face with the most corners, until none is left.
        Returns the number of joins."""
        regs = self.regions
        owner = {}

        def edges(r):
            return zip(r["loop"], r["loop"][1:] + r["loop"][:1])

        for i, r in regs.items():
            for e in edges(r):
                owner.setdefault(e, set()).add(i)
        heap, fresh, first = [], max(regs, default=-1) + 1, max(regs, default=-1) + 1

        def offer(i):
            for a, b in edges(regs[i]):
                for j in owner.get((b, a), ()):
                    m = self.join(regs[i], regs[j]) if j != i else None
                    if m:
                        heapq.heappush(heap, (-len(m["loop"]), min(i, j), max(i, j)))
        for i in list(regs):
            offer(i)
        while heap:
            _, i, j = heapq.heappop(heap)
            m = self.join(regs[i], regs[j]) if i in regs and j in regs else None
            if m is None:
                continue
            for k in (i, j):
                for e in edges(regs.pop(k)):
                    owner[e].discard(k)
            regs[fresh] = m
            for e in edges(m):
                owner.setdefault(e, set()).add(fresh)
            offer(fresh)
            fresh += 1
        return fresh - first

    def _on_edge(self, a, b, q):
        """Position q lies on the edge a - b, between its ends."""
        line, rel = _sub(self.pos[b], self.pos[a]), _sub(self.pos[q], self.pos[a])
        size = _dot(line, line)
        x = _cross(line, rel)
        return 0.0 < _dot(line, rel) < size and _dot(x, x) <= self.eps * self.eps * size

    def straighten(self):
        """Remove corners on straight edges (module doc). Marks the changed regions "cut".
        Returns the number of corners removed."""
        regs = self.regions
        users = {}
        for i, r in regs.items():
            for q in r["loop"]:
                users.setdefault(q, []).append(i)
        plain = {i: all(_linear([(self.pos[q], a[k]) for q, a in r["seen"].items()], r["n"], tol)
                        for k, tol in ((0, UV_FIT), (1, LN_FIT))) for i, r in regs.items()}
        on, count = self.on, 0  # on[{a, b}]: positions removed from the edge a - b, in any round
        for q, us in users.items():
            if q in self.fixed or not all(plain[i] for i in us):
                continue
            new = {}
            for i in us:
                loop = regs[i]["loop"]
                k = loop.index(q)
                a, b = loop[k - 1], loop[(k + 1) % len(loop)]
                gone = on.get(frozenset((a, q)), []) + [q] + on.get(frozenset((q, b)), [])
                if len(loop) <= 3 or not all(self._on_edge(a, b, g) for g in gone):
                    break
                new[frozenset((a, b))] = gone
            else:
                on.update(new)
                count += 1
                for i in us:
                    regs[i]["loop"].remove(q)
                    regs[i]["cut"] = True
        return count


def flat(ir, max_corners=MAX_CORNERS - CUT_ROOM, light="fit"):
    """(ir, sources): the IR with flat neighbours merged and straight corners removed, and per
    polygon of it the input polygons it is made of (ids over the subobjects in index order,
    core.md 3.2). A merged polygon stands where its first part stood. The input IR is returned
    itself if nothing changes."""
    subs, sources, base, merged = [], [], 0, False
    for sub in ir["subobjects"]:
        polys = sub["polygons"]
        work = _Sub(sub, max_corners, light)
        work.merge()
        while work.straighten() and work.merge():  # fewer corners: more may fit under the limit
            pass
        groups = {min(r["ids"]): r for r in work.regions.values() if len(r["ids"]) > 1 or r.get("cut")}
        gone = {i for r in groups.values() for i in r["ids"]} - set(groups)
        out = []
        for i, p in enumerate(polys):
            if i in gone:
                continue
            r = groups.get(i)
            if r:
                corners = [r["corner"][q] for q in r["loop"]]
                p = {"v": [c[0] for c in corners], "mat": r["mat"], "uv": [c[1] for c in corners],
                     "normal": r["n"], "ln": [c[2] for c in corners]}
            out.append(p)
            sources.append([base + k for k in sorted(r["ids"])] if r else [base + i])
        base += len(polys)
        if not groups:
            subs.append(sub)
            continue
        merged = True
        V = sub["vertices"]
        place = [pack("<3f", *v) for v in V]
        idle = ({place[i] for p in polys for i in p["v"]} - {place[i] for p in out for i in p["v"]})
        if idle:  # vertices only the merged faces had, at corners that are gone
            keep = [i for i in range(len(V)) if place[i] not in idle]
            new = {old: k for k, old in enumerate(keep)}
            out = [dict(p, v=[new[i] for i in p["v"]]) for p in out]
            sub = dict(sub, vertices=[V[i] for i in keep], normals=[sub["normals"][i] for i in keep])
        subs.append(dict(sub, polygons=out))
    return (dict(ir, subobjects=subs) if merged else ir), sources


def _newell(pts):
    n = [0.0, 0.0, 0.0]
    for (x1, y1, z1), (x2, y2, z2) in zip(pts, pts[1:] + pts[:1]):
        n[0] += (y1 - y2) * (z1 + z2)
        n[1] += (z1 - z2) * (x1 + x2)
        n[2] += (x1 - x2) * (y1 + y2)
    size = math.sqrt(_dot(n, n))
    return [c / size for c in n] if size > 1e-300 else None


def _hides(a, na, b, nb, eps):
    """Flat face a can hide flat face b (docs/design/core.md 5.1): b reaches behind a's plane
    and a reaches in front of b's."""
    return (any(_dot(na, _sub(p, a[0])) < -eps for p in b)
            and any(_dot(nb, _sub(p, b[0])) > eps for p in a))


class Fold:
    """Level "folded", for bsp_encode.encode(ir, res, fold): merge faces after the tree.

    Faces become one folded polygon if
    - they stand in the same list of one node, before or after its children. The polygon takes
      the place of the first of them. A face that moves forward in the list may pass another
      face only if neither can hide the other; a warped or folded face in between stops it;
    - each is flat, all touch one corner (the apex) and follow each other around it;
    - same material, and equal UV and light normal at the corners they share;
    - no two of them can hide each other: their order inside the polygon is fixed;
    - the outline is convex seen along the polygon's normal, with at most MAX_CORNERS corners,
      and no part turns more than max_angle degrees away from that normal.
    The apex goes last in "v": the writer stores the corners reversed, so it is stored first.
    After a call: faces (polygons now), line (for the report)."""

    def __init__(self, max_angle=FOLD_ANGLE):
        self.max_angle, self.faces, self.line = float(max_angle), 0, ""

    def __call__(self, out, res):
        subs = out["subobjects"]
        base = [0]
        for s in subs:
            base.append(base[-1] + len(s["polygons"]))
        work = [_Sub(s, MAX_CORNERS, "corners") for s in subs]
        start, lst, before = res["node_list_start"], res["node_list"], res["node_before"]
        lists, merged, gone, s = [], {}, set(), 0
        for i, t in enumerate(res["node_type"]):
            if t == 4:
                s = res["node_a"][i]
            ids = lst[start[i]:start[i + 1]]
            lists.append([self._segment(work[s], base[s], seg, merged, gone)
                          for seg in (ids[:before[i]], ids[before[i]:])])
        total = base[-1]
        self.faces = total - len(gone)
        self.line = (f"fold ({self.max_angle:g} degrees): {total} faces into {self.faces}" if gone
                     else f"fold ({self.max_angle:g} degrees): nothing to fold")
        if not gone:
            return out, res
        new, polys = {}, []
        for k, sub in enumerate(subs):
            polys.append([])
            for j, p in enumerate(sub["polygons"]):
                q = base[k] + j
                if q not in gone:
                    new[q] = len(new)
                    polys[-1].append(merged.get(q, p))
        offsets, pos = [], 0
        for p in (p for ps in polys for p in ps):
            offsets.append(pos)
            pos += 13 + 6 * len(p["v"])
        node_start, node_list, node_before, node_offset, pos = [0], [], [], [], 0
        for t, (first, second) in zip(res["node_type"], lists):
            node_list += [new[q] for q in first + second]
            node_start.append(len(node_list))
            node_before.append(len(first))
            node_offset.append(pos)
            pos += NODE_HEAD[t] + (2 * len(first + second) if t != 4 else 0)
        return (dict(out, subobjects=[dict(sub, polygons=ps) for sub, ps in zip(subs, polys)]),
                dict(res, node_list=node_list, node_list_start=node_start, node_before=node_before,
                     node_offset=node_offset, poly_offset=offsets))

    def _segment(self, w, base, seg, merged, gone):
        """Fold inside one list of a node; returns the new list. Largest fans first: for each
        size from big to small, every corner takes a run of that many faces around it."""
        regs = w.regions
        at = {q - base: k for k, q in enumerate(seg)}  # local polygon -> place in the list
        owner, around = {}, {}
        for j in at:
            if j in regs:
                loop = regs[j]["loop"]
                for e in zip(loop, loop[1:] + loop[:1]):
                    owner.setdefault(e, []).append(j)
                for q in loop:
                    around.setdefault(q, []).append(j)
        used, place = set(), {}  # place: list index -> fan standing there

        def run_from(a, j, size):
            """size faces around a, from j on, each the neighbour across the last one's edge a -> next."""
            run = [j]
            while len(run) < size:
                last = regs[run[-1]]
                q = last["loop"][(last["loop"].index(a) + 1) % len(last["loop"])]
                nxt = next((n for n in owner.get((q, a), ()) if n not in used and n not in run
                            and regs[n]["mat"] == last["mat"] and regs[n]["key"][a] == last["key"][a]
                            and regs[n]["key"][q] == last["key"][q]), None)
                if nxt is None:
                    return None
                run.append(nxt)
            return run

        def fan(a, run):
            loop = [a]
            for k, j in enumerate(reversed(run)):
                rl = regs[j]["loop"]
                turned = rl[rl.index(a):] + rl[:rl.index(a)]
                loop += turned[1:] if k == 0 else turned[2:]
            if len(set(loop)) != len(loop) or len(loop) > MAX_CORNERS:
                return None
            n = _newell([w.pos[q] for q in loop])
            if n is None or any(_dot(n, regs[j]["n"]) < math.cos(math.radians(self.max_angle)) for j in run):
                return None
            if not w._convex(n, loop):
                return None
            flats = [([w.pos[q] for q in regs[j]["loop"]], regs[j]["n"]) for j in run]
            if any(_hides(*x, *y, w.width) or _hides(*y, *x, w.width) for k, x in enumerate(flats) for y in flats[:k]):
                return None
            lo, hi = min(at[j] for j in run), max(at[j] for j in run)
            for k in range(lo + 1, hi):  # the faces the parts pass on their way to the first place
                j = seg[k] - base
                if j in run or j in used and k not in place:
                    continue
                if k in place or j not in regs:
                    return None
                c = ([w.pos[q] for q in regs[j]["loop"]], regs[j]["n"])
                if any(_hides(*c, *x, w.width) or _hides(*x, *c, w.width) for x in flats):
                    return None
            return loop

        for size in range(max(map(len, around.values()), default=0), 1, -1):
            for a, ring in around.items():
                for j in ring:
                    run = None if j in used else run_from(a, j, size)
                    loop = run and fan(a, run)
                    if loop:
                        used.update(run)
                        corner = {}
                        for r in run:
                            corner.update(regs[r]["corner"])
                        corners = [corner[q] for q in loop[1:] + loop[:1]]  # apex last
                        first = min(run)
                        merged[base + first] = {
                            "v": [c[0] for c in corners], "mat": regs[first]["mat"],
                            "uv": [c[1] for c in corners], "ln": [c[2] for c in corners],
                            "normal": [writer._f32(c) + 0.0 for c in _newell([w.pos[q] for q in loop])]}
                        gone.update(base + r for r in run if r != first)
                        place[min(at[r] for r in run)] = base + first
        return [place.get(k, q) for k, q in enumerate(seg) if k in place or q - base not in used]


def to_input_ids(report, sources):
    """Turn the polygon ids of a report on the merged model back into ids of the model before."""
    for kind in ("errors", "warnings"):
        for e in report.get(kind, ()):
            if "polys" in e:
                e["polys"] = [i for p in e["polys"] for i in sources[p]]


def over_limit(res, sources):
    """Output polygons that are pieces of a merged face and have more than MAX_CORNERS corners."""
    start = res["poly_loop_start"]
    return [q for q, s in enumerate(res["poly_source"])
            if len(sources[s]) > 1 and start[q + 1] - start[q] > MAX_CORNERS]


def key(cand):
    """Order of two results of bsp_adapter.fit, the better one first. A written file; then the
    order: the exact one before a relaxed one, the smaller allowed overhang, fewer face pairs a
    relaxed order or the overhang may draw wrong, less of the picture wrong in the order by what is
    seen (as the report rounds it),
    fewer pairs the self-check can only place within the plane width; then fewer faces; then the
    smaller file."""
    _, report, data, _, tried = cand
    relaxed = next((w.get("pairs") for w in report.get("warnings", ()) if w.get("code") == "ORDER_RELAXED"), 0)
    counts = report.get("counts", {})
    return (data is None, len(tried), report.get("graze") or 0.0,
            (relaxed if isinstance(relaxed, int) else 0) + bsp_adapter.grazed_pairs(report),
            round((report.get("visible") or {}).get("wrong", 0.0), 1),
            (report.get("self_check") or {}).get("epsilon_band", 0),  # None with strategy "none"
            counts.get("polys_written", counts.get("polys_out", 0)), len(data or b""))


def better(ir, plain, args, *rest, **kw):
    """better_steps at once."""
    return bsp_adapter.drive(better_steps(ir, plain, args, *rest, **kw))


def better_steps(ir, plain, args, fold=None, say=None, **kw):
    """Steps for bsp_adapter.drive: build the tree for the merged model too and keep the better result. plain:
    bsp_adapter.fit(ir, *args, fold=fold). Returns ((ir, result of fit, sources or None), report
    line): the merged IR with its sources if merging won, else the arguments. The line is also in
    the chosen report ("merge"); polygon ids in a merged report are those of the model before."""
    small, sources = flat(ir, **kw)
    corners = [sum(len(p["v"]) for s in m["subobjects"] for p in s["polygons"]) for m in (ir, small)]
    faces = f"{sum(map(len, sources))} faces with {corners[0]} corners into {len(sources)} with {corners[1]}"
    if small is ir:
        choice, line = (ir, plain, None), "nothing to merge"
    else:
        cand = yield from bsp_adapter.fit_steps(small, *args, fold=fold,
                                                say=say and (lambda step: say(f"merged faces, {step}")))
        over = over_limit(cand[0], sources) if cand[2] else []
        to_input_ids(cand[1], sources)
        if over:
            choice, line = (ir, plain, None), (f"{faces}, not used: {len(over)} pieces of merged faces have"
                                               f" more than {MAX_CORNERS} corners after the cuts")
        elif key(cand) < key(plain):
            choice, line = (small, cand, sources), f"{faces}"
        else:
            why = ("the tree without merging is as good" if cand[2] else
                   "the build fails with the merged faces" + (" too" if plain[2] is None else ""))
            choice, line = (ir, plain, None), f"{faces}, not used: {why}"
    line = f"merge (flat): {line}"
    choice[1][1]["merge"] = line
    return choice, line
