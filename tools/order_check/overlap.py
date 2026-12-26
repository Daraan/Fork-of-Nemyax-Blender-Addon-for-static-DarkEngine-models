"""Polygons of a .bin that cover the same area in the same stored plane.

    python tools/order_check/overlap.py FILE.bin | DIR ...

Per file: the pairs and the area they share. The pieces of a cut face must never do that
(core error PIECES_MISMATCH checks it at build time, with the input at hand). Two faces of the
model itself may: a decal modelled in the plane of its wall. So this reports, it does not judge.
The order certificate cannot see it: faces in one plane never hide each other. Stdlib only."""
import sys, os, glob
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bin_look

def clip(sub, a, b, n):
    """sub clipped to the left of edge a->b, seen against n (convex clipper)"""
    e = [b[k] - a[k] for k in range(3)]
    inward = [n[1] * e[2] - n[2] * e[1], n[2] * e[0] - n[0] * e[2], n[0] * e[1] - n[1] * e[0]]
    h = [sum(inward[k] * (p[k] - a[k]) for k in range(3)) for p in sub]
    out = []
    for i in range(len(sub)):
        j = (i + 1) % len(sub)
        if h[i] >= 0: out.append(sub[i])
        if h[i] * h[j] < 0:
            t = h[i] / (h[i] - h[j]); out.append([sub[i][k] + t * (sub[j][k] - sub[i][k]) for k in range(3)])
    return out

def area(pts, n):
    s = 0.0
    for p, q in zip(pts, pts[1:] + pts[:1]):
        c = [p[1] * q[2] - p[2] * q[1], p[2] * q[0] - p[0] * q[2], p[0] * q[1] - p[1] * q[0]]
        s += sum(n[k] * c[k] for k in range(3)) / 2
    return s

for d in sys.argv[1:]:
    hit, files = 0, sorted(glob.glob(os.path.join(d, "*.bin"))) if os.path.isdir(d) else [d]
    for path in files:
        m = bin_look.load(path)
        V = m["vertices"]; groups = {}
        owner = bin_look.poly_subobject(m)  # planes are in the space of their subobject
        for q, p in enumerate(m["polygons"]): groups.setdefault((owner[q], *p["plane"]), []).append(q)
        pairs, total = 0, 0.0
        for plane, ids in groups.items():
            n = plane[1:4]
            polys = []
            for q in ids:
                pts = [V[i] for i in m["polygons"][q]["verts"]]
                if area(pts, n) < 0: pts.reverse()
                polys.append(pts)
            for i in range(len(polys)):
                for j in range(i + 1, len(polys)):
                    sub = polys[i]
                    for a, b in zip(polys[j], polys[j][1:] + polys[j][:1]):
                        sub = clip(sub, a, b, n)
                        if len(sub) < 3: break
                    if len(sub) >= 3:
                        s = abs(area(sub, n))
                        areas = abs(area(polys[i], n)), abs(area(polys[j], n))
                        # above float32 rounding of cut vertices: such slivers are 1e-7 of the larger face
                        if s > 1e-5 * min(areas) and s > 1e-6 * max(areas):
                            pairs += 1; total += s
        if pairs:
            hit += 1; print(f"  {os.path.basename(path)}: {pairs} pairs, shared area {total:.3g}")
    print(d, "files with overlap:", hit, "of", len(files))
