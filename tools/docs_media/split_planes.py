"""Pictures of the split planes and the cuts the darkbsp core makes, for docs/dev.

    blender -b --factory-startup --python-exit-code 1 --python tools/docs_media/split_planes.py -- \
        OUT.png MODEL.json [--strategy S] [--free 1] [--levels | --compare S,S] [--eye X,Y,Z] [--size N] [--frames N]

Everything shown is read from the core's Result (core.md 3.3), built from the scene the exporter
would export: `node_plane` / `node_plane_poly` give the planes and tell a face's plane from a free
one, `poly_source` the original face of each written polygon. Nothing is recomputed or guessed.

Default: three panels. The original faces, those that get cut in colour | the split planes of the
root subobject, each clipped to the part of space its node splits, numbered in tree order, colour =
depth | the written polygons, pieces in the colour of their original face, new cut edges red.
Back faces are left out of the coloured panels (a double-sided card is two faces).
--levels     instead: the planes of depth 0, then 0 to 1, and so on
--compare    instead: only the third panel, one per strategy
--frames N   OUT is a directory for N frames, the eye goes once around z
Transparency is sorted per pixel here: an X-ray view, not a draw-order simulation.
"""
import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path[:0] = [HERE, os.path.join(REPO, "addon"), os.path.join(REPO, "core", "python"),
                os.path.join(REPO, "tests", "blender")]
import cases  # noqa: E402
import load_model  # noqa: E402
import simulate as sim  # noqa: E402
from dark_bin import bsp_adapter, export_bin  # noqa: E402

DEPTH = [(214, 40, 40), (240, 140, 20), (40, 150, 70), (30, 110, 210), (135, 70, 180), (20, 150, 160), (120, 80, 50)]
PIECES = [(225, 120, 60), (70, 130, 200), (90, 170, 90), (190, 110, 180), (215, 180, 60), (80, 175, 175),
          (200, 90, 100), (140, 125, 215), (150, 160, 80), (110, 145, 165), (230, 150, 150), (100, 110, 100)]
GREY, CUT = (205, 205, 210), (230, 0, 60)


def build(path, strategy, free):
    load_model.build_scene(path)
    ir, message = export_bin.extract_ir(dict(cases.options("none")))
    assert ir, message
    res, report = bsp_adapter.build(ir, mode="full", strategy=strategy, free_planes=free)
    assert report["ok"] and report["backend"] == "native", report["errors"]
    return ir, res, report


def geometry(ir, res):
    """(original faces, written faces, subobject per written face), all in the root's space."""
    basis = []
    for sub in ir["subobjects"]:
        m = np.array(sub["matrix"], dtype=float)
        basis.append(m if sub["parent"] is None else basis[sub["parent"]] @ m)
    verts, source, owner = [], [], []
    for s, sub in enumerate(ir["subobjects"]):
        base = len(verts)
        verts += [basis[s] @ [*v, 1.0] for v in sub["vertices"]]
        for p in sub["polygons"]:
            source.append([base + i for i in p["v"]])
            owner.append(s)
    new = np.array(res["new_vertices"]).reshape(-1, 3)
    verts += [basis[s] @ [*v, 1.0] for v, s in zip(new, res["new_vert_subobject"])]
    verts = np.array(verts)[:, :3]
    ls = res["poly_loop_start"]
    written = [verts[res["loop_vertex"][ls[q]:ls[q + 1]]] for q in range(len(ls) - 1)]
    return [verts[f] for f in source], written, [owner[p] for p in res["poly_source"]]


def clip(face, plane, sign):
    """The part of a convex polygon on one side of a plane."""
    d = sign * (face @ plane[:3] + plane[3])
    out = []
    for i in range(len(face)):
        j = (i + 1) % len(face)
        if d[i] >= 0:
            out.append(face[i])
        if d[i] * d[j] < 0:
            out.append(face[i] + (face[j] - face[i]) * d[i] / (d[i] - d[j]))
    return np.array(out).reshape(-1, 3)


def planes(res, written, owner, bounds):
    """Split planes of the root's tree in depth-first order: depth, free or not, and the polygon
    of the plane inside its node's region. Checks that each subtree lies on its side."""
    typ, a, b = res["node_type"], res["node_a"], res["node_b"]
    ls, polys = res["node_list_start"], res["node_list"]
    size = np.linalg.norm(bounds[1] - bounds[0])
    box = [np.array([*(-n), c]) for n, c in zip(np.eye(3), bounds[1])] + [
        np.array([*n, -c]) for n, c in zip(np.eye(3), bounds[0])]
    found = []

    def walk(i, depth, region):
        """polygons of the subtree; region = [(plane, sign)] of the splits above"""
        if typ[i] == 4:
            return [] if i != res["subobj_node"][0] else walk(i + 1, depth, region)
        here = polys[ls[i]:ls[i + 1]]
        if typ[i] == 2:
            walk(a[i], depth, region)
        if typ[i] != 1:
            return here
        plane = np.array(res["node_plane"][4 * i:4 * i + 4])
        if not plane.any():  # fork node: no plane
            return here + walk(a[i], depth, region) + walk(b[i], depth, region)
        n = plane[:3]
        u = np.cross(n, np.eye(3)[np.argmin(np.abs(n))])
        u /= np.linalg.norm(u)
        v, mid = np.cross(n, u), -plane[3] * n
        face = np.array([mid + size * 3 * (x * u + y * v) for x, y in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
        for q, sign in [(q, 1) for q in box] + region:
            face = clip(face, q, sign)
        found.append((depth, res["node_plane_poly"][i] < 0, face))
        below = [walk(kid, depth + 1, region + [(plane, sign)]) for kid, sign in ((a[i], -1), (b[i], 1))]
        for ids, sign in zip(below, (-1, 1)):
            for q in ids:
                off = sign * (written[q] @ n + plane[3])
                assert off.min() > -2e-3 * size, f"polygon {q} is on the wrong side of node {i}"
        return here + below[0] + below[1]

    walk(res["subobj_node"][0], 0, [])
    return found


def cut_edges(source, written, poly_source):
    """Edges of written polygons that run through the inside of their original face."""
    out = []
    for q, face in enumerate(written):
        old = source[poly_source[q]]
        size = np.linalg.norm(old.max(axis=0) - old.min(axis=0))
        for i in range(len(face)):
            p, r = face[i], face[(i + 1) % len(face)]
            middle, gaps = (p + r) / 2, []
            for j in range(len(old)):
                a, along = old[j], old[(j + 1) % len(old)] - old[j]
                t = np.clip((middle - a) @ along / (along @ along), 0, 1)
                gaps.append(np.linalg.norm(middle - a - t * along))
            if min(gaps) > 1e-3 * size:
                out.append((p, r))
    return out


def xray(things, lines, eye, size, view):
    """things: (face, colour, alpha, outline, dashed), blended back to front per pixel."""
    cam, e = sim.camera(eye), np.array(eye, dtype=float)
    depth = np.full((len(things), size, size), np.inf, dtype=np.float32)
    paint = np.zeros((len(things), size, size, 4), dtype=np.float32)
    for k, (face, colour, alpha, outline, dashed) in enumerate(things):
        hit = sim.raster(face, cam, e, size, view) if len(face) > 2 else None
        if hit is None:
            continue
        ys, xs, side, z, n = hit
        inside, rim = side >= 0, (side >= 0) & (side < outline)
        yy, xx = np.mgrid[ys, xs]
        if dashed:  # free plane: hatched, dashed rim
            stripe = (xx + yy) % 9 < 2
            rim = (rim & ((xx + yy) % 14 < 8)) | (inside & stripe & (side > outline + 2))
        rgba = np.empty(side.shape + (4,), dtype=np.float32)
        rgba[..., :3], rgba[..., 3] = np.array(colour) * sim.shade(n) ** 0.5, alpha
        rgba[rim, :3], rgba[rim, 3] = np.array(colour) * 0.55, max(alpha, 0.85 if outline > 1.2 else 0.5)
        depth[k, ys, xs] = np.where(inside, z, np.inf)
        paint[k, ys, xs] = np.where(inside[..., None], rgba, 0)
    order = np.argsort(-depth, axis=0)
    img = np.empty((size, size, 3))
    img[:] = sim.BACKGROUND
    for k in range(len(things)):  # empty pixels sort first, with alpha 0
        layer = np.take_along_axis(paint, order[k][None, ..., None], axis=0)[0]
        img = img * (1 - layer[..., 3:]) + layer[..., :3] * layer[..., 3:]
    for p, r in lines:
        for t in np.linspace(0, 1, 2 * size):
            x, y = pixel(p + t * (r - p), eye, size, view)
            img[max(0, y - 1):y + 1, max(0, x - 1):x + 1] = CUT
    return img


def solid(faces, colours, eye):
    """Front faces only; cut ones in colour, the others as a grey ghost."""
    return [(f, c or GREY, 0.75 if c else 0.14, 1.0, False) for f, c in zip(faces, colours)
            if np.cross(f[1] - f[0], f[2] - f[0]) @ (np.array(eye) - f[0]) > 0]


def pixel(point, eye, size, view):
    fwd, right, up = sim.camera(eye)
    q = point - np.array(eye)
    return (int((q @ right / (q @ fwd) - view[1] + view[0]) / (2 * view[0]) * size),
            int((view[0] - q @ up / (q @ fwd) + view[2]) / (2 * view[0]) * size))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("model")
    ap.add_argument("--strategy", default="auto")
    ap.add_argument("--free", type=int, default=0)
    ap.add_argument("--levels", action="store_true")
    ap.add_argument("--compare")
    ap.add_argument("--eye", default="6,-9,6")
    ap.add_argument("--size", type=int, default=360)
    ap.add_argument("--frames", type=int)
    a = ap.parse_args(sys.argv[sys.argv.index("--") + 1:])
    eye = sim.bin_look.floats(a.eye)
    titles, panels = [], []  # panel = (eye -> things, lines, notes [(point, text)])
    for strategy in a.compare.split(",") if a.compare else [a.strategy]:
        ir, res, report = build(a.model, strategy, bool(a.free))
        source, written, owner = geometry(ir, res)
        of = res["poly_source"]
        cut = sorted({p for p in of if of.count(p) > 1})
        colour = {p: PIECES[p % len(PIECES)] for p in cut}
        every = np.concatenate(source)
        margin = 0.06 * np.linalg.norm(every.max(axis=0) - every.min(axis=0))
        split = planes(res, written, owner, (every.min(axis=0) - margin, every.max(axis=0) + margin))
        edges = cut_edges(source, written, of)
        ghost = [(f, GREY, 0.10, 1.0, False) for f in source]
        slab = [(f, DEPTH[d % len(DEPTH)], 0.30, 2.0, free) for d, free, f in split]
        name = [(f.mean(axis=0), str(i + 1)) for i, (_, _, f) in enumerate(split)]
        # things depend on the eye (back faces), so panels hold a function of it
        pieces = (lambda e, f=written, c=[colour.get(p) for p in of]: solid(f, c, e), edges, [])
        counts = report["counts"]
        assert counts["split_nodes"] >= len(split)
        if a.compare:
            titles.append(f"{strategy}: {len(written)} polygons, {counts['cuts']} cuts")
            panels.append(pieces)
        elif a.levels:
            deepest = max(d for d, _, _ in split)
            for level in range(deepest + 1):
                keep = [i for i, (d, _, _) in enumerate(split) if d <= level]
                titles.append(f"depth 0 to {level}: {len(keep)} planes" if level else "depth 0: the root plane")
                panels.append((lambda e, t=ghost + [slab[i] for i in keep]: t, [], [name[i] for i in keep]))
        else:
            titles += [f"Original: {len(source)} faces, {len(cut)} get cut", f"Split planes: {len(split)}",
                       f"Written: {len(written)} polygons"]
            panels += [(lambda e, c=[colour.get(p) for p in range(len(source))]: solid(source, c, e), [], []),
                       (lambda e: ghost + slab, [], name), pieces]
        kinds = [("free" if free else "face") + f" d{d}" for d, free, _ in split]
        print(f"{os.path.basename(a.model)} {report['strategy_used']}: {len(source)} faces, {len(written)} polygons,"
              f" {counts['cuts']} cuts, planes in tree order: {', '.join(kinds) or 'none'}")
    label = "From the core's Result. Planes: colour = depth, solid = a face's plane, hatched = free plane. Red = cut edge"
    if a.compare:
        label = "From the core's Result. Colour = original face, grey = not cut, red = cut edge"
    faces = source if a.compare else source + [f for _, _, f in split]
    eyes = sim.orbit(eye, a.frames) if a.frames else [eye]
    view = sim.fit_all(faces, eyes) if a.frames else sim.fit(faces, eyes)
    if a.frames:
        os.makedirs(a.out, exist_ok=True)
    for i, e in enumerate(eyes):
        notes = [(0, c, x - 4, y + 5, t) for c, p in enumerate(panels) for point, t in p[2]
                 for x, y in [pixel(point, e, a.size, view)]]
        sim.sheet(os.path.join(a.out, f"{i:04d}.png") if a.frames else a.out,
                  [[xray(things(e), lines, e, a.size, view) for things, lines, _ in panels]], titles, a.size, label, notes)


main()
