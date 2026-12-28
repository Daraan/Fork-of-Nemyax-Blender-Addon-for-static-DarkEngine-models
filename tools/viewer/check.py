"""Count the pixels View.exe draws wrong: its picture against a depth-correct rendering of the same .bin.

    python -I tools/viewer/check.py --viewer PATH/View.exe --out worst.png OLD.bin NEW.bin

Per model it prints, over many views:
- order: a nearer polygon is painted over. This is the BSP order.
- culled: the nearest polygon is hidden by its stored plane. On a closed model that is a hole;
  on faces with one side only it is normal.
- overlap: polygons in one plane that cover the same area (from the file alone).

--out shows one view (the worst of the first model) for every model: viewer | correct | wrong pixels.
"Patches" are wrong pixels that touch, 4 or more; single pixels are mostly edge rounding.
Run a known-bad and a known-good file along, to see that the script still tells them apart.
Exit code: 0 = measured, 1 = a model was not measured.

One part only (no sub-objects). Colours repeat every 256 bytes of polygon records, so a few errors
can hide. Every view is taken twice, to tell background from polygons. This is View.exe's behaviour, not NewDark's. See docs/dev/viewer.md.
"""

import argparse
import collections
import hashlib
import itertools
import math
import os
import shutil
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import shots

W, H = shots.CROP[2] - shots.CROP[0], shots.CROP[3] - shots.CROP[1]
FOCAL, CENTRE_X, CENTRE_Y = 320.0, 239.5, 238.5  # the viewer's projection in the cropped picture, fitted
AROUND = (-W - 1, -W, -W + 1, -1, 1, W - 1, W, W + 1)
BACKGROUND_INDEX = 0x46483C  # variable of the viewer: palette index of the background
NOTHING = b"\x01\x02\x03"  # marks background pixels in a frame
GREY = b"\xc7\xc7\xc7"     # the viewer's own background, for the pictures


def shoot(viewer):
    """One frame with the background marked. A polygon can have any palette colour, the background's too,
    so the view is taken with two backgrounds: what changes between them is background."""
    pair = []
    for index in (0, 255):
        viewer.put(BACKGROUND_INDEX, "<i", index)
        pair.append(b"".join(viewer.picture()))
    a, b = pair
    if a == b:
        raise RuntimeError("the background did not change")
    return b"".join(NOTHING if a[i:i + 3] != b[i:i + 3] else a[i:i + 3] for i in range(0, len(a), 3))


def view_directions(count):
    """(azimuth, elevation) spread evenly over the sphere."""
    step = 180 * (3 - 5 ** 0.5)
    return [((i * step) % 360, math.degrees(math.asin(0.98 * (2 * (i + 0.5) / count - 1)))) for i in range(count)]


def camera(model, view, distance):
    """The eye in model space, and the vertices as (x, y, 1 / depth) on screen, for Viewer.look()."""
    header = model["header"]
    mid = [(a + b) / 2 for a, b in zip(header["bbox_max"], header["bbox_min"])]
    turn, tilt, away = math.radians(-90 - view[0]), math.radians(view[1]), distance * header["radius"]
    c, s, ct, st = math.cos(turn), math.sin(turn), math.cos(tilt), math.sin(tilt)
    eye = (mid[0] - away * ct * c, mid[1] + away * ct * s, mid[2] + away * st)
    points = []
    for vertex in model["vertices"]:
        x, y, z = (a - b for a, b in zip(vertex, mid))
        dx, dy, dz = x * c - y * s + away * ct, x * s + y * c, z - away * st
        right, up, depth = -dy, dx * st + dz * ct, dx * ct - dz * st
        points.append((CENTRE_X + FOCAL * right / depth, CENTRE_Y - FOCAL * up / depth, 1 / depth))
    return eye, points


def raster(polygons, points):
    """Nearest polygon per pixel (-1 = none), fan from the first stored corner, and {pixel: polygons at one depth}."""
    ids, near, ties = [-1] * (W * H), [0.0] * (W * H), {}
    for number, polygon in enumerate(polygons):
        a, *rest = [points[v] for v in polygon["verts"]]
        for b, c in itertools.pairwise(rest):
            area = (b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1])
            if abs(area) < 1e-9:
                continue
            x0, x1 = max(0, int(min(a[0], b[0], c[0]))), min(W - 1, int(max(a[0], b[0], c[0])))
            y0, y1 = max(0, int(min(a[1], b[1], c[1]))), min(H - 1, int(max(a[1], b[1], c[1])))
            for y in range(y0, y1 + 1):
                for x in range(x0, x1 + 1):
                    u = ((b[0] - x) * (c[1] - y) - (c[0] - x) * (b[1] - y)) / area
                    v = ((c[0] - x) * (a[1] - y) - (a[0] - x) * (c[1] - y)) / area
                    if u < -1e-9 or v < -1e-9 or u + v > 1 + 1e-9:
                        continue
                    z, p = u * a[2] + v * b[2] + (1 - u - v) * c[2], y * W + x
                    if z > near[p] * (1 + 1e-6):
                        near[p], ids[p] = z, number
                        ties.pop(p, None)
                    elif z >= near[p] * (1 - 1e-6) and ids[p] != number:
                        ties.setdefault(p, {ids[p]}).add(number)
    return ids, ties


def patches(pixels):
    """How many of the pixels are in groups of 4 or more that touch."""
    left, total = set(pixels), 0
    while left:
        stack, size = [left.pop()], 0
        while stack:
            p = stack.pop()
            size += 1
            for q in (p + o for o in AROUND):
                if q in left:
                    left.remove(q)
                    stack.append(q)
        total += size if size >= 4 else 0
    return total


def hidden_polygons(model, eye):
    """Polygons the viewer skips because the eye is behind their stored plane."""
    return {n for n, q in enumerate(model["polygons"])
            if sum(a * b for a, b in zip(model["normals"][q["norm"]], eye)) + q["d"] <= 0}


def analyse(model, frames, views, distance):
    """(colour of each polygon, [(wrong pixels, hidden polygons) per view], model pixels, interior agreement)."""
    polygons = model["polygons"]
    # The viewer picks a solid colour from the address of the polygon record, modulo 256.
    offsets = sorted({o for node in model["nodes"] for o in node.get("polys", [])})
    if len(offsets) != len(polygons):
        raise RuntimeError("the node lists do not match the polygons")
    votes = collections.defaultdict(collections.Counter)
    seen_views = []
    for view, shot in zip(views, frames):
        eye, points = camera(model, view, distance)
        ids, ties = raster(polygons, points)
        hidden = hidden_polygons(model, eye)
        seen_views.append((ids, ties, hidden))
        for p in range(W, W * H - W):
            n = ids[p]
            if n >= 0 and n not in hidden and p not in ties and ids[p - 1] == n == ids[p + 1] == ids[p - W] == ids[p + W]:
                votes[offsets[n] % 256][shot[3 * p:3 * p + 3]] += 1
    best = {k: c.most_common(1)[0] for k, c in votes.items()}
    agreement = sum(n for _, n in best.values()) / max(1, sum(sum(c.values()) for c in votes.values()))
    colour = {n: best[o % 256][0] for n, o in enumerate(offsets) if o % 256 in best}

    results, drawn = [], 0
    for (ids, ties, hidden), shot in zip(seen_views, frames):
        wrong = []
        if shot != NOTHING * (W * H):  # nothing at all: one-sided faces seen from behind
            drawn += sum(n >= 0 for n in ids)
            for y in range(1, H - 1):
                for p in range(y * W + 1, y * W + W - 1):
                    seen = shot[3 * p:3 * p + 3]
                    if seen == colour.get(ids[p], NOTHING):
                        continue
                    near = [p, *(p + o for o in AROUND)]
                    if any(ids[q] >= 0 and ids[q] not in colour for q in near):
                        continue  # a polygon of unknown colour is here: cannot judge
                    if any(colour.get(n, NOTHING) == seen for q in near for n in (ids[q], *ties.get(q, ()))):
                        continue  # an edge pixel, or one of two polygons in the same place
                    wrong.append(p)
        results.append((wrong, hidden))
    return colour, results, drawn, agreement


def split(model, views, distance, results):
    """[(order pixels, culled pixels)] per view."""
    out = []
    for view, (wrong, hidden) in zip(views, results):
        ids = raster(model["polygons"], camera(model, view, distance)[1])[0] if wrong else None
        out.append(([p for p in wrong if ids[p] not in hidden], [p for p in wrong if ids[p] in hidden]))
    return out


def overlaps(model):
    """(pairs, area) of polygons in one plane that cover the same area."""
    def area(p):
        return sum(a[0] * b[1] - b[0] * a[1] for a, b in zip(p, p[1:] + p[:1])) / 2

    def clip(p, a, b):
        def side(q):
            return (b[0] - a[0]) * (q[1] - a[1]) - (b[1] - a[1]) * (q[0] - a[0])
        out = []
        for q, r in zip(p, p[1:] + p[:1]):
            s, t = side(q), side(r)
            if s >= 0:
                out.append(q)
            if (s >= 0) != (t >= 0):
                out.append(tuple(x + (y - x) * s / (s - t) for x, y in zip(q, r)))
        return out

    def triangles(polygon, drop):
        a, *rest = [tuple(x for k, x in enumerate(model["vertices"][v]) if k != drop) for v in polygon["verts"]]
        return [t if area(t) > 0 else t[::-1] for t in ([a, b, c] for b, c in itertools.pairwise(rest))]

    pairs, total, polygons = 0, 0.0, model["polygons"]
    for i, a in enumerate(polygons):
        normal = model["normals"][a["norm"]]
        drop = max(range(3), key=lambda k: abs(normal[k]))
        for b in polygons[i + 1:]:
            if sum(x * y for x, y in zip(normal, model["normals"][b["norm"]])) < 0.9999 or abs(a["d"] - b["d"]) > 1e-3:
                continue
            size = 0.0
            for p in triangles(a, drop):
                for w in triangles(b, drop):
                    cut = p
                    for c, d in zip(w, w[1:] + w[:1]):
                        cut = clip(cut, c, d) if cut else cut
                    size += abs(area(cut) / normal[drop]) if len(cut) > 2 else 0
            if size > 1e-5:
                pairs, total = pairs + 1, total + size
    return pairs, total


def capture(folder, models, views, distance):
    """Solid-mode pictures of the files 0.bin, 1.bin, ... in folder: one list of frames per model."""
    api = shots.windows_api()

    def run(i):
        viewer = shots.Viewer(api, folder, f"{i}.bin")
        try:
            viewer.wait()
            viewer.put(shots.DRAW_MODE, "<i", shots.MODES["solid"])
            viewer.put(shots.BACK_TO_FRONT, "<B", 1)
            viewer.pose(None)
            frames = []
            for view in views:
                viewer.look(models[i], *view, distance)
                frames.append(shoot(viewer))
            return frames
        except (RuntimeError, OSError) as error:
            return str(error)
        finally:
            viewer.close()

    with ThreadPoolExecutor(4) as pool:
        return list(pool.map(run, range(len(models))))


def measure(model, frames, views, distance):
    """Everything about one model, or the error text. Runs in its own process."""
    try:
        if isinstance(frames, str):
            return frames
        colour, results, drawn, agreement = analyse(model, frames, views, distance)
        edge = [*range(W), *range(W * H - W, W * H), *range(0, W * H, W), *range(W - 1, W * H, W)]
        clipped = sum(any(f[3 * p:3 * p + 3] != NOTHING for p in edge) for f in frames)
        return colour, split(model, views, distance, results), drawn, agreement, clipped, overlaps(model)
    except (RuntimeError, ValueError, KeyError, IndexError) as error:
        return str(error)


def picture(model, shot, view, distance, colour, wrong):
    """Rows: viewer | correct | viewer darkened, wrong pixels magenta."""
    ids = raster(model["polygons"], camera(model, view, distance)[1])[0]
    gap, rows = b"\xff\xff\xff" * 4, []
    wrong = set(wrong)
    for y in range(H):
        line = range(y * W, (y + 1) * W)
        correct = b"".join(colour.get(ids[p], GREY if ids[p] < 0 else b"\0\0\0") for p in line)
        marked = b"".join(b"\xff\0\xff" if p in wrong else bytes(v // 3 for v in shot[3 * p:3 * p + 3]) for p in line)
        seen = b"".join(GREY if shot[3 * p:3 * p + 3] == NOTHING else shot[3 * p:3 * p + 3] for p in line)
        rows.append(seen + gap + correct + gap + marked)
    return rows


def self_check():
    """Two squares on screen, the second nearer: it must win, and equal depth must be reported."""
    square = [(10, 10), (20, 10), (20, 20), (10, 20)]
    points = [(x, y, 1.0) for x, y in square] + [(x, y, 2.0) for x, y in square]
    polygons = [{"verts": [0, 1, 2, 3]}, {"verts": [4, 5, 6, 7]}]
    ids, ties = raster(polygons, points)
    assert ids[15 * W + 15] == 1 and not ties
    assert raster(polygons[:1] * 2, points)[1][15 * W + 15] == {0, 1}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("models", nargs="+", metavar="MODEL.bin")
    ap.add_argument("--viewer", required=True, help="path of View.exe")
    ap.add_argument("--out", help="picture of one view, .png")
    ap.add_argument("--count", type=int, default=60, help="number of views (default 60; a minute per model for 200)")
    ap.add_argument("--distance", type=float, default=2.0, help="from the centre, in model radii")
    args = ap.parse_args()
    if args.count < 1:
        ap.error("--count must be at least 1")
    self_check()
    with open(args.viewer, "rb") as f:
        if hashlib.sha256(f.read()).hexdigest() != shots.SHA256:
            ap.error("not the known build of View.exe; its variables would be elsewhere")

    views, names, models = view_directions(args.count), {}, []
    with tempfile.TemporaryDirectory(prefix="view_exe_") as folder:
        shutil.copyfile(args.viewer, os.path.join(folder, "View.exe"))
        for i, path in enumerate(args.models):
            with open(path, "rb") as f:
                data, model = shots.patched(f.read(), names)
            if len(model["subobjects"]) > 1:
                ap.error(f"{path}: has sub-objects, this script handles one part only")
            with open(os.path.join(folder, f"{i}.bin"), "wb") as f:
                f.write(data)
            models.append(model)
        for name, file in names.items():
            shots.write_texture(os.path.join(folder, file), name)
        frames = capture(folder, models, views, args.distance)

    with ProcessPoolExecutor(4) as pool:
        done = list(pool.map(measure, models, frames, [views] * len(models), [args.distance] * len(models)))

    worst, rows, failed = None, [], False
    for i, (path, result) in enumerate(zip(args.models, done)):
        if isinstance(result, str):
            print(f"{path}: FAILED, {result}")
            failed = True
            continue
        colour, causes, drawn, agreement, clipped, (pairs, shared) = result
        print(f"{path}: {args.count} views, {drawn} model pixels, interior colour agreement {agreement:.2%}")
        for label, k in (("order ", 0), ("culled", 1)):
            total = sum(len(c[k]) for c in causes)
            big = [patches(c[k]) for c in causes]
            print(f"  {label}: {total} px ({total / max(1, drawn):.4%}), in patches {sum(big)} px in {sum(map(bool, big))} views")
        print(f"  overlap: {pairs} polygon pairs, shared area {shared:.4f}")
        if clipped:
            print(f"  WARNING: the model touches the picture edge in {clipped} views; use a larger --distance")
        if worst is None:
            worst = max(range(len(views)), key=lambda v: (patches(causes[v][0]), len(causes[v][0])))
            print(f"  worst order view: azimuth {views[worst][0]:.0f}, elevation {views[worst][1]:.0f}")
        rows += picture(models[i], frames[i][worst], views[worst], args.distance, colour, causes[worst][0] + causes[worst][1])
        rows += [b"\xff\xff\xff" * (3 * W + 8)] * 6
    if args.out and rows:
        shots.write_png(args.out, 3 * W + 8, len(rows), rows)
        print(f"{args.out}: written")
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
