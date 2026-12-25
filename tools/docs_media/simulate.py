"""Painter pictures of .bin files side by side, for docs/dev. A simulation under traversal H0
(docs/design/core.md 2), not what the game shows; every picture carries that label.

    blender -b --factory-startup --python-exit-code 1 --python tools/docs_media/simulate.py -- \
        OUT.png [--eye X,Y,Z | --worst K] [--angles A,B] [--size N] [--mark] [--frames N [--orbit]] \
        "Title=MODEL.bin" ...

Faces are painted in the order bin_look.draw_order gives, colour by material, translucent ones
blended with their stored alpha. Thin outlines show the polygons as written, cuts included.
(write --eye=-1,2,3 when the first number is negative)
--worst K   take the eye with the most wrong pixels of the K-th file (0 = first)
--angles    turn subobjects 1, 2, ... about their joints (radians), as bin_look.py does
--mark      a second row, magenta where a nearer face was drawn before a farther one
--frames N  OUT is a directory for N frames instead: the joints swing from 0 to --angles and back,
            or with --orbit the eye goes once around z
--selfcheck MODEL.bin EYE   compare with bin_look.py's own `paint` (slow, pure Python), no picture
Prints the eye and, per file, the wrong pixels and the polygon count.
Same rules as `bin_look.py paint`, but fast (NumPy, which Blender ships) and with labels.
"""
import argparse
import math
import os
import struct
import sys
import zlib

import blf
import bpy
import imbuf
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "order_check"))
import bin2json  # noqa: E402  (puts addon/dark_bin on sys.path)
import bin_look  # noqa: E402
import binreader  # noqa: E402

LABEL = "Simulation by the order checker's draw rules (H0), not DromEd"
PALETTE = {"glass": (110, 190, 235), "leaf": (80, 160, 70), "flame": (250, 170, 60), "wood": (165, 115, 70),
           "bark": (125, 90, 60), "stone": (150, 150, 158), "metal": (120, 125, 140)}
SPARE = [(200, 95, 85), (100, 130, 215), (215, 185, 95), (135, 185, 125), (170, 120, 190), (110, 180, 180)]
BACKGROUND, HEADER = (236, 236, 236), 34


def load(path):
    """order_check model plus a colour and an alpha per polygon."""
    with open(path, "rb") as f:
        raw = binreader.read_bin(f.read())
    m = bin_look.load(path)
    look = {}
    for i, (rec, aux) in enumerate(zip(raw["materials"], raw["aux"])):
        name = rec[0].split(b"\0")[0].decode("latin-1").lower()
        colour = next((c for k, c in PALETTE.items() if k in name), SPARE[i % len(SPARE)])
        look[rec[2]] = (colour, aux[0] if 0.0 < aux[0] < 1.0 else 1.0)
    m["look"] = [look.get(p["mat"], (SPARE[0], 1.0)) for p in raw["polygons"]]
    return m


def camera(eye):
    fwd = bin_look.unit([-c for c in eye])
    right = bin_look.unit(bin_look.cross(fwd, [0.0, 0.0, 1.0] if abs(fwd[2]) < 0.99 else [0.0, 1.0, 0.0]))
    return np.array(fwd), np.array(right), np.array(bin_look.cross(right, fwd))


def world(m):
    owner = bin_look.poly_subobject(m)
    return [np.array([bin_look.to_root(m, owner[i], m["vertices"][v]) for v in p["verts"]])
            for i, p in enumerate(m["polygons"])]


def raster(face, cam, e, size, view):
    """One convex polygon: (rows, columns, distance to the outline in pixels (inside > 0),
    depth, unit normal) on the pixels of its bounding box, or None. view = half width, centre."""
    (fwd, right, up), (zoom, cx, cy) = cam, view
    axis = zoom * ((np.arange(size) + 0.5) / size * 2 - 1)
    rel = face - e
    depth = rel @ fwd
    u, v = rel @ right / depth - cx, rel @ up / depth - cy  # tangent plane; row 0 is the top
    x0, x1 = np.searchsorted(axis, [u.min(), u.max()])
    y0, y1 = np.searchsorted(axis, [-v.max(), -v.min()])
    if x0 == x1 or y0 == y1:
        return None
    gx, gy = np.meshgrid(axis[x0:x1], -axis[y0:y1])
    un, vn = np.roll(u, -1), np.roll(v, -1)
    area = np.sum(u * vn - un * v)
    side = np.full(gx.shape, np.inf)
    for a, b, c, d in zip(u, v, un, vn):
        length = math.hypot(c - a, d - b)
        if length > 1e-12:
            side = np.minimum(side, math.copysign(1, area) * ((c - a) * (gy - b) - (d - b) * (gx - a)) / length)
    n = np.cross(face[1] - face[0], face[2] - face[0])
    n /= np.linalg.norm(n)
    den = n @ fwd + (gx + cx) * (n @ right) + (gy + cy) * (n @ up)
    with np.errstate(divide="ignore", invalid="ignore"):
        z = np.where(np.abs(den) > 1e-9, (n @ rel[0]) / den, np.inf)
    return slice(y0, y1), slice(x0, x1), side * size / (2 * zoom), z, n


def shade(n):
    return 0.45 + 0.55 * abs(n @ np.array(bin_look.unit([0.3, -0.5, -0.8])))  # as bin_look.paint


def paint(m, eye, size, view, outline=True):
    """(size x size x 3 picture, mask of the wrong pixels)"""
    faces = world(m)
    radius = max(np.linalg.norm(f, axis=1).max() for f in faces)
    cam, e = camera(eye), np.array(eye, dtype=float)
    img = np.empty((size, size, 3))
    img[:] = BACKGROUND
    nearest = np.full((size, size), np.inf)
    wrong = np.zeros((size, size), bool)
    for p in bin_look.draw_order(m, list(eye)):
        hit = raster(faces[p], cam, e, size, view)
        if hit is None:
            continue
        ys, xs, side, z, n = hit
        colour, alpha = m["look"][p]
        canvas, near, bad = img[ys, xs], nearest[ys, xs], wrong[ys, xs]
        inside = side >= 0
        canvas[inside] = canvas[inside] * (1 - alpha) + np.array(colour) * shade(n) * alpha
        if outline:
            edge = inside & (side < 1.0)
            canvas[edge] = canvas[edge] * 0.45
        solid = side > 1.0  # shared outlines are at one depth and would only add noise
        bad |= solid & (z > near + 2e-3 * radius)
        near[solid] = np.minimum(near[solid], z[solid])
    return img, wrong


def marked(img, wrong):
    out = img.copy()
    out[wrong] = out[wrong] * 0.35 + np.array((255, 0, 200)) * 0.65
    return out


def fit(faces, eyes):
    """(half width, centre x, centre y) in tangents that holds the faces from every eye."""
    lo, hi = np.full(2, np.inf), np.full(2, -np.inf)
    for eye in eyes:
        fwd, right, up = camera(eye)
        pts = np.concatenate(faces) - np.array(eye)
        uv = np.stack([pts @ right, pts @ up]) / (pts @ fwd)
        lo, hi = np.minimum(lo, uv.min(axis=1)), np.maximum(hi, uv.max(axis=1))
    return (0.53 * (hi - lo).max(), *(0.5 * (lo + hi)))


def fit_all(faces, eyes):
    """One window around the image centre for a whole orbit."""
    views = [fit(faces, [e]) for e in eyes]
    return (max(v[0] + max(abs(v[1]), abs(v[2])) for v in views), 0.0, 0.0)


def orbit(eye, count):
    r, start = math.hypot(eye[0], eye[1]), math.atan2(eye[1], eye[0])
    return [[r * math.cos(start + math.tau * i / count), r * math.sin(start + math.tau * i / count), eye[2]]
            for i in range(count)]


def every_face(models):
    return [f for m in models for f in world(m)]


def distance(m):
    return 3.2 * max(np.linalg.norm(f, axis=1).max() for f in world(m))


def worst_eye(m, count=160):
    r, found = distance(m), (-1, None)
    for i in range(count):  # Fibonacci sphere
        z = 1 - 2 * (i + 0.5) / count
        a, s = i * math.pi * (3 - math.sqrt(5)), math.sqrt(1 - z * z)
        eye = [r * s * math.cos(a), r * s * math.sin(a), r * z]
        found = max(found, (int(paint(m, eye, 72, fit(world(m), [eye]), outline=False)[1].sum()), eye))
    return found[1]


def pixels(path):
    """RGB rows, top first. ImBuf has no public pixel access in every version, bpy.data has."""
    image = bpy.data.images.load(path)
    w, h = image.size
    flat = np.empty(w * h * 4, dtype=np.float32)
    image.pixels.foreach_get(flat)
    bpy.data.images.remove(image)
    return (flat.reshape(h, w, 4)[::-1, :, :3] * 255).round()


def write_png(path, img):
    """bin_look.write_png takes lists and is slow for hundreds of frames; this takes an array."""
    img = img.clip(0, 255).astype(np.uint8)
    h, w = img.shape[:2]
    raw = np.concatenate([np.zeros((h, 1), np.uint8), img.reshape(h, -1)], axis=1).tobytes()
    with open(path, "wb") as f:
        f.write(b"\x89PNG\r\n\x1a\n")
        for tag, data in ((b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)), (b"IDAT", zlib.compress(raw)), (b"IEND", b"")):
            f.write(struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data)))


def text(buf, x, y, size, string):
    blf.size(0, size)
    blf.color(0, 0.1, 0.1, 0.1, 1.0)
    blf.position(0, x, y, 0)
    with blf.bind_imbuf(0, buf):
        blf.draw_buffer(0, string)


def sheet(path, rows, titles, size, label=LABEL, notes=()):
    """Rows of panels, a title above each column, the label below. notes: (row, column, x, y, text)."""
    gap = 8
    width = len(titles) * (size + gap) + gap
    out = np.full((HEADER + len(rows) * (size + gap) + 18, width, 3), 255.0)
    for j, row in enumerate(rows):
        for i, img in enumerate(row):
            x, y = gap + i * (size + gap), HEADER + j * (size + gap)
            out[y:y + size, x:x + size] = img
    write_png(path, out)
    buf = imbuf.load(path)
    for i, title in enumerate(titles):
        text(buf, gap + i * (size + gap), out.shape[0] - 23, 16, title)
    for j, i, x, y, string in notes:
        text(buf, gap + i * (size + gap) + x, out.shape[0] - HEADER - j * (size + gap) - y, 15, string)
    text(buf, gap, 8, 13, label)
    imbuf.write(buf, filepath=path)


def pose(models, angles):
    return [dict(bin_look.turned(m, angles), look=m["look"]) for m in models]


def selfcheck(path, eye, size=60):
    """bin_look.paint and paint() must agree but for pixels on an outline."""
    m = load(path)
    owner = bin_look.poly_subobject(m)
    m["look"] = [((90, 120, 230) if s == 0 else (230, 110, 90), 1.0) for s in owner]
    ours = paint(m, eye, size, (0.42, 0.0, 0.0), outline=False)[0]
    theirs = np.array(bin_look.paint(m, eye, size), dtype=float)
    theirs[(theirs == 225).all(axis=2)] = BACKGROUND
    share = (np.abs(ours - theirs).max(axis=2) > 1.5).mean()
    print(f"selfcheck {os.path.basename(path)}: {share:.2%} of the pixels differ")
    assert share < 0.01


def main():
    argv = sys.argv[sys.argv.index("--") + 1:]
    if argv[0] == "--selfcheck":
        return selfcheck(argv[1], bin_look.floats(argv[2]))
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("files", nargs="+")
    ap.add_argument("--eye")
    ap.add_argument("--worst", type=int)
    ap.add_argument("--angles")
    ap.add_argument("--size", type=int, default=360)
    ap.add_argument("--mark", action="store_true")
    ap.add_argument("--frames", type=int)
    ap.add_argument("--orbit", action="store_true")
    a = ap.parse_args(argv)
    titles, paths = zip(*(f.split("=", 1) for f in a.files))
    models = [load(p) for p in paths]
    angles = bin_look.floats(a.angles) if a.angles else []
    still = pose(models, angles)
    eye = bin_look.floats(a.eye) if a.eye else worst_eye(still[a.worst or 0])

    def draw(path, models, eye, view):
        done = [paint(m, eye, a.size, view) for m in models]
        sheet(path, [[img for img, _ in done]] + ([[marked(*d) for d in done]] if a.mark else []), titles, a.size)
        return [int(bad.sum()) for _, bad in done]

    print("eye", ",".join(f"{c:.2f}" for c in eye))
    if a.frames:
        os.makedirs(a.out, exist_ok=True)
        if a.orbit:
            shots = [(still, e) for e in orbit(eye, a.frames)]
            view = fit_all(every_face(still), [e for _, e in shots])
        else:
            swing = [0.5 - 0.5 * math.cos(math.tau * i / a.frames) for i in range(a.frames)]
            shots = [(pose(models, [x * t for x in angles]), eye) for t in swing]
            view = fit(every_face([m for ms, _ in shots for m in ms]), [eye])
        wrong = [draw(os.path.join(a.out, f"{i:04d}.png"), ms, e, view) for i, (ms, e) in enumerate(shots)]
        wrong = [max(column) for column in zip(*wrong)]
    else:
        wrong = draw(a.out, still, eye, fit(every_face(still), [eye]))
    for title, bad, m in zip(titles, wrong, models):
        print(f"{title}: {bad} wrong pixels{' in the worst frame' if a.frames else ''}, {len(m['polygons'])} polygons")


if __name__ == "__main__":
    main()
