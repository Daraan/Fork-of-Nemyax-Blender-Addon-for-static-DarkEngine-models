"""OUR MODEL, NOT THE ENGINE: how wrong could merged (non-planar) polygons look?
(docs/research/nonplanar.md)

    PY -I tools/nonplanar/simulate.py risk              # table: wrong pixels per culling rule
    PY -I tools/nonplanar/simulate.py look OUT_DIR BIN_DIR   # what the DromEd probe files look like per rule

PY is a Python with NumPy, for example the one inside Blender:
<blender>/4.5/python/bin/python.exe. Nothing is installed.

The painter follows what DromEd showed on 2026-12-24: one list, drawn in file order, later over
earlier, no depth test. Everything else is an assumption, and each one is a switch:

  cull "plane"  a polygon is drawn, whole, when the eye is in front of its stored plane
  cull "wind"   each triangle of the fan is drawn when its corners run clockwise on screen
  cull "both"   both tests
  hub           which stored corner the fan starts from: 0 (KCTools) or -1 (openDarkEngine)

The reference picture is the unmerged model with a depth buffer. A pixel is wrong when the
painter shows a different depth there, or shows nothing, or shows something where nothing is.
"""

import math
import os
import struct
import sys
import zlib

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "addon", "dark_bin"))
import binreader  # noqa: E402
import merge  # noqa: E402
import solids  # noqa: E402


def from_bin(path):
    """[(stored corners n x 3, stored normal, d)] in file order (one raw node)."""
    with open(path, "rb") as f:
        m = binreader.read_bin(f.read())
    return [(np.array([m["vertices"][i] for i in p["verts"]], float), np.array(m["normals"][p["norm"]]), p["d"])
            for p in m["polygons"]]


def from_mesh(mesh):
    """The same from a merge.Mesh: apex first, corners clockwise, plane through the corner centroid."""
    out = []
    for p in mesh.model()["polygons"]:
        loop = p["v"][p["apex"] or 0:] + p["v"][:p["apex"] or 0]
        pts = np.array([mesh.pos[i] for i in [loop[0]] + loop[:0:-1]], float)
        n = np.array(p["normal"])
        out.append((pts, n, -float(n @ pts.mean(axis=0))))
    return out


def camera(eye, centre):
    fwd = centre - eye
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, [0.0, 0.0, 1.0] if abs(fwd[2]) < 0.99 else [0.0, 1.0, 0.0])
    right /= np.linalg.norm(right)
    return fwd, right, np.cross(right, fwd)


def render(polys, eye, centre, zoom, size, cull="wind", hub=0, depth_test=False):
    """(depth, shade) pictures; depth is inf where nothing is drawn."""
    fwd, right, up = camera(eye, centre)
    axis = zoom * ((np.arange(size) + 0.5) / size * 2 - 1)
    depth = np.full((size, size), np.inf)
    shade = np.zeros((size, size))
    for pts, normal, d in polys:
        if cull in ("plane", "both") and normal @ eye + d <= 0:
            continue
        k = len(pts)
        order = [(hub + i) % k for i in range(k)]
        for i in range(1, k - 1):
            tri = pts[[order[0], order[i], order[i + 1]]]
            rel = tri - eye
            z = rel @ fwd
            if z.min() <= 1e-9:
                continue
            u, v = rel @ right / z, rel @ up / z
            area = (u[1] - u[0]) * (v[2] - v[0]) - (u[2] - u[0]) * (v[1] - v[0])
            if abs(area) < 1e-14 or (cull in ("wind", "both") and area > 0):  # clockwise = front
                continue
            x0, x1 = np.searchsorted(axis, [u.min(), u.max()])
            y0, y1 = np.searchsorted(axis, [-v.max(), -v.min()])
            if x0 == x1 or y0 == y1:
                continue
            gx, gy = np.meshgrid(axis[x0:x1], -axis[y0:y1])
            w0 = ((u[1] - gx) * (v[2] - gy) - (u[2] - gx) * (v[1] - gy)) / area
            w1 = ((u[2] - gx) * (v[0] - gy) - (u[0] - gx) * (v[2] - gy)) / area
            w2 = 1.0 - w0 - w1
            inside = (w0 >= 0) & (w1 >= 0) & (w2 >= 0)
            zz = 1.0 / (w0 / z[0] + w1 / z[1] + w2 / z[2])
            if depth_test:
                inside &= zz < depth[y0:y1, x0:x1]
            n = np.cross(tri[1] - tri[0], tri[2] - tri[0])
            depth[y0:y1, x0:x1][inside] = zz[inside]
            shade[y0:y1, x0:x1][inside] = 0.35 + 0.65 * abs(n @ np.array([0.3, -0.5, -0.8])) / np.linalg.norm(n)
    return depth, shade


def eyes(count, radius):
    for i in range(count):  # Fibonacci sphere
        z = 1 - 2 * (i + 0.5) / count
        a, s = i * math.pi * (3 - math.sqrt(5)), math.sqrt(1 - z * z)
        yield np.array([radius * s * math.cos(a), radius * s * math.sin(a), radius * z])


def wrong_share(reference, polys, cull, hub=0, views=150, size=120, tol=0.01):
    """(mean, worst) share of the object's pixels that the painter gets wrong, over the views.
    polys: the list in draw order, or a function eye -> list (a tree's order depends on the eye).
    tol: depth difference that counts as wrong, as a share of the model radius."""
    pts = np.concatenate([p for p, _, _ in reference])
    centre = (pts.min(axis=0) + pts.max(axis=0)) / 2
    radius = np.linalg.norm(pts - centre, axis=1).max()
    shares = []
    for eye in eyes(views, 3.2 * radius):
        eye = eye + centre
        want, _ = render(reference, eye, centre, 0.36, size, "wind", depth_test=True)
        got, _ = render(polys(eye) if callable(polys) else polys, eye, centre, 0.36, size, cull, hub)
        seen = np.isfinite(want)
        both = seen & np.isfinite(got)
        bad = (seen != np.isfinite(got)) | False
        bad[both] = np.abs(want[both] - got[both]) > tol * radius
        shares.append(bad.sum() / max(1, seen.sum()))
    return float(np.mean(shares)), float(np.max(shares))


def risk():
    print("OUR MODEL, NOT THE ENGINE. Wrong pixels, share of the object's pixels: mean / worst of 150 views.")
    print("List order as the merge leaves it; no BSP tree. Reference: unmerged, depth buffer.\n")
    print(f"{'model':<10} {'merge':<14} {'faces':>5} {'bytes':>6} {'angle':>5} | {'plane':>13} {'wind':>13} {'both':>13}")
    for make in (solids.cylinder, solids.barrel, solids.uv_sphere, solids.icosphere):
        source = make()
        reference = from_mesh(merge.Mesh(source))
        for label, limit, convex in (("as is", None, True), ("fan 12", 12.0, False), ("fan 25", 25.0, False),
                                     ("fan 25 convex", 25.0, True), ("fan 45", 45.0, False)):
            mesh = merge.Mesh(source)
            if limit:
                mesh.coplanar()
                mesh.fans(limit, convex=convex)
            st = mesh.stats()
            polys = from_mesh(mesh)
            cells = ["{:5.2f}% /{:5.1f}%".format(*(100 * x for x in wrong_share(reference, polys, c)))
                     for c in ("plane", "wind", "both")]
            print(f"{source['name']:<10} {label:<14} {st['faces']:>5} {st['bytes']:>6} {st['angle']:>5.1f} | "
                  + " ".join(cells), flush=True)
    # a fan drawn from the wrong corner: the cost of guessing the hub wrong
    mesh = merge.Mesh(solids.uv_sphere())
    mesh.coplanar()
    mesh.fans(25.0, convex=False)
    reference = from_mesh(merge.Mesh(solids.uv_sphere()))
    print("\nuv_sphere fan 25, fan drawn from the last stored corner instead of the first (wind): "
          "{:.2f}% / {:.1f}%".format(*(100 * x for x in wrong_share(reference, from_mesh(mesh), "wind", hub=-1))))


def write_png(path, grey):
    img = (np.clip(grey, 0, 1) * 255).astype(np.uint8)
    h, w = img.shape
    raw = np.concatenate([np.zeros((h, 1), np.uint8), img], axis=1).tobytes()
    with open(path, "wb") as f:
        f.write(b"\x89PNG\r\n\x1a\n")
        for tag, data in ((b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 0, 0, 0, 0)), (b"IDAT", zlib.compress(raw)),
                          (b"IEND", b"")):
            f.write(struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data)))


# probe pictures: file, eye relative to the centre, the switch settings to show side by side
LOOKS = [
    ("np_cull", "front", (0, -14, 3), [("plane", 0), ("wind", 0)]),
    ("np_cull", "back", (0, 14, 3), [("plane", 0), ("wind", 0)]),
    ("np_cull", "front_low", (0, -14, -3), [("plane", 0), ("wind", 0)]),
    ("np_fan", "side", (-2, -12, 5), [("wind", 0), ("wind", -1)]),
    ("np_crown", "front", (0, -22, 0.5), [("wind", 0), ("wind", -1)]),
    ("np_fold", "az70", (11.3, -4.1, 1), [("wind", 0), ("wind", -1)]),
    ("np_fold", "az100", (11.8, 2.1, 1), [("plane", 0), ("wind", 0)]),
]


def look(out_dir, bin_dir, size=900):
    """One picture per row of LOOKS: one strip per setting, top to bottom as listed."""
    os.makedirs(out_dir, exist_ok=True)
    for name, view, eye, settings in LOOKS:
        polys = from_bin(os.path.join(bin_dir, name + ".bin"))
        pts = np.concatenate([p for p, _, _ in polys])
        centre = (pts.min(axis=0) + pts.max(axis=0)) / 2
        e = centre + np.array(eye, float)
        zoom = 0.6 * np.linalg.norm(pts.max(axis=0) - pts.min(axis=0)) / np.linalg.norm(eye)
        panels = []
        for cull, hub in settings:
            depth, shade = render(polys, e, centre, zoom, size, cull, hub)
            panels.append(np.where(np.isfinite(depth), shade, 0.93)[size // 3: 2 * size // 3])
            panels.append(np.zeros((4, size)))
        path = os.path.join(out_dir, f"{name}_{view}.png")
        write_png(path, np.concatenate(panels[:-1], axis=0))
        print(path, " | ".join(f"{c} hub {h}" for c, h in settings))


if __name__ == "__main__":
    if sys.argv[1] == "risk":
        risk()
    else:
        look(sys.argv[2], sys.argv[3])
