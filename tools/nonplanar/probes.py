"""DromEd probe files for the non-planar face research (docs/research/nonplanar.md).

    python -I tools/nonplanar/probes.py OUT_DIR      # the .bin files and README.txt (probes_readme.txt)

Every file answers one question about how NewDark draws a polygon with more than three corners.
The files are hand-built: IR -> addon/dark_bin/writer.py, one raw node, file order = list order.
Stdlib only. Each file is read back and its stored corner order is checked against the intent.

Words used below:
  ccw     corners counter-clockwise seen from the front (Blender, IR "v")
  stored  corners as the .bin holds them: clockwise seen from the front (the writer reverses "v")
"""

import math
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "addon", "dark_bin"))
sys.path.insert(0, HERE)
import binreader  # noqa: E402
import merge  # noqa: E402
import solids  # noqa: E402
import writer  # noqa: E402

IDENTITY = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]]
TEXTURES = ["Book4", "Blkglas", "leaves1"]  # stock textures the user has
PGON_FLAGS = 0x1B  # what the exporter writes: texture mapped, lit by vertex normals


def newell(pts):
    n = [0.0, 0.0, 0.0]
    for (x1, y1, z1), (x2, y2, z2) in zip(pts, pts[1:] + pts[:1]):
        n[0] += (y1 - y2) * (z1 + z2)
        n[1] += (z1 - z2) * (x1 + x2)
        n[2] += (x1 - x2) * (y1 + y2)
    length = math.sqrt(sum(c * c for c in n))
    return [c / length + 0.0 for c in n]


class Model:
    """One subobject, no shared vertices unless positions are equal (the writer merges those)."""

    def __init__(self, name):
        self.name = name
        self.vertices, self.normals, self.polygons = [], [], []
        self.intent = []  # per polygon: stored corner positions, for the read-back check

    def poly(self, ccw, first=0, normal=None, d=None, light=None, mat=0, uv=None, reverse=False, uvs=None):
        """ccw: corner positions, front = counter-clockwise. first: index into ccw of the corner
        stored first. normal / d: stored plane (default: Newell normal through the centroid).
        light: one light normal for all corners, or a list per ccw corner (default: the normal).
        uv: function position -> (u, v) (default: planar, picked from the true normal).
        uvs: instead of uv, one (u, v) per ccw corner.
        reverse: store the corners in the opposite direction (winding lies about the front)."""
        true_n = newell(ccw)
        n = len(ccw)
        stored = [ccw[(first - i) % n] for i in range(n)]
        lights = light if light and isinstance(light[0], (list, tuple)) else [light or true_n] * n
        stored_l = [lights[(first - i) % n] for i in range(n)]
        uv = uv or planar_uv(true_n)
        stored_t = [(uvs[(first - i) % n] if uvs else uv(ccw[(first - i) % n])) for i in range(n)]
        if reverse:
            stored, stored_l, stored_t = stored[::-1], stored_l[::-1], stored_t[::-1]
        base = len(self.vertices)
        v_pts, v_l = stored[::-1], stored_l[::-1]  # the writer reverses again
        self.vertices += [[float(c) for c in p] for p in v_pts]
        self.normals += [list(x) for x in v_l]
        p = {"v": list(range(base, base + n)), "mat": mat, "uv": [list(t) for t in stored_t[::-1]],
             "normal": [c + 0.0 for c in (normal or true_n)]}
        if d is not None:
            p["d"] = d
        self.polygons.append(p)
        self.intent.append(stored)

    def flag(self, x, z, y=0.0):
        """A small two-sided triangle: marks piece 1, so left and right stay clear from behind."""
        tri = [(x - 0.25, y, z), (x + 0.25, y, z), (x, y, z + 0.5)]
        self.poly(tri)
        self.poly(tri[::-1])

    def ir(self):
        vs = self.vertices
        return {"schema": "dark-bin-ir/1", "use_trans": True, "use_illum": True,
                "bbox": {"min": [min(v[i] for v in vs) for i in range(3)],
                         "max": [max(v[i] for v in vs) for i in range(3)]},
                "materials": [{"name": t, "alpha": 1.0, "emission": 0.0, "transparent": False}
                              for t in TEXTURES[:1 + max(p["mat"] for p in self.polygons)]],
                "subobjects": [{"name": self.name, "parent": None, "matrix": IDENTITY,
                                "motion": {"type": "none", "min": 0.0, "max": 0.0}, "joint": -1,
                                "vhots": [], "vertices": vs, "normals": self.normals,
                                "polygons": self.polygons}]}

    def write(self, out_dir, flags=None):
        """flags: polygon type byte for every polygon (default: the writer's 0x1B)."""
        assert len(self.name) <= 15, self.name
        data = writer.build_bin(self.ir())
        m = binreader.read_bin(data)
        if flags is not None:
            for p in m["polygons"]:
                p["type"] = flags
            data = binreader.write_bin(m)
            m = binreader.read_bin(data)
        for p, want in zip(m["polygons"], self.intent, strict=True):  # read-back check
            got = [m["vertices"][i] for i in p["verts"]]
            assert all(math.dist(a, b) < 1e-5 for a, b in zip(got, want, strict=True)), self.name
        path = os.path.join(out_dir, self.name + ".bin")
        with open(path, "wb") as f:
            f.write(data)
        s = binreader.summary(m)
        print(f"{self.name}.bin: {len(data)} bytes, {s['polygons']} polygons,"
              f" polygon bytes {s['polygon_bytes']}, most corners {max(p['num'] for p in m['polygons'])}")
        return path


def planar_uv(n):
    """Texture coordinates from the two axes the face is most square to, one texture per 2 units."""
    drop = max(range(3), key=lambda i: abs(n[i]))
    a, b = [i for i in range(3) if i != drop]
    return lambda p: (round(p[a] * 0.5, 4), round(1.0 - p[b] * 0.5, 4))


def shifted(pts, dx):
    return [(p[0] + dx, p[1], p[2]) for p in pts]


# --- probes ----------------------------------------------------------------------------------

def cull():
    """Which rule hides the back of a face: the stored plane, or the corner order on screen?"""
    m = Model("np_cull")
    sq = [(0, 0, 0), (2, 0, 0), (2, 0, 2), (0, 0, 2)]  # faces -y
    front = [0.0, -1.0, 0.0]
    m.poly(sq)                                                            # 1 control
    m.poly(shifted(sq, 3), normal=[0.0, 1.0, 0.0], d=0.0, light=front)    # 2 stored plane flipped
    m.poly(shifted(sq, 6), reverse=True, normal=front, d=0.0, light=front)  # 3 corner order flipped
    m.poly(shifted(sq, 9), normal=[0.0, 0.0, 1.0], d=-1.0, light=front)   # 4 stored plane level, z = 1
    m.flag(1.0, 2.2)
    return m


def fan():
    """Which diagonal does a folded quad get: that of the first stored corner, or the other?"""
    m = Model("np_fan")
    a, b, c, d = (0, 0, 1), (2, 0, 0), (2, 2, 1), (0, 2, 0)  # a and c high, b and d low; faces +z
    up = [0.0, 0.0, 1.0]
    m.poly([a, b, c, d], first=0, light=up)                    # 1 stored from a (high)
    m.poly(shifted([a, b, c, d], 3), first=1, light=up)        # 2 stored from b (low)
    for tri in ([a, b, c], [a, c, d]):                         # 3 control: roof, ridge a-c
        m.poly(shifted(tri, 6), light=up)
    for tri in ([b, c, d], [b, d, a]):                         # 4 control: gutter, valley b-d
        m.poly(shifted(tri, 9), light=up)
    m.flag(1.0, 1.2, y=2.0)
    return m


CROWN = [(0, 0, 0), (1.2, 0, 1.8), (0.42, 0, 0.9), (0, 0, 1.8), (-0.42, 0, 0.9), (-1.2, 0, 1.8)]


def crown():
    """Which stored corner is the centre of the fan? Only corner P0 sees all other corners."""
    m = Model("np_crown")
    front = [0.0, -1.0, 0.0]
    for i in range(1, 5):                                     # piece 0: control from four triangles
        m.poly([CROWN[0], CROWN[i], CROWN[i + 1]], light=front)
    for k in range(6):                                        # piece k+1: P0 is stored corner k
        m.poly(shifted(CROWN, 3 * (k + 1)), first=k, normal=front, d=0.0, light=front)
    m.flag(0.0, 2.0)
    return m


def fold():
    """A quad folded by 80 degrees with the stored plane in the middle: what is hidden when?"""
    m = Model("np_fold")
    al = math.radians(40)
    a, c = (0, 0, 0), (0, 0, 2)
    b, d = (math.cos(al), math.sin(al), 1), (-math.cos(al), math.sin(al), 1)
    front = [0.0, -1.0, 0.0]
    for tri in ([a, b, c], [a, c, d]):                                  # 1 control: two triangles
        m.poly(tri, light=front)
    m.poly(shifted([a, b, c, d], 3), first=0, normal=front, light=front)  # 2 stored from a (fold a-c)
    m.poly(shifted([a, b, c, d], 6), first=1, normal=front, light=front)  # 3 stored from b
    m.flag(0.0, 2.2)
    return m


def disc(n, x=0.0):
    return [(x + math.cos(math.tau * i / n), 0.0, 1.0 - math.sin(math.tau * i / n)) for i in range(n)][::-1]


def ngon(name, counts):
    """How many corners may one polygon have?"""
    m = Model(name)
    for i, n in enumerate(counts):
        pts = disc(n, 3.0 * i)
        assert newell(pts)[1] < -0.99
        m.poly(pts)
    return m


def solid(name, source, merged, flat=False, scale=2.0):
    """A closed solid from tools/nonplanar/solids.py, as it is or with its faces merged into fans
    (limit 25 degrees, outlines need not be convex). A merged polygon stores its apex first.
    flat: every corner gets its polygon's stored normal as light normal, instead of the smooth
    vertex normals."""
    mesh = merge.Mesh(source)
    if merged:
        mesh.coplanar()
        mesh.fans(25.0, convex=False)
    out = mesh.model()
    m = Model(name)
    for p in out["polygons"]:
        pts = [tuple(c * scale for c in out["vertices"][i]) for i in p["v"]]
        m.poly(pts, first=p["apex"] or 0, normal=p["normal"], light=None if flat else p["ln"], uvs=p["uv"])
    return m


# polygon type bytes tried in the shading files: texture mapped (3) plus the two "lit" bits
SHADE_FLAGS = {"1b": 0x1B, "13": 0x13, "0b": 0x0B, "03": 0x03}


def main(out_dir):
    os.makedirs(out_dir, exist_ok=True)
    shutil.copyfile(os.path.join(HERE, "probes_readme.txt"), os.path.join(out_dir, "README.txt"))
    for m in (cull(), fan(), crown(), fold(), ngon("np_ngon", [8, 16, 32]), ngon("np_ngon64", [64]),
              ngon("np_ngon128", [128])):
        m.write(out_dir)
    for tag, merged in (("a", False), ("m", True)):
        solid(f"np_cyl_{tag}", solids.cylinder(), merged).write(out_dir)
        solid(f"np_ico_{tag}", solids.icosphere(), merged).write(out_dir)
        solid(f"np_ball_{tag}", solids.uv_sphere(), merged).write(out_dir)
        for key, flags in SHADE_FLAGS.items():
            if flags != PGON_FLAGS:
                solid(f"np_ball_{tag}{key}", solids.uv_sphere(), merged).write(out_dir, flags)
        solid(f"np_ball_{tag}fl", solids.uv_sphere(), merged, flat=True).write(out_dir)


if __name__ == "__main__":
    main(sys.argv[1])
