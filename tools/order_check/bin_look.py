"""Look into a Dark Engine .bin: its node table, its order with joints turned, a picture.

    python -I tools/order_check/bin_look.py nodes MODEL.bin
    python -I tools/order_check/bin_look.py pose  MODEL.bin CHECKER 0.4,0.4 [1.0,0 ...]
    python -I tools/order_check/bin_look.py paint MODEL.bin OUT.png EYE [ANGLES] [SIZE]
    python -I tools/order_check/bin_look.py eyes  MODEL.bin [EYES]

nodes  One line per node: type, links, plane, before count, polygon list, bounds of the list.
pose   Runs order_check (CHECKER = path of the binary) with the child subobjects turned about
       their joint: one run per angle list, the angles (radians, about the child's own x axis)
       go to subobjects 1, 2, ... The tool itself checks the rest pose only.
paint  Paints the model as a painter engine would under traversal H0 (core.md 4): faces in
       file order, later over earlier, back faces left out. EYE is x,y,z in the root's space,
       looking at the origin, z up. Root faces blue, child faces red, each shaded by its
       normal. Pure Python: about a minute for 80 faces at the default 160 pixels.
       A simulation of the assumed draw rules, not what the game shows.
eyes   Looks for proof of order_check's "wrong pairs" by trying EYES random eye positions
       (default 1000000, the same ones on every PC): one line per pair of faces with an eye
       that sees the first, nearer one drawn before the second. Shares no formula with the
       tool. It can miss a pair and never invents one, so it finds at most the tool's number.

Stdlib only. Built on bin2json.py.
"""
import json
import math
import os
import random
import struct
import subprocess
import sys
import zlib

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bin2json  # noqa: E402

NAMES = {0: "raw", 1: "split", 2: "call", 3: "vcall", 4: "subobj"}


def sub(a, b):
    return [a[0] - b[0], a[1] - b[1], a[2] - b[2]]


def dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def cross(a, b):
    return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]


def unit(a):
    length = math.sqrt(dot(a, a))
    return [x / length for x in a]


def face_normal(pts):
    """Newell's method: the first three corners can lie on one line."""
    return unit([sum(cross(sub(a, pts[0]), sub(b, pts[0]))[k] for a, b in zip(pts[1:], pts[2:])) for k in range(3)])


def load(path):
    with open(path, "rb") as f:
        return bin2json.convert(f.read())


def turned(model, angles):
    """The model with subobject 1, 2, ... turned by `angles` about its own x axis."""
    m = json.loads(json.dumps(model))
    for s, a in enumerate(angles, start=1):
        x, c, si = m["subobjects"][s]["matrix"], math.cos(a), math.sin(a)
        for r in range(3):  # M * Rx(a): columns 1 and 2 of the 3x3
            y, z = x[4 * r + 1], x[4 * r + 2]
            x[4 * r + 1], x[4 * r + 2] = y * c + z * si, -y * si + z * c
    return m


def poly_subobject(m):
    out, cur = [0] * len(m["polygons"]), 0
    for n in m["nodes"]:
        if n["type"] == 4:
            cur = n["a"]
        for p in n.get("list", []):
            out[p] = cur
    return out


def to_root(m, s, p):
    while m["subobjects"][s]["parent"] >= 0:
        x = m["subobjects"][s]["matrix"]
        p = [x[4 * r] * p[0] + x[4 * r + 1] * p[1] + x[4 * r + 2] * p[2] + x[4 * r + 3] for r in range(3)]
        s = m["subobjects"][s]["parent"]
    return p


def eye_in(m, s, eye):
    """The eye in subobject s's own space; the 3x3 of a matrix is a rotation."""
    chain = []
    while m["subobjects"][s]["parent"] >= 0:
        chain.append(s)
        s = m["subobjects"][s]["parent"]
    for c in reversed(chain):
        x = m["subobjects"][c]["matrix"]
        q = [eye[0] - x[3], eye[1] - x[7], eye[2] - x[11]]
        eye = [x[k] * q[0] + x[4 + k] * q[1] + x[8 + k] * q[2] for k in range(3)]
    return eye


def nodes(m):
    verts = m["vertices"]

    def bounds(ids):
        pts = [verts[v] for p in ids for v in m["polygons"][p]["verts"]]
        return " ".join("%.2f..%.2f" % (min(q[i] for q in pts), max(q[i] for q in pts)) for i in range(3)) if pts else ""

    lines = []
    for i, n in enumerate(m["nodes"]):
        ids = n.get("list", [])
        lines.append(" ".join(str(x) for x in (
            i, NAMES.get(n["type"], n["type"]), "a", n.get("a"), "b", n.get("b"), "plane", [round(x, 3) for x in n.get("plane", [])],
            "before", n.get("before"), "n", len(ids), ids, "|", bounds(ids))))
    return lines


def draw_order(m, eye, gaps=None):
    """Polygons in the order traversal H0 draws them for an eye in the root's space.
    gaps: a list that gets the eye's distance to each split plane."""
    seq, polys, node_list = [], m["polygons"], m["nodes"]

    def lst(ids, e):
        seq.extend(p for p in ids if dot(polys[p]["plane"], e) + polys[p]["plane"][3] > 0)

    def draw(i, e):
        n = node_list[i]
        if n["type"] == 4:
            return draw(i + 1, eye_in(m, n["a"], eye))
        ids, b = n.get("list", []), n.get("before", 0)
        if n["type"] == 0:
            return lst(ids, e)
        kids = [n["a"]]
        if n["type"] == 1:
            pl = n["plane"]
            side = dot(pl, e) + pl[3]
            if gaps is not None and pl != [0.0] * 4:
                gaps.append(abs(side))
            kids = [n["a"], n["b"]] if pl == [0.0] * 4 or side >= 0 else [n["b"], n["a"]]
        lst(ids[:b], e)
        for k in kids:
            draw(k, e)
        lst(ids[b:], e)

    draw(m["subobj_node"][0], eye)
    return seq


def paint(m, eye, size):
    """Rows of (r, g, b): the last drawn front face under each pixel."""
    owner = poly_subobject(m)
    world = [[to_root(m, owner[i], m["vertices"][v]) for v in p["verts"]] for i, p in enumerate(m["polygons"])]
    normal = [face_normal(pts) for pts in world]
    rank = {p: i for i, p in enumerate(draw_order(m, eye))}
    fwd = unit(sub([0, 0, 0], eye))
    right = unit(cross(fwd, [0.0, 0.0, 1.0] if abs(fwd[2]) < 0.99 else [0.0, 1.0, 0.0]))
    up, light = cross(right, fwd), unit([0.3, -0.5, -0.8])

    def colour(p):
        shade = 0.45 + 0.55 * abs(dot(normal[p], light))
        return tuple(int(c * shade) for c in ((90, 120, 230) if owner[p] == 0 else (230, 110, 90)))

    rows = []
    for y in range(size):
        row = []
        for x in range(size):
            d = [fwd[i] + 0.42 * ((x + 0.5) / size * 2 - 1) * right[i] - 0.42 * ((y + 0.5) / size * 2 - 1) * up[i] for i in range(3)]
            top = None
            for p in rank:
                pts, n = world[p], normal[p]
                den = dot(n, d)
                if abs(den) < 1e-12:
                    continue
                t = dot(n, sub(pts[0], eye)) / den
                if t <= 0:
                    continue
                hit = [eye[i] + t * d[i] for i in range(3)]
                signs = [dot(cross(sub(pts[(i + 1) % len(pts)], pts[i]), sub(hit, pts[i])), n) for i in range(len(pts))]
                if (all(v >= -1e-9 for v in signs) or all(v <= 1e-9 for v in signs)) and (top is None or rank[p] > rank[top]):
                    top = p
            row.append(colour(top) if top is not None else (225, 225, 225))
        rows.append(row)
    return rows


def wrong_pairs(m, eyes, width=None):
    """{(first drawn, later drawn): eye} for pairs in which the first hides the second, among
    `eyes` random eye positions. width: an eye closer than this to a split plane is left out,
    because rounding decides its side of the plane and both faces show as lines from there.
    Default: 1e-5 of the model's size, about the core's plane width."""
    owner, rnd = poly_subobject(m), random.Random(1)
    if width is None:
        width = 1e-5 * max(max(abs(x) for x in v) for v in m["vertices"])
    world = [[to_root(m, owner[i], m["vertices"][v]) for v in p["verts"]] for i, p in enumerate(m["polygons"])]
    normal = [face_normal(pts) for pts in world]

    def reach(p, q):  # how far face q gets from face p's plane
        return max(abs(dot(normal[p], sub(x, world[p][0]))) for x in world[q])

    def point(p):  # inside face p, often close to a corner
        w = [rnd.random() ** rnd.choice((1, 4, 12)) for _ in world[p]]
        return [sum(a * x[k] for a, x in zip(w, world[p])) / sum(w) for k in range(3)]

    faces = range(len(world))
    left = [(i, j) for i in faces for j in faces if i != j and reach(i, j) > 1e-4 and reach(j, i) > 1e-4]
    found, tried = {}, 0
    while left and tried < eyes:
        for i, j in left[:eyes - tried]:
            tried += 1
            x, y = point(i), point(j)
            if abs(dot(normal[i], sub(y, world[i][0]))) < 1e-4 or abs(dot(normal[j], sub(x, world[j][0]))) < 1e-4:
                continue
            s = 10 ** rnd.uniform(-3, 2)
            eye = [x[k] + s * (x[k] - y[k]) for k in range(3)]  # y, x and the eye on one line
            gaps = []
            rank = {p: r for r, p in enumerate(draw_order(m, eye, gaps))}  # front faces only
            if i in rank and j in rank and rank[i] < rank[j] and min(gaps, default=width) >= width:
                found[i, j] = eye
        left = [(i, j) for i, j in left if (i, j) not in found and (j, i) not in found]
    return {k: e for k, e in found.items() if k[0] < k[1] or (k[1], k[0]) not in found}


def write_png(path, rows):
    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data))

    raw = b"".join(b"\0" + bytes(c for px in row for c in px) for row in rows)
    with open(path, "wb") as f:
        f.write(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", len(rows[0]), len(rows), 8, 2, 0, 0, 0))
                + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))


def check_pose(model, checker, angles):
    """order_check's summary line for the model with its children turned."""
    tmp = os.path.join(os.environ.get("TEMP", "."), "bin_look_pose_%d.json" % os.getpid())
    with open(tmp, "w") as f:
        json.dump(turned(model, angles), f)
    try:
        res = subprocess.run([os.path.abspath(checker), tmp, "--rays"], capture_output=True, text=True)
    finally:
        os.remove(tmp)
    return (res.stdout + res.stderr).strip().splitlines()[-1]


def floats(text):
    return [float(x) for x in text.split(",")]


def main(argv):
    if len(argv) < 3 or argv[1] not in ("nodes", "pose", "paint", "eyes"):
        print(__doc__)
        return 2
    m = load(argv[2])
    if argv[1] == "nodes":
        print("\n".join(nodes(m)))
    elif argv[1] == "pose":
        for pose in argv[4:]:
            print(pose, "|", check_pose(m, argv[3], floats(pose)))
    elif argv[1] == "eyes":
        pairs = wrong_pairs(m, int(argv[3]) if len(argv) > 3 else 1000000)
        for (i, j), eye in sorted(pairs.items()):
            print(f"face {i} is drawn before {j} and hides it, seen from", ",".join("%.4g" % x for x in eye))
        print(len(pairs), "pairs")
    else:
        angles = floats(argv[5]) if len(argv) > 5 else []
        write_png(argv[3], paint(turned(m, angles), floats(argv[4]), int(argv[6]) if len(argv) > 6 else 160))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
