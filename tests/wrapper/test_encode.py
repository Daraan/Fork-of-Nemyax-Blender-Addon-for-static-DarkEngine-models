"""Wrapper encoder tests, stdlib only (no Blender):

    python tests/wrapper/test_encode.py

darkbsp comes from core/python (native if `_native.pyd` was built, else the stub).

1. Parity: every stored `*.none` IR -> darkbsp strategy "none" -> bsp_encode -> bytes must
   equal the `.none.bin` fixture (the legacy node layout through the Result path). Over-budget
   models must be refused.
2. A hand-built Result with real split nodes, an after-list, two cuts and a nested cut (a cut
   vertex derived from two cut vertices) encodes and round-trips through binreader; tree,
   polygon references, planes, positions, UVs and light normals are checked against values
   computed by hand.
"""

import gzip
import json
import math
import os
import sys
from struct import pack

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
FIXTURES = os.path.join(REPO, "tests", "fixtures")
sys.path[:0] = [os.path.join(REPO, "addon", "dark_bin"), os.path.join(REPO, "core", "python")]

import binreader  # noqa: E402
import bsp_adapter  # noqa: E402
import bsp_encode  # noqa: E402
import darkbsp  # noqa: E402
import writer  # noqa: E402

print(f"darkbsp {darkbsp.BACKEND} from {darkbsp.__file__}")

failures = []


def check(cond, msg):
    print(("PASS " if cond else "FAIL ") + msg)
    if not cond:
        failures.append(msg)


# --- 1. parity with the legacy fixtures --------------------------------------------------------

def parity():
    with open(os.path.join(FIXTURES, "expected.txt"), encoding="utf-8") as f:
        expected = dict(line.split() for line in f)
    for key, want in expected.items():
        if not key.endswith(".none"):
            continue
        with gzip.open(os.path.join(FIXTURES, "ir", key + ".json.gz"), "rb") as g:
            ir = json.loads(g.read())
        res, rep = bsp_adapter.build(ir, strategy="none")
        fits = rep["budgets"]["fits"]
        err = "written"
        try:
            data = bsp_encode.encode(ir, res)
        except writer.BinLimitError as e:
            data = None
            err = str(e)
        if fits:
            with open(os.path.join(FIXTURES, key + ".bin"), "rb") as f:
                check(data == f.read(), f"parity {key}: Result path == fixture")
        else:  # the Result path applies the conservative budgets; the legacy path does not
            check(data is None and not rep["ok"], f"parity {key}: over budget refused ({err})")


# --- 2. hand-built split Result -----------------------------------------------------------------

Y = 0.3  # plane of B: y = 0.3, normal (0, -1, 0), d = 0.3
A = [(0, -1, -1), (0, 1, -1), (0, 1, 1), (0, -1, 1)]        # plane x = 0
B = [(-1, Y, -1), (3, Y, -1), (3, Y, 1), (-1, Y, 1)]        # cut by A, then a fragment by C
C = [(0.5, -0.5, 0.5), (1.5, -0.5, 0.5), (1.5, 0.5, 0.5), (0.5, 0.5, 0.5)]  # plane z = 0.5
UV = [(0, 0), (1, 0), (1, 1), (0, 1)]
B_LIGHT = [(0, -1, 0), (1, 0, 0), (1, 0, 0), (0, -1, 0)]


def split_ir():
    sub = {"name": "root", "parent": None, "matrix": [[float(i == j) for j in range(4)] for i in range(4)],
           "motion": {"type": "none", "min": 0.0, "max": 0.0}, "joint": -1, "vhots": [],
           "vertices": [list(v) for v in A + B + C],
           "normals": [[1, 0, 0]] * 4 + [list(n) for n in B_LIGHT] + [[0, 0, 1]] * 4,
           "polygons": [{"v": [0, 1, 2, 3], "mat": 0, "uv": UV, "normal": [1, 0, 0]},
                        {"v": [4, 5, 6, 7], "mat": 0, "uv": UV, "normal": [0, -1, 0]},
                        {"v": [8, 9, 10, 11], "mat": 0, "uv": UV, "normal": [0, 0, 1]}]}
    return {"schema": "dark-bin-ir/1", "use_trans": True, "use_illum": True,
            "bbox": {"min": [-1, -1, -1], "max": [3, 1, 1]},
            "materials": [{"name": "glass", "alpha": 0.5, "emission": 0.0, "transparent": True}],
            "subobjects": [sub]}


def split_result():
    # cut vertices: 12 n0 on B0-B1 (t .25), 13 n1 on B2-B3 (t .75) by A's plane x = 0;
    # 14 m0 on B1-B2 (t .75), 15 m1 on n1-n0 (t .25, nested) by C's plane z = 0.5.
    # Derived corners use the same numbers (corner id = loop id; B's loops are 4..7).
    pos = [(0, Y, -1), (0, Y, 1), (3, Y, 0.5), (0, Y, 0.5)]
    src = [(4, 5), (6, 7), (5, 6), (13, 12)]
    ts = [0.25, 0.75, 0.75, 0.25]
    polys = [[0, 1, 2, 3],        # q0 A
             [4, 12, 13, 7],      # q1 B behind A (x < 0)
             [12, 5, 14, 15],     # q2 B in front of A, below C
             [15, 14, 6, 13],     # q3 B in front of A, above C
             [8, 9, 10, 11]]      # q4 C
    flat = [i for p in polys for i in p]
    sphere = [1.0, 0.0, 0.0, 3.0]
    # nodes: 0 subobj; 1 split(A) before [q0], behind 2, front 3; 2 raw [q1];
    #        3 split(C) after [q4], behind 4, front 5; 4 raw [q2]; 5 raw [q3]
    lists = [[], [0], [1], [4], [2], [3]]
    starts = [0]
    for lst in lists:
        starts.append(starts[-1] + len(lst))
    return darkbsp.make_result(
        new_vertices=[c for p in pos for c in p], new_vert_src=[i for s in src for i in s],
        new_vert_t=ts, new_vert_subobject=[0] * 4,
        poly_loop_start=[0, 4, 8, 12, 16, 20], loop_vertex=flat, loop_corner=flat,
        poly_source=[0, 1, 1, 1, 2], poly_offset=[0, 37, 74, 111, 148],
        corner_src=[i for s in src for i in s], corner_t=ts,
        node_type=[4, 1, 0, 1, 0, 0], node_offset=[0, 3, 36, 57, 90, 111],
        node_a=[0, 2, -1, 4, -1, -1], node_b=[-1, 3, -1, 5, -1, -1],
        node_plane=[0] * 4 + [1, 0, 0, 0] + [0] * 4 + [0, 0, 1, -0.5] + [0] * 8,
        node_plane_poly=[-1, 0, -1, 2, -1, -1], node_sphere=sphere * 6,
        node_list_start=starts, node_list=[i for lst in lists for i in lst],
        node_before=[0, 1, 1, 0, 1, 1], subobj_node=[0])


def unpack_light(v):
    out = []
    for shift in (22, 12, 2):
        x = (v >> shift) & 0x3FF
        out.append((x - 1024 if x & 0x200 else x) / 256)
    return out


def split_roundtrip():
    ir = split_ir()
    res = {k: getattr(split_result(), k).tolist() for k in bsp_adapter.RESULT_FIELDS}
    data = bsp_encode.encode(ir, res)
    m = binreader.read_bin(data)
    check(binreader.write_bin(m) == data, "split: binreader round trip byte-identical")
    nodes = m["nodes"]
    check([n["type"] for n in nodes] == [4, 1, 0, 1, 0, 0], "split: node types")
    check([n["offset"] for n in nodes] == [0, 3, 36, 57, 90, 111], "split: node offsets")
    by_off = {n["offset"]: i for i, n in enumerate(nodes)}
    check((by_off[nodes[1]["behind"]], by_off[nodes[1]["front"]]) == (2, 3), "split: A children")
    check((by_off[nodes[3]["behind"]], by_off[nodes[3]["front"]]) == (4, 5), "split: C children")
    check((nodes[1]["before"], nodes[1]["after"], nodes[3]["before"], nodes[3]["after"]) == (1, 0, 0, 1),
          "split: before / after counts")
    poly_at = {p["offset"]: i for i, p in enumerate(m["polygons"])}
    refs = [[poly_at[o] for o in n.get("polys", [])] for n in nodes]
    check(refs == [[], [0], [1], [4], [2], [3]], f"split: polygon refs {refs}")
    check(binreader.summary(m)["unreferenced_polygons"] == 0, "split: every polygon referenced")
    check(binreader.tree_depth(m) == 4, "split: tree depth 4")

    # planes: normal index of A / C, d as given
    pa, pc = m["polygons"][0], m["polygons"][4]
    check(nodes[1]["norm"] == pa["norm"] and m["normals"][pa["norm"]] == [1, 0, 0], "split: A normal index")
    check(nodes[3]["norm"] == pc["norm"] and nodes[3]["d"] == -0.5, "split: C normal index, d -0.5")
    b_d = pack("<f", Y)
    check(all(pack("<f", m["polygons"][q]["d"]) == b_d and m["polygons"][q]["norm"] == m["polygons"][1]["norm"]
              for q in (1, 2, 3)), "split: fragments keep B's normal and d bit for bit")

    # positions and UVs per corner, engine winding (reversed)
    f32 = writer._f32
    want_pos = {1: [B[0], (0, Y, -1), (0, Y, 1), B[3]],
                2: [(0, Y, -1), B[1], (3, Y, 0.5), (0, Y, 0.5)],
                3: [(0, Y, 0.5), (3, Y, 0.5), B[2], (0, Y, 1)]}
    want_uv = {1: [(0, 0), (0.25, 0), (0.25, 1), (0, 1)],
               2: [(0.25, 0), (1, 0), (1, 0.75), (0.25, 0.75)],
               3: [(0.25, 0.75), (1, 0.75), (1, 1), (0.25, 1)]}
    for q in (1, 2, 3):
        p = m["polygons"][q]
        got_pos = [tuple(m["vertices"][i]) for i in reversed(p["verts"])]
        check(got_pos == [tuple(f32(c) for c in v) for v in want_pos[q]], f"split: q{q} positions")
        got_uv = [m["uvs"][i] for i in reversed(p["uvs"])]
        err = max(abs(a - b) for g, w in zip(got_uv, want_uv[q]) for a, b in zip(g, w))
        check(err < 1e-6, f"split: q{q} UVs {got_uv} (max error {err:.1e})")
    check(len(m["vertices"]) == 16, "split: 12 input + 4 cut vertices")

    # light normal of the nested cut corner m1 (q2 corner 3): (1, -3, 0) / sqrt(10)
    q2 = m["polygons"][2]
    light = m["lights"][list(reversed(q2["lights"]))[3]]
    got = unpack_light(light[2])
    want = [1 / math.sqrt(10), -3 / math.sqrt(10), 0]
    check(max(abs(a - b) for a, b in zip(got, want)) <= 1 / 256, f"split: nested light normal {got}")

    # mutations the encoder must reject
    for field, value, what in [("poly_offset", [0, 37, 74, 111, 149], "wrong polygon offset"),
                               ("node_offset", [0, 3, 36, 57, 90, 112], "wrong node offset"),
                               ("corner_src", [4, 5, 6, 7, 5, 6, 13, 16], "corner not in topological order"),
                               ("node_plane", [0] * 4 + [0, 1, 0, 0] + [0] * 16, "plane normal mismatch"),
                               ("node_a", [0, -1, -1, 4, -1, -1], "split child -1"),
                               ("poly_source", [0, 1, 1, 1, 9], "polygon source out of range")]:
        try:
            bsp_encode.encode(ir, dict(res, **{field: value}))
            check(False, f"split: rejects {what}")
        except (bsp_encode.EncodeError, ValueError):
            check(True, f"split: rejects {what}")


def child_split_roundtrip():
    """Same polygons, but B and C (and every cut) live in child subobject 1, whose tree is
    split(C) under a call node at the root: cut vertices in a child's range, a normal index
    with n_off > 0, the grouping check, call -> subobj -> split."""
    ir = split_ir()
    root = ir["subobjects"][0]
    child = dict(root, name="child", parent=0, vertices=root["vertices"][4:], normals=root["normals"][4:],
                 polygons=[dict(p, v=[i - 4 for i in p["v"]]) for p in root["polygons"][1:]])
    ir["subobjects"] = [dict(root, vertices=root["vertices"][:4], normals=root["normals"][:4],
                             polygons=root["polygons"][:1]), child]
    r = {k: getattr(split_result(), k).tolist() for k in bsp_adapter.RESULT_FIELDS}
    lists = [[], [0], [], [4], [1, 2], [3]]
    r.update(new_vert_subobject=[1] * 4,
             node_type=[4, 2, 4, 1, 0, 0], node_offset=[0, 3, 28, 31, 64, 87],
             node_a=[0, 2, 1, 4, -1, -1], node_b=[-1, -1, -1, 5, -1, -1],
             node_plane=[0] * 12 + [0, 0, 1, -0.5] + [0] * 8, node_plane_poly=[-1, -1, -1, 2, -1, -1],
             node_list_start=[0, 0, 1, 1, 2, 4, 5], node_list=[i for lst in lists for i in lst],
             node_before=[0, 1, 0, 0, 2, 1], subobj_node=[0, 2])
    data = bsp_encode.encode(ir, r)
    m = binreader.read_bin(data)
    nodes = m["nodes"]
    check([n["type"] for n in nodes] == [4, 2, 4, 1, 0, 0] and nodes[1]["call"] == 28
          and [s["node_start"] for s in m["subobjects"]] == [0, 28], "child: call -> subobj -> split layout")
    pc = m["polygons"][4]
    check(nodes[3]["norm"] == pc["norm"] == 2 and m["normals"][2] == [0, 0, 1], "child: normal index with n_off 1")
    s1 = m["subobjects"][1]
    lo, hi = s1["point_start"], s1["point_start"] + s1["point_num"]
    check((lo, s1["point_num"]) == (4, 12) and all(lo <= v < hi for p in m["polygons"][1:] for v in p["verts"]),
          "child: cut vertices in the child's vertex range")
    got_uv = [m["uvs"][i] for i in reversed(m["polygons"][2]["uvs"])]
    check(got_uv == [[0.25, 0.0], [1.0, 0.0], [1.0, 0.75], [0.25, 0.75]], f"child: q2 UVs {got_uv}")
    try:
        bsp_encode.encode(ir, dict(r, poly_source=[1, 0, 1, 1, 2]))
        check(False, "child: rejects a polygon chunk not grouped by subobject")
    except bsp_encode.EncodeError:
        check(True, "child: rejects a polygon chunk not grouped by subobject")


def material_records():
    """A face whose material has no record is refused (it would name a texture slot that does not
    exist); a model without any material keeps its numbers, byte for byte as before."""
    import copy
    import writer
    with gzip.open(os.path.join(REPO, "tests", "fixtures", "ir", "cube_opaque.none.json.gz"), "rt") as f:
        ir = json.load(f)
    good = writer.build_bin(ir)
    bad = copy.deepcopy(ir)
    bad["subobjects"][0]["polygons"][3]["mat"] = len(ir["materials"])
    try:
        writer.build_bin(bad)
        check(False, "material without a record: refused")
    except ValueError as e:
        check("polygon 3" in str(e) and "no material record" in str(e), f"material without a record: refused ({e})")
    check(writer.build_bin(copy.deepcopy(ir)) == good, "valid input: the same bytes")
    bare = dict(copy.deepcopy(ir), materials=[])
    check(len(writer.build_bin(bare)) > 0, "a model without materials still writes")
    sys.path.insert(0, os.path.join(REPO, "tools", "nonplanar"))
    import merge_report
    import solids
    for model in (solids.cylinder(), solids.barrel()):  # caps use material 1
        cap = merge_report.solid(model)
        check(len(cap["materials"]) == 2 and len(writer.build_bin(cap)) > 0,
              f"tools/nonplanar {model['name']}: a record for the caps' material, writes")


parity()
material_records()
split_roundtrip()
child_split_roundtrip()
print(f"test_encode: {len(failures)} failed")
sys.exit(1 if failures else 0)
