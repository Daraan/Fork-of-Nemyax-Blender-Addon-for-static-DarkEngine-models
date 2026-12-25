"""binreader -> IR -> writer, without Blender (stdlib only):

    python tests/test_bin_to_ir.py

Every fixture goes through bin_to_ir.to_ir and writer.build_bin. The new file must hold the same
polygons (corners, UVs, light normals, plane, type, material), joints, vhots and header values.
Also: short BSP.exe header, colour materials, unlit faces, layers and pairs of double-sided faces,
and damaged files, which must all end in BinFormatError.
"""

import glob
import os
import random
import struct
import sys

TESTS = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(TESTS), "addon", "dark_bin"))
import bin_to_ir  # noqa: E402
import binreader  # noqa: E402
import unsplit  # noqa: E402
import writer  # noqa: E402

failures = []


def check(cond, msg):
    if not cond:
        print("FAIL " + msg)
        failures.append(msg)


def read(name):
    with open(os.path.join(TESTS, "fixtures", name + ".bin"), "rb") as f:
        return f.read()


def content(m):
    """What a .bin says, independent of index numbers and tree."""
    names = {r[2]: bin_to_ir.text(r[0]) for r in m["materials"]}
    out = {}
    for s, idx in zip(m["subobjects"], bin_to_ir.subobject_polygons(m)[0]):
        polys = sorted(
            (names[p["data"]], p["type"], m["normals"][p["norm"]], p["d"],
             [(m["vertices"][v], m["uvs"][u], m["lights"][l][2])
              for v, u, l in zip(p["verts"], p["uvs"], p["lights"])])
            for p in (m["polygons"][i] for i in idx))
        vhots = m["vhots"][s["vhot_start"]:s["vhot_start"] + s["vhot_num"]]
        out[s["name"]] = (polys, vhots, s["type"], s["parm"], s["min"], s["max"], s["xform"])
    h = m["header"]
    return out, h["bbox_min"], h["bbox_max"], h.get("mat_flags"), sorted(m["aux"])


def test_fixtures():
    paths = sorted(glob.glob(os.path.join(TESTS, "fixtures", "*.bin")))
    same_bytes = 0
    for path in paths:
        name = os.path.basename(path)[:-4]
        data = read(name)
        m = binreader.read_bin(data)
        new = writer.build_bin(bin_to_ir.to_ir(m))
        same_bytes += new == data
        a, b = content(m), content(binreader.read_bin(new))
        check(a[0].keys() == b[0].keys(), f"{name}: subobject names")
        for sub in a[0].keys() & b[0].keys():
            for part, x, y in zip(("polygons", "vhots", "type", "joint", "min", "max", "matrix"),
                                  a[0][sub], b[0][sub]):
                check(x == y, f"{name} {sub}: {part}")
        check(a[1:] == b[1:], f"{name}: header or aux values")
    check(len(paths) > 40, "fixtures found")
    print(f"fixtures: {len(paths)}, of which {same_bytes} are byte-identical after the round trip")


def test_materials():
    m = binreader.read_bin(read("features.none"))
    ir = bin_to_ir.to_ir(m)
    check(any(x.get("bright") for x in ir["materials"]), "features: unlit polygons give a bright material")
    # the header switch off: the stored alpha does not count
    glass = binreader.read_bin(read("nested_glass_boxes.none"))
    check(any(x["transparent"] for x in bin_to_ir.to_ir(glass)["materials"]), "glass is transparent")
    glass["header"]["mat_flags"] = 0
    check(all(x["alpha"] == 1.0 for x in bin_to_ir.to_ir(glass)["materials"]), "alpha switch off")
    # colour material, and a solid polygon as in fan-mission files
    m = binreader.read_bin(read("cube_opaque.none"))
    m["materials"][0][1], m["materials"][0][3] = 1, 0x0000FE95
    p = m["polygons"][0]
    p["type"] = 0x59
    del p["uvs"]
    ir = bin_to_ir.to_ir(m)
    check([round(c * 255) for c in ir["materials"][0]["color"]] == [0x95, 0xFE, 0], "colour R, G, B")
    check(sum("untextured" in q for q in ir["subobjects"][0]["polygons"]) == 1, "untextured polygon")
    p["data"] = 77  # no such material
    check(any(x["name"] == "color77" for x in bin_to_ir.to_ir(m)["materials"]), "unknown slot")
    p["type"], p["data"] = 0x39, 0  # palette colour 0, not material 0
    check(any(x["name"] == "color0" for x in bin_to_ir.to_ir(m)["materials"]), "palette colour is no material slot")
    # one texture with lit and unlit faces: two materials in the IR, one slot in the file
    m = binreader.read_bin(read("cube_opaque.none"))
    m["polygons"][0]["type"] &= ~0x18
    ir = bin_to_ir.to_ir(m)
    new = binreader.read_bin(writer.build_bin(ir))
    check(len(ir["materials"]) == len(m["materials"]) + 1 and content(new)[0] == content(m)[0]
          and new["materials"] == m["materials"] and new["aux"] == m["aux"], "lit and unlit share the material slot")


def test_short_header():
    """BSP.exe ends the v4 header after amat_size (122 bytes)."""
    data = read("nested_glass_boxes.none")
    h = binreader.read_bin(data)["header"]
    offs = list(struct.unpack_from("<9I", data, 70))
    short = bytearray(data[:122] + data[132:])
    struct.pack_into("<9I", short, 70, *(o - 10 for o in offs))
    struct.pack_into("<I", short, 106, h["mod_size"] - 10)
    struct.pack_into("<I", short, 114, h["amat_off"] - 10)
    m = binreader.read_bin(bytes(short))
    check(binreader.write_bin(m) == bytes(short), "short header: round trip")
    check(m["header"]["mat_flags"] == h["mat_flags"] and len(m["aux"]) == len(m["materials"]),
          "short header: flags and aux table")


def box(at=0):
    """A cube's six faces, front and back copies mixed on purpose."""
    front = [[0, 3, 2, 1], [4, 5, 6, 7], [0, 1, 5, 4], [1, 2, 6, 5], [2, 3, 7, 6], [3, 0, 4, 7]]
    polys = []
    for i, v in enumerate(front):
        pair = [{"v": v, "mat": 0, "front": True}, {"v": v[::-1], "mat": 0, "front": False}]
        polys += pair if i % 2 else pair[::-1]
    return polys


def test_double_sided():
    polys = box()
    lay = bin_to_ir.layers(polys)
    check({(p["front"], k) for p, k in zip(polys, lay)} in ({(True, 0), (False, 1)}, {(True, 1), (False, 0)}),
          "each side of a double-sided box is one layer")
    check(bin_to_ir.layers(polys[:1]) == [0], "single face")
    ir = {"materials": [{}], "subobjects": [{"polygons": box()}]}
    check(bin_to_ir.pairs_to_double_sided(ir) == 6 and ir["materials"][0] == {"double_sided": True}
          and len({p["front"] for p in ir["subobjects"][0]["polygons"]}) == 1, "pairs to DBL")
    ir = {"materials": [{}], "subobjects": [{"polygons": box()[:-1]}]}
    check(bin_to_ir.pairs_to_double_sided(ir) == 0 and ir["materials"] == [{}], "one face without a back: no DBL")
    # a pair beside three faces on the same corners: neither of its faces is on layer 0
    polys = [{"v": v, "mat": 0} for v in ([0, 1, 5, 4], [1, 2, 6, 5], [1, 2, 6, 5], [5, 6, 2, 1])]
    polys += [{"v": v, "mat": 1} for v in ([2, 3, 7, 6], [6, 7, 3, 2])]
    ir = {"materials": [{}, {}], "subobjects": [{"polygons": polys}]}
    check(0 not in bin_to_ir.layers(polys)[4:], "pair without a face on layer 0")
    check(bin_to_ir.pairs_to_double_sided(ir) == 1
          and [p["mat"] for p in ir["subobjects"][0]["polygons"]].count(1) == 1, "one face of the pair stays")
    uv = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]
    for back, n in ((uv[::-1], 1), ([[1.0 - u, w] for u, w in uv[::-1]], 0)):
        polys = [{"v": [0, 1, 2, 3], "uv": uv, "mat": 0}, {"v": [3, 2, 1, 0], "uv": back, "mat": 0}]
        ir = {"materials": [{}], "subobjects": [{"polygons": polys}]}
        check(bin_to_ir.pairs_to_double_sided(ir) == n, f"back with {'the same' if n else 'another'} UV: {n} removed")


def test_damaged():
    data = read("subobjects.none")
    rng, ends = random.Random(1), {}
    for k in range(600):
        bad = bytearray(data)
        if k % 3 == 0:
            bad = bad[:rng.randrange(len(bad))]
        else:
            for _ in range(rng.randrange(1, 6)):
                bad[rng.randrange(4, len(bad))] = rng.randrange(256)
        try:
            m = binreader.read_bin(bytes(bad))
            bin_to_ir.to_ir(m, unsplit.undo_cuts(m)[0])
            end = "read"
        except (binreader.BinFormatError, struct.error):
            end = "refused"
        except Exception as e:  # anything else would be a traceback for the user
            end = type(e).__name__
            check(False, f"damaged file {k}: {end}: {e}")
        ends[end] = ends.get(end, 0) + 1
    print("damaged files:", ends)


for test in (test_fixtures, test_materials, test_short_header, test_double_sided, test_damaged):
    test()
print(f"test_bin_to_ir: {len(failures)} failed")
sys.exit(bool(failures))
