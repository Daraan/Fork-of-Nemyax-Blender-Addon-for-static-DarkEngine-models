"""Structure of the WIP-feature fixtures (tests/fixtures/features*.bin) and the IR transforms.
Stdlib only:

    python tests/wrapper/test_features.py

features.json materials: stone, card (DBL), lamp (bright), ghost (no Principled BSDF,
TRANSP 0.4, ILLUM 0.6); the exporter numbers them by name. features_off is the same scene with the three switches off.
"""

import gzip
import json
import math
import os
import struct
import sys

TESTS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIXTURES = os.path.join(TESTS, "fixtures")
sys.path.insert(0, os.path.join(os.path.dirname(TESTS), "addon", "dark_bin"))
import binreader  # noqa: E402
import writer  # noqa: E402

FAILED = []


def check(ok, what):
    print(f"{'PASS' if ok else 'FAIL'} {what}")
    if not ok:
        FAILED.append(what)


def read(key):
    with open(os.path.join(FIXTURES, key + ".bin"), "rb") as f:
        return binreader.read_bin(f.read())


def light_normal(packed):
    """Inverse of writer.pack_light: 3 x 10-bit two's complement, 8 fraction bits."""
    out = []
    for shift in (22, 12, 2):
        raw = (packed >> shift) & 0x3FF
        out.append((raw - 1024 if raw >= 512 else raw) / 256)
    return out


def has_negative_zero(xyz):
    return any(c == 0.0 and math.copysign(1.0, c) < 0 for c in xyz)


def same_cycle(a, b):
    return len(a) == len(b) and any(a[k:] + a[:k] == b for k in range(len(a)))


def check_features(sorting):
    m, off = read(f"features.{sorting}"), read(f"features_off.{sorting}")
    tag = f"features.{sorting}:"
    mat = {r[0].rstrip(b"\0").decode(): i for i, r in enumerate(m["materials"])}
    CARD, LAMP, GHOST = mat["card"], mat["lamp"], mat["ghost"]
    polys = m["polygons"]
    check(len(polys) == len(off["polygons"]) + 2, f"{tag} 2 double-sided copies "
          f"({len(polys)} vs {len(off['polygons'])} polygons)")
    check(sorted(p["type"] for p in polys if p["mat"] == LAMP) == [3]
          and all(p["type"] == 27 for p in polys if p["mat"] != LAMP), f"{tag} lamp type 3, rest 27")
    check(all(p["type"] == 27 for p in off["polygons"]), f"{tag} off: all types 27")
    f32 = [struct.unpack("<f", struct.pack("<f", x))[0] for x in (0.4, 0.6)]
    check(m["aux"][GHOST][:2] == f32, f"{tag} ghost aux {m['aux'][GHOST][:2]} == TRANSP, ILLUM")
    check(off["aux"][GHOST][:2] == [1.0, 0.0], f"{tag} off: ghost aux {off['aux'][GHOST][:2]}")

    lights = [(lt[1], light_normal(lt[2])) for lt in m["lights"]]
    cards = [p for p in polys if p["mat"] == CARD]
    check(len(cards) == 4, f"{tag} 4 card polygons (2 + 2 copies)")
    pairs = 0
    for a in cards:
        for b in cards:
            if a is b or not same_cycle(a["verts"][::-1], b["verts"]):
                continue
            na, nb = m["normals"][a["norm"]], m["normals"][b["norm"]]
            if na != [-c for c in nb]:
                continue
            la = {lights[i][0]: lights[i][1] for i in a["lights"]}
            lb = {lights[i][0]: lights[i][1] for i in b["lights"]}
            pairs += (b["d"] == -a["d"] and la.keys() == lb.keys()
                      and all(lb[v] == [-c for c in la[v]] for v in la))
    check(pairs == 4, f"{tag} each card has a reversed twin: opposite normal, d and light normals")


def load_ir(key):
    with gzip.open(os.path.join(FIXTURES, "ir", key + ".json.gz"), "rb") as g:
        return json.loads(g.read())


def check_transforms():
    ir = load_ir("features_off.none")
    check(writer.double_sided(ir, [7])[0] is ir, "double_sided: no DBL material, IR unchanged")
    ir = load_ir("features.none")
    copies = [p for s in ir["subobjects"] for p in s["polygons"] if "ln" in p]
    check(len(copies) == 2 and not any(has_negative_zero(p["normal"]) for p in copies),
          "features.none IR: 2 copies (with ln), no -0.0 in their normals")
    p = {"v": [0, 1, 2], "mat": 0, "uv": [[0, 0]] * 3, "normal": [0.0, 0.0, 1.0], "d": 2.5}
    q = dict(p, mat=1)
    sub = {"normals": [[0.0, 0.0, 1.0]] * 3, "polygons": [p, q]}
    out, ids = writer.double_sided({"materials": [{"double_sided": True}, {}], "subobjects": [sub]},
                                   ["a", "b"])
    check(ids == ["a", "a", "b"], f"double_sided: face ids follow the copies ({ids})")
    check(out["subobjects"][0]["polygons"][1]["d"] == -2.5, "double_sided: plane d override negated")

    base = load_ir("nested_glass_boxes.bsp")
    fixed = writer.fix_zero_normals(base)
    normals = binreader.read_bin(writer.build_bin(fixed))["normals"]
    check(not any(has_negative_zero(n) for n in normals) and len(normals) == 6,
          f"fix_zero_normals: nested_glass_boxes.bsp 7 -> {len(normals)} normals, no -0.0")
    check(writer.FIX_ZERO_NORMALS is True, "FIX_ZERO_NORMALS default on (fixture tests pin it off)")


def main():
    for sorting in ("vgs", "none", "bsp"):
        check_features(sorting)
    check_transforms()
    print(f"test_features: {len(FAILED)} failed")
    if FAILED:
        raise SystemExit(1)


main()
