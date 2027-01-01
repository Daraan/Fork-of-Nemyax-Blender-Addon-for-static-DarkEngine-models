"""Functional check of viewer2 --hwtl: renders docs/guide/examples/chest (and variants of its .mtl files) with
--shot and compares the pictures. Prints PASS/FAIL per check, exit code 1 on a failure. Python 3, standard
library only. --out gets the scratch folders and pictures.

Usage: python tools/viewer2/scripts/hwtl_check.py --viewer2 PATH/viewer2.exe --out DIR
"""
import argparse
import shutil
import struct
import subprocess
import zlib
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

CHEST = Path(__file__).resolve().parents[3] / "docs/guide/examples/chest"


def read_png(path):
    """(width, rows of RGB(A) bytes, bytes per pixel) of an 8-bit RGB/RGBA PNG, which is what --shot writes."""
    data, at, idat = path.read_bytes(), 8, b""
    while at < len(data):
        size, kind = struct.unpack(">I4s", data[at:at + 8])
        chunk = data[at + 8:at + 8 + size]
        at += 12 + size
        if kind == b"IHDR":
            width, height, depth, colour = struct.unpack(">IIBB", chunk[:10])
            assert depth == 8 and colour in (2, 6), "unexpected PNG format"
        elif kind == b"IDAT":
            idat += chunk
    step = 3 if colour == 2 else 4
    raw, stride, rows = zlib.decompress(idat), width * step, []
    prev = bytearray(stride)
    for y in range(height):
        start = y * (stride + 1)
        kind, line = raw[start], bytearray(raw[start + 1:start + 1 + stride])
        for x in range(stride):
            a = line[x - step] if x >= step else 0
            b, c = prev[x], prev[x - step] if x >= step else 0
            if kind == 1:
                line[x] = (line[x] + a) & 255
            elif kind == 2:
                line[x] = (line[x] + b) & 255
            elif kind == 3:
                line[x] = (line[x] + (a + b) // 2) & 255
            elif kind == 4:
                p = a + b - c
                pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
                line[x] = (line[x] + (a if pa <= pb and pa <= pc else b if pb <= pc else c)) & 255
        rows.append(line)
        prev = line
    return width, rows, step


SIDES = {"X+": (200, 40, 40), "X-": (40, 200, 40), "Y+": (40, 40, 200), "Y-": (200, 200, 40), "Z+": (200, 40, 200), "Z-": (40, 200, 200)}


def cube_dds(colours, size=16):
    """An uncompressed cube map as DirectX 9 has it: one plain colour per side."""
    head = struct.pack("<7I44x", 124, 0x100F, size, size, size * 4, 0, 0)
    pixels = struct.pack("<2I4s5I", 32, 0x41, b"", 32, 0xFF0000, 0xFF00, 0xFF, 0xFF000000)
    caps = struct.pack("<4I4x", 0x1008, 0xFE00, 0, 0)
    return b"DDS " + head + pixels + caps + b"".join(bytes((b, g, r, 255)) * size * size for r, g, b in colours)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--viewer2", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()
    exe, out = args.viewer2.resolve(), args.out.resolve() / "hwtl_check"
    out.mkdir(parents=True, exist_ok=True)
    mtl = {n: (CHEST / "txt16" / f"{n}.mtl").read_text() for n in ("oak", "iron", "rune")}
    failed = []

    def variant(name, files=None, drop=()):
        folder = out / name
        shutil.rmtree(folder, ignore_errors=True)
        shutil.copytree(CHEST / "txt16", folder / "txt16")
        shutil.copy(CHEST / "chest.bin", folder)
        for n in drop:
            (folder / "txt16" / f"{n}.mtl").unlink()
        for file, content in (files or {}).items():
            (folder / "txt16" / file).write_bytes(content if isinstance(content, bytes) else content.encode())
        return folder / "chest.bin"

    def shot(name, model, *more, hwtl=True, heading=270):
        png = out / f"{name}.png"
        png.unlink(missing_ok=True)
        cmd = [exe, "--size", "640x480", "--heading", str(heading), "--pitch", "0", *more, "--shot", png, model]
        if hwtl:
            cmd.insert(1, "--hwtl")
        try:
            run = subprocess.run(cmd, capture_output=True, timeout=60)
        except subprocess.TimeoutExpired:
            return None
        return read_png(png) if run.returncode == 0 and png.exists() else None

    def check(name, ok):
        print("PASS" if ok else "FAIL", name, flush=True)
        if not ok:
            failed.append(name)

    def rounding(a, b):
        """The pictures are the same but for rounding: the same command gives a few pixels of one row one step
        off in some runs (GeForce GTX 980, 2026-12-31: 4 of 12 runs, at most 12 pixels)."""
        if a[1] == b[1]:
            return True
        if a[0] != b[0] or len(a[1]) != len(b[1]):
            return False
        off = [abs(p - q) for ra, rb in zip(a[1], b[1]) if ra != rb for p, q in zip(ra, rb) if p != q]
        return len(off) <= 64 and max(off) <= 2

    def same(a, b):
        return a is not None and b is not None and rounding(a, b)

    def differ(a, b):
        return a is not None and b is not None and not rounding(a, b)

    def brightness(pic, x0, y0, x1, y1):
        _, rows, step = pic
        values = [sum(rows[y][x * step:x * step + 3]) / 3 for y in range(y0, y1) for x in range(x0, x1)]
        return sum(values) / len(values)

    every = ("oak", "iron", "rune")
    chest, bare = variant("chest"), variant("bare", drop=every)
    plain = shot("plain", bare, hwtl=False)
    check("off: .mtl files do not change the picture", same(plain, shot("off", chest, hwtl=False)))
    check("on without any .mtl: the standard picture", same(plain, shot("on_bare", bare)))
    on = shot("on", chest)
    check("on with the chest's .mtl files: differs", differ(plain, on))

    mapped = {"oak": "shader map normal obj/txt16/oak_n", "iron": "shader map normal obj/txt16/iron_n"}
    zero = variant("zero", {f"{n}.mtl": mtl[n].replace("shader normal 1", "shader normal 0") for n in mapped})
    gone = variant("gone", {f"{n}.mtl": mtl[n].replace(line, "") for n, line in mapped.items()})
    flat = shot("strength0", zero)
    check("normal strength 0 = no normal map", same(flat, shot("nomap", gone)))
    check("normal strength 1 differs from 0", differ(flat, on))

    def highlight_x(pic):
        """Mean x of the brightest pixels of one iron stud."""
        if pic is None:
            return None
        _, rows, step = pic
        points = sorted(((sum(rows[y][x * step:x * step + 3]), x) for y in range(105, 187) for x in range(150, 192)), reverse=True)
        return sum(x for _, x in points[:150]) / 150

    zoom = ("--zoom", "4", "--move", "0,0.55,0")
    left = highlight_x(shot("light_left", chest, *zoom, "--light", "135,0"))
    right = highlight_x(shot("light_right", chest, *zoom, "--light", "225,0"))
    check("the light's side flips the bright side of a stud", left is not None and right is not None and left + 5 < right)

    # the .bin material of the rune glows by itself, so the .mtl's part is what it adds on top
    dark = ("--light", "0,0", "--diffuse", "1")
    glow = shot("glow", chest, *dark)
    off = shot("glow_off", variant("noglow", {"rune.mtl": mtl["rune"].replace("shader illumination 1 1", "shader illumination 0 0")}), *dark)
    rune, oak = (284, 254, 356, 326), (225, 200, 260, 330)
    ok = glow is not None and off is not None
    check("no diffuse, unlit side: rune glows, oak is black", ok and brightness(glow, *rune) > 40 and brightness(glow, *oak) < 2)
    check("shader illumination adds to the glow", ok and brightness(glow, *rune) > brightness(off, *rune) + 5)

    def tiled(factor):
        return shot(f"tile{factor}", variant(f"tile{factor}", {"oak.mtl": f"shader diffuse 1 1\ntile_factor {factor}\n"}), heading=90)

    check("tile_factor -2 = 0.5", same(tiled("-2"), tiled("0.5")))
    check("tile_factor 2 differs from 1", differ(tiled("2"), tiled("1")))
    # NewDark: -2 repeats the picture, 2 magnifies it. More repeats, more changes of brightness from pixel to pixel
    detail = [sum(abs(a - b) for row in rows for a, b in zip(row, row[step:])) for _, rows, step in map(tiled, ("-2", "1", "2"))]
    check("tile_factor -2 repeats, 2 magnifies", detail[0] > detail[1] > detail[2])

    half = "shader diffuse 0.5 0\n"
    direct = shot("direct", variant("direct", {"oak.mtl": half}, drop=("iron", "rune")))
    included = shot("include", variant("include", {"oak.mtl": "include other.mtl\n", "other.mtl": half}, drop=("iron", "rune")))
    check("include reads the other file", same(direct, included))
    skipped = shot("ifndef", variant("ifndef", {"oak.mtl": f".ifndef HWTL\n{half}.endif\n"}, drop=("iron", "rune")))
    check(".ifndef HWTL is skipped", same(plain, skipped))

    # reflections: a cube map with a colour per side; at heading 270 the oak front faces the camera
    def mirror(name, lines, env=None, more=()):
        model = variant(name, {"oak.mtl": lines}, drop=("iron", "rune"))
        for file, data in (env or {}).items():
            (model.parent / file).parent.mkdir(parents=True, exist_ok=True)
            (model.parent / file).write_bytes(data)
        return shot(name, model, "--channel", "reflection", *more)

    def colour(pic):
        """The most common colour that is not the background: that of the oak front, if it mirrors one colour."""
        if pic is None:
            return None
        width, rows, step = pic
        count = Counter(bytes(row[x:x + 3]) for row in rows for x in range(0, width * step, step))
        return next(tuple(c) for c, _ in count.most_common() if tuple(c) != (187, 205, 203))

    cube, other = cube_dds(list(SIDES.values())), out / "other.dds"
    other.write_bytes(cube_dds([(9, 99, 199)] * 6))
    shader = "shader environment 1 0 0 0\n"
    named = shader + "shader map environment tex/envmaps/room\n"
    room, given = {"tex/envmaps/room.dds": cube}, ("--env", str(other))
    shots = {
        "cube": (named, room), "tilted": (named, room, ("--bank", "-45")),
        "layer": ("env_map 1 1 tex/envmaps/room\n", room), "layer_half": ("env_map 0.5 1 tex/envmaps/room\n", room),
        "found": (shader, room), "sky": (shader,), "two": (shader, {**room, "tex/envmaps/other.dds": cube}),
        "env": (shader, room, given), "env_named": (named, room, given),
        "env_mission": (named + "shader use_location_envtex\n", room, given), "flat2d": ("env_map 1 1 oak\n",),
        "incidence": ("shader environment 1 0 1 0\n", room), "blur": ("shader environment 1 0 0 1\n", room, ("--bank", "20")),
        "noblur": (shader, room, ("--bank", "20")), "broken_cube": (shader, {"tex/envmaps/room.dds": cube[:300]}),
    }
    with ThreadPoolExecutor(4) as pool:
        pics = dict(zip(shots, pool.map(lambda n: mirror(f"mirror_{n}", *shots[n]), shots)))
    seen = {n: colour(p) for n, p in pics.items()}
    check("cube map: a surface facing the camera mirrors what is behind the camera (Z-)", seen["cube"] == SIDES["Z-"])
    # an edge towards the camera: the oak above it looks up, the oak below it down
    pixel = lambda pic, x, y: tuple(pic[1][y][x * pic[2]:x * pic[2] + 3]) if pic else None
    check("cube map: faces looking up mirror the sky (Y+), looking down the floor (Y-)",
          (pixel(pics["tilted"], 230, 200), pixel(pics["tilted"], 230, 300)) == (SIDES["Y+"], SIDES["Y-"]))
    check("env_map: the same on a flat face, facets on a smooth one", seen["cube"] == seen["layer"] and differ(pics["cube"], pics["layer"]))
    check("env_map 0.5 is half as strong", seen["layer_half"] is not None and all(abs(h - c / 2) < 2 for h, c in zip(seen["layer_half"], SIDES["Z-"])))
    check("the only picture in tex/envmaps is found", same(pics["cube"], pics["found"]))
    check("of two pictures none is taken: the plain sky", same(pics["sky"], pics["two"]) and differ(pics["sky"], pics["cube"]))
    check("--env goes before the one found", seen["env"] == (9, 99, 199))
    check("--env does not go before the one named", same(pics["env_named"], pics["cube"]))
    check("--env goes first with use_location_envtex", same(pics["env_mission"], pics["env"]))
    check("a 2D picture is drawn too", differ(pics["flat2d"], pics["sky"]) and differ(pics["flat2d"], pics["incidence"]))
    # a flat picture that gets redder to the right and greener downwards: on the oak front redder is up, greener is right
    row = b"\0" + bytes(b for x in range(256) for b in (x, 0, 0))
    ramp = b"".join(row[:1] + bytes(v if k % 3 != 1 else y for k, v in enumerate(row[1:])) for y in range(256))
    chunk = lambda kind, data: struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", 256, 256, 8, 2, 0, 0, 0)) + chunk(b"IDAT", zlib.compress(ramp)) + chunk(b"IEND", b"")
    laid = mirror("mirror_ramp", "env_map 1 1 tex/envmaps/ramp\n", {"tex/envmaps/ramp.png": png})
    up, down, left, right = (pixel(laid, *at) for at in ((240, 220), (240, 360), (130, 300), (510, 300)))
    check("a 2D picture lies as in NewDark", laid and up[0] > down[0] + 20 and right[1] > left[1] + 20 and abs(up[1] - down[1]) < 6 and abs(left[0] - right[0]) < 6)
    check("incidence 1: next to nothing from the front", differ(pics["incidence"], pics["found"]) and max(seen["incidence"]) < 40)
    check("blur mixes the sides", differ(pics["blur"], pics["noblur"]))
    check("a broken cube map: the plain sky", same(pics["sky"], pics["broken_cube"]))

    # alpha of dds pictures, as seen in NewDark 1.27; the .mtl lines count with --hwtl and without
    def picture(four, block):
        head = struct.pack("<4s7I44x2I4s5I5I", b"DDS ", 124, 0x81007, 4, 4, len(block), 0, 0, 32, 4, four, 0, 0, 0, 0, 0, 0x1000, 0, 0, 0, 0)
        return head + block

    def alpha(name, dds, line, *more, hwtl=False):
        model = variant(name, {"oak.dds": dds, "oak.mtl": line}, drop=("iron", "rune"))
        return shot(name, model, "--back", "200,60,200", "--fullbright", *more, hwtl=hwtl)

    dxt1 = picture(b"DXT1", struct.pack("<HHI", 0, 0, 0xFFFFFFFF))  # nothing but holes, black below them
    soft = picture(b"DXT3", struct.pack("<QHHI", 0xF8, 0x07E0, 0x07E0, 0))  # holes, one pixel solid, one half
    front = (105, 230, 155, 360)  # oak only
    solid, keyed = alpha("dxt1", dxt1, ""), alpha("dxt1_key", dxt1, "force_alpha_key\n")
    check("DXT1: the holes are solid", solid is not None and brightness(solid, *front) < 2)
    check("DXT1: the same with --hwtl", same(solid, alpha("dxt1_hwtl", dxt1, "", hwtl=True)))
    check("DXT1 with force_alpha_key: holes", keyed is not None and brightness(keyed, *front) > 20)
    check("DXT1 with force_full_alpha: holes", differ(solid, alpha("dxt1_full", dxt1, "force_full_alpha\n")))
    order = {n: alpha(n, soft, line, "--depth", "--no-cull", *more) for n, line, more in (
        ("soft", "", ()), ("soft_rev", "", ("--reverse",)), ("key", "force_alpha_key\n", ()), ("key_rev", "force_alpha_key\n", ("--reverse",)),
        ("both", "force_alpha_key\nforce_full_alpha\n", ()))}
    def changed(a, b):
        step = a[2]
        return sum(p[i:i + 3] != q[i:i + 3] for p, q in zip(a[1], b[1]) for i in range(0, len(p), step))

    check("soft picture, depth buffer: the order shows", all(order.values()) and changed(order["soft"], order["soft_rev"]) > 10000)
    # not 0: a few back faces of the iron lie in the plane of the oak
    check("the same with force_alpha_key: it does not", all(order.values()) and changed(order["key"], order["key_rev"]) < 1000)
    check("with force_full_alpha as well: soft again", same(order["soft"], order["both"]))

    broken = {
        "binary": bytes(range(256)) * 64,
        "huge": b"#x\n" * 700_000,
        "loop": "include oak.mtl\n",
        "layers": "render_pass\n{\n texture x\n}\nillum_map 0.3 x\n",
    }
    for name, content in broken.items():
        check(f"{name} .mtl: no crash, the standard picture", same(plain, shot(name, variant(name, {"oak.mtl": content}, drop=("iron", "rune")))))

    print(f"{len(failed)} failed")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
