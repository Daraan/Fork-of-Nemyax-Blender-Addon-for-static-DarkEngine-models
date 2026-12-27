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

    def same(a, b):
        return a is not None and b is not None and a[1] == b[1]

    def differ(a, b):
        return a is not None and b is not None and a[1] != b[1]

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

    half = "shader diffuse 0.5 0\n"
    direct = shot("direct", variant("direct", {"oak.mtl": half}, drop=("iron", "rune")))
    included = shot("include", variant("include", {"oak.mtl": "include other.mtl\n", "other.mtl": half}, drop=("iron", "rune")))
    check("include reads the other file", same(direct, included))
    skipped = shot("ifndef", variant("ifndef", {"oak.mtl": f".ifndef HWTL\n{half}.endif\n"}, drop=("iron", "rune")))
    check(".ifndef HWTL is skipped", same(plain, skipped))

    broken = {
        "binary": bytes(range(256)) * 64,
        "huge": b"#x\n" * 700_000,
        "loop": "include oak.mtl\n",
        "layers": "render_pass\n{\n texture x\n}\nenv_map 0.3 1 x\n",
    }
    for name, content in broken.items():
        check(f"{name} .mtl: no crash, the standard picture", same(plain, shot(name, variant(name, {"oak.mtl": content}, drop=("iron", "rune")))))

    print(f"{len(failed)} failed")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
