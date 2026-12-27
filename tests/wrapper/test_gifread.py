"""dark_bin.gifread without Blender: python tests/wrapper/test_gifread.py"""

import os
import random
import struct
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "addon", "dark_bin"))
import gifread  # noqa: E402

COLOURS = [(10, 20, 30), (200, 0, 0), (0, 200, 0), (0, 0, 200)]


def lzw(pixels, min_size=2):
    """A clear code before every second pixel, so the code size never grows: the simplest valid stream."""
    clear, size = 1 << min_size, min_size + 1
    codes = []
    for i, p in enumerate(pixels):
        if i % 2 == 0:
            codes.append(clear)
        codes.append(p)
    codes.append(clear + 1)
    n = bits = 0
    for c in codes:
        bits |= c << n
        n += size
    return bits.to_bytes((n + 7) // 8, "little")


def lzw_full(pixels, min_size=8):
    """As real encoders write it: a growing table and code size, a clear code when the table is full."""
    clear = 1 << min_size
    out = [0, 0]  # bits, their count

    def put(code, size):
        out[0] |= code << out[1]
        out[1] += size

    table, size, run = {}, min_size + 1, b""
    put(clear, size)
    for p in pixels:
        nxt = run + bytes([p])
        if len(nxt) == 1 or nxt in table:
            run = nxt
            continue
        put(table[run] if len(run) > 1 else run[0], size)
        table[nxt] = clear + 2 + len(table)
        if table[nxt] == 1 << size and size < 12:
            size += 1
        if len(table) + clear + 2 == 4096:
            put(clear, size)
            table, size = {}, min_size + 1
        run = bytes([p])
    put(table[run] if len(run) > 1 else run[0], size)
    put(clear + 1, size)
    return out[0].to_bytes((out[1] + 7) // 8, "little")


def gif(w, h, pixels, flags=0, transparent=None, screen=None, left=0, top=0, data=None):
    sw, sh = screen or (w, h)
    out = b"GIF89a" + struct.pack("<HHBBB", sw, sh, 0x81, 0, 0) + bytes(c for rgb in COLOURS for c in rgb)
    if transparent is not None:
        out += b"\x21\xf9\x04\x01\x00\x00" + bytes([transparent]) + b"\x00"
    data = lzw(pixels) if data is None else data
    blocks = b"".join(bytes([len(data[i:i + 255])]) + data[i:i + 255] for i in range(0, len(data), 255))
    return out + b"\x2c" + struct.pack("<HHHHB", left, top, w, h, flags) + b"\x02" + blocks + b"\x00\x3b"


def rows(result):
    """Colour indices (None: transparent), top row first."""
    w, h, rgba = result
    px = [None if not rgba[i + 3] else COLOURS.index(tuple(rgba[i:i + 3])) for i in range(0, len(rgba), 4)]
    return [px[y * w:(y + 1) * w] for y in reversed(range(h))]


def broken(data):
    try:
        gifread.decode(data)
    except gifread.Broken as e:
        return str(e)
    return None


FAILS = []


def check(ok, what):
    print(("PASS " if ok else "FAIL ") + what)
    if not ok:
        FAILS.append(what)


check(rows(gifread.decode(gif(3, 2, [0, 1, 2, 3, 0, 1]))) == [[0, 1, 2], [3, 0, 1]], "pixels, top row first")
check(rows(gifread.decode(gif(2, 2, [0, 1, 2, 3], transparent=2))) == [[0, 1], [None, 3]], "transparent colour")
check(rows(gifread.decode(gif(1, 4, [0, 1, 2, 3], flags=0x40))) == [[0], [2], [1], [3]], "interlaced")
check(rows(gifread.decode(gif(1, 1, [1], screen=(2, 2), left=1, top=1))) == [[None, None], [None, 1]],
      "a frame smaller than the screen")
good = gif(3, 2, [0, 1, 2, 3, 0, 1])
check(broken(b"") and broken(b"GIF89a") and broken(b"no picture"), "not a GIF")
check("5000 x 5000" in (broken(gif(5000, 5000, [0])) or ""), "too large: refused before it is read")
check("0 x 1" in (broken(gif(0, 1, [0], screen=(1, 1))) or ""), "an empty frame")
check(broken(gif(3, 2, [0, 1])) == "the picture data ends too early", "too few pixels")
check(broken(gif(1, 1, [], data=b"\xff" * 8)) == "bad code in the picture data", "a code that is not in the table")
check(broken(gif(1, 1, [], data=b"\x24\x49\x92" * 300)) == "bad code in the picture data", "nothing but clear codes: given up")
random.seed(0)
noise = bytes(random.randrange(4) for _ in range(300 * 200))  # fills the table several times
big = b"GIF89a" + struct.pack("<HHBBB", 300, 200, 0x81, 0, 0) + bytes(c for rgb in COLOURS for c in rgb)
data = lzw_full(noise, 2)
big += (b"\x2c" + struct.pack("<HHHHB", 0, 0, 300, 200, 0) + b"\x02"
        + b"".join(bytes([len(data[i:i + 255])]) + data[i:i + 255] for i in range(0, len(data), 255)) + b"\x00\x3b")
check([c for row in rows(gifread.decode(big)) for c in row] == list(noise), "growing code size and full table")
if len(sys.argv) > 1:
    with open(sys.argv[1], "wb") as f:
        f.write(big)
# every cut and many random changes: only Broken may come out
try:
    for n in range(len(good) - 2):
        assert broken(good[:n]), n
    random.seed(1)
    for _ in range(20000):
        data = bytearray(good)
        for _ in range(random.randint(1, 6)):
            data[random.randrange(6, len(data))] = random.randrange(256)
        if data[6:10].count(0) >= 2:  # keep it small: huge sizes are refused anyway
            broken(bytes(data))
    check(True, "cut and changed files: only Broken")
except Exception as e:  # noqa: BLE001
    check(False, f"cut and changed files: {type(e).__name__}: {e}")
print(f"{len(FAILS)} failed")
sys.exit(1 if FAILS else 0)
