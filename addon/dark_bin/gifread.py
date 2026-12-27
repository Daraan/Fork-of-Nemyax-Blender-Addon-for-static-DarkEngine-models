"""GIF reader, first frame only: Blender cannot read GIF. Written from the GIF89a specification; no bpy.

The files may come from anybody: every problem raises Broken, and no size in the file is trusted."""

import struct

MAX_SIZE = 4096  # pixels per side, as material_files.MAX_SIZE
MAX_BYTES = 64 * 1024 * 1024


class Broken(Exception):
    """The text says why."""


def load(path):
    """(width, height, RGBA bytes, bottom row first as Blender wants it). Raises Broken and OSError."""
    with open(path, "rb") as f:
        data = f.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise Broken("the file is too large")
    return decode(data)


def decode(data):
    try:
        return _decode(data)
    except (IndexError, struct.error) as e:
        raise Broken("the file ends too early") from e


def _sizes(width, height):
    if not (0 < width <= MAX_SIZE and 0 < height <= MAX_SIZE):
        raise Broken(f"its size {width} x {height} is not 1 to {MAX_SIZE} pixels")


def _blocks(data, at):
    """The joined sub-blocks that start at `at`, and where the next part of the file starts."""
    parts = []
    while True:
        n = data[at]
        at += 1
        if not n:
            return b"".join(parts), at
        if at + n > len(data):
            raise Broken("the file ends too early")
        parts.append(data[at:at + n])
        at += n


def _lzw(packed, min_size, count):
    """The first `count` colour indices of the compressed data."""
    if not 2 <= min_size <= 8:
        raise Broken("bad code size")
    clear = 1 << min_size
    start = [bytes([i]) for i in range(clear)] + [b"", b""]  # the two codes: clear and end
    table, size, old = start[:], min_size + 1, b""
    out, bits, have, at, clears = bytearray(), 0, 0, 0, 0
    while len(out) < count:
        while have < size:
            if at >= len(packed):
                raise Broken("the picture data ends too early")
            bits |= packed[at] << have
            have += 8
            at += 1
        code = bits & ((1 << size) - 1)
        bits >>= size
        have -= size
        if code == clear:
            table, size, old = start[:], min_size + 1, b""
            clears += 1
            if clears > count + 1:  # no picture needs so many; a file of them alone would take most of a minute
                raise Broken("bad code in the picture data")
            continue
        if code == clear + 1:
            raise Broken("the picture data ends too early")
        if code < len(table):
            entry = table[code]
        elif code == len(table) and old:
            entry = old + old[:1]
        else:
            raise Broken("bad code in the picture data")
        out += entry
        if old and len(table) < 4096:
            table.append(old + entry[:1])
            if len(table) == 1 << size and size < 12:
                size += 1
        old = entry
    return out[:count]


def _decode(data):
    if data[:6] not in (b"GIF87a", b"GIF89a"):
        raise Broken("it is not a GIF file")
    width, height, flags = struct.unpack_from("<HHB", data, 6)
    at, table, clear_index = 13, b"", None
    if flags & 0x80:
        n = 3 * (2 << (flags & 7))
        table, at = data[at:at + n], at + n
    while data[at] != 0x2C:  # until the first picture
        if data[at] != 0x21:
            raise Broken("there is no picture in it")
        label, first = data[at + 1], data[at + 2]
        if label == 0xF9 and first >= 4 and data[at + 3] & 1:  # graphic control: a transparent colour
            clear_index = data[at + 6]
        _, at = _blocks(data, at + 2)
    left, top, w, h, flags = struct.unpack_from("<HHHHB", data, at + 1)
    at += 10
    if flags & 0x80:
        n = 3 * (2 << (flags & 7))
        table, at = data[at:at + n], at + n
    if not width or not height:
        width, height = left + w, top + h
    _sizes(width, height)
    _sizes(w, h)
    if not table:
        raise Broken("it has no colour table")
    min_size = data[at]
    packed, _ = _blocks(data, at + 1)
    pixels = _lzw(packed, min_size, w * h)

    rows = [y for first, step in ((0, 8), (4, 8), (2, 4), (1, 2)) for y in range(first, h, step)] \
        if flags & 0x40 else range(h)  # interlaced
    table = table.ljust(768, b"\0")[:768]
    channels = [table[c::3] for c in range(3)] + [bytes(0 if i == clear_index else 255 for i in range(256))]
    rgba = bytearray(4 * width * height)  # outside the picture: transparent
    for i, y in enumerate(rows):
        y += top
        if y >= height or left >= width:
            continue
        line = bytes(pixels[i * w:(i + 1) * w][:width - left])
        start = 4 * ((height - 1 - y) * width + left)
        for c, lookup in enumerate(channels):
            rgba[start + c:start + 4 * len(line):4] = line.translate(lookup)
    return width, height, bytes(rgba)
