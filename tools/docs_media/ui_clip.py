"""Frames for a clip from ui_capture.py's pictures: a drawn pointer, clicks and a caption line.

    blender -b --factory-startup --python-exit-code 1 --python tools/docs_media/ui_clip.py -- \
        SHOTS_DIR/SCENARIO_timeline.json FRAMES_DIR [FPS]

A Blender screenshot has no pointer, so it is painted in. encode_clip.py makes the MP4.
"""
import json
import os
import re
import sys

import blf
import imbuf
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from simulate import pixels, write_png  # noqa: E402

BAR = 40


def pointer(img, x, y, pressed):
    """A white arrow with a dark rim, and a ring while pressed."""
    yy, xx = np.mgrid[:img.shape[0], :img.shape[1]]
    dx, dy = xx - x, yy - y
    if pressed:
        ring = np.abs(np.hypot(dx, dy) - 15) < 2.5
        img[ring] = (255, 190, 40)
    for grow, colour in ((2, (20, 20, 20)), (0, (255, 255, 255))):
        img[(dx >= -grow) & (dy >= dx - grow * 0.5) & (dy <= 24 - 0.55 * dx + grow) & (dx <= 15 + grow)] = colour


def main():
    path, out, *rest = sys.argv[sys.argv.index("--") + 1:]
    fps = int(rest[0]) if rest else 10
    os.makedirs(out, exist_ok=True)
    for name in os.listdir(out):  # encode_clip.py takes every PNG: none may stay from a longer clip
        if re.fullmatch(r"\d{4,}\.png", name):
            os.remove(os.path.join(out, name))
    with open(path, encoding="utf-8") as f:
        timeline = json.load(f)
    at, count = np.array([640.0, 400.0]), 0
    for step in timeline:
        base = pixels(os.path.join(os.path.dirname(path), step["image"]))
        base = np.concatenate([base, np.full((BAR, base.shape[1], 3), 24.0)])
        target = np.array(step["cursor"], dtype=float)
        still, move, press = int(step["hold"] * fps), max(1, int(0.6 * fps)), 3 if step["click"] else 0
        if step.get("live"):  # one of a row of pictures: only as long as it lasted
            still, move = max(0, round(step["hold"] * fps) - 1), 1
        for i in range(still + move + press):
            t = min(max((i - still + 1) / move, 0), 1)
            img = base.copy()
            pointer(img, *(at + (target - at) * t * t * (3 - 2 * t)), i >= still + move)
            name = os.path.join(out, f"{count:04d}.png")
            write_png(name, img)
            buf = imbuf.load(name)
            blf.size(0, 19)
            blf.color(0, 1, 1, 1, 1)
            blf.position(0, 16, 13, 0)
            with blf.bind_imbuf(0, buf):
                blf.draw_buffer(0, step["caption"])
            imbuf.write(buf, filepath=name)
            count += 1
        at = target
    print(f"{count} frames, {count / fps:.1f} s")


main()
