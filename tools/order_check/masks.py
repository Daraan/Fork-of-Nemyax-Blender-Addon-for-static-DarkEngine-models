"""Write the alpha of textures as raw bytes, for `bin2json.py --look`.

    blender -b --python tools/order_check/masks.py -- OUT FOLDER [FOLDER ...]

Reads every .tga, .png and .dds in the folders. A texture without holes gets no file, so its faces
count as solid. OUT/masks.json lists the sizes, OUT/NAME.alpha has one byte per texel, row 0 on
top. A name that is in several folders is taken from the first.
"""
import json
import os
import sys

import bpy
import numpy as np

out, *folders = sys.argv[sys.argv.index("--") + 1:]
os.makedirs(out, exist_ok=True)
known, seen = {}, set()
for folder in folders:
    for name in sorted(os.listdir(folder)):
        stem, ext = os.path.splitext(name.lower())
        if ext not in (".tga", ".png", ".dds") or stem in seen:
            continue
        seen.add(stem)
        image = bpy.data.images.load(os.path.join(folder, name))
        w, h = image.size
        if w and h and image.channels == 4:
            alpha = np.empty(4 * w * h, np.float32)
            image.pixels.foreach_get(alpha)
            alpha = alpha.reshape(h, w, 4)[::-1, :, 3]
            if (alpha < 0.5).any():
                known[stem] = {"w": w, "h": h}
                (alpha * 255 + 0.5).astype(np.uint8).tofile(os.path.join(out, stem + ".alpha"))
        bpy.data.images.remove(image)
with open(os.path.join(out, "masks.json"), "w", encoding="utf-8") as f:
    json.dump(known, f, indent=1)
print(f"{len(known)} of {len(seen)} textures have holes")
