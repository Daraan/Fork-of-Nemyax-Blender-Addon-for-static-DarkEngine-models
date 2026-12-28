"""All screenshots of a folder on one picture, half size, two in a row, for a quick check.

    blender -b --factory-startup --python-exit-code 1 --python contact_sheet.py -- SHOTS_DIR OUT.png
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../../../tools/docs_media"))
from simulate import pixels, write_png  # noqa: E402

folder, out = sys.argv[sys.argv.index("--") + 1:]
names = sorted(n for n in os.listdir(folder) if n.endswith(".png") and n != os.path.basename(out))
tiles = [pixels(os.path.join(folder, n))[::2, ::2] for n in names]
if len(tiles) % 2:
    tiles.append(np.zeros_like(tiles[0]))
write_png(out, np.concatenate([np.concatenate(tiles[i:i + 2], axis=1) for i in range(0, len(tiles), 2)]))
print(f"{len(names)} pictures, {out}")
