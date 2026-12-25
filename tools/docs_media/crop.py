"""Cut a rectangle out of a PNG (screenshots of ui_capture.py).

    blender -b --factory-startup --python-exit-code 1 --python tools/docs_media/crop.py -- \
        IN.png OUT.png X Y WIDTH HEIGHT

X, Y count from the top left corner.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from simulate import pixels, write_png  # noqa: E402

if __name__ == "__main__":
    source, out, *box = sys.argv[sys.argv.index("--") + 1:]
    x, y, w, h = map(int, box)
    img = pixels(os.path.abspath(source))[y:y + h, x:x + w]
    if img.shape[:2] != (h, w):
        sys.exit(f"rectangle reaches outside the picture: got {img.shape[1]}x{img.shape[0]}")
    write_png(out, img)
