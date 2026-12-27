"""Pixel comparison of View.exe and Viewer2 from the same camera, in solid mode. Windows only.

    python -I tools/viewer2/scripts/compare_viewexe.py --viewer PATH/View.exe --viewer2 PATH/viewer2.exe --out C:/tmp/sheet.png --views="25,20 205,-40" [--joints 0 0.5 1] MODEL.bin ...

Sheet: a row per model, joint position and view: View.exe | Viewer2 | marks (magenta: another polygon on top,
yellow: only Viewer2 paints, red: only View.exe paints). NAME_diff.png holds the rows with marks.
Counts ignore outlines (the viewers round edges differently). Views are azimuth,elevation as in
tools/viewer/shots.py. View.exe crashes on polygons with more than 32 corners: such a model is drawn by
Viewer2 only. Viewer windows open while it runs.
"""
import argparse
import collections
import hashlib
import math
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import time
import zlib

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "viewer"))
import check
import shots

W, H = 480, 478  # size of shots.CROP
DISTANCE = 1.5   # model radii


def v2_camera(model, az, el):
    """Viewer2 options that give the picture of shots.Viewer.look(model, az, el, DISTANCE)."""
    t, e = math.radians(-90 - az), math.radians(el)
    heading = math.atan2(math.sin(t), math.cos(t) * math.cos(e))
    pitch = math.asin(-math.sin(e) * math.cos(t))
    bank = math.atan2(-math.sin(e) * math.sin(t), math.cos(e))
    head = model["header"]
    x, y, z = ((a + c) / 2 for a, c in zip(head["bbox_max"], head["bbox_min"]))
    x, y = x * math.cos(t) - y * math.sin(t), x * math.sin(t) + y * math.cos(t)
    x, z = x * math.cos(e) - z * math.sin(e), x * math.sin(e) + z * math.cos(e)
    r = head["radius"]
    # View.exe's light stays in the world (heading 135, pitch 45); here it has to turn with the camera
    lh, lp = math.radians(135), math.radians(45)
    sx, sy, sz = math.cos(lp) * math.cos(lh), math.cos(lp) * math.sin(lh), math.sin(lp)
    sx, sz = sx * math.cos(e) - sz * math.sin(e), sx * math.sin(e) + sz * math.cos(e)
    return ["--heading", f"{math.degrees(heading):.4f}", "--pitch", f"{math.degrees(pitch):.4f}",
            "--bank", f"{math.degrees(bank):.4f}", "--move", f"{-x / r:.5f},{-y / r:.5f},{-z / r:.5f}",
            "--light", f"{math.degrees(math.atan2(sy, sx)):.3f},{math.degrees(math.asin(max(-1, min(1, sz)))):.3f}"]


def read_png(path):
    """The middle W x H of an 8-bit RGB or RGBA PNG, as RGB bytes."""
    with open(path, "rb") as f:
        data = f.read()
    at, packed = 8, b""
    while at < len(data):
        n = struct.unpack(">I", data[at:at + 4])[0]
        tag, body = data[at + 4:at + 8], data[at + 8:at + 8 + n]
        at += 12 + n
        if tag == b"IHDR":
            width, height, depth, kind = struct.unpack(">IIBB", body[:10])
            assert depth == 8 and kind in (2, 6), "unexpected PNG format"
        elif tag == b"IDAT":
            packed += body
    bpp = 4 if kind == 6 else 3
    raw, stride = zlib.decompress(packed), width * bpp
    prev, rows = bytearray(stride), []
    for y in range(height):
        f, line = raw[y * (stride + 1)], bytearray(raw[y * (stride + 1) + 1:(y + 1) * (stride + 1)])
        for x in range(stride if f else 0):
            a = line[x - bpp] if x >= bpp else 0
            b, c = prev[x], prev[x - bpp] if x >= bpp else 0
            if f == 4:
                q = a + b - c
                pa, pb, pc = abs(q - a), abs(q - b), abs(q - c)
                add = a if pa <= pb and pa <= pc else b if pb <= pc else c
            else:
                add = a if f == 1 else b if f == 2 else (a + b) // 2
            line[x] = (line[x] + add) & 255
        prev = line
        rows.append(bytes(line) if bpp == 3 else b"".join(line[i:i + 3] for i in range(0, stride, 4)))
    left, top = (width - W) // 2, (height - H) // 2
    return b"".join(r[left * 3:(left + W) * 3] for r in rows[top:top + H])


def v2_shot(exe, path, out, args):
    """One frame of Viewer2 with the background marked, like check.shoot."""
    pair = []
    for back in ("0,0,0", "255,255,255"):
        if os.path.exists(out):
            os.remove(out)
        run = subprocess.run([exe, path, "--shot", out, "--size", "640x480", "--no-dialog", "--back", back, *args],
                             capture_output=True, text=True, timeout=60)
        if not os.path.exists(out):
            raise RuntimeError(f"Viewer2 wrote no picture: {run.stderr.strip()}")
        pair.append(read_png(out))
    a, b = pair
    return b"".join(check.NOTHING if a[i:i + 3] != b[i:i + 3] else a[i:i + 3] for i in range(0, len(a), 3))


def compare(left, right):
    """(other polygon on top, only Viewer2 paints, only View.exe paints), pixel numbers without outlines."""
    a = [left[i:i + 3] for i in range(0, len(left), 3)]
    b = [right[i:i + 3] for i in range(0, len(right), 3)]
    none = check.NOTHING
    inner = [y * W + x for y in range(1, H - 1) for x in range(1, W - 1)]
    cross = (-W, -1, 0, 1, W)
    extra = [p for p in inner if all(a[p + o] == none and b[p + o] != none for o in cross)]
    missing = [p for p in inner if all(b[p + o] == none and a[p + o] != none for o in cross)]
    # the viewers colour polygons differently: each Viewer2 colour stands for View.exe's most frequent one there
    votes = collections.defaultdict(collections.Counter)
    for x, y in zip(a, b):
        if x != none and y != none:
            votes[y][x] += 1
    best = {k: c.most_common(1)[0][0] for k, c in votes.items()}
    order = [p for p in inner if a[p] != none and b[p] != none and a[p] != best[b[p]]
             and not any(a[p] == best.get(b[p + o]) for o in check.AROUND)]
    return order, extra, missing


def rows_of(pixels):
    return [pixels[y * W * 3:(y + 1) * W * 3] for y in range(H)]


def write_sheet(path, grid):
    bar, out = shots.LINE * 4, []
    for row in grid:
        out += [bar.join(line) + bar for line in zip(*(rows_of(cell) for cell in row))]
        out += [shots.LINE * (W + 4) * len(row)] * 4
    shots.write_png(path, (W + 4) * len(grid[0]), len(out), out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("models", nargs="+", metavar="MODEL.bin")
    ap.add_argument("--viewer", required=True, help="path of View.exe")
    ap.add_argument("--viewer2", required=True, help="path of viewer2.exe")
    ap.add_argument("--out", required=True, help="contact sheet, .png")
    ap.add_argument("--views", required=True, type=shots.view_list, metavar="'AZ,EL ...'")
    ap.add_argument("--joints", nargs="+", type=shots.joint_part, default=[None], metavar="PART")
    args = ap.parse_args()
    with open(args.viewer, "rb") as f:
        if hashlib.sha256(f.read()).hexdigest() != shots.SHA256:
            ap.error("not the known build of View.exe")

    api, grid, marked, failed = shots.windows_api(), [], [], 0
    with tempfile.TemporaryDirectory(prefix="v2cmp_") as folder:
        shutil.copyfile(args.viewer, os.path.join(folder, "View.exe"))
        names, models = {}, []
        for i, path in enumerate(args.models):
            with open(path, "rb") as f:
                data, model = shots.patched(f.read(), names)
            with open(os.path.join(folder, f"{i}.bin"), "wb") as f:
                f.write(data)
            models.append(model)
        for name, file in names.items():
            shots.write_texture(os.path.join(folder, file), name)
        tmp = os.path.join(folder, "v2.png")
        for i, (path, model) in enumerate(zip(args.models, models)):
            label = os.path.basename(path)
            viewer = None
            if args.joints != [None] and any(s["type"] and not 0 <= s["parm"] < 16 for s in model["subobjects"]):
                print(f"{label}: SKIPPED, View.exe mis-handles its joint numbers; run it without --joints")
                failed = 1
                continue
            try:
                if max(len(p["verts"]) for p in model["polygons"]) > 32:
                    print(f"{label}: more than 32 corners, Viewer2 only")
                else:
                    viewer = shots.Viewer(api, folder, f"{i}.bin")
                    viewer.wait()
                    viewer.put(shots.DRAW_MODE, "<i", shots.MODES["solid"])
                    viewer.put(shots.BACK_TO_FRONT, "<B", 1)
                for part in args.joints:
                    if viewer:
                        viewer.pose(part)
                    for view in args.views:
                        options = v2_camera(model, *view) + ["--mode", "solid", "--opaque"]
                        if part is not None:
                            options += ["--joint-pos", str(part)]
                        right = v2_shot(args.viewer2, os.path.join(folder, f"{i}.bin"), tmp, options)
                        if viewer:
                            viewer.look(model, *view, DISTANCE)
                            left = check.shoot(viewer)
                            if left == check.NOTHING * (W * H):  # the first frame can still be empty
                                time.sleep(1)
                                left = check.shoot(viewer)
                            if part is not None:  # View.exe writes the joint values in the top left corner
                                left = bytearray(left)
                                for y in range(70):
                                    left[y * W * 3:(y * W + 80) * 3] = check.NOTHING * 80
                                left = bytes(left)
                            order, extra, missing = compare(left, right)
                        else:
                            left, order, extra, missing = check.NOTHING * (W * H), [], [], []
                        order = order if check.patches(order) else []
                        marks = bytearray(c // 3 for c in right.replace(check.NOTHING, check.GREY))
                        for pixels, colour in ((order, b"\xff\0\xff"), (extra, b"\xff\xff\0"), (missing, b"\xff\0\0")):
                            for p in pixels:
                                marks[3 * p:3 * p + 3] = colour
                        row = [left.replace(check.NOTHING, check.GREY), right.replace(check.NOTHING, check.GREY), bytes(marks)]
                        grid.append(row)
                        differs = bool(order or extra or missing)
                        if differs:
                            marked.append(row)
                        print(f"row {len(grid)}: {label} joints {part} view {view[0]:g},{view[1]:g}: "
                              f"order {check.patches(order)} only-V2 {len(extra)} only-View {len(missing)}"
                              + (f" (diff row {len(marked)})" if differs else ""), flush=True)
            except (RuntimeError, OSError) as error:
                print(f"{label}: FAILED, {error}")
                failed = 1
            finally:
                if viewer:
                    viewer.close()
    if grid:
        write_sheet(args.out, grid)
    if marked:
        write_sheet(os.path.splitext(args.out)[0] + "_diff.png", marked)
    return failed


if __name__ == "__main__":
    sys.exit(main())
