"""Pictures of .bin models in View.exe, Looking Glass's viewer from 1998, from fixed views.

    python tools/viewer/shots.py --viewer PATH/View.exe --out sheet.png OLD.bin NEW.bin

- Writes one contact sheet: a row per model (and joint position), a column per view.
- Prints how many pixels differ from the first model, per view.
- Exit code: 0 = all pictures taken, 1 = a model crashed the viewer or did not load.

View.exe is not part of this repository and it is not NewDark: see docs/dev/viewer.md.
The script works on copies in a temp folder. There each material gets a placeholder texture, because the
viewer opens a file dialog for a missing one. It opens viewer windows for a few seconds, takes pictures of
those windows only, and ends only the processes it started. Windows only, stdlib only.
"""

import argparse
import colorsys
import ctypes
import ctypes.wintypes as wt
import hashlib
import itertools
import math
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import time
import zlib
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "addon", "dark_bin"))
from binreader import read_bin

# Variables of the one known build. The script sets them directly: keys cannot give exact, repeatable views.
SHA256 = "6bc3fc990892d6cf5ec69f71e7a23272e04e7514fbc10af3498dc2dfcc21a4d4"
CAM_ANGLES, CAM_POS = 0x490CE0, 0x490D10
OBJ_ANGLES, OBJ_POS = 0x490CF0, 0x490DC0
DRAW_MODE, BACK_TO_FRONT = 0x464840, 0x45CA9C
JOINTS_MOVE, JOINT_CLOCK, JOINT_SPEED = 0x451EA0, 0x464720, 0x451EBC
JOINT_NONE = 0x464724  # value of joint -1: the slot before the table, which nothing clears

WINDOW_CLASS = "LookingGlass"
WINDOW = (646, 509)
CROP = (83, 27, 563, 505)  # left, top, right, bottom: the middle of the picture
SETTLE = 0.25              # seconds until a new view is on screen
MODES = {"textured": 0, "solid": 1, "wire": 2}
LINE = b"\xff\0\xff"


def missing_slots(model):
    """Texture slots that textured faces name and no material record has. View.exe crashes when it draws one."""
    # View.exe stops reading texture records at the first record of another type
    records = {material[2] for material in itertools.takewhile(lambda m: m[1] == 0, model["materials"])}
    return sorted({p["data"] for p in model["polygons"] if p["type"] & 0xE7 == 3} - records)


def patched(data, names):
    """Copy of a .bin whose material names point to placeholder textures. Nothing else changes."""
    model, out = read_bin(data), bytearray(data)
    for i, material in enumerate(model["materials"]):
        name = names.setdefault(material[0].split(b"\0")[0], f"m{len(names):03}.pcx")
        at = model["header"]["mat_off"] + 26 * i
        out[at:at + 16] = name.encode().ljust(16, b"\0")
    after = read_bin(bytes(out))
    assert all(after[k] == model[k] for k in model if k != "materials"), "patch changed more than names"
    return bytes(out), model


def write_texture(path, name):
    """8-bit PCX, 64 x 64, checkered; the colour depends only on the material name."""
    hue = hashlib.md5(name).digest()[0] / 256
    palette = bytearray()
    for i in range(256):
        palette += bytes(int(255 * c) for c in colorsys.hsv_to_rgb(hue, 0.55, 0.35 + 0.6 * i / 255))
    header = struct.pack("<4B4H2H48sBBHH", 10, 5, 1, 8, 0, 0, 63, 63, 72, 72, bytes(48), 0, 1, 64, 1)
    pixels = b"".join(bytes((0xC1, 254 if (x // 8 + y // 8) & 1 else 200)) for y in range(64) for x in range(64))
    with open(path, "wb") as f:
        f.write(header.ljust(128, b"\0") + pixels + b"\x0c" + palette)


def write_png(path, width, height, rows):
    def chunk(tag, body):
        return struct.pack(">I", len(body)) + tag + body + struct.pack(">I", zlib.crc32(tag + body))
    raw = b"".join(b"\0" + row for row in rows)
    with open(path, "wb") as f:
        f.write(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
                + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))


def windows_api():
    user, gdi, kernel = (ctypes.WinDLL(n, use_last_error=True) for n in ("user32", "gdi32", "kernel32"))
    user.GetWindowDC.restype = gdi.CreateCompatibleDC.restype = wt.HDC
    gdi.CreateCompatibleBitmap.restype = wt.HBITMAP
    gdi.SelectObject.restype = wt.HGDIOBJ
    user.GetWindowDC.argtypes = [wt.HWND]
    user.ReleaseDC.argtypes = [wt.HWND, wt.HDC]
    user.PrintWindow.argtypes = [wt.HWND, wt.HDC, wt.UINT]
    user.GetWindowRect.argtypes = [wt.HWND, ctypes.POINTER(wt.RECT)]
    gdi.CreateCompatibleDC.argtypes = gdi.DeleteDC.argtypes = [wt.HDC]
    gdi.CreateCompatibleBitmap.argtypes = [wt.HDC, ctypes.c_int, ctypes.c_int]
    gdi.SelectObject.argtypes = [wt.HDC, wt.HGDIOBJ]
    gdi.DeleteObject.argtypes = [wt.HGDIOBJ]
    gdi.GetDIBits.argtypes = [wt.HDC, wt.HBITMAP, wt.UINT, wt.UINT, ctypes.c_void_p, ctypes.c_void_p, wt.UINT]
    for access in (kernel.WriteProcessMemory, kernel.ReadProcessMemory):
        access.argtypes = [wt.HANDLE, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p]
    # Without this, display scaling changes the size of the window.
    user.SetProcessDpiAwarenessContext(ctypes.c_void_p(-1))
    return user, gdi, kernel


class Viewer:
    """One View.exe process. folder holds View.exe; more: further models, reached with the key h.

    With cwd it starts as a user would: in that folder, and without the variables that tell it where to
    look for textures."""

    def __init__(self, api, folder, model, cwd=None, more=(), flags=0):
        self.user, self.gdi, self.kernel = api
        if cwd is None:
            cwd, env = folder, dict(os.environ, IDATA=folder, RAW=folder)
        else:
            env = {k: v for k, v in os.environ.items() if k.upper() not in ("IDATA", "RAW")}
        self.process = subprocess.Popen([os.path.join(folder, "View.exe"), model, *more], cwd=cwd, env=env,
                                        stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, creationflags=flags)
        self.window = None
        self.settings = {}  # address: bytes, everything put() wrote

    def wait(self, seconds=8):
        end = time.time() + seconds
        while time.time() < end:
            self.check()
            found = self.windows()
            if any(c == "#32770" for _, c in found):
                raise RuntimeError("the viewer opened a dialog")
            self.window = next((h for h, c in found if c.startswith(WINDOW_CLASS)), None)
            if self.window:
                time.sleep(0.7)  # the model loads after the window opens
                if any(c == "#32770" for _, c in self.windows()):
                    raise RuntimeError("the viewer opened a dialog")
                return self.check()
            time.sleep(0.1)
        raise RuntimeError("no viewer window")

    def check(self):
        code = self.process.poll()
        if code is not None:
            raise RuntimeError(f"the viewer ended, exit code {code & 0xFFFFFFFF:#x}")

    def windows(self):
        found = []

        @ctypes.WINFUNCTYPE(wt.BOOL, wt.HWND, wt.LPARAM)
        def visit(handle, _):
            pid = wt.DWORD()
            self.user.GetWindowThreadProcessId(wt.HWND(handle), ctypes.byref(pid))
            if pid.value == self.process.pid and self.user.IsWindowVisible(wt.HWND(handle)):
                name = ctypes.create_unicode_buffer(256)
                self.user.GetClassNameW(wt.HWND(handle), name, 256)
                found.append((handle, name.value))
            return True

        self.user.EnumWindows(visit, 0)
        return found

    def put(self, address, fmt, *values):
        self.settings[address] = struct.pack(fmt, *(v + 0 for v in values))  # + 0: the viewer turns -0.0 into 0.0
        self.write(address)

    def write(self, address):
        data = self.settings[address]
        if not self.kernel.WriteProcessMemory(int(self.process._handle), address, data, len(data), None):
            self.check()
            raise ctypes.WinError(ctypes.get_last_error())

    def kept(self, address):
        data = self.settings[address]
        found = ctypes.create_string_buffer(len(data))
        if not self.kernel.ReadProcessMemory(int(self.process._handle), address, found, len(data), None):
            self.check()
            raise ctypes.WinError(ctypes.get_last_error())
        return found.raw == data

    def look(self, model, azimuth, elevation, distance):
        """Azimuth 0 = seen from -y, positive walks towards +x. Distance in model radii."""
        header = model["header"]
        x, y, z = ((a + b) / 2 for a, b in zip(header["bbox_max"], header["bbox_min"]))
        turn, tilt, away = math.radians(-90 - azimuth), math.radians(elevation), distance * header["radius"]
        c, s = math.cos(turn), math.sin(turn)
        self.put(OBJ_ANGLES, "<3H", 0, 0, angle(turn))
        self.put(OBJ_POS, "<3f", y * s - x * c, -x * s - y * c, -z)
        self.put(CAM_POS, "<3f", -away * math.cos(tilt), 0, away * math.sin(tilt))
        self.put(CAM_ANGLES, "<3H", 0, angle(tilt), 0)

    def pose(self, part):
        """Every joint at `part` of its range in the file, or at 0 if None."""
        self.put(JOINT_NONE, "<i", 0)
        self.put(JOINT_SPEED, "<f", 0)
        if part is None:
            self.put(JOINTS_MOVE, "<B", 0)  # the viewer now sets all numbered joints to 0 in every frame
        else:
            del self.settings[JOINT_NONE]  # the viewer calculates it, like all others
            self.put(JOINT_CLOCK, "<H", angle(math.asin(2 * part - 1)))  # it swings as a sine from min to max
            self.put(JOINTS_MOVE, "<B", 1)

    def picture(self):
        """grab() with the settings of put(). A viewer that is still starting overwrites them with its own.
        They never come back by themselves, so if they are right after the capture, they were right in it."""
        for _ in range(5):
            time.sleep(SETTLE)
            rows = self.grab()
            lost = [address for address in self.settings if not self.kept(address)]
            if not lost:
                return rows
            for address in lost:
                self.write(address)
        raise RuntimeError("the viewer does not keep the view settings")

    def grab(self):
        """The rows of the cropped picture, as RGB bytes."""
        self.check()
        user, gdi, (width, height) = self.user, self.gdi, WINDOW
        rect = wt.RECT()
        user.GetWindowRect(self.window, ctypes.byref(rect))
        if (rect.right - rect.left, rect.bottom - rect.top) != WINDOW:
            raise RuntimeError("unexpected window size")
        source = user.GetWindowDC(self.window)
        memory = gdi.CreateCompatibleDC(source)
        bitmap = gdi.CreateCompatibleBitmap(source, width, height)
        old = gdi.SelectObject(memory, bitmap)
        ok = user.PrintWindow(self.window, memory, 2)
        gdi.SelectObject(memory, old)
        info = ctypes.create_string_buffer(struct.pack("<IiiHHIIiiII", 40, width, -height, 1, 32, 0, 0, 0, 0, 0, 0), 64)
        pixels = ctypes.create_string_buffer(width * height * 4)
        lines = gdi.GetDIBits(memory, bitmap, 0, height, pixels, info, 0)
        gdi.DeleteObject(bitmap)
        gdi.DeleteDC(memory)
        user.ReleaseDC(self.window, source)
        self.check()
        if not ok or lines != height:
            raise RuntimeError("could not capture the window")
        rgb = bytearray(width * height * 3)
        rgb[0::3], rgb[1::3], rgb[2::3] = pixels.raw[2::4], pixels.raw[1::4], pixels.raw[0::4]
        left, top, right, bottom = CROP
        return [bytes(rgb[(y * width + left) * 3:(y * width + right) * 3]) for y in range(top, bottom)]

    def close(self):
        if self.process.poll() is None:
            self.process.terminate()
        self.process.wait(5)


def angle(radians):
    return round(radians / math.tau * 65536) & 0xFFFF


def shoot(api, folder, file, model, args):
    """{(joint position, view): picture rows} and None, or {} and the error text."""
    pictures, viewer = {}, Viewer(api, folder, file)
    try:
        viewer.wait()
        viewer.put(DRAW_MODE, "<i", MODES[args.mode])
        viewer.put(BACK_TO_FRONT, "<B", not args.reverse)
        for sub in model["subobjects"]:
            if sub["type"] and not -1 <= sub["parm"] < 16:  # the viewer uses it as a table index without a check
                raise RuntimeError(f"joint number {sub['parm']}")
        for part in args.joints:
            viewer.pose(part)
            for view in args.views:
                viewer.look(model, *view, args.distance)
                pictures[part, view] = viewer.picture()
    except (RuntimeError, OSError) as error:
        return {}, str(error)  # the picture before a crash can be empty and would mislead
    finally:
        viewer.close()
    return pictures, None


def changed(a, b):
    return sum(p[i:i + 3] != q[i:i + 3] for p, q in zip(a, b) if p != q for i in range(0, len(p), 3))


def joint_part(text):
    value = float(text)
    if not 0 <= value <= 1:
        raise ValueError
    return value


def view_list(text):
    views = [tuple(float(n) for n in view.split(",")) for view in text.split()]
    if not views or any(len(v) != 2 for v in views):
        raise ValueError
    return views


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("models", nargs="+", metavar="MODEL.bin")
    ap.add_argument("--viewer", required=True, help="path of View.exe")
    ap.add_argument("--out", required=True, help="contact sheet, .png")
    ap.add_argument("--views", type=view_list, metavar="'AZ,EL ...'",
                    default=[(25, 20), (115, 20), (205, 20), (295, 20), (25, -20), (205, -20)],
                    help="degrees; azimuth 0 = from -y, 90 = from +x. With = if the first number is negative: --views='-25,20 0,5'")
    ap.add_argument("--mode", choices=MODES, default="textured",
                    help="solid gives each polygon its own colour by its place in the file, so do not compare files with it")
    ap.add_argument("--joints", nargs="+", type=joint_part, default=[None], metavar="PART",
                    help="joint positions as parts of the range in the file, 0 = min, 1 = max (default: value 0)")
    ap.add_argument("--reverse", action="store_true", help="draw front to back, as a counter-check")
    ap.add_argument("--distance", type=float, default=2.0, help="from the centre, in model radii")
    args = ap.parse_args()
    with open(args.viewer, "rb") as f:
        if hashlib.sha256(f.read()).hexdigest() != SHA256:
            ap.error("not the known build of View.exe; its variables would be elsewhere")

    names, models = {}, []
    with tempfile.TemporaryDirectory(prefix="view_exe_") as folder:
        shutil.copyfile(args.viewer, os.path.join(folder, "View.exe"))
        for i, path in enumerate(args.models):
            with open(path, "rb") as f:
                data, model = patched(f.read(), names)
            with open(os.path.join(folder, f"{i}.bin"), "wb") as f:
                f.write(data)
            models.append(model)
            if args.mode == "textured" and missing_slots(model):
                print(f"{path}: faces name texture slot {missing_slots(model)} without a material record;"
                      " the viewer will crash")
        for name, file in names.items():
            write_texture(os.path.join(folder, file), name)
        api = windows_api()
        with ThreadPoolExecutor(4) as pool:
            results = list(pool.map(lambda i: shoot(api, folder, f"{i}.bin", models[i], args), range(len(models))))

    width, height = CROP[2] - CROP[0], CROP[3] - CROP[1]
    empty, rows = [LINE * width] * height, []
    for path, (pictures, error) in zip(args.models, results):
        for part in args.joints:
            cells = [pictures.get((part, v)) for v in args.views]
            label = path if part is None else f"{path} joints {part:g}"
            if error:
                print(f"{label}: FAILED, {error}")
            else:
                first = results[0][0]
                counts = [str(changed(first[part, v], c)) if (part, v) in first else "-" for v, c in zip(args.views, cells)]
                print(f"{label}: pixels unlike the first model: {' '.join(counts)}")
            rows += [b"".join(line + LINE * 4 for line in lines) for lines in zip(*(c or empty for c in cells))]
            rows += [LINE * (width + 4) * len(cells)] * 4
    write_png(args.out, (width + 4) * len(args.views), len(rows), rows)
    print(f"{args.out}: {len(rows) // (height + 4)} rows, {len(args.views)} views")
    return int(any(error for _, error in results))


if __name__ == "__main__":
    sys.exit(main())
