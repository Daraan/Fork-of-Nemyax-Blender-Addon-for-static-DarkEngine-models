"""Make every Viewer2 picture and clip of the documentation again (background runs only, no window takes focus).

Usage: python tools/viewer2/scripts/docs_shots.py --viewer2 PATH/viewer2.exe --out docs/guide/media [--testpkg DIR] [--blender PATH/blender.exe]

--testpkg is the unzipped test package (it has zbuffer_probe/); without it the sorting-order pictures are skipped.
--blender encodes the chest turntable as viewer2_chest.mp4; without it that clip is skipped.
"""
import argparse
import shutil
import struct
import subprocess
import tempfile
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXAMPLES = ROOT / "docs/guide/examples"
CHEST = EXAMPLES / "chest/chest.bin"
DOORS = EXAMPLES / "doors/doors.bin"
LANTERN = EXAMPLES / "lantern/lantern.bin"
VASE = EXAMPLES / "vase/vase.bin"


def view(heading, pitch, away, size):
    return ["--heading", str(heading), "--pitch", str(pitch), "--move", f"{away},0,0", "--size", size]


def flat_png(path, colour):
    """A 64x64 one-colour texture: the probe models come without textures."""
    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
    raw = (b"\0" + bytes(colour) * 64) * 64
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", 64, 64, 8, 2, 0, 0, 0))
                     + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))


def shared_joint_doors(work):
    """The doors example with its second leaf on joint 1 too: two parts that share a joint id."""
    folder = work / "double_doors"
    shutil.copytree(DOORS.parent / "txt16", folder / "txt16")
    data = bytearray(DOORS.read_bytes())
    at = struct.unpack_from("<I", data, 70)[0] + 93 * 2 + 9  # sub-object records are 93 bytes, the joint id at 9
    assert struct.unpack_from("<i", data, at)[0] == 2, "doors.bin changed"
    struct.pack_into("<i", data, at, 1)
    path = folder / "double_doors.bin"
    path.write_bytes(data)
    return path


def cut_off_chest(work):
    """The first 70 % of the chest, as a copy that stopped half way leaves it."""
    folder = work / "cut"
    shutil.copytree(CHEST.parent / "txt16", folder / "txt16")
    data = CHEST.read_bytes()
    path = folder / "chest.bin"
    path.write_bytes(data[:len(data) * 7 // 10])
    return path


def pictures(work, testpkg):
    """(file name, options) of every still picture."""
    chest = view(250, -25, 0.2, "1000x700")
    yield "hero", ["--ui", "--hwtl", *chest, CHEST]

    if testpkg:
        textures = []
        for name, colour in (("red", (200, 30, 30)), ("blue", (30, 60, 200)), ("blueglass", (60, 140, 255))):
            flat_png(work / f"{name}.png", colour)
            textures += ["--texture", f"{name}={work / f'{name}.png'}"]
        probe = ["--ui", "--level", "minimal", *view(250, 0, 0.3, "440x320"), *textures]
        for name, model, extra in (("wrong", "zwrong", []), ("right", "zright", []), ("depth", "zwrong", ["--depth"])):
            yield f"order_{name}", [*probe, *extra, testpkg / "zbuffer_probe" / f"{model}.bin"]

    shared = shared_joint_doors(work)
    doors = view(250, -20, 0.8, "1000x640")
    yield "highlight_part", ["--ui", "--highlight", "part=2", "--joint-pos", "0.55", *doors, DOORS]
    yield "highlight_slot", ["--ui", "--highlight", "slot=1", *view(250, -25, 0.4, "900x560"), CHEST]
    yield "highlight_joint", ["--ui", "--highlight", "joint=1", "--joint-pos", "0.55", *doors, shared]
    joints = ["--mode", "joint", "--info", "1", "--joint-pos", "0.55", *view(250, -20, 0.5, "480x400")]
    yield "joints_own", [*joints, DOORS]
    yield "cut_off", ["--ui", "--level", "normal", *view(250, -25, 0.4, "900x560"), cut_off_chest(work)]
    yield "wide", ["--ui", "--hwtl", *view(250, -25, 0.2, "1500x620"), CHEST]

    for mode in ("textured", "solid", "sub", "material", "wire", "joint"):
        yield f"mode_{mode}", ["--mode", mode, "--joint-pos", "0.55", *view(80, -20, 0.35, "360x300"), DOORS]

    small = view(250, -20, 0.5, "480x400")
    yield "overlay_parts", ["--info", "1", "--joint-pos", "0.55", *small, DOORS]
    yield "overlay_vhots", ["--info", "2", *view(30, -15, 0.3, "480x400"), LANTERN]
    yield "overlay_normals", ["--info", "3", *view(30, -15, 0.3, "480x400"), VASE]
    yield "overlay_bounds", ["--info", "4", *view(30, -15, 1.0, "480x400"), VASE]

    # the chest without one of its textures
    lacking = work / "chest"
    shutil.copytree(EXAMPLES / "chest/txt16", lacking / "txt16")
    shutil.copy(CHEST, lacking)
    for f in (lacking / "txt16").glob("rune*"):
        f.unlink()
    textures = ["--ui", "--panel", *view(250, -25, 0.4, "1000x700")]
    yield "textures_missing", [*textures, lacking / "chest.bin"]
    yield "textures_found", [*textures, CHEST]

    close = view(250, -25, -0.1, "440x360")
    yield "maps_off", [*close, CHEST]
    yield "maps_on", ["--hwtl", *close, CHEST]
    yield "maps_normal", ["--hwtl", "--channel", "normal", *close, CHEST]
    yield "reflection", ["--ui", "--hwtl", "--panel", *view(230, 12, 0, "1000x640"), CHEST]
    yield "builder", ["--ui", "--builder", "oak", *view(230, 12, 0, "1100x860"), CHEST]
    mix = work / "mix"
    shutil.copytree(EXAMPLES / "chest/txt16", mix / "txt16")
    shutil.copy(CHEST, mix)
    (mix / "txt16/iron.mtl").write_text("// shiny iron\nforce_opaque\nenv_map 0.3 1 *\nshader map normal obj/txt16/iron_n\nshader specular 0.5 0 0.8\n")
    yield "builder_mix", ["--ui", "--builder", "iron", *view(230, 12, 0, "1100x700"), mix / "chest.bin"]
    yield "material", ["--ui", "--hwtl", "--level", "detail", "--panel", *view(250, -25, 0.4, "1000x800"), CHEST]
    yield "edit", ["--ui", "--hwtl", "--level", "detail", "--edit", *view(250, -25, 0.4, "1000x800"), CHEST]

    for level in ("minimal", "normal", "detail"):
        yield f"level_{level}", ["--ui", "--level", level, *view(250, -25, 0.5, "640x560"), CHEST]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--viewer2", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--testpkg", type=Path)
    ap.add_argument("--blender", type=Path)
    args = ap.parse_args()
    exe, out = args.viewer2.resolve(), args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)

    def viewer(target, options):
        run = subprocess.run([exe, *options, target], capture_output=True, timeout=300)
        if run.returncode:
            raise SystemExit(f"{target.name}: {run.stderr.decode(errors='replace')}")
        print(target.name)

    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        shots = list(pictures(work, args.testpkg and args.testpkg.resolve()))
        with ThreadPoolExecutor(4) as pool:
            list(pool.map(lambda shot: viewer(out / f"viewer2_{shot[0]}.png", [*shot[1], "--shot"]), shots))
        swing = ["--joints", "file", "--swing", "30", "--frames", "36", "--fps", "12", *view(250, -20, 0.6, "400x320")]
        viewer(out / "viewer2_doors.gif", [*swing, DOORS, "--turntable"])
        viewer(out / "viewer2_joints_shared.gif",
               ["--mode", "joint", "--info", "1", *swing, shared_joint_doors(work / "clip"), "--turntable"])
        if args.blender:
            frames = work / "frames"
            viewer(frames, ["--hwtl", "--frames", "90", "--tilt", "20", *view(250, -15, 0.3, "640x480"), CHEST,
                            "--turntable"])
            subprocess.run([args.blender, "-b", "--factory-startup", "--python-exit-code", "1", "--python",
                            ROOT / "tools/docs_media/encode_clip.py", "--", frames, out / "viewer2_chest.mp4", "15"],
                           check=True, capture_output=True, timeout=600)
            print("viewer2_chest.mp4")
    if not args.testpkg:
        print("skipped: viewer2_order_*.png (no --testpkg)")


if __name__ == "__main__":
    main()
