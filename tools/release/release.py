"""Release files of dark_bin and viewer2: the same code runs in .github/workflows/release.yml and locally.

    python tools/release/release.py local --blender B45 [--blender B52 ...] [--out DIR]
        Dry run for this machine: wheel, extension zip, viewer2 zip, SHA256SUMS. Publishes nothing.
    python tools/release/release.py version [--tag vX.Y.Z]
    python tools/release/release.py extension --wheels DIR (--blender EXE ... | --blender-dir DIR)
        [--require windows-x64,linux-x64,macos-arm64] [--smoke] --out DIR
    python tools/release/release.py viewer2 --exe PATH --platform win64|linux-x64|macos-arm64 --out DIR

--blender-dir downloads the pinned Blender builds (Windows x64, checked by SHA-256) into DIR.
--smoke installs the zip into a throwaway profile of each Blender and runs the operator tests.
Stdlib only, Python 3.11+. Details: docs/dev/release.md.
"""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import tomllib
import urllib.request
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
URL = "https://github.com/Daraan/Fork-of-Nemyax-Blender-Addon-for-static-DarkEngine-models"
# Blender that builds (the first) and validates the extension: oldest supported, current LTS, latest.
# The hashes are those of https://download.blender.org/release/BlenderX.Y/blender-X.Y.Z.sha256
BLENDERS = {
    "4.2.23": "82e791475779a7342424a480bdde9a20b43710da9264c60346125aa16cd910cb",
    "4.5.18": "a30713554b8fe83e92114d7792a75cbc5204333b6edd886852c82195572a6c34",
    "5.2.6": "005457c5228eb777adadc3587a8d8eef864cac730b92001f6cffd1918c1f033e",
    "5.3.1": "7545c1e6e505297e8ba63d2cd6939daeba6c90c91946a8f6b7ef741e334b8005",
}
TRIPLES = {"windows-x64": ["x86_64-pc-windows-msvc"], "linux-x64": ["x86_64-unknown-linux-gnu"],
           "macos-arm64": ["aarch64-apple-darwin"]}
VIEWER_TRIPLES = {"win64": "x86_64-pc-windows-msvc", "linux-x64": "x86_64-unknown-linux-gnu",
                  "macos-arm64": "aarch64-apple-darwin"}


def manifest_version():
    with open(REPO / "addon" / "dark_bin" / "blender_manifest.toml", "rb") as f:
        return tomllib.load(f)["version"]


def viewer_version():
    with open(REPO / "tools" / "viewer2" / "Cargo.toml", "rb") as f:
        return tomllib.load(f)["package"]["version"]


def check_tag(tag):
    """The add-on manifest is the one source of the release's version."""
    want = "v" + manifest_version()
    if tag != want:
        raise SystemExit(f"tag {tag!r} and blender_manifest.toml disagree: the tag must be {want!r}")


def out_of(*cmd, cwd=REPO):
    return subprocess.run(cmd, cwd=cwd, check=True, capture_output=True, text=True, encoding="utf-8").stdout.strip()


def build_info(name, version):
    commit = out_of("git", "rev-parse", "HEAD")
    dirty = bool(out_of("git", "status", "--porcelain"))
    if dirty and os.environ.get("GITHUB_ACTIONS"):
        raise SystemExit("the working tree has changes: a release build must be the tagged commit exactly\n"
                         + out_of("git", "status", "--porcelain"))
    env = os.environ.get
    run = (f"{env('GITHUB_SERVER_URL')}/{env('GITHUB_REPOSITORY')}/actions/runs/{env('GITHUB_RUN_ID')}"
           if env("GITHUB_RUN_ID") else None)  # None: built on somebody's machine
    return {"name": name, "version": version, "commit": commit + ("-dirty" if dirty else ""),
            "ref": env("GITHUB_REF"), "run": run, "source": URL}


def zip_name(name, info, platform=None):
    short = info["commit"][:7] + ("-dirty" if info["commit"].endswith("-dirty") else "")
    return "-".join(filter(None, [name, info["version"], short, platform])) + ".zip"


def third_party(manifest_dir, package, triples, extra=""):
    """The licence texts of the Rust crates linked into `package`, for one or more targets."""
    crates, missing = {}, []
    for triple in triples:
        meta = json.loads(out_of("cargo", "metadata", "--format-version", "1", "--locked",
                                 "--filter-platform", triple, cwd=manifest_dir))
        packages = {p["id"]: p for p in meta["packages"]}
        nodes = {n["id"]: n for n in meta["resolve"]["nodes"]}
        todo = [i for i, p in packages.items() if p["name"] == package and p["source"] is None]
        seen = set()
        while todo:
            node = todo.pop()
            if node in seen:
                continue
            seen.add(node)
            # normal dependencies only: build and dev dependencies are not in the binary
            todo += [d["pkg"] for d in nodes[node]["deps"] if any(k["kind"] is None for k in d["dep_kinds"])]
        for i in seen:
            p = packages[i]
            if p["source"] is not None:  # our own crates are covered by LICENSE
                crates[(p["name"], p["version"])] = p
    lines = [f"Third-party code in {package}. Rust standard library: MIT OR Apache-2.0,",
             "https://github.com/rust-lang/rust", extra, ""]
    for (name, version), p in sorted(crates.items()):
        root = Path(p["manifest_path"]).parent
        files = sorted(f for f in root.iterdir()
                       if f.is_file() and f.name.upper().startswith(("LICENSE", "LICENCE", "COPYING", "NOTICE",
                                                                      "UNLICENSE")))
        lines += ["=" * 80, f"{name} {version} - {p['license'] or 'see license file'}",
                  p["repository"] or f"https://crates.io/crates/{name}"]
        if not files:
            missing.append(f"{name} {version}")
            lines.append("(the crate package has no licence file; see its repository)")
        for f in files:
            lines += [f"--- {f.name}", f.read_text("utf-8", errors="replace")]
    if missing:
        print(f"{package}: no licence file in: {', '.join(missing)}")
    return "\n".join(lines) + "\n"


def verify_extension(path, require=()):
    """What must be in the zip is, and what must not be is not."""
    with zipfile.ZipFile(path) as z:
        names = set(z.namelist())
        manifest = tomllib.loads(z.read("blender_manifest.toml").decode())
    wheels = [w.removeprefix("./") for w in manifest.get("wheels", [])]
    problems = [f"missing {n}" for n in ["LICENSE", "NOTICE", "build_info.json", "THIRD_PARTY_LICENSES.txt", *wheels]
                if n not in names]
    problems += [f"should not be there: {n}" for n in names if "__pycache__" in n or n.endswith(".pyc")]
    problems += [f"no platform {p}" for p in require if p not in manifest.get("platforms", [])]
    problems += [f"platform {p} has no wheel" for p in manifest.get("platforms", [])
                 if not any(_tag_of(p) in w for w in wheels)]
    if problems:
        raise SystemExit(f"{path}: " + "; ".join(problems))


def _tag_of(platform):
    return {"windows-x64": "win_amd64", "linux-x64": "_x86_64", "macos-arm64": "_arm64", "macos-x64": "_x86_64"}[platform]


def fetch_blenders(folder):
    """blender.exe of every pinned version, downloaded into `folder` if not there."""
    exes = []
    for version, sha256 in BLENDERS.items():
        name = f"blender-{version}-windows-x64"
        exe = Path(folder) / name / "blender.exe"
        if not exe.is_file():
            Path(folder).mkdir(parents=True, exist_ok=True)
            archive = Path(folder) / (name + ".zip")
            url = f"https://download.blender.org/release/Blender{version.rsplit('.', 1)[0]}/{name}.zip"
            print("download", url, flush=True)
            request = urllib.request.Request(url, headers={"User-Agent": "dark_bin-release"})
            with urllib.request.urlopen(request) as response, open(archive, "wb") as f:
                shutil.copyfileobj(response, f)
            if sha256_of(archive) != sha256:
                raise SystemExit(f"{archive}: SHA-256 is not the pinned one")
            with zipfile.ZipFile(archive) as z:
                z.extractall(folder)
            archive.unlink()
        exes.append(str(exe))
    return exes


def smoke(zip_path, blenders):
    """Install the zip into a throwaway profile and run the operator tests on it."""
    for blender in blenders:
        with tempfile.TemporaryDirectory(prefix="dark_bin_smoke_", ignore_cleanup_errors=True) as profile:
            # test_extension.py compares path prefixes: no short NAME~1 form
            env = dict(os.environ, BLENDER_USER_RESOURCES=os.path.realpath(profile))
            run = [blender, "-b", "--python-exit-code", "1", "--python"]
            for cmd in ([blender, "--command", "extension", "install-file", "-r", "user_default", "-e", str(zip_path)],
                        [*run, str(REPO / "tests" / "wrapper" / "test_operator.py"), "--", "--installed"],
                        [*run, str(REPO / "tests" / "blender" / "test_extension.py")]):
                print(">", " ".join(cmd), flush=True)
                subprocess.run(cmd, env=env, cwd=REPO, check=True)


def extension(wheels, blenders, out, require=(), run_smoke=False):
    info = build_info("dark_bin", manifest_version())
    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        (tmp / "build_info.json").write_text(json.dumps(info, indent=2) + "\n", "utf-8", newline="\n")
        triples = [t for ts in TRIPLES.values() for t in ts] if require else [host_triple()]
        (tmp / "THIRD_PARTY_LICENSES.txt").write_text(third_party(REPO / "core", "darkbsp-py", triples), "utf-8", newline="\n")
        cmd = [sys.executable, str(REPO / "tools" / "build_zip.py"), "--wheels", str(wheels), "--out", str(tmp / "zip"),
               "--add", str(tmp / "build_info.json"), "--add", str(tmp / "THIRD_PARTY_LICENSES.txt")]
        for b in blenders:
            cmd += ["--blender", b]
        sys.stdout.flush()
        subprocess.run(cmd, check=True)
        built = tmp / "zip" / f"dark_bin-{info['version']}.zip"
        verify_extension(built, require)
        target = out / zip_name("dark_bin", info)
        shutil.move(built, target)
    if run_smoke:
        smoke(target, blenders)
    print("release file", target)
    return target


def viewer2(exe, platform, out):
    info = build_info("viewer2", viewer_version())
    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    exe = Path(exe)
    font = "ProggyClean.ttf (Tristan Grimmer, MIT) is embedded by macroquad."
    files = {
        exe.name: exe.read_bytes(),
        "LICENSE": (REPO / "LICENSE").read_bytes(),
        "README.md": (REPO / "tools" / "viewer2" / "README.md").read_bytes(),
        "THIRD_PARTY_LICENSES.txt": third_party(REPO / "tools" / "viewer2", "viewer2", [VIEWER_TRIPLES[platform]],
                                                font).encode(),
        "build_info.json": (json.dumps(info, indent=2) + "\n").encode(),
    }
    target = out / zip_name("viewer2", info, platform)
    with zipfile.ZipFile(target, "w") as z:
        for name, data in files.items():
            entry = zipfile.ZipInfo("viewer2/" + name, date_time=time.localtime()[:6])
            entry.compress_type = zipfile.ZIP_DEFLATED
            entry.external_attr = (0o100755 if name == exe.name else 0o100644) << 16  # keeps Linux/macOS runnable
            z.writestr(entry, data)
    print("release file", target)
    return target


def sha256_of(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write_sums(files):
    """SHA256SUMS beside the files, in the format of sha256sum (and of the release workflow)."""
    target = Path(files[0]).parent / "SHA256SUMS"
    target.write_bytes("".join(f"{sha256_of(f)}  {Path(f).name}\n" for f in sorted(files)).encode())
    print(target.read_text(), end="")
    return target


def host_triple():
    return next(line.split()[1] for line in out_of("rustc", "-vV").splitlines() if line.startswith("host:"))


def bash():
    """Git's bash: on Windows a plain "bash" can be WSL's."""
    if sys.platform != "win32":
        return "bash"
    return str(Path(out_of("git", "--exec-path")).parents[2] / "bin" / "bash.exe")


def local(blenders, out, run_smoke):
    cargo_bin = Path.home() / ".cargo" / "bin"
    os.environ["PATH"] = f"{cargo_bin}{os.pathsep}{os.environ['PATH']}"
    target_dir = Path(os.environ.get("CARGO_TARGET_DIR") or REPO / "tools" / "viewer2" / "target")
    platform = {"win32": "win64", "linux": "linux-x64", "darwin": "macos-arm64"}[sys.platform]
    with tempfile.TemporaryDirectory() as wheels:  # fresh: no wheel of an earlier build slips in
        env = dict(os.environ, WHEEL_DIR=Path(wheels).as_posix())
        env.pop("CARGO_TARGET_DIR", None)
        subprocess.run([bash(), "core/build_wheel.sh", "--locked"], cwd=REPO, env=env, check=True)
        zips = [extension(wheels, blenders, out, run_smoke=run_smoke)]
    subprocess.run(["cargo", "build", "--release", "--locked"], cwd=REPO / "tools" / "viewer2", check=True)
    exe = target_dir / "release" / ("viewer2.exe" if sys.platform == "win32" else "viewer2")
    zips.append(viewer2(exe, platform, out))
    write_sums(zips)


def main(argv):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="command", required=True)
    p = sub.add_parser("version")
    p.add_argument("--tag")
    p = sub.add_parser("extension")
    p.add_argument("--wheels", required=True)
    p.add_argument("--blender", action="append", default=[])
    p.add_argument("--blender-dir")
    p.add_argument("--require", default="", help="platforms that must be in the zip, comma-separated")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--out", required=True)
    p = sub.add_parser("viewer2")
    p.add_argument("--exe", required=True)
    p.add_argument("--platform", required=True, choices=VIEWER_TRIPLES)
    p.add_argument("--out", required=True)
    p = sub.add_parser("local")
    p.add_argument("--blender", action="append", required=True)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--out", default=str(REPO / "dist" / "release"))
    a = ap.parse_args(argv)

    if a.command == "version":
        if a.tag:
            check_tag(a.tag)
        print(f"dark_bin {manifest_version()}, viewer2 {viewer_version()}")
    elif a.command == "extension":
        blenders = a.blender or (fetch_blenders(a.blender_dir) if a.blender_dir else [])
        if not blenders:
            ap.error("give --blender or --blender-dir")
        extension(a.wheels, blenders, a.out, [p for p in a.require.split(",") if p], a.smoke)
    elif a.command == "viewer2":
        viewer2(a.exe, a.platform, a.out)
    else:
        local(a.blender, a.out, a.smoke)


if __name__ == "__main__":
    main(sys.argv[1:])
