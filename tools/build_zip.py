"""Build the dark_bin extension zip, with the darkbsp core inside, and validate it.

    python tools/build_zip.py --blender B45 [--blender B53] [--wheels DIR] [--stub-src DIR] [--out DIR]
                              [--add FILE]

- --wheels DIR: every *.whl in DIR goes into the zip (the native darkbsp wheel; it carries its own
  pure-Python stub fallback). The manifest gets `wheels` and the `platforms` of their tags.
- otherwise, a stub-only zip: the pure-Python package in --stub-src (default core/python/darkbsp)
  is packed into a py3-none-any wheel. Without that package the zip has no darkbsp at all; the
  "BSP tree" sort then refuses with "darkbsp missing". The script says which case it built.
- Every wheel gets the version `<its version>+<hash of its files>`, so installing a zip with a
  changed core over an older one replaces the core (Blender keeps an installed wheel whose
  name and version it already has).
- LICENSE and NOTICE go into the zip, and every --add FILE (tools/release/release.py adds
  build_info.json and THIRD_PARTY_LICENSES.txt). testmodel.py is for tests and stays out.
- The zip is built with the first --blender and validated with every --blender
  (`blender --command extension validate`). Each Blender runs with its own throwaway
  BLENDER_USER_RESOURCES, so the real Blender config is never touched.
Stdlib only. Exit code 0 only if the build and every validation pass.
"""

import argparse
import base64
import glob
import hashlib
import os
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SOURCE = os.path.join(REPO, "addon", "dark_bin")
PLATFORMS = [(r"win_amd64", "windows-x64"), (r"(manylinux|linux).*_x86_64", "linux-x64"),
             (r"macosx.*_arm64", "macos-arm64"), (r"macosx.*_x86_64", "macos-x64")]


def platforms_of(wheel):
    tag = os.path.basename(wheel)[:-4].split("-")[-1]
    if tag == "any":
        return []
    for pattern, name in PLATFORMS:
        if re.search(pattern, tag):
            return [name]
    raise SystemExit(f"unknown platform tag {tag!r} in {wheel}")


def stub_wheel(pkg_dir, out_dir, version="0.0.0"):
    """A py3-none-any wheel of the pure-Python package in pkg_dir."""
    name = os.path.basename(os.path.normpath(pkg_dir))
    dist = f"{name}-{version}.dist-info"
    files = {}
    for path in sorted(glob.glob(os.path.join(pkg_dir, "**", "*"), recursive=True)):
        # skip the native module core/build_wheel.sh copies in: a none-any wheel stays pure Python
        if (os.path.isfile(path) and "__pycache__" not in path
                and not os.path.basename(path).startswith("_native")):
            with open(path, "rb") as f:
                files[f"{name}/" + os.path.relpath(path, pkg_dir).replace(os.sep, "/")] = f.read()
    files[f"{dist}/METADATA"] = f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n".encode()
    files[f"{dist}/WHEEL"] = (b"Wheel-Version: 1.0\nGenerator: tools/build_zip.py\n"
                              b"Root-Is-Purelib: true\nTag: py3-none-any\n")
    files[f"{dist}/RECORD"] = record(files, dist)
    path = os.path.join(out_dir, f"{name}-{version}-py3-none-any.whl")
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        for arc, data in files.items():
            z.writestr(arc, data)
    return path


def record(files, dist):
    """RECORD of a wheel whose other members are `files` (arcname -> bytes)."""
    rows = []
    for arc, data in files.items():
        digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode()
        rows.append(f"{arc},sha256={digest},{len(data)}")
    return ("\n".join(rows + [f"{dist}/RECORD,,"]) + "\n").encode()


def content_versioned(path):
    """Rewrite the wheel at `path` to version `<version>+<hash of its package files>` and return
    the new path. Blender keys installed wheels by their dist-info directory name and keeps one
    whose name it already has (wheel_manager.apply_action), so a changed core with an unchanged
    version would never replace the old one."""
    with zipfile.ZipFile(path) as z:
        files = {i.filename: z.read(i) for i in z.infolist() if not i.is_dir()}
    dist = next(n.split("/")[0] for n in files if n.endswith(".dist-info/METADATA"))
    name, version = dist[:-len(".dist-info")].rsplit("-", 1)
    h = hashlib.sha256()
    for arc in sorted(n for n in files if not n.startswith(dist + "/")):
        h.update(arc.encode() + b"\0" + hashlib.sha256(files[arc]).digest())
    version = f"{version.split('+')[0]}+{h.hexdigest()[:12]}"  # PEP 440 local version label
    new_dist = f"{name}-{version}.dist-info"
    out = {}
    for arc, data in files.items():
        if arc.startswith(dist + "/"):
            if arc == f"{dist}/RECORD":
                continue
            arc = new_dist + arc[len(dist):]
            if arc == f"{new_dist}/METADATA":
                data = re.sub(rb"(?m)^Version: .*$", f"Version: {version}".encode(), data, count=1)
        out[arc] = data
    out[f"{new_dist}/RECORD"] = record(out, new_dist)
    tags = os.path.basename(path)[:-4].split("-")[2:]
    new_path = os.path.join(os.path.dirname(path), "-".join([name, version] + tags) + ".whl")
    os.remove(path)
    with zipfile.ZipFile(new_path, "w", zipfile.ZIP_DEFLATED) as z:
        for arc, data in out.items():
            z.writestr(arc, data)
    return new_path


def run(blender, args, user_dir):
    env = dict(os.environ, BLENDER_USER_RESOURCES=user_dir)
    print(">", os.path.basename(os.path.dirname(blender)), " ".join(args), flush=True)
    return subprocess.run([blender] + args, env=env).returncode


def main(argv):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--blender", action="append", required=True, help="blender.exe (repeat)")
    ap.add_argument("--wheels", help="directory with the darkbsp wheel(s)")
    ap.add_argument("--stub-src", default=os.path.join(REPO, "core", "python", "darkbsp"),
                    help="pure-Python darkbsp package for a stub-only zip")
    ap.add_argument("--out", default=os.path.join(REPO, "addon", "dist"))
    ap.add_argument("--add", action="append", default=[], help="file to put beside the add-on (repeat)")
    a = ap.parse_args(argv)

    tmp = tempfile.mkdtemp(prefix="dark_bin_zip_")
    stage = os.path.join(tmp, "dark_bin")
    shutil.copytree(SOURCE, stage, ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "wheels", "testmodel.py"))
    for path in [os.path.join(REPO, "LICENSE"), os.path.join(REPO, "NOTICE")] + a.add:  # GPL: the text travels along
        shutil.copy(path, stage)
    wheel_dir = os.path.join(stage, "wheels")
    os.makedirs(wheel_dir)

    wheels = sorted(glob.glob(os.path.join(a.wheels, "*.whl"))) if a.wheels else []
    if a.wheels and not wheels:
        raise SystemExit(f"no *.whl in {a.wheels}")
    if wheels:
        kind = "with wheels: "  # + the content-versioned names below
        for w in wheels:
            shutil.copy(w, wheel_dir)
    elif os.path.isfile(os.path.join(a.stub_src, "__init__.py")):
        kind = f"STUB-ONLY (no native wheel): pure-Python darkbsp from {a.stub_src}"
        stub_wheel(a.stub_src, wheel_dir)
    else:
        kind = ("WITHOUT darkbsp (no wheels, no stub package): the BSP tree sort will"
                " refuse with 'darkbsp missing'")
    names = sorted(os.path.basename(content_versioned(w))
                   for w in glob.glob(os.path.join(wheel_dir, "*.whl")))
    if wheels:
        kind += ", ".join(names)
    if names:
        platforms = sorted({p for n in names for p in platforms_of(n)})
        extra = f"wheels = [{', '.join(repr('./wheels/' + n) for n in names)}]\n"
        if platforms:
            extra += f"platforms = [{', '.join(repr(p) for p in platforms)}]\n"
        manifest = os.path.join(stage, "blender_manifest.toml")
        with open(manifest, encoding="utf-8") as f:
            text = f.read()
        i = text.index("\n[")  # top-level keys must come before the first table
        with open(manifest, "w", encoding="utf-8") as f:
            f.write(text[:i] + "\n" + extra.replace("'", '"') + text[i:])
    else:
        os.rmdir(wheel_dir)

    os.makedirs(a.out, exist_ok=True)
    users = os.path.join(tmp, "user")
    if run(a.blender[0], ["--command", "extension", "build", "--source-dir", stage,
                          "--output-dir", a.out], os.path.join(users, "build")):
        raise SystemExit("extension build failed")
    with open(os.path.join(stage, "blender_manifest.toml"), encoding="utf-8") as f:
        version = re.search(r'^version = "([^"]+)"', f.read(), re.M).group(1)
    zip_path = os.path.join(a.out, f"dark_bin-{version}.zip")
    bad = [b for i, b in enumerate(a.blender)
           if run(b, ["--command", "extension", "validate", zip_path], os.path.join(users, str(i)))]
    shutil.rmtree(tmp, ignore_errors=True)
    with zipfile.ZipFile(zip_path) as z:
        missing = [n for n in ("LICENSE", "NOTICE") if n not in z.namelist()]
    if missing:
        raise SystemExit(f"{zip_path} lacks {', '.join(missing)}")
    print(f"built {zip_path}\n  {kind}")
    if bad:
        print("validation FAILED with: " + ", ".join(bad))
        return 1
    print(f"validated with {len(a.blender)} Blender build(s)")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
