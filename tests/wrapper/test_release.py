"""tools/release/release.py, without Blender (needs cargo for the licence list):

    python tests/wrapper/test_release.py

The tag check, file names, SHA256SUMS, the check of the extension zip, the viewer2 zip for Linux and the third-party licence list.
"""

import hashlib
import os
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.dont_write_bytecode = True  # no __pycache__ in tools/
sys.path.insert(0, str(REPO / "tools" / "release"))
import release  # noqa: E402

os.environ["PATH"] = f"{Path.home() / '.cargo' / 'bin'}{os.pathsep}{os.environ['PATH']}"
failures = []


def check(cond, msg):
    print(("PASS " if cond else "FAIL ") + msg)
    if not cond:
        failures.append(msg)


def refuses(call):
    try:
        call()
    except SystemExit as e:
        return str(e)
    return ""


version = release.manifest_version()
check(not refuses(lambda: release.check_tag("v" + version)), f"tag v{version} accepted")
check(refuses(lambda: release.check_tag("v0.0.1")) and refuses(lambda: release.check_tag(version)),
      "another version, or no v: refused")

info = {"version": "1.2.3", "commit": "0123456789abcdef"}
check(release.zip_name("dark_bin", info) == "dark_bin-1.2.3-0123456.zip", "name of the extension zip")
check(release.zip_name("viewer2", dict(info, commit="0123456789abcdef-dirty"), "win64")
      == "viewer2-1.2.3-0123456-dirty-win64.zip", "a build from a changed tree says so in its name")

tmp = Path(tempfile.mkdtemp())
try:
    (tmp / "b.zip").write_bytes(b"b")
    (tmp / "a.zip").write_bytes(b"a")
    sums = release.write_sums([tmp / "b.zip", tmp / "a.zip"]).read_bytes()
    check(sums == "".join(f"{hashlib.sha256(x.encode()).hexdigest()}  {x}.zip\n" for x in "ab").encode(),
          "SHA256SUMS: sha256sum format, sorted, LF")

    def extension_zip(*names, platforms='["windows-x64"]'):
        path = tmp / "ext.zip"
        with zipfile.ZipFile(path, "w") as z:
            z.writestr("blender_manifest.toml", f'platforms = {platforms}\nwheels = ["./wheels/x-1-cp311-abi3-win_amd64.whl"]\n')
            for name in names:
                z.writestr(name, "")
        return path

    good = ["LICENSE", "NOTICE", "build_info.json", "THIRD_PARTY_LICENSES.txt", "wheels/x-1-cp311-abi3-win_amd64.whl"]
    check(not refuses(lambda: release.verify_extension(extension_zip(*good), ["windows-x64"])), "complete zip accepted")
    check("LICENSE" in refuses(lambda: release.verify_extension(extension_zip(*good[1:]))), "no LICENSE: refused")
    check("linux-x64" in refuses(lambda: release.verify_extension(extension_zip(*good), ["linux-x64"])),
          "a required platform is missing: refused")
    check("no wheel" in refuses(lambda: release.verify_extension(
        extension_zip(*good, platforms='["windows-x64", "macos-arm64"]'))), "a declared platform without wheel: refused")

    (tmp / "viewer2").write_bytes(b"elf")
    with zipfile.ZipFile(release.viewer2(tmp / "viewer2", "linux-x64", tmp / "out")) as z:
        names = {n.removeprefix("viewer2/") for n in z.namelist()}
        check(z.filename.endswith("-linux-x64.zip") and names
              == {"viewer2", "LICENSE", "README.md", "THIRD_PARTY_LICENSES.txt", "build_info.json"}, "files of viewer2 for Linux")
        check(z.getinfo("viewer2/viewer2").external_attr >> 16 == 0o100755, "viewer2 for Linux is executable")
        check("\nwayland-sys " in z.read("viewer2/THIRD_PARTY_LICENSES.txt").decode(), "its licences are those of the Linux build")

    text = release.third_party(REPO / "core", "darkbsp-py", ["x86_64-pc-windows-msvc"])
    check("\npyo3 " in text and "\nserde_json " in text and "Apache License" in text, "crates and licence texts")
    check("order_check " not in text and "\ndarkbsp " not in text, "our own crates are not third party")
finally:
    shutil.rmtree(tmp, ignore_errors=True)

print(f"test_release: {len(failures)} failed")
if failures:
    raise SystemExit(1)
