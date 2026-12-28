"""tools/build_zip.py content_versioned, stdlib only (no Blender):

    python tests/wrapper/test_build_zip.py

A wheel gets the version `<version>+<hash of its package files>` with dist-info, METADATA,
RECORD and file name to match. Same files: same version (also when run twice); one changed file:
another version, so Blender replaces an installed core (it keeps a dist-info name it already has).
"""

import base64
import hashlib
import os
import re
import shutil
import sys
import tempfile
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.dont_write_bytecode = True  # no __pycache__ in tools/
sys.path.insert(0, os.path.join(REPO, "tools"))
import build_zip  # noqa: E402

failures = []


def check(cond, msg):
    print(("PASS " if cond else "FAIL ") + msg)
    if not cond:
        failures.append(msg)


def wheel_facts(path):
    with zipfile.ZipFile(path) as z:
        names = z.namelist()
        rec = next(n for n in names if n.endswith(".dist-info/RECORD"))
        rows = [r.split(",") for r in z.read(rec).decode().splitlines() if r]
        bad = [p for p, h, size in rows if h and (
            h != "sha256=" + base64.urlsafe_b64encode(hashlib.sha256(z.read(p)).digest()).rstrip(b"=").decode()
            or int(size) != len(z.read(p)))]
        meta = z.read(rec.replace("RECORD", "METADATA")).decode()
    version = re.search(r"(?m)^Version: (.*)$", meta).group(1)
    return {"dist": rec.split("/")[0], "version": version, "bad": bad,
            "unlisted": set(names) - {r[0] for r in rows}}


tmp = tempfile.mkdtemp()
try:
    pkg = os.path.join(tmp, "pkg", "darkbsp")
    shutil.copytree(os.path.join(REPO, "core", "python", "darkbsp"), pkg,
                    ignore=shutil.ignore_patterns("__pycache__", "_native*"))
    a = build_zip.content_versioned(build_zip.stub_wheel(pkg, tmp, "0.1.0"))
    fa = wheel_facts(a)
    check(re.fullmatch(r"0\.1\.0\+[0-9a-f]{12}", fa["version"]) is not None, f"local version: {fa['version']}")
    check(os.path.basename(a) == f"darkbsp-{fa['version']}-py3-none-any.whl"
          and fa["dist"] == f"darkbsp-{fa['version']}.dist-info", f"file and dist-info names: {os.path.basename(a)}")
    check(not fa["bad"] and not fa["unlisted"], f"RECORD matches every file: bad {fa['bad']}, unlisted {fa['unlisted']}")
    again = build_zip.content_versioned(a)
    check(os.path.basename(again) == os.path.basename(a), "run twice: same version")
    with open(os.path.join(pkg, "__init__.py"), "a", encoding="utf-8") as f:
        f.write("\n# changed core\n")
    b = build_zip.content_versioned(build_zip.stub_wheel(pkg, tmp, "0.1.0"))
    fb = wheel_facts(b)
    check(fb["version"] != fa["version"] and fb["version"].startswith("0.1.0+") and not fb["bad"],
          f"changed file: new version {fa['version']} -> {fb['version']}")
finally:
    shutil.rmtree(tmp, ignore_errors=True)

print(f"test_build_zip: {len(failures)} failed")
if failures:
    raise SystemExit(1)
