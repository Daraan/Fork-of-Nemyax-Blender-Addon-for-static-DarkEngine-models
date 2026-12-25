# Build, test, package

## What you need

- Windows. The other platforms are not built yet.
- Rust with the GNU toolchain, `maturin`, and `uv` with a Python 3.11. The build script contains the
  linker workaround from [the spike](../../spike/wheel_smoke/README.md).
- Any Python 3.11 or newer for the scripts. No packages are needed.
- Blender 4.5 LTS and 5.3; the portable zips are fine.

Commands are for Git Bash, from the repository root. Set these first, with forward slashes:

```bash
export PATH="$HOME/.cargo/bin:$PATH"
B45=/path/to/blender-4.5/blender.exe
B53=/path/to/blender-5.3/blender.exe
PY311="$(uv python find 3.11)"
# Blender must not touch your real settings: a throwaway folder, as a full Windows path
export BLENDER_USER_RESOURCES="$(cygpath -w -l "$TEMP")\\dark_bin_tests"
```

A Windows path matters: `test_extension.py` compares path prefixes and fails if the variable has mixed slashes
or a short `NAME~1` path.

## Build

```bash
bash core/build_wheel.sh                              # wheel, and the native module for core/python
(cd tools/order_check && cargo build --release)       # the checker; some tests use it
```

Without the first step `core/python/darkbsp` falls back to its stub. The stub does not sort, says so in the
report, and `test_greedy.py` fails on purpose.

## Test

```bash
# Rust
(cd core && cargo test --release -p darkbsp)
(cd tools/order_check && cargo test --release)

# Python, no Blender
python tests/test_regression.py              # writer gives the fixtures byte for byte
python tests/test_binreader.py               # reader round trip
python tests/test_json_models.py             # writer on the raw test models
python tests/wrapper/test_encode.py          # result encoder
python tests/wrapper/test_features.py        # material switches
python tests/wrapper/test_build_zip.py       # wheel versions in the zip
"$PY311" tests/wrapper/test_greedy.py        # core to .bin to checker
"$PY311" core/tests/test_darkbsp.py          # Python API of the core
python tools/order_check/test_roundtrip.py   # core to .bin to reader to checker
python bench/models/gen_models.py --check    # simple models against their claimed cuts

# In Blender, once per version ($B45, $B53)
"$B53" -b --factory-startup --python-exit-code 1 --python tests/test_regression.py
"$B53" -b --factory-startup --python-exit-code 1 --python tests/wrapper/test_greedy.py
"$B53" -b --factory-startup --python-exit-code 1 --python tests/wrapper/test_operator.py
```

[tests/README.md](../../tests/README.md) says what each file covers and how to regenerate fixtures.
`python tests/models/gen_models.py` rewrites the test models; `git diff` must stay empty after it.

## Package

```bash
DIST="$(cygpath -m "$TEMP")/dark_bin_dist"
python tools/build_zip.py --blender "$B45" --blender "$B53" --wheels core/target/wheels --out "$DIST"
```

This puts the wheel into the extension, builds the zip with the first Blender and validates it with every
one. Without `--wheels` you get a zip with the stub only.

Then test the zip itself, installed, in each version:

```bash
"$B53" --command extension install-file -r user_default -e "$DIST/dark_bin-0.6.0.zip"
"$B53" -b --python-exit-code 1 --python tests/wrapper/test_operator.py -- --installed
"$B53" -b --python-exit-code 1 --python tests/blender/test_extension.py
```

No `--factory-startup` for the last two: it would switch the installed extension off.

### Updating an installed extension

Blender keeps a bundled wheel if it already has one with the same name and version. `build_zip.py`
therefore gives every wheel a version made from its content (`0.1.0+<hash>`), so a zip with a changed core
replaces the old core when it is installed over an older version.

Zips built before commit `8974bda` (2026-12-25) all carry `darkbsp 0.1.0`. Installing one of them over
another updates the Python files but **keeps the old Rust core**. A sign of it: a model that needs the relaxed
order is refused with "this core did not confirm it". With such a zip, remove the extension first and then
install:

```bash
"$B53" --command extension remove dark_bin
```
