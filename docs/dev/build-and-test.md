# Build, test, package

## What you need

- Windows. There are no builds for other platforms yet.
- Rust with the GNU toolchain, and `maturin`. The build script contains the linker workaround from
  [the spike](../../spike/wheel_smoke/README.md).
- `uv` with Python 3.11.
- Python 3.11 or newer for the scripts. They need no packages.
- Blender 4.2 LTS, 4.5 LTS and 5.3. The portable zips are fine.

Run the commands in Git Bash, from the repository root. Set these variables first, with forward slashes:

```bash
export PATH="$HOME/.cargo/bin:$PATH"
B42=/path/to/blender-4.2/blender.exe
B45=/path/to/blender-4.5/blender.exe
B53=/path/to/blender-5.3/blender.exe
PY311="$(uv python find 3.11)"
# Blender must not touch your real settings: a throwaway folder, as a full Windows path
export BLENDER_USER_RESOURCES="$(cygpath -w -l "$TEMP")\\dark_bin_tests"
```

`BLENDER_USER_RESOURCES` must be a full Windows path. `test_extension.py` compares path prefixes. It fails with
mixed slashes or a short `NAME~1` path.

## Build

```bash
bash core/build_wheel.sh                              # wheel, and the native module for core/python
(cd tools/order_check && cargo build --release)       # the checker; some tests use it
```

Without the first command, `core/python/darkbsp` uses its stub. The stub does not sort, and the report says so.
`test_greedy.py`, `test_unsplit.py`, `test_merge.py`, `test_split.py`, `test_visible.py`, `test_import.py` and `test_operator.py` then
fail on purpose.
`test_mtl.py` and `test_material_builder.py` also fail: the material builder has no stub.
`test_determinism.py` skips.

## Test

All tests that need no Blender, as CI runs them (`.github/workflows/ci.yml`):

```bash
bash tools/release/test.sh
```

One by one:

```bash
# Rust
(cd core && cargo test --release --locked -p darkbsp -p newdark-mtl)   # newdark-mtl: the .mtl rules
(cd tools/order_check && cargo test --release)
(cd tools/ndv && cargo test --release --locked)

# Python, no Blender
python tests/test_regression.py              # writer gives the fixtures byte for byte
python tests/test_binreader.py               # reader round trip
python tests/test_json_models.py             # writer on the raw test models
python tests/test_bin_to_ir.py               # reader to IR to writer, damaged files
python tests/wrapper/test_encode.py          # result encoder
python tests/wrapper/test_gifread.py         # GIF reader, hostile files
python tests/wrapper/test_mtl.py             # darkbsp.mtl, the .mtl rules from Python; needs the native core
python tests/wrapper/test_features.py        # material switches
python tests/wrapper/test_full_speed.py      # Windows slowdown off during an export, then as before
python tests/wrapper/test_background.py      # build on a thread, progress, cancel; needs the native core
python tests/wrapper/test_build_zip.py       # wheel versions in the zip
python tests/wrapper/test_release.py         # release script: tag, names, sums, zip contents, licences
python tests/wrapper/test_unsplit.py         # undo BSP cuts, needs the native core
python tests/wrapper/test_merge.py           # merge faces before the tree, needs the native core
python tests/wrapper/test_fallback.py        # which way a model that is too big goes, made-up builds
python tests/wrapper/test_split.py           # split planes set by hand, needs the native core
"$PY311" tests/wrapper/test_determinism.py   # same model, same bytes; needs the native core
"$PY311" tests/wrapper/test_greedy.py        # core to .bin to checker
"$PY311" core/tests/test_darkbsp.py          # Python API of the core
python tools/order_check/test_roundtrip.py   # core to .bin to reader to checker
python bench/models/gen_models.py --check    # simple models against their claimed cuts

# In Blender, once per version ($B45, $B53)
"$B53" -b --factory-startup --python-exit-code 1 --python tests/test_regression.py
"$B53" -b --factory-startup --python-exit-code 1 --python tests/wrapper/test_greedy.py
"$B53" -b --factory-startup --python-exit-code 1 --python tests/wrapper/test_operator.py
"$B53" -b --factory-startup --python-exit-code 1 --python tests/wrapper/test_see_through.py
"$B53" -b --factory-startup --python-exit-code 1 --python tests/blender/test_split.py
"$B53" -b --factory-startup --python-exit-code 1 --python tests/blender/test_visible.py
"$B53" -b --factory-startup --python-exit-code 1 --python tests/blender/test_import.py
"$B53" -b --factory-startup --python-exit-code 1 --python tests/blender/test_export_files.py
"$B53" -b --factory-startup --python-exit-code 1 --python tests/blender/test_light.py
"$B53" -b --factory-startup --python-exit-code 1 --python tests/blender/test_joints.py
"$B53" -b --factory-startup --python-exit-code 1 --python tests/blender/test_materials.py
"$B53" -b --factory-startup --python-exit-code 1 --python tests/blender/test_material_ui.py
"$B53" -b --factory-startup --python-exit-code 1 --python tests/blender/test_material_import.py
"$B53" -b --factory-startup --python-exit-code 1 --python tests/blender/test_material_builder.py  # needs the native core
```

- Three tests need a window and simulated input: `gui_export_dialog.py`, `gui_material_ui.py` and
  `gui_material_builder.py`. They need `--enable-event-simulate`, and Blender 4.5 also `--gpu-backend vulkan`
  ([how to run them](../../tests/README.md#in-blender-each-with-b45-and-b53)).
- [tests/README.md](../../tests/README.md) says what each file covers and how to regenerate fixtures.
- `python tests/models/gen_models.py` rewrites the test models. `git diff` must stay empty after it.

## Package

```bash
DIST="$(cygpath -m "$TEMP")/dark_bin_dist"
python tools/build_zip.py --blender "$B45" --blender "$B53" --wheels core/target/wheels --out "$DIST"
```

This command:

1. puts the wheel into the extension
2. builds the zip with the first Blender
3. validates the zip with every Blender

Without `--wheels` the zip contains only the stub. The zip also gets `LICENSE` and `NOTICE`. Release zips are made
differently: see [Releases](release.md).

Then install the zip and test it in each version:

```bash
"$B53" --command extension install-file -r user_default -e "$DIST/dark_bin-0.6.0.zip"
"$B53" -b --python-exit-code 1 --python tests/wrapper/test_operator.py -- --installed
"$B53" -b --python-exit-code 1 --python tests/blender/test_extension.py
```

Do not add `--factory-startup` to the last two commands. It would switch the installed extension off.

### Updating an installed extension

Blender keeps an installed wheel if the new one has the same name and version. `build_zip.py` therefore puts a
hash of the content into the wheel version (`0.1.0+<hash>`). A zip with a changed core then replaces the old core.

Zips built before commit `8974bda` (2026-12-25) do not have this hash. All of them carry `darkbsp 0.1.0`:

- Installing one over another updates the Python files but **keeps the old Rust core**.
- Typical sign: a model that needs the relaxed order is refused with "this core did not confirm it".
- Fix: remove the extension, then install the zip.

```bash
"$B53" --command extension remove dark_bin
```

In a fresh profile Blender also prints an error about the folder `blender_org`. It does no harm.

## Release

A release is made from a version tag: [release.md](release.md).

Separately, `.github/workflows/addon-package.yml` builds and tests the extension on pull requests and pushes to `main`,
and when started by hand. The zip is an artifact of the run. It runs `tools/ci.sh`, which you can run too:

```bash
bash tools/ci.sh "$B42" "$B45" "$B53" "$(cygpath -m "$TEMP")/dark_bin_ci"
```

It does not run the two window tests. Run them yourself before a release.
