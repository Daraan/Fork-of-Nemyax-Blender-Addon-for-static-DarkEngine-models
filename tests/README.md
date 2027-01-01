# Tests

Blender: portable builds from `%USERPROFILE%\tools\blender\README.txt`. Always set
`BLENDER_USER_RESOURCES` to a throwaway folder so the real Blender config is never touched.
Commands are PowerShell, run from the repo root.

```powershell
$B45 = "$HOME\tools\blender\4.5.18\blender-4.5.18-windows-x64\blender.exe"
$B53 = "$HOME\tools\blender\5.3.1\blender-5.3.1-windows-x64\blender.exe"
$env:BLENDER_USER_RESOURCES = "$env:TEMP\dark_bin_tests"
```

## Without Blender (stdlib Python 3.11+)

```powershell
python tests/models/gen_models.py; git diff --exit-code tests/models   # JSON regenerates identically
python tests/test_regression.py      # stored IR -> writer -> bytes == fixtures (51 cases)
python tests/test_binreader.py       # every fixture round-trips through the reader
python tests/test_json_models.py     # raw JSON models -> IR -> writer: structure == fixtures
python tests/test_bin_to_ir.py       # fixtures -> reader -> IR -> writer: same polygons; damaged files
python tests/wrapper/test_release.py # release script (tools/release/release.py); needs cargo
cargo test --release --locked -p newdark-mtl --manifest-path core/Cargo.toml   # .mtl rules, also NDV's
python addon/dark_bin/binreader.py --roundtrip tests/fixtures/subobjects.vgs.bin   # one summary
```

## In Blender (each with `$B45` and `$B53`)

```powershell
# scene -> IR -> writer -> bytes == fixtures; also checks the IR equals tests/fixtures/ir
& $B45 -b --factory-startup --python-exit-code 1 --python tests/test_regression.py
# importer: every fixture, one check per option and per problem of the old importer
& $B45 -b --factory-startup --python-exit-code 1 --python tests/blender/test_import.py
# light normals: Shading option, material override, transforms, sorts, import -> export
& $B45 -b --factory-startup --python-exit-code 1 --python tests/blender/test_light.py
# moving parts: which axis turns or slides
& $B45 -b --factory-startup --python-exit-code 1 --python tests/blender/test_joints.py
# draw order "By what is seen": few cuts, report, DBL, moving part, split plane; needs the native core
& $B45 -b --factory-startup --python-exit-code 1 --python tests/blender/test_visible.py
# material files (.mtl) and maps: text, names, what is kept, packed bytes, bake
& $B45 -b --factory-startup --python-exit-code 1 --python tests/blender/test_materials.py
# the .mtl export dialog, called from a script
& $B45 -b --factory-startup --python-exit-code 1 --python tests/blender/test_material_ui.py
# textures copied into txt16; one .bin per model; a failed write keeps the old file
& $B45 -b --factory-startup --python-exit-code 1 --python tests/blender/test_export_files.py
# import of .mtl files, and export > import > export; `-- cycle` or `-- files` runs one half
& $B45 -b --factory-startup --python-exit-code 1 --python tests/blender/test_material_import.py
# .mtl builder: text, controls, files, exports, preview; needs the native core (bash core/build_wheel.sh)
& $B45 -b --factory-startup --python-exit-code 1 --python tests/blender/test_material_builder.py
# operators of the built and installed extension (needs the extension steps below first)
& $B45 -b --python-exit-code 1 --python tests/blender/test_extension.py
```

In a real window, with simulated clicks (Blender 4.5 also needs `--gpu-backend vulkan`). Blender exits 0; the number of
failures is in `OUTDIR/result.txt`:

```powershell
& $B53 --factory-startup --enable-event-simulate --window-geometry 60 40 1280 800 --python tests/blender/gui_export_dialog.py -- OUTDIR
& $B53 --factory-startup --enable-event-simulate --window-geometry 60 40 1280 800 --python tests/blender/gui_material_ui.py -- OUTDIR
& $B53 --factory-startup --enable-event-simulate --window-geometry 60 40 1280 800 --python tests/blender/gui_material_builder.py -- OUTDIR
```

Do not pass `--factory-startup` to `test_extension.py`: it would ignore the user preferences in
`BLENDER_USER_RESOURCES`, so the installed extension would not be enabled.

Extension build and install (into the isolated user folder):

```powershell
New-Item -ItemType Directory -Force addon/dist | Out-Null
& $B45 --command extension build --source-dir addon/dark_bin --output-dir addon/dist
& $B45 --command extension validate addon/dist/dark_bin-0.6.0.zip
& $B45 --command extension install-file -r user_default -e addon/dist/dark_bin-0.6.0.zip
```

This zip has no BSP core: the draw order "Automatic (BSP tree)" is refused, the others work. For a complete one see
the next section.

## BSP-tree wrapper (`tests/wrapper/`)

`darkbsp` comes from `core/python` (repo runs) or the extension's wheel (`--installed`).
`bash core/build_wheel.sh` builds the native module into `core/python/darkbsp/`; without it the
package falls back to its pure-Python stub (no sorting), and `test_greedy.py` fails on purpose.

```powershell
$PY311 = uv python find 3.11
python tests/wrapper/test_encode.py   # Result path == .none fixtures; hand-built split Result round trip
& $PY311 tests/wrapper/test_greedy.py # native core, strategy greedy: cuts, budgets, planes, lights, DBL, free and sweep planes, child joints; every file through order_check
& $B45 -b --factory-startup --python-exit-code 1 --python tests/wrapper/test_greedy.py   # same, from scenes
python tests/wrapper/test_unsplit.py  # native core: cut models come back bit for bit (17 models, 5 variants, DTrees)
python tests/wrapper/test_merge.py    # native core: export option "Merge faces" (hand-built cases; 19 models as they are, triangulated, subdivided)
python tests/wrapper/test_fallback.py  # which way a model that is too big goes; made-up builds, no core needed
python tests/wrapper/test_split.py    # native core: split planes set by hand, faces left out, helper objects
python tests/wrapper/test_background.py  # native core: darkbsp.start gives the same tree, progress, cancel
python tests/wrapper/test_full_speed.py  # the Windows slowdown is off during an export, then as before
python tests/wrapper/test_gifread.py  # GIF reader: pixels, damaged files; no core needed
python tests/wrapper/test_mtl.py      # native core: darkbsp.mtl (names, numbers, callbacks, errors)
python tests/wrapper/test_build_zip.py  # wheel versions in the zip; no core needed
& $PY311 tests/wrapper/test_determinism.py  # native core: same model, same bytes in every run
python tests/wrapper/test_features.py # material switches (DBL, bright, TRANSP / ILLUM): DBL copies, bright type, aux values
& $B45 -b --factory-startup --python-exit-code 1 --python tests/wrapper/test_operator.py   # repo add-on
& $B45 -b --factory-startup --python-exit-code 1 --python tests/wrapper/test_see_through.py
& $B45 -b --factory-startup --python-exit-code 1 --python tests/blender/test_split.py
```

Zip with the core inside, built and validated by `tools/build_zip.py` (`--wheels DIR` for the
native wheel; without it a stub-only zip from `--stub-src`, default `core/python/darkbsp`; without
either the zip has no darkbsp). With the native wheel:

```powershell
bash core/build_wheel.sh   # core/target/wheels/darkbsp-0.1.0-cp311-abi3-win_amd64.whl
python tools/build_zip.py --blender $B45 --blender $B53 --wheels core/target/wheels --out "$env:TEMP\dark_bin_dist"
# per version, in a fresh isolated folder:
$env:BLENDER_USER_RESOURCES = "$env:TEMP\dark_bin_install\4.5.18"
& $B45 --command extension install-file -r user_default -e "$env:TEMP\dark_bin_dist\dark_bin-0.6.0.zip"
& $B45 -b --python-exit-code 1 --python tests/wrapper/test_operator.py -- --installed
& $B45 -b --python-exit-code 1 --python tests/blender/test_extension.py
```

## Regenerating data

- Fixtures (only when deliberately changing the baseline; they come from the minimally fixed main
  exporter, see `fixtures/README.md`):
  `& $B45 -b --factory-startup --python-exit-code 1 --python tests/blender/capture_fixtures.py -- <dir>`
  then compare `<dir>` with the same run in `$B53`, and copy the files and `expected.txt`.
- IR dumps `fixtures/ir/*.json.gz` (after an intended IR change):
  `& $B45 -b --factory-startup --python-exit-code 1 --python tests/test_regression.py -- --dump-ir`

## Files

| Path | What |
|---|---|
| `models/` | synthetic JSON models, generator, schema (`models/README.md`), `DTrees292.blend` |
| `blender/load_model.py` | JSON model -> Blender scene |
| `blender/cases.py` | the export cases (models, DTrees tree, vertex-group / joint / origin variants) |
| `blender/capture_fixtures.py` | fixtures from `fixtures/main_fixed/` |
| `blender/capture_features.py` | `features*` fixtures from this repo's exporter (main lacks the features) |
| `blender/test_joints.py` | moving parts: the limited axis X, Y or Z, the geometry unchanged, report lines, import -> export (Blender) |
| `blender/test_visible.py` | draw order *By what is seen* from scenes: cuts, report, double-sided faces, a moving part, a split plane, a flat model (native core) |
| `blender/test_light.py` | light normals: Shading / material override, transforms, sorts, import round trip, sizes |
| `blender/test_materials.py` | `.mtl` files and maps: copy and bake, file states, one texture for two materials, sources that are safe, the scene left alone |
| `blender/test_import.py` | importer: every fixture, every option |
| `blender/test_export_files.py` | textures copied into `txt16`; batch export, one `.bin` per model; a failed write keeps the old file |
| `wrapper/test_gifread.py` | GIF reader without Blender: pixels, growing code size, damaged files |
| `blender/test_material_ui.py` | the `.mtl` dialog without a window |
| `blender/gui_material_ui.py` | the `.mtl` dialog in a real window, with simulated clicks |
| `blender/test_material_builder.py` | the `.mtl` builder without a window: text and controls, undo, files and backups, built files stay safe, exports, preview (native core) |
| `blender/gui_material_builder.py` | the builder's panel in a real window: one undo per slider drag, small pictures, add menu, typing followed, mirror ball, speed |
| `wrapper/test_mtl.py` | `darkbsp.mtl`: the way from Python to the Rust rules (plain Python, native core) |
| `blender/gui_export_dialog.py` | the `.bin` export and import dialogs, report panel and material panel in a real window, with simulated clicks; the export in the background and every way it can end |
| `blender/test_extension.py` | operator smoke test of the installed extension |
| `fixtures/` | `.bin` fixtures, `expected.txt`, IR dumps, the minimally fixed main exporter |
| `test_regression.py` | byte regression (Blender or plain Python) |
| `test_binreader.py` | reader round trip and consistency |
| `test_json_models.py` | writer on the raw JSON models via `addon/dark_bin/testmodel.py` (structural) |
| `test_bin_to_ir.py` | reader to IR to writer; damaged files (plain Python) |
| `wrapper/test_encode.py` | Result encoder: fixture parity, split-node round trip (plain Python) |
| `wrapper/test_build_zip.py` | build_zip wheel versions from content, so a changed core replaces the installed one (plain Python) |
| `wrapper/test_release.py` | release script: tag check, file names, SHA256SUMS, zip contents, licence list (plain Python, cargo) |
| `wrapper/test_greedy.py` | native core, strategy greedy, end to end to binreader (plain Python or Blender) |
| `wrapper/test_features.py` | `features*` fixtures and the IR transforms, via binreader (plain Python) |
| `wrapper/test_merge.py` | `merge_faces.py`: what merges, corners on straight edges, the choice between the two trees, undo of cuts; folding after the tree, checked per triangle and with `order_check` (plain Python, native core) |
| `wrapper/test_unsplit.py` | undo of BSP cuts, bit for bit (plain Python, native core) |
| `wrapper/test_background.py` | `darkbsp.start`: same tree as `build`, progress, cancel (plain Python, native core) |
| `wrapper/test_full_speed.py` | the Windows slowdown is off during an export, then as before (plain Python) |
| `wrapper/test_determinism.py` | same model, same bytes in every run (plain Python, native core) |
| `wrapper/test_operator.py` | BSP-tree export operator, report, repair, relaxed-order fallback, selection (Blender) |
| `wrapper/test_fallback.py` | a model that is too big: overhang, order by what is seen or relaxed order, and the report text (plain Python, made-up builds) |
| `wrapper/test_split.py` | split planes set by hand without Blender: `writer.split_off`, the file without the dropped faces byte for byte, the tree with keep, drop and `TRANSP` 100, *Merge faces*, the report (plain Python, native core) |
| `blender/test_split.py` | the same from scenes: the material setting, `TRANSP` 100, helper objects, origin, every draw order, batch (Blender) |
| `wrapper/test_see_through.py` | *Only see-through faces* and *Leave out hidden faces*: what the export reads from materials and textures, the report (Blender) |
