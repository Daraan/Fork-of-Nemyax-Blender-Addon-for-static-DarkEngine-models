# Tests

Blender: portable builds from `C:\Users\DanielSperber\tools\blender\README.txt`. Always set
`BLENDER_USER_RESOURCES` to a throwaway folder so the real Blender config is never touched.
Commands are PowerShell, run from the repo root.

```powershell
$B45 = "C:\Users\DanielSperber\tools\blender\4.5.18\blender-4.5.18-windows-x64\blender.exe"
$B53 = "C:\Users\DanielSperber\tools\blender\5.3.1\blender-5.3.1-windows-x64\blender.exe"
$env:BLENDER_USER_RESOURCES = "$env:TEMP\dark_bin_tests"
```

## Without Blender (stdlib Python 3.11+)

```powershell
python tests/models/gen_models.py; git diff --exit-code tests/models   # JSON regenerates identically
python tests/test_regression.py      # stored IR -> writer -> bytes == fixtures (45 cases)
python tests/test_binreader.py       # every fixture round-trips through the reader
python tests/test_json_models.py     # raw JSON models -> IR -> writer: structure == fixtures
python addon/dark_bin/binreader.py --roundtrip tests/fixtures/subobjects.vgs.bin   # one summary
```

## In Blender (each with `$B45` and `$B53`)

```powershell
# scene -> IR -> writer -> bytes == fixtures; also checks the IR equals tests/fixtures/ir
& $B45 -b --factory-startup --python-exit-code 1 --python tests/test_regression.py
# operators of the built and installed extension (needs the extension steps below first)
& $B45 -b --python-exit-code 1 --python tests/blender/test_extension.py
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
| `blender/test_extension.py` | operator smoke test of the installed extension |
| `fixtures/` | `.bin` fixtures, `expected.txt`, IR dumps, the minimally fixed main exporter |
| `test_regression.py` | byte regression (Blender or plain Python) |
| `test_binreader.py` | reader round trip and consistency |
| `test_json_models.py` | writer on the raw JSON models via `addon/dark_bin/testmodel.py` (structural) |
