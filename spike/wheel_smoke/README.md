# wheel_smoke: Rust (PyO3) wheel inside a Blender extension

Proves the packaging chain only: Rust crate, then an abi3 wheel built with maturin, then a Blender extension zip, then a headless install and run in Blender 4.5 LTS and 5.3. There is no BSP logic here.

- `src/lib.rs`: module `wheel_smoke` with `version()` and `sum_f32(buf)`. `sum_f32` reads any buffer-protocol object. It accepts float32 buffers (`array.array('f')`, NumPy `float32`, including non-contiguous ones, and `memoryview.cast('f')`) and raw little-endian `bytes`.
- `extension/`: `blender_manifest.toml` plus `__init__.py`, whose `register()` imports the Rust module. `extension/wheels/` is generated, not committed.
- `smoke_test.py`: runs inside Blender. It reads the default cube's vertex coordinates with `foreach_get` into `array.array('f')` and into a NumPy array, then asserts the `sum_f32` results.
- `run_smoke.ps1`: does everything below end to end.

## Prerequisites (Windows x64)

- Rust stable, host `x86_64-pc-windows-gnu` (rustup, `--default-host x86_64-pc-windows-gnu`). No MSVC needed.
- `uv tool install maturin` (1.17.0 tested), and `uv python install 3.11`.
- Portable Blender 4.5.18 and 5.3.1. Paths are in `%USERPROFILE%\tools\blender\README.txt`.

## Reproduce

```powershell
cd spike\wheel_smoke
.\run_smoke.ps1 -Blenders "C:\path\to\blender-4.5\blender.exe", "C:\path\to\blender-5.3\blender.exe"   # exits non-zero on any failure
```

The same steps by hand:

```powershell
# 1. wheel. The gnu toolchain needs two env vars, see "Toolchain notes" below.
$py = uv python find 3.11
$env:PYO3_USE_RAW_DYLIB = "0"
$env:PYO3_CROSS_LIB_DIR = Join-Path (Split-Path $py) "libs"
maturin build --release -i $py
#   -> target\wheels\wheel_smoke-0.1.0-cp311-abi3-win_amd64.whl
New-Item -ItemType Directory -Force extension\wheels
Copy-Item target\wheels\wheel_smoke-0.1.0-cp311-abi3-win_amd64.whl extension\wheels\

# 2. extension zip
$B45 = "$HOME\tools\blender\4.5.18\blender-4.5.18-windows-x64\blender.exe"
$B53 = "$HOME\tools\blender\5.3.1\blender-5.3.1-windows-x64\blender.exe"
& $B45 --command extension build --source-dir extension --output-dir dist
#   -> dist\wheel_smoke_ext-0.1.0.zip

# 3. install and run, once per version, each with its own isolated user dir
$env:BLENDER_USER_RESOURCES = "$env:TEMP\wheel_smoke_blender\4.5.18"   # fresh folder
& $B45 --command extension install-file -r user_default -e dist\wheel_smoke_ext-0.1.0.zip
& $B45 -b --python-exit-code 1 --python smoke_test.py
# repeat with $B53 and a different BLENDER_USER_RESOURCES folder
```

Do not pass `--factory-startup` to the smoke run. It skips user prefs, so the extension that `install-file -e` enabled would not load. The isolated folder has no startup.blend, so the default cube is still there.

`BLENDER_USER_RESOURCES` redirects all user dirs (config, scripts, extensions, datafiles) in both 4.5 and 5.3, per `blender --help`. Your real `%APPDATA%\Blender Foundation\Blender` is never touched.

## Expected output (5.3.1; 4.5.18 is the same except python 3.11.15 and numpy 1.26.4)

```
[smoke] blender 5.3.1, python 3.13.13
[smoke] extension enabled from prefs: True
[smoke] wheel_smoke 0.1.0 from ...\blender-5.3.1-windows-x64\extensions\.local\lib\python3.13\site-packages\wheel_smoke\__init__.py
[smoke] array.array cube co+1.5: sum_f32=36.0 expected=36.0 OK
[smoke] bytes cube co+1.5: sum_f32=36.0 expected=36.0 OK
[smoke] numpy 2.3.4
[smoke] numpy float32 cube co+1.5: sum_f32=36.0 expected=36.0 OK
[smoke] numpy non-contiguous [::2]: sum_f32=22.0 expected=22.0 OK
[smoke] ALL OK
```

## Manual GUI install

1. Build the zip as above. Optionally start Blender with `BLENDER_USER_RESOURCES` set to keep it isolated.
2. Go to Edit > Preferences > Get Extensions. Open the drop-down arrow (top right) and choose Install from Disk..., then select `dist\wheel_smoke_ext-0.1.0.zip`.
3. The add-on "Wheel Smoke" gets installed and enabled. The system console (Window > Toggle System Console) shows `[wheel_smoke_ext] register: wheel_smoke 0.1.0 from ...`.
4. In the Python console: `import wheel_smoke; wheel_smoke.sum_f32(__import__('array').array('f', [1, 2, 3]))` returns `6.0`.

## Toolchain notes

- **gnu instead of MSVC.** The machine has no MSVC linker. The `stable-x86_64-pc-windows-gnu` toolchain is self-contained (mingw `ld` ships in rustup's `self-contained` dir), so the gnu target is used. The built `.pyd` imports only `python3.dll` plus system DLLs (`KERNEL32`, `msvcrt`, `ntdll`, `WS2_32`, `USERENV`, `bcryptprimitives`, `api-ms-win-core-synch`). It does not need `libgcc_s`/`libwinpthread` DLLs. Both Blender builds ship `python3.dll`.
- **`PYO3_USE_RAW_DYLIB=0` + `PYO3_CROSS_LIB_DIR`.** By default pyo3-ffi 0.30 uses `raw-dylib` linking. On windows-gnu rustc then runs `dlltool.exe`, which is not on PATH. Even rustup's self-contained `dlltool.exe` fails with `dlltool.exe: CreateProcess`, probably because the GNU assembler it spawns is missing (unverified). The workaround is to opt out of raw-dylib and link the real `python3.lib` from the uv Python 3.11 `libs` folder. Setting `PYO3_USE_RAW_DYLIB=0` without `PYO3_CROSS_LIB_DIR` also fails, for an unexamined reason.
- An MSVC-target release build (cargo-xwin or VS Build Tools) is untested. The gnu `.pyd` links `msvcrt.dll` while Python uses the UCRT. That is fine as long as no CRT objects (FILE*, malloc/free) cross the boundary, which PyO3 does not do.
