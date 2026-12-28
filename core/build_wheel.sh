#!/usr/bin/env bash
# Builds the abi3 wheel with the windows-gnu workaround of spike/wheel_smoke/README.md and
# copies the native module next to the Python sources, so tests can import it from core/python.
#   bash core/build_wheel.sh
set -euo pipefail
cd "$(dirname "$0")"
export PATH="$HOME/.cargo/bin:$PATH"
PY="$(uv python find 3.11)"
export PYO3_USE_RAW_DYLIB=0
export PYO3_CROSS_LIB_DIR="$(dirname "$PY")/libs"
maturin build --release -i "$PY"
"$PY" -I -c "
import glob, zipfile
whl = sorted(glob.glob('target/wheels/darkbsp-*.whl'))[-1]
z = zipfile.ZipFile(whl)
name = next(n for n in z.namelist() if n.endswith('.pyd') or n.endswith('.so'))
open('python/darkbsp/' + name.split('/')[-1], 'wb').write(z.read(name))
print('wheel:', whl)
"
