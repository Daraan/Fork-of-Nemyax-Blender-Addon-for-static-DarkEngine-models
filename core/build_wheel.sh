#!/usr/bin/env bash
# Builds the abi3 wheel (on windows-gnu with the workaround of spike/wheel_smoke/README.md) and
# copies the native module next to the Python sources, so tests can import it from core/python.
#   bash core/build_wheel.sh [maturin options, e.g. --locked]
# PY: the Python to build for (default: uv's 3.11). WHEEL_DIR: where the wheel goes (default
# core/target/wheels; a relative path counts from core/).
set -euo pipefail
cd "$(dirname "$0")"
export PATH="$HOME/.cargo/bin:$PATH"
PY="${PY:-$(uv python find 3.11)}"
WHEEL_DIR="${WHEEL_DIR:-target/wheels}"
if rustc -vV | grep -q 'host: .*-windows-gnu'; then
    export PYO3_USE_RAW_DYLIB=0
    export PYO3_CROSS_LIB_DIR="$(dirname "$PY")/libs"
fi
maturin build --release -i "$PY" --out "$WHEEL_DIR" "$@"
"$PY" -I -c "
import glob, os, sys, zipfile
whl = max(glob.glob(os.path.join(sys.argv[1], 'darkbsp-*.whl')), key=os.path.getmtime)
z = zipfile.ZipFile(whl)
name = next(n for n in z.namelist() if n.endswith('.pyd') or n.endswith('.so'))
open('python/darkbsp/' + name.split('/')[-1], 'wb').write(z.read(name))
print('wheel:', whl)
" "$WHEEL_DIR"
