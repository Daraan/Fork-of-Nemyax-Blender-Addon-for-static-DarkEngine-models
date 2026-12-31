#!/usr/bin/env bash
# Every test that needs no Blender and no window: what .github/workflows/ci.yml runs, also locally.
#   bash tools/release/test.sh
# PY: the Python to use (default: uv's 3.11). The list follows docs/dev/build-and-test.md.
set -euo pipefail
cd "$(dirname "$0")/../.."
export PATH="$HOME/.cargo/bin:$PATH"
export PY="${PY:-$(uv python find 3.11)}"

(cd core && cargo test --release --locked -p darkbsp -p newdark-mtl)
(cd tools/order_check && cargo test --release && cargo build --release)  # no lock file in the repository
(cd tools/viewer2 && cargo test --release --locked)
bash core/build_wheel.sh --locked

for test in \
    tests/test_regression.py tests/test_binreader.py tests/test_json_models.py tests/test_bin_to_ir.py \
    tests/wrapper/test_encode.py tests/wrapper/test_gifread.py tests/wrapper/test_features.py \
    tests/wrapper/test_mtl.py tests/wrapper/test_full_speed.py tests/wrapper/test_background.py tests/wrapper/test_build_zip.py \
    tests/wrapper/test_release.py tests/wrapper/test_unsplit.py tests/wrapper/test_merge.py tests/wrapper/test_fallback.py tests/wrapper/test_split.py \
    tests/wrapper/test_determinism.py tests/wrapper/test_greedy.py core/tests/test_darkbsp.py \
    tools/order_check/test_roundtrip.py "bench/models/gen_models.py --check"; do
    echo "== $test"
    "$PY" $test
done
echo "all tests passed"
