#!/usr/bin/env bash
# The build, test and package sequence of docs/dev/build-and-test.md, as .github/workflows/release.yml
# runs it. The two window tests are left out. Run in Git Bash on Windows:
#   bash tools/ci.sh BLENDER42_EXE BLENDER45_EXE BLENDER53_EXE WORKDIR
# WORKDIR is created; the extension zip ends up in WORKDIR/dist. BLENDER_USER_RESOURCES is set
# below WORKDIR, so the real Blender config is never touched.
set -euo pipefail
[ $# -eq 4 ] || { echo "usage: bash tools/ci.sh B42 B45 B53 WORKDIR" >&2; exit 2; }
B42="$(cygpath -m "$1")"
B45="$(cygpath -m "$2")"
B53="$(cygpath -m "$3")"
mkdir -p "$4"
WORK="$(cygpath -m -l "$4")"  # long form: test_extension.py fails on a NAME~1 path
cd "$(dirname "$0")/.."
export PATH="$HOME/.cargo/bin:$PATH"
uv python install 3.11
PY311="$(uv python find 3.11)"
user_dir() { export BLENDER_USER_RESOURCES="$(cygpath -w "$WORK/$1")"; }
step() { echo; echo "=== $*"; }

step build
bash core/build_wheel.sh
(cd tools/order_check && cargo build --release)

step "test: Rust"
(cd core && cargo test --release -p darkbsp -p newdark-mtl)
(cd tools/order_check && cargo test --release)

step "test: Python"
for t in tests/test_regression.py tests/test_binreader.py tests/test_json_models.py tests/test_bin_to_ir.py \
    tests/wrapper/test_{encode,gifread,features,full_speed,background,build_zip,unsplit,merge,fallback,split,mtl}.py; do
    step "$t"
    python "$t"
done
for t in tests/wrapper/test_determinism.py tests/wrapper/test_greedy.py core/tests/test_darkbsp.py; do
    step "$t"
    "$PY311" "$t"
done
python tools/order_check/test_roundtrip.py
python bench/models/gen_models.py --check

user_dir repo
for b in "$B42" "$B45" "$B53"; do
    for t in tests/test_regression.py tests/wrapper/test_greedy.py tests/wrapper/test_operator.py tests/wrapper/test_see_through.py \
        tests/blender/test_{import,export_files,light,materials,material_ui,material_import,material_builder,split,joints,visible}.py; do
        step "$b $t"
        "$b" -b --factory-startup --python-exit-code 1 --python "$t"
    done
done

step package
VERSION="$(python -c 'import tomllib; print(tomllib.load(open("addon/dark_bin/blender_manifest.toml", "rb"))["version"])')"
ZIP="$WORK/dist/dark_bin-$VERSION.zip"
# only the wheel just built: an older one in the folder would go into the zip too
python tools/build_zip.py --blender "$B42" --blender "$B45" --blender "$B53" --wheels core/target/wheels --out "$WORK/dist"

i=0
for b in "$B42" "$B45" "$B53"; do
    i=$((i + 1))
    step "installed zip: $b"
    rm -rf "$WORK/installed$i"
    user_dir "installed$i"
    "$b" --command extension install-file -r user_default -e "$ZIP"
    # no --factory-startup here: it would switch the installed extension off
    "$b" -b --python-exit-code 1 --python tests/wrapper/test_operator.py -- --installed
    "$b" -b --python-exit-code 1 --python tests/blender/test_extension.py
done
echo
echo "ci: all passed, $ZIP"
