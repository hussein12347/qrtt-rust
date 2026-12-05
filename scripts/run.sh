#!/usr/bin/env bash
# Runs the engine from a source checkout.
#   ./scripts/run.sh --audio recitation.mp3 --export-dir out
#   ./scripts/run.sh --serve --port 8787 --home ./qhome      # local page on :8787
set -euo pipefail
HERE="$(dirname "$(readlink -f "$0")")/.."
cd "$HERE"
[ -s data/onnx/zipformer_p_arabic_v3.int8.onnx ] && [ -s lib/libonnxruntime.so.1.23.2 ] || ./scripts/fetch-data.sh
[ -x target/release/qrtt_vad ] || { echo "build it first: cargo build --release"; exit 1; }
export ORT_DYLIB_PATH="$HERE/lib/libonnxruntime.so.1.23.2"
export ONNX_NUM_THREADS="${ONNX_NUM_THREADS:-1}"
exec ./target/release/qrtt_vad --data-dir "$HERE/data" "$@"
