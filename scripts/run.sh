#!/usr/bin/env bash
# Runs the engine from a source checkout.
#   ./scripts/run.sh --audio recitation.mp3 --export-dir out
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")/.."
[ -s data/onnx/zipformer_p_arabic_v3.int8.onnx ] && [ -s lib/libonnxruntime.so.1.23.2 ] || ./scripts/fetch-data.sh
[ -x target/release/qrtt_vad ] || cargo build --release
export ORT_DYLIB_PATH="${ORT_DYLIB_PATH:-$PWD/lib/libonnxruntime.so.1.23.2}"
exec ./target/release/qrtt_vad "$@"
