#!/usr/bin/env bash
# Serves the editor UI and the engine from one process.
set -euo pipefail
HERE="$(dirname "$(readlink -f "$0")")"
cd "$HERE"
export ORT_DYLIB_PATH="${ORT_DYLIB_PATH:-$HERE/lib/libonnxruntime.so.1.23.2}"
export ONNX_NUM_THREADS="${ONNX_NUM_THREADS:-2}"
PORT="${PORT:-8787}"
exec ./qrtt_vad --serve --port "$PORT" --ui-dir "$HERE/ui" --data-dir "${DATA_DIR:-$HERE/data}" --home "${QRTT_HOME:-$HERE/qhome}"
