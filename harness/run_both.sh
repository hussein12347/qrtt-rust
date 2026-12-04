#!/bin/bash
# run_both.sh AUDIO NAME [wheel]  -> /tmp/cmp/NAME/{py,rs}
set -e
A=$1;N=$2;mkdir -p /tmp/cmp/$N
cd /tmp/up; rm -rf output; python3 run.py --audio "$A" --threads 1 >/dev/null 2>&1; rm -rf /tmp/cmp/$N/py; cp -r output /tmp/cmp/$N/py
cd /tmp/app/qrtt-app-linux; export ORT_DYLIB_PATH=$PWD/lib/libonnxruntime.so.1.23.2 ONNX_NUM_THREADS=1
if [ "$3" = wheel ]; then export QC_MINIAUDIO_SO=/tmp/bench/ma/_miniaudio.abi3.so; else unset QC_MINIAUDIO_SO; fi
rm -rf /tmp/cmp/$N/rs_$3; ${RSBIN:-/tmp/bench/qrtt_exp} --audio "$A" --export-dir /tmp/cmp/$N/rs_$3 --data-dir data >/dev/null
