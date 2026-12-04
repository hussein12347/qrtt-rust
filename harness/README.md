# Timing comparison harness

Runs the upstream Python pipeline and the Rust binary on the same audio file and
compares all five exported JSON artifacts field by field.

## What it needs

- The upstream Python project checked out, with its dependencies installed
  (`numpy`, `onnxruntime`, `numba`, `miniaudio`, `scipy`) and its models under
  `data/onnx`. `run_both.sh` expects it at `/tmp/up`; edit `PY_DIR` at the top to
  point somewhere else.
- The Rust binary, either from the Linux bundle or built from source. Set `RSBIN`
  to its path.
- One ONNX thread on both sides. The Python side takes `--threads 1`; the Rust
  side reads `ONNX_NUM_THREADS=1`. Thread count changes the output, so both sides
  must match.

## Run

```
RSBIN=/path/to/qrtt_vad ./run_both.sh /path/to/audio.mp3 myfile g14
python3 compare.py myfile/py myfile/rs_g14
```

`run_both.sh` writes `myfile/py` and `myfile/rs_g14`; `compare.py` prints one line
per check. `./nz.sh myfile` prints how many of those lines are non-zero, so `0`
means the two sides agree on every field.

## What the phases mean

| Phase | Check |
| --- | --- |
| P1 | VAD pause count and cut points |
| P2 | phoneme sequence, count, and times |
| P4 | matched ayahs, repetitions, missing/extra words |
| P5 | final timings, the five export files, and the export schema |

`recovery_time_seconds` is skipped: it is wall-clock, not output.

## Reference environment

Python 3.10, numpy 2.2.6 (OpenBLAS 0.3.29), onnxruntime 1.23.2, one thread. The
Rust decoder is bit-exact against the pyminiaudio wheel only when built with the
same compiler and flags as that wheel; see STRUCTURE.md in the source bundle.
