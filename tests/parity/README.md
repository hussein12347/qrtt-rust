# Comparing with Python

Needs the QuranReciteToText folder with its models, and its Python packages installed.

```
cargo build --release
python tests/parity/run.py ../QuranReciteToText work a.mp3 b.mp3 --qiraat hafs,warsh
```

It prints one line per phase and per exported file, and `ALL EXACT` or `DIFFERENCES FOUND`.

| File | Purpose |
| --- | --- |
| `run.py` | runs everything below for each recording |
| `reference.py`, `compare.py` | each phase alone, on Python's own inputs |
| `pipeline.py` | the whole Python pipeline; `--record` also saves what the models saw |
| `fuzz.py` | random corrupted inputs, made from the recordings in the work folder |
| `ffi_check.py` | the C library, called as the mobile packages call it |
| `wasm_replay.mjs` | the WebAssembly engine, given those model outputs |
| `make_golden.py` | regenerates `tests/golden.json` for `cargo test` |
