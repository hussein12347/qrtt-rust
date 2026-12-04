# Source layout

This crate is a port of the Python project `QuranReciteToText`. Files mirror the
Python modules one to one, with the same names, so a change in one can be found
in the other by filename alone.

| Rust | Python | Contents |
| --- | --- | --- |
| `src/run.rs` | `run.py` | CLI entry point and argument parsing |
| `src/pipeline.rs` | `src/__init__.py` | Pipeline orchestration: audio, VAD, CTC, recovery, alignment, matching, export |
| `src/config.rs` | `config.py` | Shared constants and the global timeline assembly |
| `src/audio.rs` | `src/audio.py` | Decoding, resampling, peak clipping |
| `src/vad.rs` | `src/vad.py` | Silero session and pause/segment detection |
| `src/transcriber.rs` | `src/transcriber.py` | Kaldi/Povey fbank, streaming CTC, speech recovery |
| `src/models.rs` | `src/models.py` | Result models and the canonical JSON artifacts |
| `src/aligner/ctc_aligner.rs` | `src/aligner/ctc_aligner.py` | Viterbi alignment, held-blank attribution, boundary refinement |
| `src/matching/matcher.rs` | `src/matching/matcher.py` | Ayah packaging plus word/onset refinement |
| `src/matching/detector.rs` | `src/matching/detector.py` | Phonetic search and surah detection |
| `src/matching/kernels.rs` | `src/matching/kernels.py` | Dynamic-time-warping kernels |
| `src/matching/phonetics.rs` | `src/matching/phonetics.py` | Phonetic code mapping and edit costs |
| `src/matching/qiraat.rs` | `src/matching/qiraat_mapper.py` | Qiraat variants |
| `src/matching/reference.rs` | `src/matching/reference.py` | Surah reference data |
| `src/matching/pipeline.rs` | `src/matching/__init__.py` | Segment matching entry point |

Three modules have no Python counterpart because they carry Rust-specific
support code:

| Rust | Contents |
| --- | --- |
| `src/np.rs` | numpy semantics: pairwise sums, `percentile(method="linear")`, `round(..., n)` |
| `src/tables.rs` | Lookup tables (mel banks, Povey window, phoneme tables) |
| `src/state_specs.rs` | ONNX state tensor shapes for the zipformer |
| `src/worker.rs` | Long-lived JSON-lines server mode used by the desktop app (`--worker`); replaces app/src-tauri/python/local_word_timing_segmenter.py |

## Numerical identity

The decoder is bit-exact only when the bundled miniaudio shim is compiled with
the same compiler and flags as the `pyminiaudio` wheel:

```
CC=gcc-14.2  -g1 -O3 -ffast-math -fPIC -fwrapv -march=x86-64 -mtune=generic
```

`build.rs` takes the compiler from `QRTT_CC`. Dropping `-fPIC` or `-fwrapv`, or
adding `-fno-semantic-interposition`, changes the decoded PCM.

One known last-bit difference remains and is documented rather than hidden:
numpy's float32 `log10` dispatches to an SVML kernel that is not correctly
rounded (41% of frames differ from the correctly rounded value by 1-2 ulp, about
4e-6 dB). Threshold comparisons in the boundary refinement therefore see a value
that can differ in the last bit. It has never changed a decision across the
verification set.

## Embedding surface

| File | Role |
| --- | --- |
| `src/lib.rs` | crate root; the CLI and every binding go through it |
| `src/ffi.rs` | C ABI (`qrtt_engine_new`, `qrtt_run_file`, `qrtt_run_pcm`, ...), used by Flutter, Kotlin, Swift, C# and C/C++ |
| `src/serve.rs` | `--serve` HTTP server (127.0.0.1): editor UI + Tauri IPC bridge (`/ipc/<cmd>`, `/poll`, `/upload`, `/asset`) and the simple API (`/health`, `/transcribe`); `web/tauri-shim.js` is injected into the UI. Local-only: per-run token on every data route, same-origin only, file access confined to `--home` and `--audio-dir` |
| `src/audio_wasm.rs` | wasm-only stand-in for `audio`: no decoder, hosts send PCM |
| `src/pipeline.rs` | `run` (files) and `run_audio` (in-memory samples) share one code path |
| `src/models.rs` | `build_all` returns the five artifacts in memory; `write_all` puts them on disk |
| `bindings/` | per-platform packages: Flutter (dart:ffi), Kotlin/Android (JNA), Swift Package, npm client, Windows layout + C# |

`--serve` and the C ABI call the same `pipeline::run_audio`, so CLI, bindings and HTTP
produce identical artifacts.
