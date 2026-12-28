# Source map

The engine is a port of the Python project
[QuranReciteToText](https://github.com/Iam-Muslim/QuranReciteToText). Files keep the Python names, so
a change in one is easy to find in the other. [How the aligner works](how-it-works.md) explains what
each stage does.

| Rust | Python | Contents |
| --- | --- | --- |
| `src/main.rs` | `run.py` | Command line |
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
| `src/dephonemizer.rs`, `src/quran_phonetizer*.rs` | `src/dephonemizer.py` and the phonetizer it uses | Letter timings |
| `src/minimal_export.rs` | `src/minimal_export.py` | `output_min.json` |

No Python counterpart:

| Rust | Contents |
| --- | --- |
| `src/export.rs` | Builds and writes the JSON files |
| `src/np.rs` | numpy semantics: pairwise sums, percentile, median, `round(x, n)` |
| `src/tables.rs` | Lookup tables (mel banks, Povey window, phoneme tables) |
| `src/ffi.rs` | C ABI, used by Flutter, Kotlin, Swift and C# |
| `src/wasm.rs`, `src/qurancaption.rs` | WebAssembly exports, used by `bindings/web/qrtt-web`; the page runs the models |
| `src/bin/phase_test.rs` | Runs one phase on saved inputs, for `tests/parity` |

## Details that keep the values identical

- `global_viterbi` uses fused multiply-adds, because numba compiles the Python kernel that way and
  ties between equally good paths depend on it.
- Percentiles and medians are computed in float32, as numpy 2 does.
- `build.rs` compiles the audio decoder with `/O2` on Windows. `/fp:fast` changes the samples.
- On x86_64 Linux the Python wheel's decoder is GCC 14.2 with
  `-g1 -O3 -ffast-math -fPIC -fwrapv -march=x86-64 -mtune=generic`; set `QRTT_CC` to that compiler.
