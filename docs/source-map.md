# Source map

The engine is a port of the Python project
[QuranReciteToText](https://github.com/Iam-Muslim/QuranReciteToText). Folders follow the stages, so
a change in one is easy to find in the other. [How the aligner works](how-it-works.md) explains what
each stage does.

| Rust | Python | Contents |
| --- | --- | --- |
| `src/main.rs` | `run.py` | Command line |
| `src/pipeline.rs` | `src/__init__.py` | Settings, the loaded engine and the order of the stages |
| `src/model.rs` | `config.py`, `src/models.py` | The data that moves between the stages |
| `src/audio/` | `src/audio.py`, `src/vad.py` | Decoding, spectra, speech and pauses |
| `src/listen/` | `src/transcriber.py` | The two models, CTC decoding, the second pass over gaps |
| `src/align/` | `src/aligner/ctc_aligner.py` | When each phoneme starts and ends |
| `src/matching/` | `src/matching/` | Finding the surah, ayahs and words; qiraat |
| `src/refine/` | `src/matching/matcher.py` | Moving the borders between words to what is heard |
| `src/letters/` | `src/dephonemizer.py` and the phonetizer it uses | Letter times |
| `src/export/` | `src/models.py`, `src/minimal_export.py` | The JSON files, and captions for the web package |
| `src/host/` | | The C library and WebAssembly |
| `src/math.rs` | | numpy's sums, percentiles and rounding |

`src/letters/rules.txt` holds the phonetizer's rules, one per line: parts written `pattern→replacement`
and separated by tabs. Between them are the words that start with a silent alif, by the vowel they
begin with. `src/audio/fbank.f32` holds the mel filters and the window of the features.

## Details that keep the values identical

- `matching/viterbi.rs` uses fused multiply-adds, because numba compiles the Python kernel that way and
  ties between equally good paths depend on it.
- Percentiles and medians are computed in float32, as numpy 2 does.
- `build.rs` compiles the audio decoder with `/O2` on Windows. `/fp:fast` changes the samples.
- On x86_64 Linux the Python wheel's decoder is GCC 14.2 with
  `-g1 -O3 -ffast-math -fPIC -fwrapv -march=x86-64 -mtune=generic`; set `QRTT_CC` to that compiler.
