# Verification

The Rust engine is compared with the Python pipeline value by value, with no tolerance. Each phase
runs alone on the inputs Python's own phase received, then the whole pipeline runs from the audio
file. [tests/parity](../tests/parity/README.md) explains how to repeat it.

Environment: Windows 11 x64, MSVC, Python 3.11, numpy 2, ONNX Runtime 1.30.0 on both sides.

## Phase by phase

18 recordings, 30 seconds to 2 hours: surahs 18, 36, 50, 55, 56, 67, 69, 70, 78, 112 (two reciters),
and Islam Sobhi's 1, 2, 12, 20, 93, 109 and 114.

| Phase | Compared | Recordings | Result |
| --- | --- | --- | --- |
| 1 Audio | every sample | 18 | identical |
| 2 VAD | segments, pauses, cut points, levels | 18 | identical |
| 3 Transcription | features, phonemes, recovered speech, log-probabilities | 18 | identical |
| 4 CTC alignment | every phoneme's times and confidence | 18 | identical |
| 5 Matching | ayahs, repetitions, words, times, scores | 18 | identical |
| 6 Export | `output.json`, `output_min.json` | 18 | identical values; key order differs |
| 7 Letters | every letter's times | 18 | identical |

## Whole pipeline

| Route | Checked | Result |
| --- | --- | --- |
| Command line | 5 recordings, up to 7 qiraat, 1, 2 and 4 threads: 87 files | identical |
| Ayah numbering | 138 recordings and corrupted cases in 8 qiraat | identical |
| C library | a file and samples, ONNX Runtime 1.30.0 | identical |
| WebAssembly, Python's model outputs replayed | 2 recordings; Hafs, Warsh and Duri | identical |
| Real browser, its own audio decoder and `onnxruntime-web` | 45 words | same words; 43 identical, two ends 20 and 40 ms early |

## Random inputs

`fuzz.py` joins, cuts and corrupts recordings (wrong, missing, repeated and skipped sounds, noise,
level changes) and compares phases 2 and 4 to 7. 180 cases, 60 of them new for this version, are
identical. The version before it was tested with 1,246.

## Not verified

- Linux, macOS, iOS and Android have not been compared with Python.
- Python's `--dir`, `--fast` and `--workers` options are not ported.
