# Verification

Method: run the Python pipeline and the Rust binary on the same file with one ONNX
thread on both sides, then compare every artifact field by field (`harness/compare.py`).
Phases: P1 VAD pauses and cut points, P2 phoneme sequence and times, P4 matched ayahs,
repetitions and words, P5 final timings, all five export files and the export schema.

Reference environment: Python 3.10, numpy 2.2.6, onnxruntime 1.23.2, one thread;
Rust built with GCC 14.2 for the C decoder.

| Recording | Nonzero diffs |
| --- | --- |
| wa0005, wa0006, wa7 | 0 |
| wa7 as 22 kHz mono mp3 | 0 |
| wa7 as 16 kHz wav | 0 |
| wa7 as 48 kHz stereo mp3 | 0 |
| wa7 as 44.1 kHz stereo wav | 0 |
| wa7 as 44.1 kHz flac | 0 |
| Bari 67, Bari 78 | 0 |
| Turki 67 | 0 |
| Juhani 67, Juhani 78 | 0 |
| Majed 67, Majed 78 | 0 |
| Swailem 67, Swailem 78 | 0 |

All 17 recordings: 0 nonzero diffs. The same 17 are re-run after every structural change
and after the C ABI and HTTP server were added.

Known residual: numpy's float32 `log10` uses SVML on AVX-512 and is not correctly
rounded (1-2 ulp on 41% of frames, about 4e-6 dB). No threshold comparison flipped in
any of the 17 recordings. It is a property of the Python reference, not of the port.
