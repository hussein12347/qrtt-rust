# qrtt-rust for Android (Kotlin)

The Android library for the Rust engine, in `bindings/kotlin/qrtt-android`. Kotlin loads
`libqrtt_vad.so` through JNA, passes audio in, and parses the JSON that comes back.

**You supply:** the 72.7 MB CTC model. **The library ships:** `libqrtt_vad.so` for
arm64-v8a, armeabi-v7a and x86_64 with `libc++_shared.so`, the 16 MB of reference data as
AAR assets, and the Silero VAD model.

## Quick start

```kotlin
val dataDir = QrttData.install(context)                       // once, copies the assets

// the model as an asset of your app, or a file you already have
val model = QrttData.installModelFromAssets(context, "models/zipformer_p_arabic_v3.int8.onnx")
val engine = QrttEngine.create(dataDir = dataDir.absolutePath, modelPath = model.absolutePath)

val out = engine.transcribeFile(audioPath)
val surahs = out.output.getJSONArray("surahs")                // surahs -> ayahs -> segments -> words
engine.close()
```

ONNX Runtime comes from `com.microsoft.onnxruntime:onnxruntime-android:1.23.2`.

## Status

Written and reviewed here; the native libraries were built with NDK r27c and export all
eight C symbols, but the module has not been compiled with Gradle and has not run on a
device: the build environment has no Android SDK. The Flutter package wraps the same
libraries and is the one that was built and tested.


## The engine it wraps

One Rust binary, `qrtt_vad`, holds the whole pipeline:

```
audio -> VAD -> fbank features -> streaming CTC -> timeline -> speech recovery
      -> CTC alignment -> word matching against the mushaf -> qiraat mapping -> JSON
```

It writes five artifacts: `raw_transcription.json`, `ctc_aligned_phonemes.json`,
`output.json` (the word timings), `qurancaption_segments.json` and
`recovered_speech.json`.

Every language binding calls the same C ABI, so nothing is reimplemented per platform:

| Function | Purpose |
| --- | --- |
| `qrtt_engine_new(data_dir, qiraat, blank_penalty, threads)` | open an engine |
| `qrtt_engine_set(engine, key, value)` | override `zip_model`, `tokens`, `decoder`, `qiraat`, `blank_penalty`, `progress` |
| `qrtt_run_file(engine, path)` | decode and transcribe an audio file, returns JSON |
| `qrtt_run_pcm(engine, samples, n, sample_rate)` | transcribe mono f32 at 16 kHz |
| `qrtt_string_free(s)` / `qrtt_engine_free(e)` | release memory |
| `qrtt_abi_version()` / `qrtt_version()` | ABI and engine version |

`bindings/include/qrtt.h` is the header. Audio decoding (mp3, wav, flac, ogg) happens
inside the engine, so no platform media plugin is needed.

## Accuracy

On x86_64 Linux the output is identical to the Python reference: 17 recordings, several
reciters, long and short files, mono and stereo, 16 kHz to 48 kHz, mp3/wav/flac, zero
differences in every phase and every export. `docs/verification.md` has the table.

Two caveats, stated plainly:

- The bundled miniaudio decoder is compiled with GCC 14.2 and the exact flags that match
  the Python wheel's PCM. Other compilers round floats differently, so on other platforms
  decoded PCM can differ in the last bits. No timing decision changed in anything
  measured.
- numpy's float32 `log10` on AVX-512 is not correctly rounded, so the Python reference
  itself varies by 1-2 ulp on about 41% of frames. It never changed a decision across the
  17 recordings.


## Branches

`main` holds the engine and every package. Each platform branch adds that platform's
package, its example and the editor UI:

| Branch | Package | What it carries |
| --- | --- | --- |
| `main` | `bindings/` | the engine, the C ABI, every package, the harness |
| `flutter` | `bindings/flutter/qrtt` | Dart FFI package, `dart:ffi`, bundled for Android, Windows and Linux |
| `kotlin-android` | `bindings/kotlin/qrtt-android` | Android library, JNA over the C ABI, `.so` for three ABIs |
| `swift` | `bindings/swift/QrttEngine` | SwiftPM package, links the engine statically |
| `web` | `bindings/web/qrtt-web` | npm client for the local server |
| `windows` | `bindings/windows/qrtt-windows` | x86_64 app: exe, DLL, C# example, bundled data |
| `linux` | `bindings/include` | the reference platform: CLI, shared library, verified output |

```
git clone -b flutter https://github.com/hussein12347/qrtt-rust
```

## The model

Every package bundles the engine, ONNX Runtime 1.23.2, the 16 MB of reference data and
the Silero VAD model. The one file you supply is the 72.7 MB CTC model, because it is
published by its own project:

```
https://github.com/Iam-Muslim/Natlu/releases/download/models-latest/zipformer_p_arabic_v3.int8.onnx
```

A package that ships the model too is possible: the Flutter package can take it as an
app asset, and the standalone bundles just need it dropped into `data/onnx/`.


## Licence

The engine is a derivative of
[QuranReciteToText](https://github.com/Iam-Muslim/QuranReciteToText) and carries its
covenant: free for all end users, no commercial use, and the terms pass through to every
fork and derivative work. It is not an OSI licence. Read `LICENSE` before building
anything commercial on it.

ONNX Runtime and the Silero VAD model are MIT. The reference data comes from the upstream
project and travels under the same covenant. The acoustic model belongs to its own
project and is downloaded, not redistributed here.
