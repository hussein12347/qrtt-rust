# qrtt-rust for Flutter

The Dart package for the Rust engine, in `bindings/flutter/qrtt`. It is an FFI plugin:
Dart passes audio in, the engine returns JSON, and no timing logic lives in Dart.

**You supply:** the 72.7 MB CTC model (link below). **The package ships:** the engine for
Android (arm64-v8a, armeabi-v7a, x86_64), Windows x64 and Linux x64, ONNX Runtime 1.23.2
for the desktop targets (Android gets it from Gradle), the 16 MB of reference data and
the Silero VAD model as assets.

## Quick start

```yaml
dependencies:
  qrtt:
    git:
      url: https://github.com/hussein12347/qrtt-rust.git
      path: bindings/flutter/qrtt
      ref: flutter              # or pin a tag: ref: flutter-v0.2.2
```

That is the whole install. `flutter pub get` clones the branch and resolves the package
with the engine, ONNX Runtime and the reference data already inside it: no zip to
unpack, no library to copy, no extra dependency. Working from a local checkout instead?
Use `path: ../qrtt`.

The install path was tested here from a clean `flutter create` project against a local
clone of this branch: `flutter pub get`, then a test that opens the engine through the
package, installs the bundled data from the package's own assets and transcribes a real
recitation, 13 words with the reference timings (first word 2.665 s - 3.785 s, last
22.290 s - 23.145 s).

The repository has to be public for the dependency to resolve on someone else's
machine: a private one needs credentials in the URL, which is not something to put in a
`pubspec.yaml` that gets committed.

```dart
import 'package:qrtt/qrtt.dart';

// 1. the model is an asset of your app (no download)
final engine = await Qrtt.open(modelAsset: 'assets/models/zipformer_p_arabic_v3.int8.onnx');

// 2. or a file you already have
// final engine = await Qrtt.open(modelPath: '/path/to/zipformer_p_arabic_v3.int8.onnx');

// 3. or download it once
// final file = await QrttModel.download(onProgress: (r, t) => print('$r/$t'));
// final engine = await Qrtt.open(modelPath: file.path);

final result = engine.runFile('/path/to/recitation.mp3');
for (final word in result.words) {
  print('${word.text}  ${word.start.toStringAsFixed(3)}s - ${word.end.toStringAsFixed(3)}s');
}
engine.close();
```

The package installs its bundled data into the app's support directory on first launch
(about 12 MB, once). With `modelAsset`, the model is copied there once too; Flutter reads
an asset whole, so that copy peaks at about the model's size in RAM.

An example app is in `bindings/flutter/qrtt/example`: download the model, pick an audio
file, read the timings.

## Status

| Platform | State |
| --- | --- |
| Linux x64 | built and tested here: `flutter analyze` clean, four tests pass, one of them transcribing a real recitation through the package |
| Windows x64 | engine and DLLs bundled, cross-built with llvm-mingw, never run |
| Android | engine bundled for three ABIs with NDK r27c, never run on a device |
| iOS, macOS | not bundled: build the static library on a Mac |

`flutter pub publish --dry-run` reports no warnings, and the package is 27 MB.

## What the package ships

| Piece | Size | How it arrives |
| --- | --- | --- |
| engine: `libqrtt_vad.so`, `qrtt_vad.dll` + C++ runtime | 4-6 MB per platform | bundled |
| ONNX Runtime 1.23.2 | 22 MB Linux, 16 MB Windows | bundled; Android from Gradle |
| reference data, tokens, Silero VAD, qiraat mappings | 16 MB | bundled as Flutter assets |
| CTC model `zipformer_p_arabic_v3.int8.onnx` | 72.7 MB | you supply it |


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
