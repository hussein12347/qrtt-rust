# qrtt

Word-level timings for Quran recitations, from the Rust engine (the same engine as
`qrtt_vad`, wrapped for Dart through its C ABI).

The package is ready to run: the engine, its reference data and the voice-activity
model are inside the package. **The one file you supply is the CTC model**, because it
is 70 MB and published by its own project:

```
https://github.com/Iam-Muslim/Natlu/releases/download/models-latest/zipformer_p_arabic_v3.int8.onnx
```

```dart
import 'package:qrtt/qrtt.dart';

final engine = await Qrtt.open(modelPath: '/path/to/zipformer_p_arabic_v3.int8.onnx');
final result = engine.runFile('/path/to/recitation.mp3');
for (final word in result.words) {
  print('${word.text}  ${word.start.toStringAsFixed(3)}s - ${word.end.toStringAsFixed(3)}s');
}
engine.close();
```

`Qrtt.open()` installs the bundled data into the app's support directory on first call
(about 12 MB, once per install).

## Three ways to give the app the model

Pick one, depending on how the app is meant to get the 72.7 MB CTC model.

**1. The app bundles it as an asset** (no download at all). Put the file in the app's
own assets, declare it in the app's `pubspec.yaml`, and pass the asset key:

```yaml
flutter:
  assets:
    - assets/models/zipformer_p_arabic_v3.int8.onnx
```

```dart
final engine = await Qrtt.open(
  modelAsset: 'assets/models/zipformer_p_arabic_v3.int8.onnx',
  onModelProgress: (received, total) => print('$received / $total'),
);
```

The package copies the asset into `<app support>/qrtt/models/` on first launch and
records which asset it was, so later launches reuse the file. Flutter reads an asset
whole, so that one copy peaks at about the model's size in RAM (roughly 80 MB for the
72.7 MB model); it happens once per install.

**2. The app downloads it** (small install, needs a network once):

```dart
final file = await QrttModel.download(onProgress: (received, total) => ...);
final engine = await Qrtt.open(modelPath: file.path);
```

**3. The app already has the file** (picked by the user, shared, copied by native code):

```dart
final engine = await Qrtt.open(modelPath: '/path/to/zipformer_p_arabic_v3.int8.onnx');
```

All three end up at the same engine call. Leave everything out and `Qrtt.open()` looks in
`<app support>/qrtt/models/`, which is where `QrttModel.download()` puts the file:

```dart
final file = await QrttModel.download(onProgress: (received, total) => ...);
final engine = await Qrtt.open();     // picks up that file
```

## What is bundled and what you fetch

| Piece | Size | How it arrives |
| --- | --- | --- |
| Rust engine (`libqrtt_vad.so` / `qrtt_vad.dll`, and the C++ runtime DLLs on Windows) | 4-6 MB per platform | inside the package |
| ONNX Runtime 1.23.2 | 22 MB (Linux, Windows) | inside the package; on Android it comes from the `onnxruntime-android` Gradle dependency |
| Reference data: `ordered_quran_phonemes.json`, `ph_index.npy`, `ref_norm_ph.txt`, `surah_info.json`, `onnx/tokens.txt` | 10.4 MB | inside the package, as Flutter assets, installed once on first run |
| Silero VAD model (`silero_vad_half.onnx`) | 1.3 MB | inside the package (MIT upstream) |
| CTC model `zipformer_p_arabic_v3.int8.onnx` | 72.7 MB | **you supply it**: download link above, or `QrttModel.download()` |

## Platform status

| Platform | State |
| --- | --- |
| Linux x64 | engine bundled, built and tested here: `flutter test` transcribes a real recitation through this package's own FFI code |
| Windows x64 | engine and all DLLs bundled; cross-built with llvm-mingw and import-checked, but not run (no Windows machine here) |
| Android | engine bundled for `arm64-v8a`, `armeabi-v7a` and `x86_64` (NDK r27c), ONNX Runtime pulled in by Gradle; cross-built, not run on a device |
| iOS, macOS | not bundled. The engine has to be built on a Mac (`cargo build --release --target aarch64-apple-ios`, then add the static library to the Xcode project). The Dart side already loads it with `DynamicLibrary.process()` |

Audio decoding happens inside the engine (miniaudio), so mp3, wav, flac and ogg work
with no platform plugins. For hosts that decode audio themselves, `runPcm` takes mono
float samples at 16 kHz.

## Building it

```
flutter pub get
LD_LIBRARY_PATH=native/linux-x64 QRTT_TEST_AUDIO=recitation.mp3 \
  QRTT_TEST_MODEL=/path/to/zipformer_p_arabic_v3.int8.onnx flutter test
```

The three tests check the library loads and speaks ABI 1, every bundled asset is
readable through `rootBundle`, and (when you pass an audio file and the model) a real
recitation transcribes into words with sane timings.

## Accuracy

The engine is a line-for-line port of the Python reference, and on Linux x64 it matches
it bit for bit: 17 recordings, zero differing timings. On other platforms the pipeline
is the same code but the C audio decoder is compiled by a different compiler, so decoded
samples can differ in the last bits; no timing decision changed in anything measured.

## Licences

| Piece | Licence | Redistribution |
| --- | --- | --- |
| Engine code (`qrtt_vad`, this package's Dart layer) | the project covenant, inherited from `QuranReciteToText`: free for all end users, no commercial use, terms pass through to every fork | allowed inside a free, non-commercial app; see `LICENSE` |
| ONNX Runtime 1.23.2 | MIT | allowed |
| Silero VAD model | MIT (upstream) | allowed |
| Reference data (`ordered_quran_phonemes.json`, `ph_index.npy`, `ref_norm_ph.txt`, `surah_info.json`, `tokens.txt`) | comes from `QuranReciteToText`, so it travels under the same covenant | allowed inside a free, non-commercial app |
| CTC model `zipformer_p_arabic_v3.int8.onnx` | its own project (Quran-Lab, published through `Iam-Muslim/Natlu`) publishes no licence file | **not bundled**; the app supplies it, so the app author takes that decision |

What this means in practice for the app author:

- A free app, with no ads, no paywall and no in-app purchase, is what the covenant
  allows, and it covers the data this package ships.
- A paid app, a subscription, or anything monetised, including ads, is not allowed by
  the covenant. That is true whether the model is bundled or downloaded.
- Bundling the 72.7 MB model inside the app is redistribution of a file whose own
  project states no terms, so ask its author for permission before doing that.

The engine is not MIT and not OSI-licensed: it is the upstream covenant, which is free
for end users and non-commercial, and passes through to anything built on it. Read
`LICENSE` before publishing.
