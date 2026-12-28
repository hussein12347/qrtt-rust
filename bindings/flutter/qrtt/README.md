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
(about 16 MB, once per install).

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
| Rust engine (`libqrtt_vad.so` / `qrtt_vad.dll`) | 4-6 MB per platform | inside the package |
| ONNX Runtime 1.23.2 | 22 MB (Linux, Windows) | inside the package; on Android it comes from the `onnxruntime-android` Gradle dependency |
| Reference data and qiraat mappings | 15 MB | inside the package, as Flutter assets, installed once on first run |
| Silero VAD model (`silero_vad_half.onnx`) | 1.3 MB | inside the package (MIT) |
| CTC model `zipformer_p_arabic_v3.int8.onnx` | 72.7 MB | **you supply it**: download link above, or `QrttModel.download()` |

## Platform status

| Platform | State |
| --- | --- |
| Windows x64 | tests pass, and a release app was built and run (Hafs and Warsh) |
| Android | libraries for `arm64-v8a`, `armeabi-v7a` and `x86_64` built with NDK r28; ONNX Runtime comes from Gradle; not run on a device |
| Linux x64 | the bundled library predates the latest accuracy fixes: run `tool/build_native.sh` on Linux |
| iOS, macOS | not bundled. Build the static library on a Mac (see `docs/integration.md`) and add it to the Xcode project |

`runFile` blocks until it finishes. Open and use the engine in a background isolate to keep the
app responsive.

Audio decoding happens inside the engine (miniaudio), so mp3, wav, flac and ogg work
with no platform plugins. For hosts that decode audio themselves, `runPcm` takes mono
float samples at 16 kHz.

## Testing it

Set `QRTT_TEST_AUDIO` to a recitation, `QRTT_TEST_MODEL` to the CTC model and `ORT_DYLIB_PATH` to the
ONNX Runtime library in `native/<platform>/`, then run `flutter test`.

## Accuracy

The engine returns the same values as the Python pipeline; the repository's
`docs/verification.md` says on which platforms this was measured.

## Licences

The engine and the reference data follow the QuranReciteToText covenant in `LICENSE`: free for all
end users, no commercial use, and the terms pass through to every derivative. ONNX Runtime and the
Silero VAD model are MIT. The CTC model belongs to its own project and is not bundled.
