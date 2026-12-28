# qrtt-android (Kotlin)

Android library for the Rust engine. Kotlin holds no timing logic: it loads
`libqrtt_vad.so` through JNA, passes audio in, and parses the JSON the engine returns.

## Use it

```kotlin
// once, on first launch
val dataDir = QrttData.install(context)

// the CTC model is the only file your app supplies
val engine = QrttEngine.create(dataDir = dataDir.absolutePath, modelPath = modelFile.absolutePath)
val out = engine.transcribeFile(audioPath)     // Rust decodes mp3/wav/flac/ogg
val words = out.output.getJSONArray("surahs")  // surahs -> ayahs -> segments -> words
engine.close()
```

If the app ships the model instead of downloading it, copy it out of the app's own
assets once:

```kotlin
val model = QrttData.installModelFromAssets(context, "models/zipformer_p_arabic_v3.int8.onnx")
val engine = QrttEngine.create(dataDir = dataDir.absolutePath, modelPath = model.absolutePath)
```

Model download link (72.7 MB, the one file you supply):

```
https://github.com/Iam-Muslim/Natlu/releases/download/models-latest/zipformer_p_arabic_v3.int8.onnx
```

## What the library ships

The libraries and data are not duplicated on `main`. Copy them from the Flutter package first, from
this folder:

```
cp -r ../../flutter/qrtt/android/src/main/jniLibs/* qrtt/src/main/jniLibs/
cp -r ../../flutter/qrtt/assets/data/* qrtt/src/main/assets/qrtt-data/
cp ../../flutter/qrtt/assets/models/silero_vad_half.onnx qrtt/src/main/assets/qrtt-data/onnx/
```

| Piece | Where |
| --- | --- |
| `libqrtt_vad.so` for arm64-v8a, armeabi-v7a, x86_64 | `src/main/jniLibs/<abi>/` |
| `libc++_shared.so` per ABI | `src/main/jniLibs/<abi>/` |
| reference data, `tokens.txt`, Silero VAD model, qiraat mappings (16 MB) | `src/main/assets/qrtt-data/` |
| ONNX Runtime 1.23.2 | Gradle dependency `com.microsoft.onnxruntime:onnxruntime-android` |

`QrttData.install(context)` copies the assets into `filesDir/qrtt/data` once, and the
engine reads them from there.

## Build

```
./gradlew :qrtt:assembleRelease
```

The example app is `:example`.

## Status

The engine libraries are built with NDK r28. The module itself has not been compiled with Gradle or
run on a device.

## Licences

The engine carries the upstream `QuranReciteToText` covenant: free for all end users, no
commercial use, terms pass through to derivatives. It is not an OSI licence. ONNX Runtime
and the Silero VAD model are MIT. The reference data comes from `QuranReciteToText` and
travels under the same covenant; the CTC model belongs to its own project and is not
bundled.
