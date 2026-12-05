# qrtt-android (Kotlin)

Android library for the Rust engine. Kotlin holds no timing logic: it loads
`libqrtt_vad.so` through JNA, passes audio in, and parses the JSON the engine returns.

## Install from GitHub

There is nothing to publish: clone the branch and let Gradle include the module.

```bash
git clone -b kotlin-android https://github.com/hussein12347/qrtt-rust third_party/qrtt-rust
# or, to pin it to the app's history:
# git submodule add -b kotlin-android https://github.com/hussein12347/qrtt-rust third_party/qrtt-rust
```

```kotlin
// settings.gradle.kts
includeBuild("third_party/qrtt-rust/bindings/kotlin/qrtt-android")
```

```kotlin
// app/build.gradle.kts
dependencies {
    implementation("dev.qrtt:qrtt")
}
```

Gradle resolves the module, its plugin versions and its dependencies from the clone. The
module already contains the prebuilt `libqrtt_vad.so` for arm64-v8a, armeabi-v7a and
x86_64 plus the 16 MB of data, so the app needs no NDK and no extra download beyond the
CTC model. You need JDK 17 and Android SDK 34, as for any Android build.

Honest status: this route has **not** been run here, because this machine has no Android
SDK or Gradle. The module was written and reviewed and its native libraries were built
and symbol-checked, but no Gradle build of it has happened yet.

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

## Status, honestly

The Kotlin code and the module layout were written and reviewed here, and the native
libraries were built with NDK r27c and checked to export all 8 C symbols, but this module
has **not** been compiled with Gradle or run on a device: the build environment has no
Android SDK. The Dart/Flutter package that wraps the same libraries is the one that was
built and tested.

## Licences

The engine carries the upstream `QuranReciteToText` covenant: free for all end users, no
commercial use, terms pass through to derivatives. It is not an OSI licence. ONNX Runtime
and the Silero VAD model are MIT. The reference data comes from `QuranReciteToText` and
travels under the same covenant; the CTC model belongs to its own project and is not
bundled.
