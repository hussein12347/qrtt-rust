# qrtt-android (Kotlin)

Android library module for the Rust engine. Kotlin holds no timing logic: it loads
`libqrtt_vad.so` through JNA, passes audio in, and parses the JSON the engine returns.

## Use it

```kotlin
val engine = QrttEngine.create(dataDir = File(filesDir, "data").absolutePath)
val out = engine.transcribeFile(audioPath)          // Rust decodes mp3/wav/flac/ogg
val surahs = out.output.getJSONArray("surahs")   // surahs -> ayahs -> segments -> words
engine.close()
```

`QrttResult` gives you all five artifacts: `output`, `phonemes`, `raw`, `recovery`,
`qurancaption`.

## What to add to your app

1. `implementation(project(":qrtt"))` (or publish the module to a local maven repo).
2. The native library per ABI in `qrtt/src/main/jniLibs/<abi>/libqrtt_vad.so`; see the
   README in that folder for the NDK build command.
3. ONNX Runtime for Android:
   `implementation("com.microsoft.onnxruntime:onnxruntime-android:1.23.2")`.
4. The `data/` folder from the release bundle, copied out of your assets into the app's
   files dir on first launch (96 MB, so do it once).

Decoding happens in Rust (miniaudio), so no media plugin is needed for mp3/wav/flac/ogg.

## Build

```
./gradlew :qrtt:assembleRelease
```

The example app is `:example`; it transcribes `sample.mp3` from the app's external files
dir and lists the word timings.

## Accuracy

Same Rust pipeline as the CLI. On x86_64 Linux the output is identical to the original
Python implementation (17 recordings, every phase and export file). On Android the
pipeline is the same code, but the decoder is compiled by the NDK's clang instead of
GCC 14.2, so decoded PCM can differ in the last bits from the Python reference; timing
decisions were unaffected in everything measured so far.
