# qrtt (Flutter)

Flutter bindings for the Rust engine that turns a recitation into word-level timings.
Dart only marshals audio and JSON; every timing decision happens in Rust.

## What you get

```dart
final engine = QrttEngine(dataDir: dataPath);   // dataPath holds data/ from the release bundle
final out = await engine.transcribeFile('/path/recitation.mp3');   // decoding happens in Rust
// output.json: surahs -> ayahs -> segments -> words (each word has start/end)
for (final surah in out.output['surahs'] as List) {
  for (final ayah in surah['ayahs'] as List) {
    for (final seg in ayah['segments'] as List) {
      print(seg['words']);
    }
  }
}
engine.dispose();
```

`QrttResult` exposes all five artifacts: `output`, `phonemes`, `raw`, `recovery`,
`qurancaption`.

## Getting the native library and models

Build the Rust crate as a shared library for each target:

```
cargo build --release --target <triple>        # libqrtt_vad.so / .dylib / qrtt_vad.dll
```

Put the library where the platform looks:

| Platform | Library | Where |
| --- | --- | --- |
| Android | `libqrtt_vad.so` per ABI | `android/app/src/main/jniLibs/<abi>/` |
| iOS | `libqrtt_vad.a` (static) | link into the Runner target (Xcode: Build Phases > Link Binary) |
| macOS | `libqrtt_vad.dylib` or `.a` | Xcode Runner target |
| Windows | `qrtt_vad.dll` | next to `app.exe` |
| Linux | `libqrtt_vad.so` | next to the executable, or `LD_LIBRARY_PATH` |

The `data/` folder from the release bundle (96 MB: models, tokens, reference JSON)
has to ship with the app. Unpack it to a writable directory on first launch and pass
that path as `dataDir`.

Audio decoding is inside the library (miniaudio), so mp3, wav, flac and ogg work
without an extra plugin. If you already have PCM, use `transcribePcm(Float32List)` at
16 kHz.

## Web

Flutter web cannot load a native library, and this engine does not build to
WebAssembly (the ONNX Runtime binding it uses has no wasm backend). On web, run the
engine beside the app:

```
qrtt_vad --serve --port 8787 --data-dir ./data
```

and use `QrttHttpClient` from `package:qrtt/qrtt_http.dart`, which posts audio to it.
It is the same Rust pipeline, reached over localhost.

## Accuracy

On x86_64 Linux the engine's output is identical to the original Python
implementation (verified on 17 recordings, every phase and every export file). On
other platforms the pipeline is the same code, but the bundled decoder is compiled by
a different compiler, so decoded PCM can differ in the last bits from the Python
reference. Timing results were unaffected in everything measured so far.
