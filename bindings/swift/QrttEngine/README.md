# QrttEngine (Swift Package)

Swift wrapper over the Rust engine's C ABI, for iOS and macOS. Swift holds no timing
logic: audio in, JSON out.

## Use it

```swift
let engine = try QrttEngine(dataDir: dataDir)      // data/ from the release bundle
let out = try engine.transcribe(file: audioURL.path)
let surahs = out.output["surahs"] as? [[String: Any]]   // surahs -> ayahs -> segments -> words
```

## Linking the library

Build the engine on a Mac and copy `libqrtt_vad.a` into `../lib`, next to this package:

```
cargo rustc --release --lib --crate-type staticlib --target aarch64-apple-ios       # device
cargo rustc --release --lib --crate-type staticlib --target aarch64-apple-ios-sim   # simulator
cargo rustc --release --lib --crate-type staticlib --target aarch64-apple-darwin    # macOS
```

ONNX Runtime 1.23 or newer:

- **iOS**: link the `onnxruntime-c` pod or xcframework into the app; the engine uses it directly.
- **macOS**: ship `libonnxruntime.dylib` and set `ORT_DYLIB_PATH` to it.

Ship the `data/` folder (reference data, VAD model and the CTC model in `onnx/`) in the app and pass
its path as `dataDir`. `scripts/fetch-data.sh` downloads it.

## Example

```
swift run qrtt-example ./data /path/recitation.mp3
```

## Status

The iOS static library was built and its symbols checked, without the C audio decoder, which needs
Apple's SDK. The Swift code has not been compiled.
