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

iOS does not allow loading dylibs, so use the static build:

```
cargo build --release --target aarch64-apple-ios          # iOS device
cargo build --release --target aarch64-apple-ios-sim      # simulator
cargo build --release --target aarch64-apple-darwin       # macOS
```

Copy the resulting `libqrtt_vad.a` into `../lib` next to this package (the linker flag
in `Package.swift` points there), or add the `.a` to your Xcode target directly.

ONNX Runtime for Apple platforms comes from the official CocoaPods pod
`onnxruntime-c` (1.23.2) or the equivalent xcframework; link it into the app target.
The engine loads it at runtime, so `ORT_DYLIB_PATH` or the app's framework search path
must find it.

The `data/` folder from the release bundle (96 MB) must ship inside the app bundle;
copy it to Application Support on first launch and pass that path as `dataDir`.

## Example

```
swift run qrtt-example ./data /path/recitation.mp3
```

## Accuracy

Same Rust pipeline as the CLI, identical to the original Python implementation on
x86_64 Linux (17 recordings, every phase and export file). On Apple platforms the
decoder is compiled by clang instead of GCC 14.2, so decoded PCM can differ in the last
bits from the Python reference; timing decisions were unaffected in everything measured
so far.
