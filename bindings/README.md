# Bindings and platform packages

One engine, many hosts. Every package below is a thin binding: audio goes in, JSON
comes out, and all timing logic stays in the Rust crate. Nothing is reimplemented in
Dart, Kotlin, Swift, C# or JavaScript.

```
bindings/
  include/qrtt.h        C ABI header (the single contract all bindings use)
  flutter/qrtt/         Dart package (dart:ffi) + example app
  kotlin/qrtt-android/  Gradle library module (JNA) + example app
  swift/QrttEngine/     Swift Package (C interop) + example executable
  web/qrtt-web/         npm package (client for the engine's local HTTP server) + example page
  windows/qrtt-windows/ Windows package layout: exe, DLL, header, C# example
```

## The C ABI

```c
QrttEngine *qrtt_engine_new(const char *data_dir, const char *qiraat, float blank_penalty, int32_t threads);
char *qrtt_run_file(const QrttEngine *e, const char *audio_path);   // Rust decodes the file
char *qrtt_run_pcm(const QrttEngine *e, const float *samples, size_t n, uint32_t rate);  // rate must be 16000
void qrtt_string_free(char *s);
void qrtt_engine_free(QrttEngine *e);
```

Both calls return a heap JSON string:

```json
{"ok": true, "artifacts": {"output.json": {...}, "ctc_aligned_phonemes.json": {...},
 "raw_transcription.json": {...}, "recovered_speech.json": {...},
 "qurancaption_segments.json": {...}}}
```

`output.json` is `{total_surahs, surahs: [{surah, ayahs: [{ayah, start, end,
matched_ref, segments: [{segment, start, end, transcribed_text, words: [{word,
location, ref, start, end, score, phonemes}]}]}]}]}`.

## Where audio is decoded

| Platform | Decoding | Why |
| --- | --- | --- |
| Linux, Windows, macOS, iOS, Android | inside Rust (miniaudio: mp3/wav/flac/ogg) | the bundled decoder compiles on every native target |
| Web / Flutter web | WebAudio, then `qrtt_run_pcm` / `POST ?pcm=1` | a browser cannot run the C decoder, and the engine does not build to wasm |

## Status per platform, stated plainly

| Platform | Package | Built and run here | Notes |
| --- | --- | --- | --- |
| Linux x86_64 | C ABI, CLI, HTTP server, npm client | yes | CLI and C ABI both verified 0 diffs against the Python reference; HTTP verified end to end |
| Web (browser) | `web/qrtt-web` | npm client tested in node against the real server | the engine is native and runs beside the page; it is not WebAssembly |
| Flutter | `flutter/qrtt` | no | written and reviewed, but no Flutter SDK in this environment |
| Kotlin / Android | `kotlin/qrtt-android` | no | written, but no Android SDK or NDK here to build `libqrtt_vad.so` |
| Swift (iOS/macOS) | `swift/QrttEngine` | no | written, but no Swift toolchain here |
| Windows | `windows/qrtt-windows` | no | layout, scripts and C# example written; no MSVC here to build the DLL |

Everything in the "no" rows needs a machine with that toolchain to be called working. I
did not want to label them tested when they are not.

## Accuracy per platform

The Rust pipeline is one code path everywhere, and on x86_64 Linux its output is
identical to the original Python implementation (17 recordings, every phase and every
export file). The bundled decoder is C compiled with GCC 14.2 on Linux, and its
bit-exactness against the Python reference depends on that compiler and those flags.
Any other toolchain (MSVC, clang for Apple, the Android NDK's clang) rounds floats
slightly differently, so decoded PCM can differ in the last bits. Timing decisions were
unaffected in everything measured so far, but "identical to Python" is only claimed for
the Linux x86_64 build.

## Building the shared library for each target

```
# Linux
cargo build --release                                   # target/release/libqrtt_vad.so
# Windows (MSVC)
cargo build --release --target x86_64-pc-windows-msvc   # qrtt_vad.dll
# macOS / iOS
cargo build --release --target aarch64-apple-darwin
cargo build --release --target aarch64-apple-ios
# Android (needs the NDK)
cargo build --release --target aarch64-linux-android
```

Every target also needs ONNX Runtime 1.23.2 for that platform, and the `data/` folder
from the release bundle (models and reference JSON, 96 MB).
