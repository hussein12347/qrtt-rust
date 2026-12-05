# qrtt-rust

Word-level timing for Quran recitations, in Rust. Give it a recitation and it returns the
surah, ayah, word and phoneme timings as JSON. It is a port of the Python pipeline in
[QuranReciteToText](https://github.com/Iam-Muslim/QuranReciteToText) and reproduces its
output: 17 recordings, zero differences, on x86_64 Linux.

It ships as one engine with thin packages for every platform. Each package carries the
engine, ONNX Runtime, the reference data and the VAD model, so the only file an app
supplies is the 72.7 MB CTC model.

| Platform | Package | Status |
| --- | --- | --- |
| Linux x86_64 | `bindings/include`, the CLI and shared library | built, run, verified |
| Flutter | `bindings/flutter/qrtt` | built and tested on Linux; Android and Windows binaries cross-built |
| Android (Kotlin) | `bindings/kotlin/qrtt-android` | written; native libraries built, module not compiled |
| Windows x86_64 | `bindings/windows/qrtt-windows` | cross-built and import-checked, not run |
| Swift (iOS, macOS) | `bindings/swift/QrttEngine` | source and instructions, never compiled |
| Web | `bindings/web/qrtt-web` | npm client tested against the local server |


## Install from GitHub

Every package installs straight from this repository. Nothing to download by hand, no
build step, no separate zip: each route is a `git` reference or a clone.

| Target | Route |
| --- | --- |
| Flutter app | git dependency on the `flutter` branch |
| Android app (Kotlin) | `includeBuild` the Kotlin module from a clone |
| Windows app | clone the `windows` branch, `fetch.bat`, `open.bat` |
| Linux / server | clone the `linux` branch, `scripts/fetch-data.sh`, `scripts/run.sh` |
| Swift package | clone, then `.package(path:)` at `bindings/swift/QrttEngine` |
| Web / npm client | clone, then `npm install ./bindings/web/qrtt-web` |

### Flutter

```yaml
dependencies:
  qrtt:
    git:
      url: https://github.com/hussein12347/qrtt-rust.git
      path: bindings/flutter/qrtt
      ref: flutter            # pin a tag instead: ref: flutter-v0.2.2
```

`flutter pub get` clones the branch and resolves the package with its engine, ONNX
Runtime and data already inside. Tested end to end from a clean `flutter create` project
against a local clone of the branch: `flutter pub get`, then a test that transcribes a
real recitation through the package (13 words, first word 2.665 s - 3.785 s, the
reference values).

The repository has to be public for the dependency to resolve on someone else's
machine: a private one needs credentials in the URL, which is not something to put in a
`pubspec.yaml` that gets committed.

### Android (Kotlin)

```bash
git clone -b kotlin-android https://github.com/hussein12347/qrtt-rust third_party/qrtt-rust
```

```kotlin
// settings.gradle.kts
includeBuild("third_party/qrtt-rust/bindings/kotlin/qrtt-android")
```

```kotlin
// app/build.gradle.kts
implementation("dev.qrtt:qrtt")
```

Gradle resolves the module and its plugin versions itself; there is nothing to publish
and no build server involved. The module carries the prebuilt `.so` for arm64-v8a,
armeabi-v7a and x86_64 and the 16 MB of data, so no NDK is needed to use it. Publishing
an AAR (JitPack, Maven Central) is not set up yet.

### Windows

```bat
git clone -b windows https://github.com/hussein12347/qrtt-rust
cd qrtt-rust\bindings\windows\qrtt-windows
fetch.bat
open.bat
```

`fetch.bat` downloads the CTC model once into `data\onnx`. The clone already carries the
exe, the DLLs, ONNX Runtime and the data.

### Linux

```bash
git clone -b linux https://github.com/hussein12347/qrtt-rust
cd qrtt-rust
./scripts/fetch-data.sh          # data, VAD model, CTC model, ONNX Runtime (~120 MB)
./scripts/run.sh --audio recitation.mp3 --export-dir out
```

Or build the engine yourself on any platform with `cargo build --release`.

## Building the engine from source

```
cargo build --release                 # target/release/qrtt_vad
./scripts/fetch-data.sh               # data, models and ONNX Runtime 1.23.2 (~120 MB)
./scripts/run.sh --audio recitation.mp3 --export-dir out
```

`scripts/run.sh` sets `ORT_DYLIB_PATH` and `ONNX_NUM_THREADS` for you, and runs
`fetch-data.sh` if anything is missing.


## The engine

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


## The local server

`--serve` starts an HTTP server on `127.0.0.1` for the editor UI and for clients that
prefer HTTP to FFI. Without `--ui-dir` it serves a small built-in page: drop an audio
file on it and the word timings appear.

```
./qrtt_vad --serve --port 8787 --data-dir ./data --home ./qhome
# open http://127.0.0.1:8787/
```

| Route | Purpose |
| --- | --- |
| `GET /` | the editor UI with the Tauri shim injected, or the built-in page |
| `POST /ipc/<command>` | the editor commands: `run_align`, `get_audio_waveform`, `get_duration`, `list_projects`, `save_project`, `create_project`, `scan_audio_dir`, ... |
| `GET /poll?since=N` | progress, complete and error events |
| `POST /upload?name=X` | upload audio, returns its path |
| `GET /asset?path=P` | local audio with HTTP Range support |
| `POST /transcribe` | audio bytes (or `?pcm=1` f32le 16 kHz) -> artifacts |
| `GET /health` | `{"ok":true,"version":"0.1.0"}`, no token needed |

It is locked to one person's machine: `127.0.0.1` only, a per-run token on every data
route (the served page carries it), foreign origins refused, no wildcard CORS, and file
access confined to `--home` and `--audio-dir`. A guardrail test covers the refusals: no
token 401, wrong token 401, foreign origin 403, `/etc/passwd` and `../../etc/passwd` 403,
traversal in `delete_project` refused, while the authenticated flow still completes an
alignment.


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

A Flutter app does not need to clone anything: the git dependency above is enough. See
[Install from GitHub](#install-from-github).

## The model

Every package bundles the engine, ONNX Runtime 1.23.2, the 16 MB of reference data and
the Silero VAD model. The one file you supply is the 72.7 MB CTC model, because it is
published by its own project:

```
https://github.com/Iam-Muslim/Natlu/releases/download/models-latest/zipformer_p_arabic_v3.int8.onnx
```

A package that ships the model too is possible: the Flutter package can take it as an
app asset, and the standalone bundles just need it dropped into `data/onnx/`.


## Repository layout

```
src/run.rs          CLI                 src/ffi.rs        C ABI
src/pipeline.rs     pipeline            src/serve.rs      HTTP server
src/vad.rs          Silero VAD          src/models.rs     JSON artifacts
src/transcriber.rs  fbank + CTC         src/aligner/      CTC alignment
src/matching/       word matching       csrc/             miniaudio + pocketfft
bindings/           one package per platform
harness/            the Python-vs-Rust comparison harness
docs/               verification notes
scripts/            fetch-data.sh, run.sh
```

`STRUCTURE.md` maps every Rust file to its Python counterpart.


## Licence

The engine is a derivative of
[QuranReciteToText](https://github.com/Iam-Muslim/QuranReciteToText) and carries its
covenant: free for all end users, no commercial use, and the terms pass through to every
fork and derivative work. It is not an OSI licence. Read `LICENSE` before building
anything commercial on it.

ONNX Runtime and the Silero VAD model are MIT. The reference data comes from the upstream
project and travels under the same covenant. The acoustic model belongs to its own
project and is downloaded, not redistributed here.
