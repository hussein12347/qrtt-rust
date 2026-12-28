# Integration

Every package calls the same engine. Pick yours:

| App | Use | Section |
| --- | --- | --- |
| Flutter | `bindings/flutter/qrtt` | [Flutter](#flutter) |
| Android in Kotlin | `bindings/kotlin/qrtt-android` | [Android](#android) |
| iOS, macOS in Swift | `bindings/swift/QrttEngine` | [iOS and macOS](#ios-and-macos) |
| Website, web worker | `bindings/web/qrtt-web` | [Web](#web) |
| Tauri | the Rust crate, or the web package | [Tauri](#tauri) |
| Rust | the crate `qrtt_vad` | [Rust](#rust) |
| C, C++, C#, anything else | the C library | [C library](#c-library) |

## What an app needs

| Piece | Size | Where it comes from |
| --- | --- | --- |
| Engine | 3 to 6 MB | in the packages |
| ONNX Runtime 1.23 or newer | 15 to 22 MB on desktop | in the Flutter package; Gradle on Android; a pod on iOS; npm on the web |
| Reference data and voice model | 16 MB | in the Flutter and Windows packages, or `scripts/fetch-data.sh` |
| CTC model | 72.7 MB | [download](https://github.com/Iam-Muslim/Natlu/releases/download/models-latest/zipformer_p_arabic_v3.int8.onnx), once |

The engine expects one data folder:

```
data/
  ordered_quran_phonemes.json   ph_index.npy   ref_norm_ph.txt   surah_info.json
  mappings/                     needed for any qiraah other than Hafs
  onnx/
    tokens.txt   silero_vad_half.onnx   zipformer_p_arabic_v3.int8.onnx
```

## Rules for every platform

- **Keep the engine.** Loading takes a few seconds, so open it once and use it for every recording.
  Changing the qiraah does not reload anything.
- **Stay off the UI thread.** A run blocks until it is finished. As a guide, 7.5 minutes of recitation
  took 34 seconds and 267 MB of memory on a laptop (Intel i5-11300H, two threads).
- **One recording at a time** per engine.
- **Leave the thread count alone** unless you must change it. The model's output depends on it
  slightly.

## Settings

| Name | Default | Meaning |
| --- | --- | --- |
| `qiraat` | `hafs` | ayah counting of the result: [list](how-it-works.md#qiraat) |
| `letters` | `1` | `0` leaves out letter times |
| `threads` | `2` | threads for the CTC model |
| `blank_penalty` | `4.0` | how strongly the aligner prefers a held sound over silence |
| `zip_model`, `model`, `tokens` | in `data/onnx/` | paths of the CTC model, voice model and token list |

## Flutter

```yaml
dependencies:
  qrtt:
    git:
      url: https://github.com/hussein12347/qrtt-rust.git
      path: bindings/flutter/qrtt
      ref: main
```

```dart
import 'dart:isolate';
import 'package:qrtt/qrtt.dart';

Future<List<QrttWord>> align(String audioPath) async {
  final data = (await QrttData.install()).path;          // copied once, on first use
  final model = await QrttData.defaultModelFile();
  if (!model.existsSync()) await QrttModel.download(into: model.parent);
  final modelPath = model.path;

  return Isolate.run(() {
    final engine = QrttEngine.open(dataDir: data, modelPath: modelPath, qiraat: 'hafs');
    try {
      return engine.runFile(audioPath).words;
    } finally {
      engine.close();
    }
  });
}
```

For many recordings, keep one long-lived isolate with one engine. The model can also ship inside your
app: see the [package README](../bindings/flutter/qrtt/README.md).

## Android

Clone this repository next to your app, copy the libraries and data into the module as its
[README](../bindings/kotlin/qrtt-android/README.md) shows, then:

```kotlin
// settings.gradle.kts
includeBuild("third_party/qrtt-rust/bindings/kotlin/qrtt-android")

// app/build.gradle.kts
implementation("dev.qrtt:qrtt")
```

```kotlin
val result = withContext(Dispatchers.Default) {
    val data = QrttData.install(context)
    QrttEngine.create(data.absolutePath, modelFile.absolutePath).use { it.transcribeFile(audioPath) }
}
val surahs = result.output.getJSONArray("surahs")
```

## iOS and macOS

Build the engine on a Mac:

```
cargo rustc --release --lib --crate-type staticlib --target aarch64-apple-ios
```

Link `libqrtt_vad.a` and the `onnxruntime-c` pod, add the Swift package, and ship the data folder in
the app. The [package README](../bindings/swift/QrttEngine/README.md) has the details.

```swift
let engine = try QrttEngine(dataDir: dataDir, qiraat: "hafs")
let result = try engine.transcribe(file: audioURL.path)
let surahs = result.output["surahs"] as? [[String: Any]]
```

## Web

Everything runs in the page; the audio is not uploaded. Host the data folder with your site.

```js
import * as ort from 'onnxruntime-web/wasm';
import { QrttEngine, decodeToPcm16k } from 'qrtt-web';

const engine = await QrttEngine.load({ ort, assets: '/qrtt/' });
const pcm = await decodeToPcm16k(await file.arrayBuffer());
const { surahs } = await engine.align(pcm, { qiraat: 'hafs' });
```

Installing, progress, cancelling and web workers: [package README](../bindings/web/qrtt-web/README.md).

## Tauri

Call the crate from a command. It is faster than the web build and decodes the audio itself.

```rust
use std::sync::{Arc, Mutex};
use qrtt_vad::{audio, pipeline::{Config, Engine}};

#[derive(Default, Clone)]
struct Aligner(Arc<Mutex<Option<Engine>>>);

#[tauri::command]
async fn align(path: String, data_dir: String, state: tauri::State<'_, Aligner>) -> Result<serde_json::Value, String> {
    let aligner = state.inner().clone();
    tauri::async_runtime::spawn_blocking(move || {
        let mut slot = aligner.0.lock().map_err(|e| e.to_string())?;
        if slot.is_none() {
            *slot = Some(Engine::load(Config::new(&data_dir))?);
        }
        let samples = audio::load_audio_file(&path)?;
        let documents = slot.as_mut().unwrap().run(&samples, &mut |_| {})?;
        Ok(documents.into_iter().collect::<serde_json::Map<_, _>>().into())
    })
    .await
    .map_err(|e| e.to_string())?
}
```

Register it with `.manage(Aligner::default())` and `generate_handler![align]`, and ship the ONNX
Runtime library next to the program. If the page should do the work instead, use the
[web package](#web).

## Rust

```toml
[dependencies]
qrtt_vad = { git = "https://github.com/hussein12347/qrtt-rust" }
```

```rust
use qrtt_vad::pipeline::{Config, Engine};
use qrtt_vad::{audio, export};

fn main() -> Result<(), String> {
    let mut config = Config::new("data");
    config.qiraat = "warsh".into();
    let mut engine = Engine::load(config)?;

    let samples = audio::load_audio_file("recitation.mp3")?;
    let documents = engine.run(&samples, &mut |event| println!("{event}"))?;

    export::write_all("out", &documents)?;
    Ok(())
}
```

A C++ compiler is needed to build it.

## C library

The header is [bindings/include/qrtt.h](../bindings/include/qrtt.h).

```c
QrttEngine *engine = qrtt_engine_new("data", "hafs", 0, 0);   /* 0 = default */
qrtt_engine_set(engine, "letters", "0");

char *json = qrtt_run_file(engine, "recitation.mp3");
puts(json);
qrtt_string_free(json);

qrtt_engine_free(engine);
```

- Paths and names are UTF-8, on Windows too.
- `qrtt_engine_new` does not load the models; the first run does, and reports a missing file.
- `qrtt_run_pcm` takes mono float samples at 16 kHz.
- Always check `ok` in the result, and free every returned string.

A C# program: [Program.cs](../bindings/windows/qrtt-windows/example/QrttExample/Program.cs).

## Building the libraries

| For | Command |
| --- | --- |
| Android, Windows, Linux | `bindings/flutter/qrtt/tool/build_native.sh` |
| Web | `cargo build --release --lib --target wasm32-unknown-unknown --no-default-features --features wasm`, then copy `qrtt_vad.wasm` into `bindings/web/qrtt-web/` |
| iOS | `cargo rustc --release --lib --crate-type staticlib --target aarch64-apple-ios`, on a Mac |

## When something fails

| Message or symptom | Cause |
| --- | --- |
| ONNX Runtime cannot be loaded, or its version is refused | The library is not next to the program. Put it there or set `ORT_DYLIB_PATH`. Windows has an old copy of its own in `System32`, which can be picked up instead. |
| `.../zipformer_p_arabic_v3.int8.onnx: ...` | The CTC model is missing or the download is incomplete: it is 72,705,392 bytes. |
| `.../mappings/...: ...` | `mappings/` is missing from the data folder. |
| No surahs in the result | No recitation was recognised. Check that samples are 16 kHz mono, between -1 and 1. |
| The app freezes | The engine runs on the UI thread. |
