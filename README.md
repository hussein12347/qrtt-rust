<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/banner-dark.png">
  <img src="docs/images/banner-light.png" alt="Quran Recite To Text - Rust: the first words of Surah An-Nas under the sound wave of their recitation, each with its start time">
</picture>

# Quran Recite To Text - Rust

Give it a Quran recitation. It finds the surah and tells you when every ayah, word and letter was
recited, even when the reciter stops, goes back and repeats. It runs on the device, without a server.

It is the Rust version of
[QuranReciteToText](https://github.com/Iam-Muslim/QuranReciteToText) and returns the same values as the
Python original. One engine serves Flutter, Android, iOS, web, Tauri and desktop apps.

```json
{ "word": "قُلْ", "location": "114:1:1", "start": 3.585, "end": 3.905,
  "letters": [[0, 3.585, 3.785], [2, 3.785, 3.905]] }
```

## Use it in your app

| App | Package | State |
| --- | --- | --- |
| [Flutter](docs/integration.md#flutter) | `bindings/flutter/qrtt` | runs on Windows; Android libraries built, not yet run on a phone; Linux library needs a rebuild |
| [Web](docs/integration.md#web) | `bindings/web/qrtt-web` | runs in the browser |
| [Rust and Tauri](docs/integration.md#tauri) | this crate | runs on Windows |
| [Windows, C, C#](docs/integration.md#c-library) | `bindings/windows/qrtt-windows` | runs; the C# example is not compiled yet |
| [Android, Kotlin](docs/integration.md#android) | `bindings/kotlin/qrtt-android` | libraries built, module not compiled yet |
| [iOS, macOS](docs/integration.md#ios-and-macos) | `bindings/swift/QrttEngine` | not yet built on a Mac |

The packages on `main` are the current ones. The other branches hold an older engine.

## Try it

On Windows, with nothing to install:

```bat
git clone https://github.com/hussein12347/qrtt-rust
cd qrtt-rust\bindings\windows\qrtt-windows
powershell -ExecutionPolicy Bypass -File fetch.ps1
run.bat recitation.mp3 out
```

On Linux, with Rust and a C++ compiler:

```bash
git clone https://github.com/hussein12347/qrtt-rust
cd qrtt-rust
./scripts/run.sh --audio recitation.mp3 --export-dir out
```

Both download the 72.7 MB recitation model the first time. The times are in `out/output.json`.

## How it works

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/stages-dark.png">
  <img src="docs/images/stages-light.png" alt="One ayah as audio, speech, heard phonemes, aligned phonemes, words and letters">
</picture>

It listens for phonemes, finds where each one starts and ends, matches them to the mushaf, and lays them
over the written letters. The picture is its real output for An-Nas 114:1, read from right to left.

## Documentation

- [Integration](docs/integration.md): add it to an app, on each platform
- [How the aligner works](docs/how-it-works.md): the stages, repetitions, qiraat and limits
- [Output format](docs/output-format.md): every field of the JSON
- [Verification](docs/verification.md): how it was compared with the Python original
- [Source map](docs/source-map.md): which file does what

## Licence

Dedicated for the sake of Allah alone (<span dir="rtl">لوجه الله تعالى</span>). Free for all end users, no
commercial use, and the same terms for every derivative: read [LICENSE](LICENSE). ONNX Runtime and the
Silero voice model are MIT. The recitation model belongs to
[its own project](https://github.com/Iam-Muslim/Natlu).
