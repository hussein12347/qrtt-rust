# qrtt-rust for the web

The npm client for the engine's local server, in `bindings/web/qrtt-web`. The engine is
native Rust, not WebAssembly, so the browser talks to a server running on the same
machine.

**You supply:** the 72.7 MB CTC model to the server. **The bundle ships:** the engine, the
reference data, the Silero VAD model and ONNX Runtime.

## Get it

```bash
git clone -b web https://github.com/hussein12347/qrtt-rust
npm install ./qrtt-rust/bindings/web/qrtt-web
```

The client talks to the server from the same clone: `./scripts/fetch-data.sh` once, then
`./scripts/run.sh --serve`.

## Quick start

```
./scripts/fetch-data.sh && ./scripts/run.sh --serve --port 8787 --home ./qhome
```

```js
import { Qrtt } from 'qrtt-web';

const qrtt = new Qrtt({ baseUrl: 'http://127.0.0.1:8787' });
const health = await qrtt.health();
const result = await qrtt.transcribeFile(new Blob([bytes]));
```

Open http://127.0.0.1:8787/ for the built-in page, or point your own front end at the
same routes.

## Status

The npm client was built and run in node against the real server: health, upload and a
full alignment returning five artifacts. The server side is the same code the Linux
bundle runs.


## The engine it wraps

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

## The model

Every package bundles the engine, ONNX Runtime 1.23.2, the 16 MB of reference data and
the Silero VAD model. The one file you supply is the 72.7 MB CTC model, because it is
published by its own project:

```
https://github.com/Iam-Muslim/Natlu/releases/download/models-latest/zipformer_p_arabic_v3.int8.onnx
```

A package that ships the model too is possible: the Flutter package can take it as an
app asset, and the standalone bundles just need it dropped into `data/onnx/`.


## Licence

The engine is a derivative of
[QuranReciteToText](https://github.com/Iam-Muslim/QuranReciteToText) and carries its
covenant: free for all end users, no commercial use, and the terms pass through to every
fork and derivative work. It is not an OSI licence. Read `LICENSE` before building
anything commercial on it.

ONNX Runtime and the Silero VAD model are MIT. The reference data comes from the upstream
project and travels under the same covenant. The acoustic model belongs to its own
project and is downloaded, not redistributed here.
