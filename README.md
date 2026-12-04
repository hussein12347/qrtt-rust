# qrtt-rust

Word-level timing for Quran recitations, in Rust. It takes a recitation audio file and
produces the surah, ayah, word and phoneme timings as JSON. This is a port of the
Python pipeline in [QuranReciteToText](https://github.com/Iam-Muslim/QuranReciteToText)
and reproduces its output.

## What it does

```
audio -> VAD -> fbank features -> streaming CTC -> timeline -> speech recovery
      -> CTC alignment -> word matching against the mushaf -> qiraat mapping -> JSON
```

Five artifacts come out: `raw_transcription.json`, `ctc_aligned_phonemes.json`,
`output.json` (the word timings), `qurancaption_segments.json` and
`recovered_speech.json`.

## Quick start

```
cargo build --release                       # target/release/qrtt_vad
./fetch.sh                                  # models, data and ONNX Runtime 1.23.2 (~120 MB)
./qrtt_vad --audio recitation.mp3 --export-dir out --data-dir data
```

`fetch.sh` is in the release bundle, or copy the one in this repo's `bindings/` docs;
`data/` must hold `onnx/` (models, tokens) plus the reference JSON.

## Use it from other languages

The engine exposes one C ABI (`bindings/include/qrtt.h`) and every binding is a thin
wrapper over it. Nothing is reimplemented per platform.

| Platform | Package | Status |
| --- | --- | --- |
| Linux x86_64 | CLI, `libqrtt_vad.so`, C ABI, HTTP server | built and tested |
| Web (browser) | `bindings/web/qrtt-web` (npm) + the engine's local HTTP server | client tested in node |
| Flutter | `bindings/flutter/qrtt` (dart:ffi) | written, not built here |
| Kotlin / Android | `bindings/kotlin/qrtt-android` (JNA) | written, not built here |
| Swift (iOS/macOS) | `bindings/swift/QrttEngine` | written, not built here |
| Windows | `bindings/windows/qrtt-windows` (DLL + C#) | cross-built, not run here |

Each platform also has its own branch (`flutter`, `kotlin-android`, `swift`, `web`,
`windows`, `linux`) carrying that package, its example and the editor UI.

### Local server and editor UI

```
./qrtt_vad --serve --port 8787 --data-dir ./data --ui-dir ./ui --home ./qhome
```

Then open http://127.0.0.1:8787/ - the editor UI is served from `ui/`, and
`web/tauri-shim.js` is injected into `index.html` so the unchanged upstream front end
talks to this server instead of a Tauri shell.

| Route | Purpose |
| --- | --- |
| `GET /` | the editor UI, shim injected |
| `POST /ipc/<command>` | the app commands: `run_align`, `get_audio_waveform`, `get_duration`, `list_projects`, `save_project`, `create_project`, `scan_audio_dir`, ... |
| `GET /poll?since=N` | event stream (progress, complete, error) for the UI |
| `POST /upload?name=X` | upload an audio file, returns its path |
| `GET /asset?path=P` | local audio with HTTP Range support (waveform playback) |
| `GET /health` | `{"ok":true,"version":"0.1.0"}` |
| `POST /transcribe` | audio bytes (or `?pcm=1` f32le 16 kHz) -> `{"ok":true,"artifacts":{...}}` |

The server runs the alignment in the same binary (`--worker` child), so there is no
Python in the loop. `--home` is where projects, uploads and exports live and
`--audio-dir` adds a folder it may read audio from.


### Built-in page, no UI folder needed

`--serve` without `--ui-dir` (or with a folder that has no `index.html`) serves a small
built-in page: drop an audio file on it, it posts to `/transcribe` and shows the word
timings. The page carries the per-run token itself, so nothing else is needed:

```
./qrtt_vad --serve --port 8787 --data-dir ./data --home ./qhome
# open http://127.0.0.1:8787/
```

### Security model of the local server

The editor server is meant for one person on their own machine, and it is guarded that way:

- binds `127.0.0.1` only, never a public interface;
- every data route (`/ipc/*`, `/upload`, `/poll`, `/asset`, `/transcribe`) requires a
  per-run token, generated at startup and injected into the served page, so another
  local process or a page from another origin cannot drive the engine;
- requests carrying a foreign `Origin` are refused, and CORS allows only the origin the
  server itself serves (no `*`);
- file access is limited to `--home` (projects, uploads, exports) and `--audio-dir`
  (the folder the user picked), so `/asset?path=/etc/passwd`, `..` traversal, writes
  outside the workspace and deletes outside the projects folder are all refused;
- `GET /health` stays token-free and returns only a version string.

Verified with a guardrail test: no token 401, wrong token 401, foreign origin 403,
`/etc/passwd` and `../../etc/passwd` 403, `read_text_file`/`save_file_to_path` outside
the roots refused, `delete_project` traversal refused, and the authenticated UI flow
still completes an alignment (1 surah, 13 words on the test recitation).


## Accuracy

On x86_64 Linux the output is identical to the Python reference: 17 recordings
(several reciters, long and short files, mono/stereo, 16 kHz to 48 kHz, mp3/wav/flac),
zero differences in every phase and every export file. See `docs/verification.md`.

Two caveats, stated plainly:

- The bundled decoder (miniaudio) is compiled with GCC 14.2 and exact flags to match
  the Python wheel's PCM. Other compilers round floats differently, so on other
  platforms decoded PCM can differ in the last bits. Timing decisions were unaffected in
  everything measured.
- numpy's float32 `log10` on AVX-512 is not correctly rounded, so the Python reference
  itself varies by 1-2 ulp on ~41% of frames. It never changed a decision across the 17
  recordings.

## Layout

`STRUCTURE.md` maps every file to its Python counterpart. Short version:

```
src/run.rs        CLI              src/pipeline.rs   pipeline (run / run_audio)
src/ffi.rs        C ABI            src/serve.rs      HTTP server
src/config.rs     config.py        src/vad.rs        VAD (Silero)
src/transcriber.rs transcriber.py src/models.rs     artifacts
src/aligner/      CTC alignment    src/matching/     word matching, qiraat
```

## Licence

Dedicated for the sake of Allah alone. Free for all end users, no commercial use,
terms pass through to derivatives. See `LICENSE`; the covenant comes from the upstream
project.
