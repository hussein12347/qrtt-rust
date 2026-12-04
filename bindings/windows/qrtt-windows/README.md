# qrtt for Windows (x86_64)

The Rust engine that turns a recitation into word-level timings. It runs entirely on your
machine: no Python, no server to install, no internet after the one model download.

## 1. Get the model (once)

Double-click **fetch.bat**. It downloads one file, the CTC model (72.7 MB), into
`data\onnx\`. Everything else, the reference data, the voice-activity model, ONNX
Runtime and the engine itself, is already in this folder.

Download link, if you prefer to fetch it yourself and drop it in `data\onnx\`:

```
https://github.com/Iam-Muslim/Natlu/releases/download/models-latest/zipformer_p_arabic_v3.int8.onnx
```

## 2. Run it

Double-click **serve.bat**. It starts the engine on 127.0.0.1 and opens
http://127.0.0.1:8787/ in your browser. Drop an audio file on the page (mp3, wav, flac,
ogg) and the word timings appear with start and end times.

Or use the command line:

```
run.bat recitation.mp3 out
```

which writes the five JSON artifacts into `out\` (`output.json` holds the words).

## What is in this folder

| File | What it is |
| --- | --- |
| `qrtt_vad.exe` | the engine: CLI (`--audio`, `--export-dir`) and local server (`--serve`) |
| `qrtt_vad.dll` | the same engine as a C library for C#, C++ or Flutter (`qrtt.h` is the header) |
| `onnxruntime.dll` | ONNX Runtime 1.23.2, win-x64, the version the engine is built against |
| `libc++.dll`, `libunwind.dll` | C++ runtime the build needs; keep them next to the exe |
| `data\` | reference tables, `tokens.txt`, the Silero VAD model and the qiraat mappings (16 MB) |
| `data\onnx\zipformer_p_arabic_v3.int8.onnx` | the CTC model, added by fetch.bat |
| `fetch.bat` / `fetch.ps1` | downloads the CTC model only |
| `serve.bat` / `run.bat` | start the local page / transcribe one file |
| `open.bat` | waits a moment, then opens the page (serve.bat calls it) |
| `example\` | a C# console app that calls `qrtt_vad.dll` directly: `dotnet run -- ..\data recitation.mp3` |

## Security

The local server binds 127.0.0.1 only, refuses requests from other origins, needs a
per-run token (the built-in page carries it automatically) and only reads files under
`data\`, `qhome\` and the folders you pass it. It is not reachable from your network.

## Status, plainly

These binaries were cross-compiled from Linux with llvm-mingw (clang + UCRT). They link
and export the full C API, but **they have not been run on Windows** - there is no
Windows machine in the build environment. If Windows shows a missing-DLL error, it will
name the DLL; all of them are in this folder. The Linux build of the same code is the one
that was run and verified against the Python reference (17 recordings, 0 differences).

Expected accuracy on Windows: the pipeline is identical, but the audio decoder is
compiled by a different compiler than the Linux build, so decoded samples can differ in
the last bits. In everything measured that never changed a timing decision.

## Licences

Engine code MIT, ONNX Runtime MIT, Silero VAD MIT. The CTC model and the reference data
come from `Iam-Muslim/QuranReciteToText` and `Iam-Muslim/Natlu`, which publish no licence
file; the model is a download rather than something bundled here for that reason.
