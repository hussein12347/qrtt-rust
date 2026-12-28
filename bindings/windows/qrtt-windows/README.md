# qrtt-windows

The engine for Windows x64: command line, DLL, C header and a C# example. The binaries need no
runtime installed.

```
bin/        qrtt_vad.exe, qrtt_vad.dll, qrtt.h, onnxruntime.dll (after fetch)
data/       reference data, qiraat mappings, VAD model, CTC model (after fetch)
fetch.ps1   downloads the CTC model and ONNX Runtime 1.23.2, once
run.bat     aligns one file
example/    C# console project that calls the DLL
```

```bat
powershell -ExecutionPolicy Bypass -File fetch.ps1
run.bat recitation.mp3 out warsh
```

The JSON files land in `out\`.

## From C#

`example/QrttExample/Program.cs` is a complete program: `dotnet run -- <data folder> <audio file>`,
with `qrtt_vad.dll` and `onnxruntime.dll` next to the executable. Pass strings as UTF-8
(`UnmanagedType.LPUTF8Str`), otherwise Arabic paths break. Keep one engine for many recordings: the
models load once.

The example has not been compiled since it was last changed (no .NET SDK was available).

## Building the binaries

`bindings/flutter/qrtt/tool/build_native.sh` in Git Bash, or:

```
set RUSTFLAGS=-C target-feature=+crt-static
cargo build --release --target x86_64-pc-windows-msvc
```
