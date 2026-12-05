# qrtt-windows

Windows package layout for the Rust engine: CLI, DLL and C header, plus a C# example.

```
qrtt-windows/
  bin/            qrtt_vad.exe, qrtt_vad.dll, qrtt.h, data/ (after fetch), lib/onnxruntime.dll
  run.bat         transcribe one file
  serve.bat       start the local HTTP server for the web package
  fetch.ps1       downloads models, data and ONNX Runtime 1.23.2
  example/        C# console project that calls the DLL
```

## Quick start

```bat
fetch.ps1
run.bat recitation.mp3 out
```

`run.bat` sets `ORT_DYLIB_PATH` to `lib\onnxruntime.dll` and calls:

```
qrtt_vad.exe --audio recitation.mp3 --export-dir out --data-dir data
```

The five JSON artifacts land in `out\`. To serve a web page or the Flutter app:

```bat
serve.bat
:: listening on http://127.0.0.1:8787
```

## Using the DLL from C#

```csharp
using System.Runtime.InteropServices;

[DllImport("qrtt_vad", CallingConvention = CallingConvention.Cdecl)]
static extern IntPtr qrtt_engine_new(string dataDir, string qiraat, float blankPenalty, int threads);

[DllImport("qrtt_vad", CallingConvention = CallingConvention.Cdecl)]
static extern IntPtr qrtt_run_file(IntPtr engine, string audioPath);

[DllImport("qrtt_vad", CallingConvention = CallingConvention.Cdecl)]
static extern void qrtt_string_free(IntPtr s);
```

The returned pointer is a JSON string:

```json
{"ok":true,"artifacts":{"output.json":{...},"ctc_aligned_phonemes.json":{...},...}}
```

Release it with `qrtt_string_free`. See `example/QrttExample/Program.cs` for a full
console app (`dotnet run -- <data dir> <audio file>`).

## Building the Windows binaries

MSVC toolchain:

```
cargo build --release --target x86_64-pc-windows-msvc
```

The C decoder compiles with `cl.exe` on that target. Bit-exactness with the Python
reference is only claimed for the GCC 14.2 x86_64 Linux build: on Windows the decoder
rounds floats slightly differently, so decoded PCM can differ in the last bits. Timing
decisions were unaffected in everything measured so far.

ONNX Runtime: download the 1.23.2 win-x64 release and put `onnxruntime.dll` in `lib\`.

## What ships

| File | Role |
| --- | --- |
| `qrtt_vad.exe` | CLI (`--audio`, `--export-dir`, `--serve`, `--worker`) |
| `qrtt_vad.dll` | C ABI for C#, C++, Flutter Windows |
| `qrtt.h` | C header for the DLL |
| `data/` | models and reference JSON (fetched, ~96 MB) |
| `lib/onnxruntime.dll` | ONNX Runtime 1.23.2 (fetched) |
