# Windows

Package: `bindings/windows/qrtt-windows`

```
fetch.ps1 then run.bat recitation.mp3 out
```

Cross-built here with llvm-mingw; not run. The MSVC build is the safer shipping route.

## Status, honestly

DLL and EXE cross-built with llvm-mingw (PE32+ x86-64, all 8 ABI symbols exported) but NOT run: there is no Windows or wine in the build environment. Verify on a Windows machine before shipping.

## The editor UI

`ui/` is the upstream editor front end, and `web/tauri-shim.js` is injected into its
`index.html` by the server, so its Tauri `invoke()` calls become HTTP calls to
`/ipc/<command>`, events arrive over `/poll`, uploads go to `/upload` and audio
playback streams from `/asset`. Nothing in the UI was rewritten.

Run it:

```
cargo build --release
./qrtt_vad --serve --port 8787 --data-dir ./data --ui-dir ./ui --home ./qhome
# open http://127.0.0.1:8787/
```

Tested end to end on Linux: the page loads, an audio file uploads, `run_align` starts,
progress events arrive, and the completed result (1 surah, 13 words for the test
recitation) is delivered to the UI. `get_audio_waveform`, `get_duration`,
`create_project`, `list_projects` and `is_engine_installed` were exercised too.

## Accuracy

Identical to the Python reference on x86_64 Linux (17 recordings, 0 diffs). On
other platforms the pipeline is the same code but the decoder is compiled by a
different compiler, so decoded PCM can differ in the last bits; no timing
decision changed in anything measured.
