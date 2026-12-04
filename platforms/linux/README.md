# Linux

Package: `bindings/include (C ABI)`

```
./qrtt_vad --audio x.mp3 --export-dir out --data-dir data
```

The reference platform: built, run and verified against the Python output.

## Status, honestly

Built, run and verified: 17 recordings, 0 diffs against the Python reference; C ABI and HTTP server also verified end to end.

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
