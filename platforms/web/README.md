# Web

Package: `bindings/web/qrtt-web`

```
npm install && npx serve example
```

The engine runs as a local server (`qrtt_vad --serve --port 8787`); the page talks to it.

## Status, honestly

npm client built and run against the real server (health ok, 5 artifacts, 13 words on a test recitation). The engine itself is native, not WebAssembly: the ort crate has no usable wasm backend, so the browser talks to the local server.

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

Identical to the Python reference on x86_64 Linux (17 recordings, 0 diffs). On
other platforms the pipeline is the same code but the decoder is compiled by a
different compiler, so decoded PCM can differ in the last bits; no timing
decision changed in anything measured.
