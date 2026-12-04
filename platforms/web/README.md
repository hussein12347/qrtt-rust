# Web

Package: `bindings/web/qrtt-web`

```
npm install && npx serve example
```

The engine runs as a local server (`qrtt_vad --serve --port 8787`); the page talks to it.

## Status, honestly

npm client built and run against the real server (health ok, 5 artifacts, 13 words on a test recitation). The engine itself is native, not WebAssembly: the ort crate has no usable wasm backend, so the browser talks to the local server.

## The editor UI

`ui/` is the editor front end built for this engine (the same bundle on every
platform branch). It is a static build, served by any static file server.

Important: the current server implements `GET /health` and `POST /transcribe`
only. The UI bundle was built against the earlier desktop app and its expected
endpoints are not part of this server yet, so the UI loads but its editor flow is
not wired. Restoring those endpoints is outstanding work.

## Accuracy

Identical to the Python reference on x86_64 Linux (17 recordings, 0 diffs). On
other platforms the pipeline is the same code but the decoder is compiled by a
different compiler, so decoded PCM can differ in the last bits; no timing
decision changed in anything measured.
