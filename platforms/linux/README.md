# Linux

Package: `bindings/include (C ABI)`

```
./qrtt_vad --audio x.mp3 --export-dir out --data-dir data
```

The reference platform: built, run and verified against the Python output.

## Status, honestly

Built, run and verified: 17 recordings, 0 diffs against the Python reference; C ABI and HTTP server also verified end to end.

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
