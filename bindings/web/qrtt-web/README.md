# qrtt-web

Browser and Node client for the Rust engine that produces word-level timings from a
recitation.

## Why a local server and not WebAssembly

The engine links ONNX Runtime through the `ort` crate. That crate's wasm target expects
the host to supply the ONNX Runtime C API in JavaScript, which onnxruntime-web does not
provide (it ships its own JS API instead). So the engine cannot be built to wasm without
rewriting the two ONNX session call sites against onnxruntime-web. Until that rewrite
exists, the supported web route is the engine's own HTTP server on the same machine:

```
qrtt_vad --serve --port 8787 --data-dir ./data
```

The page then calls it with this package. Same Rust pipeline, same JSON.

## Use it

```js
import { QrttClient, decodeToPcm16k } from 'qrtt-web';

const client = new QrttClient();                 // http://127.0.0.1:8787
const out = await client.transcribeFile(file);   // mp3/wav/flac/ogg, decoded in Rust
// output.json: surahs -> ayahs -> segments -> words
for (const surah of out.artifacts['output.json'].surahs) {
  for (const ayah of surah.ayahs) {
    for (const seg of ayah.segments ?? []) {
      for (const w of seg.words ?? []) console.log(w.word, w.start, w.end);
    }
  }
}
```

If you prefer to decode in the browser (WebAudio) and send PCM:

```js
const pcm = await decodeToPcm16k(await file.arrayBuffer());   // 16 kHz mono f32
const out = await client.transcribePcm(pcm);
```

## Server

| Route | Body | Result |
| --- | --- | --- |
| `GET /health` | - | `{"ok":true,"version":"0.1.0"}` |
| `POST /transcribe?qiraat=hafs&blank_penalty=4.0` | audio bytes | `{"ok":true,"artifacts":{...}}` |
| `POST /transcribe?pcm=1` | f32le mono 16 kHz | `{"ok":true,"artifacts":{...}}` |

CORS is open, so a page from any origin on the machine can call it. The server binds
`127.0.0.1` only and serialises jobs; it is not meant for public hosting.

## Example

Open `example/index.html` from a local static server (any will do, for example
`npx serve .`), pick an audio file, and the word timings appear.

## Accuracy

The server runs the same Rust pipeline as the CLI: identical to the original Python
implementation on x86_64 Linux (17 recordings, every phase and export file). See the
main README for the one documented last-bit difference in numpy's log10.

## Where the engine comes from

The browser package talks to the local engine, so the only thing to set up is the model:

```
./serve.sh                 # from the Linux bundle: engine + built-in page on :8787
```

The bundle already carries the reference data, the VAD model and ONNX Runtime; `serve.sh`
downloads the CTC model once if it is missing. Point this package at the server with
`new Qrtt({ baseUrl: 'http://127.0.0.1:8787' })`.
