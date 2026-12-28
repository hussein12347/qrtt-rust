# qrtt-web

Word-level timings for Quran recitations, computed in the browser. The engine is the Rust crate
compiled to WebAssembly; its two models run in `onnxruntime-web`. No server is involved and the
audio never leaves the page.

```
npm install onnxruntime-web
npm install <path to a clone>/bindings/web/qrtt-web
```

```js
import * as ort from 'onnxruntime-web/wasm';
import { QrttEngine, decodeToPcm16k } from 'qrtt-web';

const engine = await QrttEngine.load({ ort, assets: '/qrtt/' });
const pcm = await decodeToPcm16k(await file.arrayBuffer());
const result = await engine.align(pcm, {
  qiraat: 'hafs',
  onProgress: ({ stage, percent }) => console.log(stage, percent),
});
for (const surah of result.surahs)
  for (const ayah of surah.ayahs)
    for (const segment of ayah.segments)
      for (const w of segment.words) console.log(w.location, w.word, w.start, w.end);
```

`assets` is a folder you host, laid out like `data/` after `scripts/fetch-data.sh`: the reference
files, `mappings/`, and `onnx/` with `tokens.txt`, `silero_vad_half.onnx` and the 72.7 MB
`zipformer_p_arabic_v3.int8.onnx`.

- Run it in a Web Worker for long recordings, so the page stays responsive. Decode on the page
  first: workers have no `OfflineAudioContext`.
- `ort.env.wasm.numThreads` above 1 needs a cross-origin isolated page.
- `signal` takes an `AbortSignal`; the engine can be used again after an abort.
- Tauri and Electron apps can use this package as is, or call the Rust crate directly.

`example/index.html` is a complete page.

## Accuracy

Given the same samples and the same model outputs, the WebAssembly engine returns exactly what the
Python pipeline returns (`tests/parity/wasm_replay.mjs`). In a real page two things can move a
timing slightly: the browser's own audio decoder, and rounding inside `onnxruntime-web`.

## Licence

The terms in the repository's `LICENSE`: free for all end users, no commercial use.
