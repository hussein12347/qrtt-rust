// Quran Recite To Text - Rust in the browser, a Web Worker or Node.
//
// The engine is the Rust crate compiled to WebAssembly; the two neural models run in
// onnxruntime-web, which the caller passes in:
//
//   import * as ort from 'onnxruntime-web/wasm';
//   const engine = await QrttEngine.load({ ort, assets: '/qrtt/' });
//   const result = await engine.align(await decodeToPcm16k(await file.arrayBuffer()));

const WINDOW = 512;
const CONTEXT = 64;
const NUM_BINS = 80;
const CHUNK_LEN = 48;
const T_LEN = 61;
const FLUSH_PAD_FRAMES = 36;

const decoder = new TextDecoder();
const encoder = new TextEncoder();

export class QrttError extends Error {
  name = 'QrttError';
}

export class QrttEngine {
  /**
   * Fetches the WebAssembly module, the models and the reference data and starts the engine.
   * `assets` is the URL of a folder laid out like the repository's `data/` folder.
   */
  static async load({ ort, assets, wasm = new URL('./qrtt_vad.wasm', import.meta.url), fetch = globalThis.fetch }) {
    const base = new URL(assets.endsWith('/') ? assets : `${assets}/`, globalThis.location?.href);
    const get = async (path) => {
      const url = new URL(path, base);
      const res = await fetch(url);
      if (!res.ok) throw new QrttError(`${url}: HTTP ${res.status}`);
      return new Uint8Array(await res.arrayBuffer());
    };
    const [wasmBytes, verses, refNorm, phIndex, tokens, surahInfo, vadModel, ctcModel] = await Promise.all([
      get(wasm),
      get('ordered_quran_phonemes.json'),
      get('ref_norm_ph.txt'),
      get('ph_index.npy'),
      get('onnx/tokens.txt'),
      get('surah_info.json'),
      get('onnx/silero_vad_half.onnx'),
      get('onnx/zipformer_p_arabic_v3.int8.onnx'),
    ]);
    const options = { executionProviders: ['wasm'], graphOptimizationLevel: 'all' };
    const vad = await ort.InferenceSession.create(vadModel, options);
    const ctc = await ort.InferenceSession.create(ctcModel, options);
    return QrttEngine.create({
      ort, wasm: wasmBytes, vad, ctc, verses, refNorm, phIndex, tokens, surahInfo,
      loadMapping: (name) => get(`mappings/${name}.json`),
    });
  }

  /** Starts the engine from bytes and ONNX sessions the caller already has. */
  static async create({ ort, wasm, vad, ctc, verses, refNorm, phIndex, tokens, surahInfo, loadMapping }) {
    const { instance } = await WebAssembly.instantiate(wasm, {});
    const engine = new QrttEngine();
    Object.assign(engine, { ort, vad, ctc, loadMapping, wasm: instance.exports, busy: false });
    engine.#call('qrtt_init', verses, refNorm, phIndex, tokens, surahInfo);
    return engine;
  }

  /**
   * Aligns 16 kHz mono samples. One recording at a time per engine.
   * Options: `qiraat`, `blankPenalty`, `onProgress({stage, percent})`, `signal` (AbortSignal).
   */
  async align(pcm, { qiraat = 'hafs', blankPenalty = 4.0, onProgress = () => {}, signal } = {}) {
    if (this.busy) throw new QrttError('the engine is already processing a recording');
    this.busy = true;
    try {
      this.#call('qrtt_mapping_name', encoder.encode(qiraat));
      const mapping = decoder.decode(this.#bytes());
      if (mapping !== 'hafs' && !this.loadMapping) throw new QrttError(`no mapping available for qiraat ${qiraat}`);
      this.#call('qrtt_set_mapping', mapping === 'hafs' ? new Uint8Array(0) : await this.loadMapping(mapping));

      this.#call('qrtt_begin_audio', pcm);
      const { split_points: splits } = this.#json();
      const probs = await this.#speechProbs(pcm, splits, (percent) => onProgress({ stage: 'vad', percent }), signal);

      this.#call('qrtt_vad_finish', probs);
      const { segments } = this.#json();
      for (let i = 0; i < segments.length; i++) {
        this.#call('qrtt_get_segment_fbank', i);
        const { logprobs, vocab } = await this.#transcribe(this.#floats(), signal);
        this.#call('qrtt_submit_segment_logprobs', i, logprobs, vocab);
        onProgress({ stage: 'transcribing', percent: ((i + 1) / segments.length) * 100 });
      }

      this.#call('qrtt_prepare_recovery');
      for (const { idx } of this.#json().gaps) {
        this.#call('qrtt_get_gap_fbank', idx);
        const { logprobs, vocab } = await this.#transcribe(this.#floats(), signal);
        this.#call('qrtt_submit_gap_logprobs', idx, logprobs, vocab);
      }

      onProgress({ stage: 'aligning', percent: 0 });
      this.#call('qrtt_finalize', encoder.encode(qiraat), blankPenalty);
      const result = this.#json();
      onProgress({ stage: 'aligning', percent: 100 });
      return result;
    } finally {
      this.wasm.qrtt_clear_audio();
      this.busy = false;
    }
  }

  // Calls an export. Typed arrays are copied into wasm memory and passed as (pointer, length).
  #call(name, ...args) {
    const { wasm } = this;
    const allocated = [];
    const flat = args.flatMap((arg) => {
      if (!ArrayBuffer.isView(arg)) return [arg];
      const size = Math.max(1, arg.byteLength);
      const ptr = wasm.qrtt_alloc(size);
      allocated.push([ptr, size]);
      new Uint8Array(wasm.memory.buffer, ptr, arg.byteLength)
        .set(new Uint8Array(arg.buffer, arg.byteOffset, arg.byteLength));
      return [ptr, arg.length];
    });
    const rc = wasm[name](...flat);
    for (const [ptr, size] of allocated) wasm.qrtt_dealloc(ptr, size);
    if (rc !== 0) {
      const text = new Uint8Array(wasm.memory.buffer, wasm.qrtt_error_ptr(), wasm.qrtt_error_len());
      throw new QrttError(`${name}: ${decoder.decode(text) || 'failed'}`);
    }
  }

  #bytes() {
    return new Uint8Array(this.wasm.memory.buffer, this.wasm.qrtt_result_ptr(), this.wasm.qrtt_result_len()).slice();
  }

  #json() {
    return JSON.parse(decoder.decode(this.#bytes()));
  }

  #floats() {
    return new Float32Array(this.#bytes().buffer);
  }

  // Silero VAD. Long audio is split at silences into streams that run as one batch.
  async #speechProbs(pcm, splits, onPercent, signal) {
    const { ort, vad } = this;
    const count = Math.ceil(pcm.length / WINDOW);
    const windows = new Float32Array(count * WINDOW);
    windows.set(pcm);
    const bounds = count > 3000 && splits.length > 2 ? splits : [0, count];
    const streams = bounds.length - 1;
    const steps = Math.max(...bounds.slice(1).map((end, b) => end - bounds[b]));

    const probs = new Float32Array(count);
    const input = new Float32Array(streams * (CONTEXT + WINDOW));
    let state = new ort.Tensor('float32', new Float32Array(2 * streams * 128), [2, streams, 128]);
    for (let step = 0; step < steps; step++) {
      signal?.throwIfAborted();
      for (let b = 0; b < streams; b++) {
        const row = input.subarray(b * (CONTEXT + WINDOW), (b + 1) * (CONTEXT + WINDOW));
        const w = bounds[b] + step;
        if (w < bounds[b + 1]) row.set(windows.subarray(w * WINDOW, (w + 1) * WINDOW), CONTEXT);
        else row.fill(0, CONTEXT);
      }
      const feeds = { input: new ort.Tensor('float32', input.slice(), [streams, CONTEXT + WINDOW]), state };
      if (vad.inputNames.includes('sr')) feeds.sr = new ort.Tensor('int64', BigInt64Array.of(16000n), []);
      const out = await vad.run(feeds);
      const speech = out[vad.outputNames[0]].data;
      state = out[vad.outputNames[1]];
      for (let b = 0; b < streams; b++) {
        if (bounds[b] + step < bounds[b + 1]) probs[bounds[b] + step] = speech[b];
        const at = b * (CONTEXT + WINDOW);
        input.copyWithin(at, at + WINDOW, at + WINDOW + CONTEXT);
      }
      if (step % 200 === 199 || step + 1 === steps) onPercent(((step + 1) / steps) * 100);
    }
    return probs;
  }

  // Streaming zipformer CTC over one segment, starting from zeroed states.
  async #transcribe(feats, signal) {
    const { ort, ctc } = this;
    const frames = feats.length / NUM_BINS;
    if (frames === 0) return { logprobs: new Float32Array(0), vocab: 0 };
    const chunks = Math.ceil((frames + FLUSH_PAD_FRAMES) / CHUNK_LEN);
    const padded = new Float32Array(Math.max(T_LEN, (chunks - 1) * CHUNK_LEN + T_LEN) * NUM_BINS);
    padded.set(feats);

    const states = ctc.inputMetadata.filter((m) => m.name !== 'x');
    const feeds = {};
    for (const { name, type, shape } of states) {
      const dims = shape.map((d) => (typeof d === 'number' ? d : 1));
      const size = dims.reduce((a, b) => a * b, 1);
      feeds[name] = new ort.Tensor(type, type === 'int64' ? new BigInt64Array(size) : new Float32Array(size), dims);
    }
    const parts = [];
    let vocab = 0;
    for (let pos = 0; (pos + T_LEN) * NUM_BINS <= padded.length; pos += CHUNK_LEN) {
      signal?.throwIfAborted();
      const x = padded.slice(pos * NUM_BINS, (pos + T_LEN) * NUM_BINS);
      const out = await ctc.run({ ...feeds, x: new ort.Tensor('float32', x, [1, T_LEN, NUM_BINS]) });
      const lp = out[ctc.outputNames[0]];
      vocab = Number(lp.dims.at(-1));
      parts.push(Float32Array.from(lp.data));
      states.forEach(({ name }, k) => { feeds[name] = out[ctc.outputNames[k + 1]]; });
    }
    const logprobs = new Float32Array(parts.reduce((n, p) => n + p.length, 0));
    let at = 0;
    for (const p of parts) {
      logprobs.set(p, at);
      at += p.length;
    }
    return { logprobs, vocab };
  }
}

/** Decodes any audio file the browser can play into 16 kHz mono samples. */
export async function decodeToPcm16k(arrayBuffer) {
  const audio = await new OfflineAudioContext(1, 1, 16000).decodeAudioData(arrayBuffer.slice(0));
  const ctx = new OfflineAudioContext(1, Math.ceil(audio.duration * 16000), 16000);
  const source = ctx.createBufferSource();
  source.buffer = audio;
  source.connect(ctx.destination);
  source.start();
  return (await ctx.startRendering()).getChannelData(0);
}
