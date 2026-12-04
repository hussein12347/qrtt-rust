// Client for the Rust engine's local HTTP server. The engine itself is native
// (Rust + ONNX Runtime); it is not compiled to WebAssembly, so the page talks to it
// over localhost. Nothing about the recitation is computed in JavaScript.
//
//   qrtt_vad --serve --port 8787 --data-dir ./data
//   const client = new QrttClient();            // http://127.0.0.1:8787
//   const out = await client.transcribeFile(file);
//   out.output.segments[0].words                // [{word, start, end}, ...]

export class QrttError extends Error {
  constructor(message, status) {
    super(message);
    this.name = 'QrttError';
    this.status = status;
  }
}

export class QrttClient {
  constructor({ baseUrl = 'http://127.0.0.1:8787', qiraat = 'hafs', blankPenalty = 4.0 } = {}) {
    this.baseUrl = baseUrl.replace(/\/$/, '');
    this.qiraat = qiraat;
    this.blankPenalty = blankPenalty;
  }

  async health() {
    try {
      const r = await fetch(`${this.baseUrl}/health`);
      if (!r.ok) return false;
      const j = await r.json();
      return j.ok === true;
    } catch {
      return false;
    }
  }

  /** Sends encoded audio (mp3/wav/flac/ogg as Blob, File, ArrayBuffer or Uint8Array). */
  async transcribeFile(audio, { qiraat = this.qiraat, blankPenalty = this.blankPenalty } = {}) {
    const body = audio instanceof Blob || audio instanceof ArrayBuffer || ArrayBuffer.isView(audio)
      ? audio
      : await (await fetch(audio)).blob();
    const url = `${this.baseUrl}/transcribe?qiraat=${encodeURIComponent(qiraat)}&blank_penalty=${blankPenalty}`;
    const r = await fetch(url, {
      method: 'POST',
      headers: { 'Content-Type': 'application/octet-stream' },
      body,
    });
    return parse(await r);
  }

  /** Sends mono f32 PCM at 16 kHz (what WebAudio's OfflineAudioContext produces). */
  async transcribePcm(samples, { qiraat = this.qiraat } = {}) {
    const f32 = samples instanceof Float32Array ? samples : new Float32Array(samples);
    const url = `${this.baseUrl}/transcribe?pcm=1&qiraat=${encodeURIComponent(qiraat)}`;
    const r = await fetch(url, {
      method: 'POST',
      headers: { 'Content-Type': 'application/octet-stream' },
      body: f32.buffer.slice(f32.byteOffset, f32.byteOffset + f32.byteLength),
    });
    return parse(await r);
  }
}

async function parse(response) {
  const text = await response.text();
  let json;
  try {
    json = JSON.parse(text);
  } catch {
    throw new QrttError(`engine returned non-JSON (HTTP ${response.status})`, response.status);
  }
  if (!json.ok) throw new QrttError(json.error || 'engine error', response.status);
  return json;
}

/** Decodes any audio file the browser can play into 16 kHz mono f32. */
export async function decodeToPcm16k(arrayBuffer) {
  const Ctx = globalThis.OfflineAudioContext || globalThis.webkitOfflineAudioContext;
  if (!Ctx) throw new QrttError('OfflineAudioContext is not available');
  const tmp = new Ctx(1, 1, 16000);
  const decoded = await tmp.decodeAudioData(arrayBuffer.slice(0));
  const frames = Math.ceil(decoded.duration * 16000);
  const ctx = new Ctx(1, frames, 16000);
  const src = ctx.createBufferSource();
  src.buffer = decoded;
  src.connect(ctx.destination);
  src.start(0);
  const rendered = await ctx.startRendering();
  return rendered.getChannelData(0);
}
