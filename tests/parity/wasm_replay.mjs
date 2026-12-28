// wasm_replay.mjs RECORDING_DIR DATA_DIR QIRAAT...
// Runs the browser engine on model outputs recorded from the Python pipeline (pipeline.py --record),
// checks that every model input is bit-identical and compares the result with output.json.
import fs from 'node:fs';
import { QrttEngine } from '../../bindings/web/qrtt-web/index.js';

const [dir, data, ...qiraat] = process.argv.slice(2);
const read = (p) => new Uint8Array(fs.readFileSync(p));
const floats = (p) => new Float32Array(read(p).buffer);

function replay(file, inputName, outputs, extra) {
  const bytes = read(`${dir}/${file}`).buffer;
  let at = 0;
  const next = () => {
    const n = new DataView(bytes).getInt32(at, true);
    const v = new Float32Array(bytes.slice(at + 4, at + 4 + n * 4));
    at += 4 + n * 4;
    return v;
  };
  return {
    calls: 0, wrongInputs: 0,
    inputNames: [inputName], outputNames: outputs, inputMetadata: [{ name: 'x' }],
    async run(feeds) {
      const want = next();
      const got = feeds[inputName].data;
      if (Buffer.compare(Buffer.from(want.buffer), Buffer.from(got.buffer, got.byteOffset, got.byteLength))) this.wrongInputs++;
      this.calls++;
      return extra(next());
    },
    rewind() { at = 0; this.calls = 0; this.wrongInputs = 0; },
    get done() { return at === bytes.byteLength; },
  };
}

class Tensor { constructor(type, data, dims) { Object.assign(this, { type, data, dims }); } }
const VOCAB = read(`${data}/onnx/tokens.txt`).reduce((n, b) => n + (b === 10), 0);
const vad = replay('vad.bin', 'input', ['output', 'stateN'], (p) => ({ output: { data: p }, stateN: null }));
const ctc = replay('ctc.bin', 'x', ['log_probs'], (p) => ({ log_probs: { data: p, dims: [1, p.length / VOCAB, VOCAB] } }));

const engine = await QrttEngine.create({
  ort: { Tensor }, vad, ctc,
  wasm: read(new URL('../../bindings/web/qrtt-web/qrtt_vad.wasm', import.meta.url)),
  verses: read(`${data}/ordered_quran_phonemes.json`), refNorm: read(`${data}/ref_norm_ph.txt`),
  phIndex: read(`${data}/ph_index.npy`), tokens: read(`${data}/onnx/tokens.txt`),
  surahInfo: read(`${data}/surah_info.json`), loadMapping: async (n) => read(`${data}/mappings/${n}.json`),
});

function diff(a, b, path = '', out = []) {
  if (a && b && typeof a === 'object' && typeof b === 'object') {
    for (const k of new Set([...Object.keys(a), ...Object.keys(b)])) diff(a[k], b[k], `${path}/${k}`, out);
  } else if (a !== b) out.push([path, a, b]);
  return out;
}

let failed = false;
for (const q of qiraat) {
  vad.rewind(); ctc.rewind();
  const t = performance.now();
  const got = await engine.align(floats(`${dir}/pcm.f32`), { qiraat: q });
  const want = JSON.parse(fs.readFileSync(`${dir}/${q}/output.json`, 'utf8'));
  const ayahs = (doc) => doc.surahs.map((s) => ({
    surah: s.surah, ayahs: s.ayahs.map(({ surah, surah_number, ...rest }) => rest),
  }));
  const d = diff(ayahs(want), ayahs(got));
  const ok = !d.length && !vad.wrongInputs && !ctc.wrongInputs && vad.done && ctc.done;
  failed ||= !ok;
  console.log(`${ok ? 'EXACT' : 'DIFF '} wasm ${q}: ${vad.calls}+${ctc.calls} model inputs (${vad.wrongInputs}+${ctc.wrongInputs} differ), ` +
    `${got.segments.length} segments, ${d.length} output differences, ${((performance.now() - t) / 1000).toFixed(1)} s`);
  for (const x of d.slice(0, 5)) console.log('   ', JSON.stringify(x).slice(0, 220));
}
process.exit(failed ? 1 : 0);
