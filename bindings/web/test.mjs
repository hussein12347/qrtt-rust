import { readFile } from 'node:fs/promises';
import { QrttClient } from './qrtt-web/index.js';

const client = new QrttClient({ baseUrl: 'http://127.0.0.1:8792' });
const ok = await client.health();
console.log('health', ok);
if (!ok) process.exit(1);

const buf = await readFile('/tmp/bench/data/wa0005.mp3');
const out = await client.transcribeFile(new Blob([buf], { type: 'audio/mpeg' }));
const surahs = out.artifacts['output.json'].surahs;
let words = 0;
let first = null;
for (const s of surahs) for (const a of s.ayahs) for (const seg of a.segments ?? []) for (const w of seg.words ?? []) {
  if (!first) first = w;
  words += 1;
}
console.log('artifacts', Object.keys(out.artifacts).length, 'surahs', surahs.length, 'words', words);
console.log('first word', JSON.stringify(first));
