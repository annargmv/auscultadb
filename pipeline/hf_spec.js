// Log-power spectrogram (the page's cnnSpec(x, 64): FFT bins 1–64 = 31–2000 Hz, 10-ms hop) of every HF_Lung_V1 recording
//   → build/hf_breath/spec_<k>.i16 (int16 = 1000 × log10 power, frames × 64) + index_<k>.jsonl (file, set, day, device, labels in seconds).
// HF_Lung_V1 (Hsu et al., PLoS One 2021, doi 10.1371/journal.pone.0254134): CC BY 4.0, gitlab.com/techsupportHF/HF_Lung_V1.
// Three browser pages work in parallel (~3 min). train_breath.py trains the breath network on the result.
//   node pipeline/hf_spec.js [every]      every = use one recording in n (smoke run)
const { open } = require('../tests/helpers'); const fs = require('fs'); const path = require('path');
const ROOT = path.resolve(__dirname, '..'), RAW = path.join(ROOT, 'raw', 'hf_lung'), OUT = path.join(ROOT, 'build', 'hf_breath'); fs.mkdirSync(OUT, { recursive: true });
const every = +process.argv[2] || 1, W = 3, sec = t => { const [h, m, s] = t.split(':').map(Number); return +(h * 3600 + m * 60 + s).toFixed(3) };
const files = ['train', 'test'].flatMap(set => fs.readdirSync(path.join(RAW, set)).filter(f => f.endsWith('.wav')).sort().map(f => ({ set, f }))).filter((_, i) => i % every === 0);
async function worker(k) {
  const { page: pg, url, close, errors } = await open({ port: 8790 + k });
  await pg.route('**/__hf/**', r => { const f = path.join(RAW, decodeURIComponent(r.request().url().split('/__hf/')[1])); if (!f.startsWith(RAW) || !fs.existsSync(f)) return r.fulfill({ status: 404 }); r.fulfill({ status: 200, contentType: 'audio/wav', body: fs.readFileSync(f) }) });
  await pg.goto(url('#none')); await pg.waitForFunction(() => typeof cnnSpec === 'function');
  const bin = fs.openSync(path.join(OUT, `spec_${k}.i16`), 'w'), idx = fs.openSync(path.join(OUT, `index_${k}.jsonl`), 'w'), base = url('').replace(/index\.html.*$/, ''); let offset = 0;
  const mine = files.filter((_, i) => i % W === k);
  for (let i = 0; i < mine.length; i += 8) {
    const part = mine.slice(i, i + 8), R = await pg.evaluate(async us => Promise.all(us.map(async u => {
      const S = cnnSpec(normalisePeak(parseWav(await (await fetch(u)).arrayBuffer())), 64), q = Int16Array.from(S.B, v => Math.round(v * 1000)), u8 = new Uint8Array(q.buffer);
      let s = ''; for (let j = 0; j < u8.length; j += 8192) s += String.fromCharCode.apply(null, u8.subarray(j, j + 8192)); return { nF: S.nF, b64: btoa(s) } })), part.map(p => `${base}__hf/${p.set}/${encodeURIComponent(p.f)}`));
    R.forEach((r, j) => { const { set, f } = part[j]; fs.writeSync(bin, Buffer.from(r.b64, 'base64'));
      const lab = fs.readFileSync(path.join(RAW, set, f.replace(/\.wav$/, '_label.txt')), 'utf8').split(/\r?\n/).filter(l => l.trim()).map(l => { const [t, a, b] = l.trim().split(/\s+/); return [t, sec(a), sec(b)] });
      fs.writeSync(idx, JSON.stringify({ f, set, dev: f.startsWith('steth') ? 'littmann' : 'hftype1', day: f.match(/\d{4}[-_]?\d\d[-_]?\d\d/)[0].replace(/[-_]/g, ''), nF: r.nF, offset, lab }) + '\n'); offset += r.nF });
  }
  fs.closeSync(bin); fs.closeSync(idx); await close(); if (errors.length) console.log('page errors', errors.slice(0, 2)); return mine.length;
}
Promise.all([...Array(W).keys()].map(worker)).then(n => console.log('recordings', n.reduce((a, b) => a + b, 0), '->', OUT));
