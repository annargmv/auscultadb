// Every PhysioNet/CinC 2016 recording (six adult databases, ODC-By 1.0) through the page's own code, for two uses:
//   cnnSpec(x)            raw log-power spectrogram (31–1000 Hz, 10-ms hop) → build/cinc/spec_<k>.f32, for train_adult.py
//   segmentHeartSounds(x) learned beat finder (trained on CirCor children, frozen) → S1 times, for beats_validate.py
// Unlike cinc_run.js, beats are computed for ALL six databases: PhysioNet publishes hand-corrected S1/systole/S2/diastole
// marks for them (annotations/hand_corrected), so the beat finder can be scored on adults without relying on the ECG.
//   node pipeline/cinc_spec.js            # 4 browsers in parallel, ~5 min
const { open } = require('../tests/helpers'); const fs = require('fs'); const path = require('path');
const ROOT = path.resolve(__dirname, '..'), SRC = path.join(ROOT, 'raw', 'cinc2016', 'cinc'), OUT = path.join(ROOT, 'build', 'cinc'); fs.mkdirSync(OUT, { recursive: true });
const K = 4, LIMIT = +process.argv[2] || Infinity;
async function worker(k, rows) {
  const { page: pg, url, close, errors } = await open({ port: 8790 + k });
  await pg.route('**/__cinc/**', r => { const f = path.join(SRC, decodeURIComponent(r.request().url().split('/__cinc/')[1]));
    if (!f.startsWith(SRC) || !fs.existsSync(f)) return r.fulfill({ status: 404 }); r.fulfill({ status: 200, contentType: 'audio/wav', body: fs.readFileSync(f) }) });
  await pg.goto(url('#none')); await pg.waitForFunction(() => typeof cnnSpec === 'function'); await pg.evaluate(() => ensureSeg());
  const base = url('').replace(/index\.html.*$/, ''), bin = fs.openSync(path.join(OUT, `spec_${k}.f32`), 'w'), idx = []; let offset = 0;
  for (const r of rows) {
    const q = await pg.evaluate(async u => {
      const x = normalisePeak(parseWav(await (await fetch(u)).arrayBuffer())), S = cnnSpec(x), s = segmentHeartSounds(x);
      const u8 = new Uint8Array(S.B.buffer); let str = ''; for (let i = 0; i < u8.length; i += 8192) str += String.fromCharCode.apply(null, u8.subarray(i, i + 8192));
      return { nF: S.nF, dur: +(x.length / SR).toFixed(2), s1: s ? s.s1 : null, b64: btoa(str) };
    }, `${base}__cinc/${r.file}`);
    fs.writeSync(bin, Buffer.from(q.b64, 'base64')); idx.push({ name: r.name, db: r.db, y: r.y, sqi: r.sqi, nF: q.nF, dur: q.dur, part: k, offset, s1: q.s1 }); offset += q.nF;
  }
  fs.closeSync(bin); if (errors.length) console.log('page errors:', errors.slice(0, 3)); await close(); return idx;
}
(async () => {
  let rows = [];
  for (const d of fs.readdirSync(SRC).filter(d => d.startsWith('training-')).sort())
    for (const l of fs.readFileSync(path.join(SRC, d, 'REFERENCE-SQI.csv'), 'utf8').trim().split(/\r?\n/)) { const [n, y, q] = l.split(','); rows.push({ db: d.slice(-1), name: n, y: +y, sqi: +q, file: `${d}/${n}.wav` }) }
  rows = rows.filter((_, i) => i % Math.max(1, Math.floor(rows.length / LIMIT)) === 0 || LIMIT === Infinity); const t0 = Date.now();
  const parts = await Promise.all(Array.from({ length: K }, (_, k) => worker(k, rows.filter((_, i) => i % K === k))));
  fs.writeFileSync(path.join(OUT, 'index.jsonl'), parts.flat().sort((a, b) => a.name < b.name ? -1 : 1).map(r => JSON.stringify(r)).join('\n') + '\n');
  console.log(`${rows.length} recordings in ${Math.round((Date.now() - t0) / 1000)} s -> ${OUT}`);
})();
