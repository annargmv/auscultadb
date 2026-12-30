// Log-power spectrograms (the page's cnnSpec(x, 64): 31–2000 Hz, 10-ms hop) for the lung-sound network, with the experts' event labels:
//   SPRSound, all 6,567 original WAV files (raw/sprsound)      → build/snd/spr_<k>.i16 + spr_<k>.jsonl
//   KAUH, 112 adults × 3 filters, the site's own MP3 copies    → build/snd/kauh_<k>.i16 + kauh_<k>.jsonl   (external test; one label per recording)
// Three browser pages work in parallel (~2 min).   node pipeline/sound_spec.js [spr|kauh]      → then pipeline/train_sounds.py
const { open } = require('../tests/helpers'); const fs = require('fs'); const path = require('path');
const ROOT = path.resolve(__dirname, '..'), OUT = path.join(ROOT, 'build', 'snd'); fs.mkdirSync(OUT, { recursive: true });
const W = 3, J = f => JSON.parse(fs.readFileSync(path.join(ROOT, f)));
const spr = J('meta/spr_full_index.json').recs.map(r => ({ f: `raw/sprsound/${r.dir}/${r.name}.wav`, m: { name: r.name, key: r.key, age: r.age, rel: r.rel, loc: r.loc, rec: r.rec, label: r.label, ev: r.ev.map(e => [e.type, e.start, e.end]) } }));
const kauh = J('meta/kauh_cohort.json').flatMap(p => Object.values(p.sites).map(s => ({ b: p.key, n: s.name + '.mp3', m: { name: s.name, key: p.key, age: p.age, sound: p.sound, loc: s.zone, mode: s.mode, disease: p.disease } })));
async function worker(k) {
  const { page: pg, url, close, errors } = await open({ port: 8790 + k });
  await pg.route('**/__raw/**', r => { const f = path.join(ROOT, decodeURIComponent(r.request().url().split('/__raw/')[1])); if (!f.startsWith(ROOT) || !fs.existsSync(f)) return r.fulfill({ status: 404 }); r.fulfill({ status: 200, contentType: 'audio/wav', body: fs.readFileSync(f) }) });
  await pg.goto(url('#none')); await pg.waitForFunction(() => typeof cnnSpec === 'function'); const base = url('').replace(/index\.html.*$/, '');
  await pg.evaluate(() => { window.packS = x => { const S = cnnSpec(normalisePeak(x), 64), q = Int16Array.from(S.B, v => Math.round(v * 1000)), u8 = new Uint8Array(q.buffer); let s = ''; for (let j = 0; j < u8.length; j += 8192) s += String.fromCharCode.apply(null, u8.subarray(j, j + 8192)); return { nF: S.nF, b64: btoa(s) } } });
  for (const [set, all] of [['spr', spr], ['kauh', kauh]].filter(s => !process.argv[2] || s[0] === process.argv[2])) {
    const bin = fs.openSync(path.join(OUT, `${set}_${k}.i16`), 'w'), idx = fs.openSync(path.join(OUT, `${set}_${k}.jsonl`), 'w'), mine = all.filter((_, i) => i % W === k); let offset = 0, bad = 0;
    for (let i = 0; i < mine.length; i += 8) {
      const part = mine.slice(i, i + 8);
      const R = set === 'spr' ? await pg.evaluate(async us => Promise.all(us.map(async u => { try { return packS(parseWav(await (await fetch(u)).arrayBuffer())) } catch (e) { return { err: e.message } } })), part.map(p => `${base}__raw/${p.f}`))
        : await pg.evaluate(async bs => Promise.all(bs.map(async b => { try { const s = atob(b), u = new Uint8Array(s.length); for (let j = 0; j < s.length; j++) u[j] = s.charCodeAt(j); return packS((await decodeToSR(new Blob([u]), 60)).x) } catch (e) { return { err: e.message } } })), part.map(p => J(`web/audio/${p.b}.json`)[p.n]));
      R.forEach((r, j) => { if (r.err) { bad++; if (bad < 3) console.log(set, part[j].m.name, r.err); return } fs.writeSync(bin, Buffer.from(r.b64, 'base64')); fs.writeSync(idx, JSON.stringify({ ...part[j].m, nF: r.nF, offset }) + '\n'); offset += r.nF });
    }
    fs.closeSync(bin); fs.closeSync(idx); console.log(set, k, mine.length - bad, 'ok', bad, 'failed');
  }
  await close(); if (errors.length) console.log('page errors', errors.slice(0, 2));
}
Promise.all([...Array(W).keys()].map(worker)).then(() => console.log('->', OUT));
