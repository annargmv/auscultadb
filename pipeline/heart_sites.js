// The page's own heart code on two sets, for pipeline/heart_character.py (nothing is trained here):
//   bmd     BMD-HS, 872 recordings of 109 adults, valve disease by echocardiography, 4 valve areas × lying / sitting (Ali et al. 2026, doi
//           10.1016/j.cmpbup.2026.100237; CC BY-NC-ND 4.0: analysed only, no audio and no weights made from it leave this machine)
//   circor  every CirCor recording of a patient with a murmur (ODC-By 1.0)
//   → build/heart/<set>_<k>.jsonl : murmur network, loudness through the heart cycle (murmurPhase), heart rate, heartFeaturesExt
//   node pipeline/heart_sites.js [bmd|circor]      three pages in parallel
const { open } = require('../tests/helpers'); const fs = require('fs'); const path = require('path');
const ROOT = path.resolve(__dirname, '..'), OUT = path.join(ROOT, 'build', 'heart'); fs.mkdirSync(OUT, { recursive: true }); const W = 3, SETS = process.argv[2] ? [process.argv[2]] : ['bmd', 'circor'];
const CC = 'raw/circor/the-circor-digiscope-phonocardiogram-dataset-1.0.3';
const csv = f => { const [h, ...R] = fs.readFileSync(path.join(ROOT, f), 'utf8').trim().split(/\r?\n/).map(l => l.split(',')); return R.map(r => Object.fromEntries(h.map((k, i) => [k, r[i]]))) };
const LIST = {
  bmd: () => fs.readdirSync(path.join(ROOT, 'raw/bmdhs/train')).filter(f => f.endsWith('.wav')).sort().map(f => ({ name: f.slice(0, -4), f: 'raw/bmdhs/train/' + f })),
  circor: () => csv(CC + '/training_data.csv').filter(r => r.Murmur === 'Present').flatMap(r => [...new Set(r['Recording locations:'].split('+'))].filter(l => l !== 'Phc').map(l => ({ name: `${r['Patient ID']}_${l}`, f: `${CC}/training_data/${r['Patient ID']}_${l}.wav` }))).filter(r => fs.existsSync(path.join(ROOT, r.f))) };
async function worker(k) {
  const { page: pg, url, close, errors } = await open({ port: 8793 + k });
  await pg.route('**/__raw/**', r => { const f = path.join(ROOT, decodeURIComponent(r.request().url().split('/__raw/')[1])); if (!f.startsWith(ROOT) || !fs.existsSync(f)) return r.fulfill({ status: 404 }); r.fulfill({ status: 200, contentType: 'audio/wav', body: fs.readFileSync(f) }) });
  await pg.goto(url('#none')); await pg.waitForFunction(() => typeof murmurPhase === 'function'); await pg.evaluate(() => Promise.all([ensureSeg(), ensureCnn()])); const base = url('').replace(/index\.html.*$/, '');
  for (const set of SETS) {
    const o = fs.openSync(path.join(OUT, `${set}_${k}.jsonl`), 'w'), mine = LIST[set]().filter((_, i) => i % W === k);
    for (const r of mine) {
      const q = await pg.evaluate(async u => { try { const x = normalisePeak(parseWav(await (await fetch(u)).arrayBuffer())), g = segmentHeartSounds(x), m = cnnMurmur(x), A = analyzeSignal(x); const h = g && reliableHr(hrvFromTimes(g.s1));
        return { dur: +(x.length / SR).toFixed(1), p: m && +m.p.toFixed(4), win: m && m.windows.map(v => +v.toFixed(3)), ph: murmurPhase(x, g), hr: h || null, ext: heartFeaturesExt(A) } } catch (e) { return { err: e.message } } }, `${base}__raw/${r.f}`);
      fs.writeSync(o, JSON.stringify({ name: r.name, ...q }) + '\n');
    }
    fs.closeSync(o); console.log(set, k, mine.length);
  }
  await close(); if (errors.length) console.log('page errors', errors.slice(0, 2));
}
Promise.all([...Array(W).keys()].map(worker)).then(() => console.log('->', OUT));
