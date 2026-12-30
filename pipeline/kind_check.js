// Heart or lung? A guess for the batch upload, so a clinician does not have to set the type file by file (it stays editable).
// Rule fixed before the run: three candidate measurements of the page's own code, one threshold each; the measurement and its threshold are
// chosen on development recordings (CirCor hearts vs HF_Lung_V1 training lungs, 150 each), then tested once on other collections
// (PhysioNet/CinC 2016 hearts, 200; KAUH and RespiratoryDatabase@TR lungs, 200). The guess is used only if both groups are ≥ 90 % right
// in the test; otherwise the page asks. RESULT 2026-12-27: failed (hearts 76.5 %, lungs 93.5 %) — the page asks. Order of files: fixed random draw (seed 20261228).
//   node pipeline/kind_check.js   → meta/kind_check.json (~1 min, 3 pages)
const { open, ROOT } = require('../tests/helpers'); const fs = require('fs'), path = require('path');
const R = (...a) => path.join(ROOT, ...a), walk = d => fs.readdirSync(d, { withFileTypes: true }).flatMap(e => e.isDirectory() || e.isSymbolicLink() && fs.statSync(path.join(d, e.name)).isDirectory() ? walk(path.join(d, e.name)) : e.name.endsWith('.wav') ? [path.join(d, e.name)] : []);
// candidates: level below 125 Hz against 190–1000 Hz, share of regular beat intervals (beat finder), share of time in a breath (breath network)
const KF = `function kindFeatures(x){const S=cnnSpec(x,64),{nF,B}=S,m=(a,b)=>{let s=0;for(let f=0;f<nF;f++)for(let j=a;j<b;j++)s+=10**B[f*64+j];return s/nF/(b-a)},G=SEG?segmentHeartSounds(x):null,h=G?hrvFromTimes(G.s1):null,P=breathNet(x);
  let q=0;if(P)for(let t=0;t<P[0].length;t++)if(P[0][t]>0.5||P[1][t]>0.5)q++;
  return {low:10*Math.log10(m(0,4)/m(6,32)),beats:h&&h.cleanFrac!=null?h.cleanFrac:0,breath:P?q/P[0].length:0}}`;
let s = 20261228; const rnd = () => (s = (s * 1664525 + 1013904223) >>> 0) / 2 ** 32, draw = (L, n) => { L = L.slice().sort(); for (let i = L.length - 1; i > 0; i--) { const j = Math.floor(rnd() * (i + 1)); [L[i], L[j]] = [L[j], L[i]] } return L.slice(0, n) };
const kauh = fs.readdirSync(R('web/audio')).filter(f => /^K/.test(f)).map(f => 'mp3:' + R('web/audio', f));
const J = [...draw(walk(R('raw/circor')), 150).map(f => [f, 1, 'dev', 'CirCor']), ...draw(walk(R('raw/hf_lung/train')), 150).map(f => [f, 0, 'dev', 'HF_Lung_V1']),
  ...draw(walk(R('raw/cinc2016')).filter(f => /training-/.test(f)), 200).map(f => [f, 1, 'test', 'CinC 2016']), ...draw(kauh, 100).map(f => [f, 0, 'test', 'KAUH']), ...draw(walk(R('raw/respdbtr')), 100).map(f => [f, 0, 'test', 'RespiratoryDatabase@TR'])];
(async () => {
  const W = 3, out = []; let next = 0; const t0 = Date.now();
  await Promise.all([...Array(W).keys()].map(async w => { const { page: pg, url, close } = await open({ port: 8790 + w });
    await pg.route('**/__f/*', r => { const f = J[+path.basename(r.request().url())][0]; r.fulfill({ status: 200, contentType: 'application/octet-stream', body: f.startsWith('mp3:') ? Buffer.from(Object.values(JSON.parse(fs.readFileSync(f.slice(4), 'utf8')))[0], 'base64') : fs.readFileSync(f) }) });
    await pg.goto(url('#none')); await pg.waitForFunction(() => typeof breathNet === 'function'); await pg.addScriptTag({ content: KF }); await pg.evaluate(async () => { await ensureBreath(); await ensureSeg() });
    while (next < J.length) { const i = next++; const v = await pg.evaluate(async ([i, mp3]) => { try { const b = await (await fetch('/__f/' + i)).blob(), { x } = await decodeToSR(new File([b], mp3 ? 'a.mp3' : 'a.wav'), 15); if (x.length < 5 * SR) return null; return kindFeatures(x) } catch (e) { return null } }, [i, J[i][0].startsWith('mp3:')]); if (v) out.push({ v, y: J[i][1], set: J[i][2], db: J[i][3] }) }
    await close() }));
  const dev = out.filter(o => o.set === 'dev'), test = out.filter(o => o.set === 'test'), acc = (S, k, t, dir) => { const f = y => { const Q = S.filter(o => o.y === y); return Q.filter(o => (dir * (o.v[k] - t) > 0 ? 1 : 0) === y).length / Q.length }; return [f(1), f(0)] };
  const best = Object.keys(dev[0].v).map(k => { let b = null; [...new Set(dev.map(o => o.v[k]))].sort((a, c) => a - c).forEach((t, i, A) => { const m = i ? (t + A[i - 1]) / 2 : t; [1, -1].forEach(d => { const a = acc(dev, k, m, d), z = (a[0] + a[1]) / 2; if (!b || z > b.z) b = { k, t: m, dir: d, z, dev: a } }) }); return b }).sort((a, b) => b.z - a.z);
  const B = best[0], a = acc(test, B.k, B.t, B.dir), p = v => Math.round(1000 * v) / 10, r = { what: 'Heart or lung recording, guessed from the sound', generated: new Date().toISOString().slice(0, 10), feature: B.k, threshold: +B.t.toFixed(4), heartIf: B.dir > 0 ? 'above' : 'below', dev: { heart: p(B.dev[0]), lung: p(B.dev[1]), n: dev.length, candidates: best.map(b => ({ feature: b.k, balanced: p(b.z) })) },
    test: { heart: p(a[0]), lung: p(a[1]), n: test.length, byDb: ['CinC 2016', 'KAUH', 'RespiratoryDatabase@TR'].map(d => { const Q = test.filter(o => o.db === d), y = Q[0].y, q = acc(Q, B.k, B.t, B.dir); return { db: d, n: Q.length, right: p(y ? q[0] : q[1]) } }) }, used: a[0] >= .9 && a[1] >= .9 };
  fs.writeFileSync(R('meta/kind_check.json'), JSON.stringify(r, null, 1)); console.log(JSON.stringify(r), ((Date.now() - t0) / 1000).toFixed(0) + ' s');
})();
