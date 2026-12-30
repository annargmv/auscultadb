// End-to-end check of AuscultaDB Lite (lite/): pages render, every finding carries its validation, the player marks beats /
// wheeze segments, Analyze runs the extracted engine and agrees with the stored results, and the engine reproduces the full
// app's numbers on an original recording (when raw/cinc2016 is on disk). Screenshots: tests/out/lite-*.png
//   npm run test:lite
const { open, check, ROOT } = require('./helpers'); const fs = require('fs'); const path = require('path');
const OUT = path.join(ROOT, 'tests', 'out'); fs.mkdirSync(OUT, { recursive: true });
const WAV = path.join(ROOT, 'raw', 'cinc2016', 'cinc', 'training-a');
(async () => {
  const { page: pg, errors, url, close } = await open({ port: 8786, root: path.join(ROOT, 'lite') });
  await pg.route('**/__wav/**', r => { const f = path.join(WAV, path.basename(r.request().url())); fs.existsSync(f) ? r.fulfill({ status: 200, contentType: 'audio/wav', body: fs.readFileSync(f) }) : r.fulfill({ status: 404 }) });
  const go = async h => { await pg.evaluate(() => { window.__ready = 0; window.__annot = null }).catch(() => {}); await pg.goto(url(h)); await pg.waitForFunction(() => window.__lite, null, { timeout: 30000 }) };
  try {
    await go('#home'); await pg.waitForSelector('table tbody tr');
    const home = await pg.evaluate(() => ({ rows: document.querySelectorAll('table tbody tr').length, notDx: /not a diagnostic device/i.test(document.body.innerText) }));
    check(home.rows >= 5 && home.notDx, `home: ${home.rows} validated measurements listed, "not a diagnostic device" shown`);
    // the home strip: a real recording on a true ECG-paper scale, opened at its longest regular run
    await pg.waitForFunction(() => (window.__ready || 0) >= 1, null, { timeout: 60000 }); await pg.waitForTimeout(400);
    const hs = await pg.evaluate(() => { const W = WS.getWrapper(), g = W.firstElementChild, s1 = stripMarks(BR.cases[0].id).filter(m => m.layer === 's1').map(m => m.t0), t = WS.getCurrentTime(), k = s1.findIndex(v => Math.abs(v - t) < 0.01), d = s1.slice(k + 1, k + 8).map((v, i) => v - s1[k + i]);
      return { box: parseFloat(g.style.backgroundSize), pps: W.clientWidth / WS.getDuration(), marks: W.querySelectorAll('[part~="region"]').length, k, rate: 60 / (d.reduce((a, b) => a + b, 0) / d.length), shown: parseFloat(document.querySelector('.read .fig').textContent) } });
    check(Math.abs(hs.box / hs.pps - 0.2) < 0.002 && hs.marks > 10 && hs.k >= 0 && Math.abs(hs.rate - hs.shown) <= 5, `home strip: one large box = ${(hs.box / hs.pps).toFixed(3)} s; ${hs.marks} S1/S2 marks; rate from the boxes ${hs.rate.toFixed(0)} vs ${hs.shown} bpm shown`);
    await pg.screenshot({ path: path.join(OUT, 'lite-home.png'), fullPage: true });
    await go('#patients'); const n0 = await pg.$$eval('tbody tr', r => r.length), minis = await pg.$$eval('.mini > div', r => r.length); await pg.click('.chip[data-f="heart"]'); const nh = await pg.$$eval('tbody tr', r => r.length);
    check(n0 === 10 && nh === 5 && minis === 10, `batch list: ${n0} recordings with their waveforms, heart filter ${nh}`);
    // heart patient: beats marked, every output with its validation line
    await go('#patient-1'); await pg.waitForFunction(() => window.__annot && (window.__ready || 0) >= 1, null, { timeout: 60000 });
    const p1 = await pg.evaluate(() => ({ finds: document.querySelectorAll('.find').length, vals: document.querySelectorAll('.val-line').length, mark: document.querySelector('#pmark').textContent }));
    const an1 = await pg.evaluate(() => window.__annot);
    check(p1.finds >= 2 && p1.finds === p1.vals && /beats found/.test(p1.mark) && an1 && an1.layers.includes('s1') && an1.layers.includes('s2'), `heart patient: ${p1.finds} findings with validation; annotated ${an1 && an1.n} regions (${an1 && an1.layers.join(', ')})`);
    const same = await pg.evaluate(() => { const c = window.__lite.cases[1], a = STR[c.id].marks, b = window.__annot.marks; return { n: a.length, ok: a.length === b.length && a.every((m, k) => m[0] === b[k][0] && Math.abs(m[1] - b[k][1]) < 0.002 && Math.abs(m[2] - b[k][2]) < 0.002) } });
    check(same.ok, `stored strip marks (data/strips.json) = marks computed live (${same.n})`);
    await pg.click('.chip[data-v="whole"]'); await pg.waitForTimeout(700); const wh = await pg.evaluate(() => ({ w: WS.getWrapper().clientWidth - document.querySelector('#pw').clientWidth, t: document.querySelector('#pgrid').textContent })); await pg.click('.chip[data-v="paper"]');
    check(Math.abs(wh.w) <= 2 && /1 s apart/.test(wh.t), 'whole-recording view fits the strip and says that its lines are 1 s apart');
    await pg.waitForTimeout(2500); await pg.screenshot({ path: path.join(OUT, 'lite-patient-heart.png'), fullPage: true });
    const ia = await pg.evaluate(() => window.__lite.cases.findIndex(c => c.regions && c.regions.length));
    await pg.evaluate(() => { window.__annot = null; window.__ready = 0 }); await pg.evaluate(i => location.hash = '#patient-' + i, ia);
    await pg.waitForFunction(() => window.__annot && (window.__ready || 0) >= 1, null, { timeout: 60000 });
    const pl = await pg.evaluate(() => document.querySelector('#pmark').textContent);
    const anl = await pg.evaluate(() => window.__annot);
    const ph = await pg.evaluate(() => ({ off: LAYERS.insp.on && !LAYERS.exp.on, said: /exhalation \(not validated\)/.test(document.querySelector('#plegend').textContent) }));
    check(/inhalations found/.test(pl) && anl && anl.layers.includes('insp') && ph.off && ph.said, `inhalations marked, exhalation hidden and labelled not validated; lung patient annotated: ${anl && anl.layers.join(', ')} — ${pl.slice(0, 60)}…`);
    const ear = await pg.evaluate(() => { const e = document.querySelector('.earOnly'); return e ? e.innerText : '' });
    check(/stridor \(AUC 0\.\d+\)/.test(ear) && /marked stridor, \d+ are flagged as/.test(ear), 'lung patient: stridor left to the ear, with the names it is flagged under');
    await pg.waitForTimeout(2500); await pg.screenshot({ path: path.join(OUT, 'lite-patient-lung.png'), fullPage: true });
    // Analyze on batch recordings (playback MP3) agrees with the stored results from the original files
    for (const i of [1, ia]) {
      const r = await pg.evaluate(async i => { const c = window.__lite.cases[i], { x } = await decodeToSR(await caseBlob(c), 120), got = (await measure(x, c.kind, c.adult ? 'adult' : 'Child')).outs[0], want = c.outputs[0]; return { skill: got.skill, got: parseFloat(got.value), want: parseFloat(want.value) } }, i);
      check(Math.abs(r.got - r.want) <= 5, `analyze ${r.skill}: ${r.got} on the MP3 copy vs ${r.want} stored from the original (≤ 5 points)`);
    }
    // heart rate is reported only when the beats are regular enough: one batch recording passes the check, one does not
    const hrOf = async i => { await go('#analyze'); await pg.evaluate(() => { window.__analyze = null; window.__card = null }); await pg.selectOption('#aCase', String(i)); await pg.waitForFunction(() => window.__analyze && window.__card, null, { timeout: 120000 });
      return pg.evaluate(i => ({ got: window.__analyze.outs.find(o => o.skill === 'Heart rate').value, want: window.__lite.cases[i].outputs.find(o => o.skill === 'Heart rate').value, mur: window.__analyze.outs[0] }), i) };
    const q = await pg.evaluate(() => { const C = window.__lite.cases.map((c, i) => ({ i, o: c.outputs.find(o => o.skill === 'Heart rate'), a: c.adult })).filter(x => x.o && x.a); return { ok: C.find(x => !x.o.withheld).i, no: (C.find(x => x.o.withheld) || {}).i } });
    const h1 = await hrOf(q.ok); check(Math.abs(parseFloat(h1.got) - parseFloat(h1.want)) <= 2, `heart rate reported when the beats are regular: ${h1.got} (stored ${h1.want})`);
    if (q.no != null) { const h2 = await hrOf(q.no); check(h2.got === 'withheld' && h2.want === 'withheld', `heart rate withheld when they are not (${h2.got})`) }
    check(/^no flag level/.test(h1.mur.flagText) && h1.mur.flag === false, 'adult murmur result carries no flag before the stethoscope is calibrated');
    // calibration tool: refuses fewer than 9 recordings, then sets the split-conformal level and uses it
    const lv = await pg.evaluate(() => [calibLevel([.1, .2, .3, .4, .5, .6, .7, .8]), calibLevel([.9, .2, .3, .4, .5, .6, .7, .8, .1]), calibLevel(Array.from({ length: 20 }, (_, k) => (k + 1) / 100))]);
    check(lv[0] === null && lv[1] === 0.9 && Math.abs(lv[2] - 0.19) < 1e-9, `flag level = ceil(0.9·(N+1))-th smallest score (8 → none, 9 → ${lv[1]}, 20 → ${lv[2]})`);
    const mp3 = Buffer.from(Object.values(JSON.parse(fs.readFileSync(path.join(ROOT, 'lite', 'audio', 'cinc-a0153.json'), 'utf8')))[0], 'base64'), many = n => Array.from({ length: n }, (_, k) => ({ name: `normal-${k + 1}.mp3`, mimeType: 'audio/mpeg', buffer: mp3 }));
    await pg.evaluate(() => document.querySelector('#calCard').open = true); await pg.setInputFiles('#calFiles', many(3)); await pg.click('#calGo'); const few = await pg.textContent('#calOut');
    await pg.setInputFiles('#calFiles', many(9)); await pg.click('#calGo'); await pg.waitForFunction(() => /^Flag level/.test(document.querySelector('#calOut').textContent), null, { timeout: 120000 });
    await pg.screenshot({ path: path.join(OUT, 'lite-calibrate.png'), fullPage: true });
    const h3 = await hrOf(q.ok); check(/at least 9/.test(few) && h3.mur.flagText === 'not flagged' && Math.abs(100 * h3.mur.level - parseFloat(h3.mur.value)) <= 1, `calibration from 9 recordings sets the level used for adults (${Math.round(100 * h3.mur.level)} %)`);
    await pg.evaluate(() => { document.querySelector('#calClear').click() });
    // engine parity with the full app on an original recording
    const st = fs.existsSync(path.join(WAV, 'a0251.wav')) ? JSON.parse(fs.readFileSync(path.join(ROOT, 'meta', 'features', 'cinc2016.jsonl'), 'utf8').split('\n').find(l => l.includes('"a0251"'))) : null;
    if (st) {
      const p = await pg.evaluate(async () => { await ensureModels('heart'); const x = normalisePeak(parseWav(await (await fetch('/__wav/a0251.wav')).arrayBuffer())); return cnnMurmur(x).p });
      check(Math.abs(p - st.cnnP) < 1e-4, `engine = full app on the original WAV: murmur probability ${p.toFixed(5)} vs ${st.cnnP}`);
    } else check(true, 'engine parity skipped (raw/cinc2016 not on disk)');
    // breath network: the page's forward pass = PyTorch (meta/breath_parity.json); survival curve = lifelines (person.check)
    const bp = JSON.parse(fs.readFileSync(path.join(ROOT, 'meta', 'breath_parity.json'), 'utf8'));
    const par = await pg.evaluate(async bp => { await ensureModels('lung'); const P = breathForward(BREATH, f32(bp.z), bp.nF); let d = 0, n = 0; bp.p.forEach((row, t) => row.forEach((v, k) => { d = Math.max(d, Math.abs(P[t][25 * k] - v)); n++ }));
      const H = window.__lite.heard.person, X = H.check.x, lp = H.vars.reduce((s, v) => s + H.coef[v] * (X[v] || 0), 0); return { d, n, s: [10, 20].map(t => Math.pow(H.s0[t], Math.exp(lp))), want: H.check } }, bp).catch(e => ({ err: e.message }));
    check(!par.err && par.n >= 60 && par.d < 2e-3, `breath network in the page = PyTorch: largest difference ${par.err || par.d.toExponential(1)} over ${par.n} outputs`);
    check(!par.err && [].concat(par.want.s).every((v, k) => Math.abs(v - par.s[k]) < 1e-3), `survival curve in the page = lifelines: ${(par.s || []).map(v => v.toFixed(4)).join(', ')}`);
    // lung sounds by name: the page's forward pass = PyTorch (meta/sounds_parity.json); murmur character = scikit-learn; only names that passed are printed
    const sp = JSON.parse(fs.readFileSync(path.join(ROOT, 'meta', 'sounds_parity.json'), 'utf8'));
    const sn = await pg.evaluate(async sp => { await ensureModels('lung'); await ensureModels('heart'); const P = breathForward(SOUNDS, f32(sp.z), sp.nF); let d = 0, n = 0, c = 0; sp.p.forEach((row, i) => row.forEach((v, k) => { d = Math.max(d, Math.abs(P[i][25 * k] - v)); n++ }));
      for (const q of Object.values(CHARM.questions)) for (const [k, x] of (q.check.x[0].length ? q.check.x : [q.check.x]).entries()) c = Math.max(c, Math.abs(charProb(q, x) - [].concat(q.check.p)[k]));
      const bad = []; for (const g of ['children', 'adults']) for (const F of [soundFindings(P, g === 'adults')]) F.forEach(f => { if (!SOUNDS.show[g][f.id].reported || !window.__lite.validation.sounds[g][f.id]) bad.push(g + ' ' + f.id) });
      return { d, n, c, bad, names: soundFindings(P, false).map(f => f.name) } }, sp).catch(e => ({ err: e.message }));
    check(!sn.err && sn.n >= 60 && sn.d < 2e-3 && sn.c < 1e-3 && !sn.bad.length, `lung-sound network in the page = PyTorch: largest difference ${sn.err || sn.d.toExponential(1)} over ${sn.n} outputs; murmur character = scikit-learn (${sn.err ? '' : sn.c.toExponential(0)}); children: ${(sn.names || []).join(', ')}`);
    // body map: every view opens, a place says what lies under it and plays a real recording, its counts are those of the data file
    const mp = []; for (const h of ['map-heart-AV', 'map-adults-bRL', 'map-children-p3']) { await pg.evaluate(() => { window.__atlasReady = 0 }).catch(() => {}); await go('#' + h); await pg.waitForFunction(() => window.__atlasReady >= 1, null, { timeout: 60000 }).catch(() => {});
      mp.push(await pg.evaluate(() => { const t = document.querySelector('#view').innerText, P = Atlas.data.views[window.__atlas.view].places[window.__atlas.place]; return { ok: (window.__atlasReady || 0) >= 1 && t.includes(P.name) && t.includes(P.under) && P.clips.length > 0 && document.querySelectorAll('.bm-spot').length >= 4, place: P.name } })) }
    await pg.screenshot({ path: path.join(OUT, 'lite-map.png'), fullPage: true });
    check(mp.every(m => m.ok), `body map: ${mp.map(m => m.place).join(', ')} — anatomy, counts and a playing recording`);
    // your patients: a folder of files with a list → one line per patient, in order of attention → confirm by ear → next test, survival, what can change
    await go('#analyze'); await pg.evaluate(() => { window.__analyze = null; window.__card = null });
    const aud = id => Buffer.from(Object.values(JSON.parse(fs.readFileSync(path.join(ROOT, 'lite', 'audio', id + '.json'), 'utf8')))[0], 'base64'), wav2k = (() => { const n = 2000 * 8, b = Buffer.alloc(44 + 2 * n); b.write('RIFF', 0); b.writeUInt32LE(36 + 2 * n, 4); b.write('WAVEfmt ', 8); b.writeUInt32LE(16, 16); b.writeUInt16LE(1, 20); b.writeUInt16LE(1, 22); b.writeUInt32LE(2000, 24); b.writeUInt32LE(4000, 28); b.writeUInt16LE(2, 32); b.writeUInt16LE(16, 34); b.write('data', 36); b.writeUInt32LE(2 * n, 40); for (let i = 0; i < n; i++) b.writeInt16LE(Math.round(3000 * Math.sin(i / 4) * (i % 1700 < 200)), 44 + 2 * i); return b })();
    await pg.setInputFiles('#aFile', [{ name: '12_heart.mp3', mimeType: 'audio/mpeg', buffer: aud('cinc-a0153') }, { name: '12_lung_RUL.mp3', mimeType: 'audio/mpeg', buffer: aud('kauh-KAUH_D111') }, { name: '7_heart.wav', mimeType: 'audio/wav', buffer: wav2k }, { name: 'broken.wav', mimeType: 'audio/wav', buffer: Buffer.from('not audio') },
      { name: 'list.csv', mimeType: 'text/csv', buffer: Buffer.from('file;patient;age;sex;smoking\n12_heart.mp3;12;62;M;current\n7_heart.wav;7;55;F;never\n') }]);
    await pg.waitForFunction(() => window.__analyze, null, { timeout: 120000 });
    const wl = await pg.evaluate(() => ({ n: PT.P.length, two: PT.P.find(p => p.who === '12'), rows: [...document.querySelectorAll('#aOut tbody tr')].map(r => r.innerText.replace(/\s+/g, ' ')), err: PT.P.find(p => p.who === 'broken').recs[0].err, k2: PT.P.find(p => p.who === '7').recs[0] }));
    check(wl.n === 3 && wl.two.recs.length === 2 && wl.two.age === 62 && wl.two.smk === 'now' && wl.two.recs[1].kind === 'lung' && !wl.k2.err && wl.err && wl.rows.some(r => /Record again/.test(r)), `batch: ${wl.n} patients from 4 files, heart and lung of patient 12 joined, list read, 2 kHz WAV accepted, unreadable file listed for repeating`);
    await pg.evaluate(() => openPatient(PT.P.findIndex(p => p.who === '12'))); await pg.waitForFunction(() => window.__card, null, { timeout: 60000 });
    const before = await pg.textContent('#psurv'); await pg.click('[data-h="wheeze"]');
    const af = await pg.evaluate(() => ({ s: document.querySelector('#psurv').innerText, n: document.querySelector('#pnext').innerText, c: document.querySelector('#pchg').innerText, m: window.__meaning, first: document.querySelector('#aOut tbody tr').innerText, chart: document.querySelector('#pcv').width }));
    check(/only a finding you confirm/.test(before) && !/hazard ratio/.test(before), 'survival is not shown from a computed flag: it waits for the physician');
    check(/Arrange spirometry/.test(af.first) && /Next: spirometry/.test(af.n) && /Asthma/.test(af.n) && /former smokers/.test(af.c) && af.m.B[20] < af.m.A[20] && af.m.A[0] > 99.9 && af.chart > 0, `confirmed finding: spirometry first on the list, of 100 people ${af.m.A[20].toFixed(0)} without and ${af.m.B[20].toFixed(0)} with it alive at 20 years`);
    await pg.click('#copyNote'); await pg.waitForFunction(() => window.__copied, null, { timeout: 10000 }); const nt = await pg.evaluate(() => window.__copied);
    check(/Heard: wheeze/.test(nt) && /Recorded at: .*right upper back/i.test(nt) && /Next: Arrange spirometry/.test(nt) && /association/.test(nt) && /not a diagnosis/.test(nt), 'copied note: what was heard, measured, the next test and the limits');
    await pg.fill('#pAge', '12'); await pg.dispatchEvent('#pAge', 'change'); await pg.waitForFunction(() => /Not valid in children/.test(document.querySelector('#pfind').innerText), null, { timeout: 30000 }).catch(() => {});
    const kid = await pg.evaluate(() => document.querySelector('#psurv').innerText + document.querySelector('#pfind').innerText); check(/nothing is shown for a child/.test(kid) && /Not valid in children/.test(kid), 'age 12: no survival figures and no breathing rate');
    await go('#home'); await go('#analyze'); await pg.evaluate(() => { window.__analyze = null }); await pg.selectOption('#aCase', 'all'); await pg.waitForFunction(() => window.__analyze && window.__analyze.n === 7, null, { timeout: 120000 });
    const ex = await pg.evaluate(() => ({ hidden: [...document.querySelectorAll('#aOut .res')].every(t => /hidden/.test(t.innerText)), same: PT.P.every(p => p.recs.every(r => r.outs.every(o => { const c = r.stored.find(q => q.skill === o.skill); return !c || c.value === o.value }))) }));
    check(ex.hidden && ex.same, 'seven adult examples: results hidden until answered, and equal to the batch page');
    await pg.click('#blind'); await pg.screenshot({ path: path.join(OUT, 'lite-worklist.png'), fullPage: true });
    await pg.evaluate(() => { window.__card = null; openPatient(PT.P.findIndex(p => /COPD\. /.test(p.ref))) }); await pg.waitForFunction(() => window.__card); await pg.click('[data-h="wheeze"]'); await pg.waitForTimeout(500);
    check(/You and the expert agree/.test(await pg.textContent('#pref')), 'expert label revealed after the answer'); await pg.screenshot({ path: path.join(OUT, 'lite-card.png'), fullPage: true });
    await go('#conclusions'); await pg.waitForSelector('ol.concl li');
    const c = await pg.evaluate(() => ({ li: document.querySelectorAll('ol.concl li').length, charts: [...document.querySelectorAll('canvas')].filter(x => x.width).length }));
    check(c.li >= 5 && c.charts === 2, `conclusions: ${c.li} statements, ${c.charts} charts`);
    await pg.waitForFunction(() => window.__exam, null, { timeout: 20000 }).catch(() => {}); const xm = await pg.evaluate(() => { const n = q => document.querySelectorAll('#examBand .bm-st.' + q).length; return { n: window.__exam || 0, rows: document.querySelectorAll('#examBand tbody tr').length, m: n('measured'), f: n('failed'), e: n('ear') } });
    check(xm.rows === xm.n && xm.n >= 18 && xm.m >= 5 && xm.f >= 1 && xm.e >= 3, `examination table: ${xm.n} steps — ${xm.m} measured, ${xm.e} by ear, ${xm.f} tested and failed`);
    await pg.screenshot({ path: path.join(OUT, 'lite-conclusions.png'), fullPage: true });
    // disease atlas: result stated as failed validation when it failed, batch answers out-of-fold, two charts from the training result
    await go('#disease'); await pg.waitForSelector('#dLodo');
    const d = await pg.evaluate(() => { const P = window.__lite.disease.populations; return { failedShown: /failed validation/.test(document.body.innerText), anyFail: !P.children.passed || !P.adults.passed,
      rows: document.querySelectorAll('#dBatch tbody tr').length, nOof: window.__lite.cases.filter(c => c.diseaseOof).length, charts: [...document.querySelectorAll('canvas')].filter(x => x.width).length, refs: document.querySelectorAll('.refs a[href^="https://doi.org/"]').length } });
    check((d.failedShown || !d.anyFail) && d.rows === d.nOof && d.nOof >= 4 && d.charts === 2 && d.refs >= 3, `disease page: ${d.rows} batch answers (out-of-fold), ${d.charts} charts, ${d.refs} DOI links, failed validation stated: ${d.failedShown}`);
    await pg.screenshot({ path: path.join(OUT, 'lite-disease.png'), fullPage: true });
    // longevity: the page's Cox formula reproduces lifelines' own prediction, and the exercise scenarios lower the risk
    await go('#longevity'); await pg.waitForSelector('#lgChart');
    const L = await pg.evaluate(() => { const M = window.__lite.longevity, k = M.cox.check; return { js: coxRisk(M, k.x), py: k.risk, out: document.querySelector('#lgOut').textContent, charts: [...document.querySelectorAll('canvas')].filter(x => x.width).length } });
    const nums = [...L.out.matchAll(/(?:Now|\)): ([\d.]+) %/g)].map(m => +m[1]);
    check(Math.abs(L.js - L.py) < 1e-6 && L.charts === 4 && nums.length === 3 && nums[1] < nums[0] && nums[2] < nums[1], `longevity: page risk ${L.js.toFixed(6)} = lifelines ${L.py.toFixed(6)}; ${L.out.slice(0, 90)}…`);
    const LA = await pg.evaluate(() => ({ t: document.body.innerText, kids: window.__lite.cases.filter(c => !c.adult || c.ageBand || (c.ageYears != null && c.ageYears < 18)).map(c => c.title),
      rows: [...document.querySelectorAll('h2')].find(h => /Adult data available/.test(h.textContent))?.parentElement.querySelectorAll('tbody tr').length }));
    check(/adult lung recordings in the batch/.test(LA.t) && /left out of this page/.test(LA.t) && LA.kids.every(k => !LA.t.includes(k)) && LA.rows >= 5,
      `longevity: adults only (${LA.kids.length} child recordings left out, none named); adult data table ${LA.rows} sources`);
    const rp = await pg.evaluate(() => { const R = window.__lite.replication, t = document.body.innerText; return { ok: R.replicates === /holds in another country/.test(t), per: t.includes(R.per10.hr.toFixed(2)), n: R.cohort.analysed, chart: !!document.querySelector('#lgRep').width } });
    check(rp.ok && rp.per && rp.chart, `longevity: replication in ${rp.n.toLocaleString()} patients in Brazil shown with its verdict and chart`);
    await pg.screenshot({ path: path.join(OUT, 'lite-longevity.png'), fullPage: true });
    await pg.setViewportSize({ width: 400, height: 900 }); await go('#patient-1'); await pg.waitForTimeout(800);
    const wide = await pg.evaluate(() => document.documentElement.scrollWidth - innerWidth);
    let lbl = false; const over = []; for (const h of ['home', 'patients', 'analyze', 'map', 'disease', 'longevity', 'conclusions', 'data']) { await go('#' + h); await pg.waitForTimeout(400); const w = await pg.evaluate(() => document.documentElement.scrollWidth - innerWidth); if (w > 1) over.push(`${h} ${w}`); if (h === 'patients') lbl = await pg.$$eval('.stack td:not(.whole)', T => T.every(t => t.dataset.l)) }
    check(wide <= 1 && !over.length && lbl, `phone width: table cells carry their column names; no sideways scroll on any page${over.length ? ': ' + over.join(', ') : ''}`); await go('#patient-1'); await pg.waitForTimeout(800); await pg.screenshot({ path: path.join(OUT, 'lite-phone.png') });
    check(errors.length === 0, `no page errors${errors.length ? ': ' + errors.slice(0, 2).join(' | ') : ''}`);
  } catch (e) { check(false, 'lite: ' + e.message) } finally { await close() }
})();
