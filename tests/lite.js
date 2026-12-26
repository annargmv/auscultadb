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
    const ph = await pg.evaluate(() => ({ off: !LAYERS.insp.on && !LAYERS.exp.on, said: /inspiration \(not validated\)/.test(document.querySelector('#plegend').textContent) }));
    check(/breath cycles/.test(pl) && anl && anl.layers.includes('wz') && ph.off && ph.said, `breath phases hidden and labelled not validated; lung patient annotated: ${anl && anl.layers.join(', ')} — ${pl.slice(0, 60)}…`);
    await pg.waitForTimeout(2500); await pg.screenshot({ path: path.join(OUT, 'lite-patient-lung.png'), fullPage: true });
    // Analyze on batch recordings (playback MP3) agrees with the stored results from the original files
    for (const i of [1, ia]) {
      await go('#analyze'); await pg.selectOption('#aCase', String(i)); await pg.evaluate(() => window.__analyze = null); await pg.click('#aGo');
      await pg.waitForFunction(() => window.__analyze, null, { timeout: 120000 });
      const r = await pg.evaluate(i => { const c = window.__lite.cases[i], got = window.__analyze.outs[0], want = c.outputs[0]; return { skill: got.skill, got: parseFloat(got.value), want: parseFloat(want.value) } }, i);
      check(Math.abs(r.got - r.want) <= 5, `analyze ${r.skill}: ${r.got} on the MP3 copy vs ${r.want} stored from the original (≤ 5 points)`);
    }
    await pg.screenshot({ path: path.join(OUT, 'lite-analyze.png'), fullPage: true });
    // heart rate is reported only when the beats are regular enough: one batch recording passes the check, one does not
    const hrOf = async i => { await go('#analyze'); await pg.selectOption('#aCase', String(i)); await pg.evaluate(() => window.__analyze = null); await pg.click('#aGo'); await pg.waitForFunction(() => window.__analyze, null, { timeout: 120000 });
      return pg.evaluate(i => ({ got: window.__analyze.outs.find(o => o.skill === 'Heart rate').value, want: window.__lite.cases[i].outputs.find(o => o.skill === 'Heart rate').value, mur: window.__analyze.outs[0] }), i) };
    const q = await pg.evaluate(() => { const C = window.__lite.cases.map((c, i) => ({ i, o: c.outputs.find(o => o.skill === 'Heart rate'), a: c.adult })).filter(x => x.o && x.a); return { ok: C.find(x => !x.o.withheld).i, no: (C.find(x => x.o.withheld) || {}).i } });
    const h1 = await hrOf(q.ok); check(Math.abs(parseFloat(h1.got) - parseFloat(h1.want)) <= 2, `heart rate reported when the beats are regular: ${h1.got} (stored ${h1.want})`);
    if (q.no != null) { const h2 = await hrOf(q.no); check(h2.got === 'withheld' && h2.want === 'withheld', `heart rate withheld when they are not (${h2.got})`) }
    check(h1.mur.flagText === 'no flag level set' && h1.mur.flag === false, 'adult murmur result carries no flag before the stethoscope is calibrated');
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
    await go('#conclusions'); await pg.waitForSelector('ol.concl li');
    const c = await pg.evaluate(() => ({ li: document.querySelectorAll('ol.concl li').length, charts: [...document.querySelectorAll('canvas')].filter(x => x.width).length }));
    check(c.li >= 5 && c.charts === 2, `conclusions: ${c.li} statements, ${c.charts} charts`);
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
    check(Math.abs(L.js - L.py) < 1e-6 && L.charts === 3 && nums.length === 3 && nums[1] < nums[0] && nums[2] < nums[1], `longevity: page risk ${L.js.toFixed(6)} = lifelines ${L.py.toFixed(6)}; ${L.out.slice(0, 90)}…`);
    const LA = await pg.evaluate(() => ({ t: document.body.innerText, kids: window.__lite.cases.filter(c => !c.adult || c.ageBand || (c.ageYears != null && c.ageYears < 18)).map(c => c.title),
      rows: [...document.querySelectorAll('h2')].find(h => /Adult data available/.test(h.textContent))?.parentElement.querySelectorAll('tbody tr').length }));
    check(/adult lung recordings in the batch/.test(LA.t) && /left out of this page/.test(LA.t) && LA.kids.every(k => !LA.t.includes(k)) && LA.rows >= 5,
      `longevity: adults only (${LA.kids.length} child recordings left out, none named); adult data table ${LA.rows} sources`);
    const rp = await pg.evaluate(() => { const R = window.__lite.replication, t = document.body.innerText; return { ok: R.replicates === /holds in another country/.test(t), per: t.includes(R.per10.hr.toFixed(2)), n: R.cohort.analysed, chart: !!document.querySelector('#lgRep').width } });
    check(rp.ok && rp.per && rp.chart, `longevity: replication in ${rp.n.toLocaleString()} patients in Brazil shown with its verdict and chart`);
    await pg.screenshot({ path: path.join(OUT, 'lite-longevity.png'), fullPage: true });
    await pg.setViewportSize({ width: 400, height: 900 }); await go('#patient-1'); await pg.waitForTimeout(800);
    const wide = await pg.evaluate(() => document.documentElement.scrollWidth - innerWidth);
    let lbl = false; const over = []; for (const h of ['home', 'patients', 'analyze', 'disease', 'longevity', 'conclusions', 'data']) { await go('#' + h); await pg.waitForTimeout(400); const w = await pg.evaluate(() => document.documentElement.scrollWidth - innerWidth); if (w > 1) over.push(`${h} ${w}`); if (h === 'patients') lbl = await pg.$$eval('.stack td:not(.whole)', T => T.every(t => t.dataset.l)) }
    check(wide <= 1 && !over.length && lbl, `phone width: table cells carry their column names; no sideways scroll on any page${over.length ? ': ' + over.join(', ') : ''}`); await go('#patient-1'); await pg.waitForTimeout(800); await pg.screenshot({ path: path.join(OUT, 'lite-phone.png') });
    check(errors.length === 0, `no page errors${errors.length ? ': ' + errors.slice(0, 2).join(' | ') : ''}`);
  } catch (e) { check(false, 'lite: ' + e.message) } finally { await close() }
})();
