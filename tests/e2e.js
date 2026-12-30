// End-to-end smoke test of the built site (web/): patient list, a child, a KAUH adult, a CirCor heart-sound
// patient, site/mode/valve switch, cache, Datasets, Discoveries (incl. the cardiac validation section).
// Usage: npm test        (screenshots go to tests/out/)
const { open, liveReady, check, ROOT } = require('./helpers'); const fs = require('fs'); const path = require('path');
const OUT = path.join(ROOT, 'tests', 'out'); fs.mkdirSync(OUT, { recursive: true });
const BREATH_TXT = /breath network|two ways of counting/;
(async () => {
  const { page: pg, errors, url, close } = await open();
  try {
    let t0 = Date.now(); await pg.goto(url('#patients'));
    await pg.waitForFunction(() => window.__app.REAL.status === 'ready' && document.querySelector('#fDx'), null, { timeout: 60000 });
    const n = await pg.evaluate(() => [__app.patients.length, __app.patients.filter(p => p.source === 'sprsound').length, __app.patients.filter(p => p.source === 'kauh').length, __app.patients.filter(p => p.source === 'circor').length]);
    check(n[1] > 0 && n[2] > 0 && n[3] > 0, `list: ${n[0]} patients (${n[1]} SPRSound, ${n[2]} KAUH, ${n[3]} CirCor) in ${Date.now() - t0} ms`);
    await pg.screenshot({ path: path.join(OUT, 'list.png') });

    // a severe child that uses a matched healthy control as baseline
    const child = await pg.evaluate(() => (__app.patients.find(p => p.severe && p.ref) || __app.patients.find(p => p.source === 'sprsound')).id);
    t0 = Date.now(); await pg.goto(url('#patient-' + child)); await liveReady(pg);
    check(true, `child ${child} playable in ${Date.now() - t0} ms`);
    const gh = () => pg.evaluate(() => document.querySelector('.livegrid').offsetHeight);
    const hs = new Set([await gh()]); await pg.click('#playPath');
    for (let i = 0; i < 12; i++) { await pg.waitForTimeout(80); hs.add(await gh()); }
    check(hs.size === 1, `live panels keep their height while playing (${[...hs].join(', ')} px)`);
    await pg.screenshot({ path: path.join(OUT, 'child.png'), fullPage: true });
    const other = await pg.evaluate(id => { const p = __app.patients.find(x => x.id === id); return (p.sites.find(s => s.loc !== p.curLoc) || p.sites[0]).loc }, child);
    t0 = Date.now(); await pg.click(`#map3d .b3-m[data-loc="${other}"]`); await liveReady(pg); check(true, `site switch in ${Date.now() - t0} ms`);

    // revisit comes from Cache Storage
    await pg.goto(url('#patients')); t0 = Date.now(); await pg.goto(url('#patient-' + child)); await liveReady(pg);
    const cache = await pg.evaluate(async () => { const k = await caches.keys(); return k.length ? (await (await caches.open(k[0])).keys()).length : 0 });
    check(cache > 0, `revisit in ${Date.now() - t0} ms, ${cache} cache entries`);

    // a KAUH adult, switch filter mode
    const adult = await pg.evaluate(() => __app.patients.find(p => p.source === 'kauh' && !p.control).id);
    await pg.goto(url('#patient-' + adult)); await liveReady(pg);
    await pg.click('[data-listen$="-B"]');
    await pg.waitForFunction(id => __app.patients.find(p => p.id === id).curLoc.endsWith('-B') && window.__live() && window.__live().ok, adult, { timeout: 60000 });
    check(true, `KAUH ${adult}: switched to ${await pg.evaluate(id => __app.patients.find(p => p.id === id).site, adult)}`);
    await pg.screenshot({ path: path.join(OUT, 'adult.png'), fullPage: true });

    // a CirCor heart-sound patient: four valve sites, the heart map, and the expert annotation
    const heart = await pg.evaluate(() => { const p = __app.patients.find(x => x.source === 'circor' && x.murmur === 'Present' && x.sites.length === 4) || __app.patients.find(x => x.source === 'circor'); return p && { id: p.id, murmur: p.murmur, murLoc: p.murLoc, audible: p.audible } });
    check(heart && heart.murmur, `CirCor patient ${heart && heart.id}: murmur ${heart && heart.murmur} at ${heart && (heart.murLoc || []).join('+')}, audible ${heart && heart.audible}`);
    t0 = Date.now(); await pg.goto(url('#patient-' + heart.id)); await liveReady(pg);
    check(true, `CirCor ${heart.id} playable in ${Date.now() - t0} ms`);
    const tr = await pg.evaluate(() => { const f = document.querySelector('#findings'); const body = document.body.innerText;
      return { key: !!document.querySelector('.markkey'), det: !!document.querySelector('#findings .swatch.det') || !f || !f.textContent.trim(),
               record: /Track record:/.test(body) || !/confidence/.test(body) }; });
    check(tr.key, 'expert vs detected mark key shown');
    check(tr.record, 'findings carry a measured track record, not just a confidence score');
    const valves = await pg.evaluate(() => [...document.querySelectorAll('#map3d .b3-m')].map(g => g.dataset.loc));
    check(valves.length === 4, `heart map shows ${valves.length} valves (${valves.join(',')})`);
    const lic = await pg.evaluate(() => { const d = [...document.querySelectorAll('dt')].find(x => x.textContent === 'Source'); const t = d && d.nextElementSibling.textContent; return { t, ok: /ODC-By/.test(t) && !/CC BY/.test(t) } });
    check(lic.ok, `CirCor credited under its own licence: ${(lic.t || '').replace(/\s+/g, ' ').trim().slice(0, 64)}`);
    // a heart-sound recording must not advertise respiratory measurements it cannot make
    const resp = await pg.evaluate(() => {
      const body = document.body.innerText;
      const rr = [...document.querySelectorAll('dt')].filter(d => /Resp\. rate/.test(d.textContent)).map(d => d.nextElementSibling.textContent.trim());
      return { chart: !!document.querySelector('#flowChart'), stats: !!document.querySelector('#flowStats'),
               rr, explained: /not applicable — heart-sound recording/.test(body) };
    });
    check(!resp.chart && !resp.stats, 'no apnea/AHI panel on a cardiac-only recording');
    check(resp.rr.every(t => /not applicable/.test(t)) && resp.explained, `respiratory rate withheld on heart sounds (${resp.rr[0] || '—'})`);
    // written summary: fixed template over every valve's findings; heart recordings never report lung-detector output
    const sm = await pg.evaluate(() => { const t = document.querySelector('#sumTxt'); return t && { txt: t.innerText, sites: (t.innerText.match(/valve/g) || []).length } });
    check(sm && /not a diagnosis/.test(sm.txt) && sm.sites >= 4 && !/crackle|wheeze|rhonch/i.test(sm.txt), `written summary on the heart patient (${sm ? sm.txt.split('\n').length : 0} lines, no lung findings, not-a-diagnosis)`);
    check(await pg.evaluate(() => !document.body.innerText.includes('SPRSound physicians labelled')), 'no SPRSound event-label card on a dataset without event timings');
    await pg.waitForFunction(() => { const c = document.querySelector('#hrAgeCard'); return c && !/loading/.test(c.innerText) }, null, { timeout: 15000 });
    const ha = await pg.evaluate(() => { const c = document.querySelector('#hrAgeCard'); return { t: c.innerText.replace(/\s+/g, ' '), chart: !!c.querySelector('#c-hrAge') } });
    check(/bpm/.test(ha.t) && (ha.chart || /No heart rate|No healthy reference/.test(ha.t)) && /not a risk score|No heart rate|No healthy/.test(ha.t), `heart rate for age: ${ha.t.slice(18, 90)}`);
    // HRV appears as a number only if it passed its pre-set agreement rule against expert-marked beats
    await pg.waitForFunction(() => /Heart-rate variability/.test(document.querySelector('#hrAgeCard').innerText), null, { timeout: 15000 });
    const hv = await pg.evaluate(id => { const G = window.__DISC.hrv && window.__DISC.hrv.segmenter, p = __app.patients.find(x => x.id === id);
      return { pass: !!(G && G.pass), band: p.ageBand, shown: G && G.pass && (G.showBands || []).includes(p.ageBand), txt: document.querySelector('#hrAgeCard').innerText } }, heart.id);
    check(hv.shown ? /ms RMSSD|Too few clean beats/.test(hv.txt) : (/Not shown/.test(hv.txt) && !/ms RMSSD/.test(hv.txt)),
      `HRV on the patient card follows its validation (${hv.band}: ${hv.shown ? 'passed: value shown' : 'not validated here: no number shown, reason given'})`);
    // the learned beat finder in the page reproduces the Python classifier exactly (parity sample in segmenter.json)
    const sp = await pg.evaluate(async () => { await ensureSeg(); const P = SEG.parity, B = Float32Array.from(P.bands), rows = segFeatures({ nF: B.length / P.nb, nb: P.nb, B }); let mx = 0;
      P.frames.forEach((f, i) => modelProba(SEG, rows[f]).forEach((q, c) => { mx = Math.max(mx, Math.abs(q - P.p[i][c])) })); return mx });
    check(sp < 1e-6, `learned beat finder matches scikit-learn (max |Δp| ${sp.toExponential(1)})`);
    // a child whose band passed: a number is shown
    const kid = await pg.evaluate(() => { const G = window.__DISC.hrv.segmenter, pr = G && G.perRecording || {};
      const p = __app.patients.find(x => x.source === 'circor' && (G.showBands || []).includes(x.ageBand) && x.sites.every(s => pr[s.name] && pr[s.name].rmssd != null)); return p && p.id });
    if (kid) { await pg.evaluate(id => { location.hash = '#patient-' + id }, kid);
      await pg.waitForFunction(() => { const c = document.querySelector('#hrAgeCard'); return c && /Heart-rate variability/.test(c.innerText) }, null, { timeout: 20000 });
      const t = await pg.evaluate(() => document.querySelector('#hrAgeCard').innerText);
      check(/ms RMSSD/.test(t) && /held-out/.test(t), `HRV shown for ${kid}: ${(t.match(/Heart-rate variability\s*([\d.]+)/) || ['', '?'])[1]} ms RMSSD`);
      await pg.evaluate(id => { location.hash = '#patient-' + id }, heart.id); await liveReady(pg) }
    const rel = await pg.evaluate(() => [...document.querySelectorAll('dt')].find(d => d.textContent === 'Release').nextElementSibling.textContent);
    check(/CC201[45]/.test(rel), `CirCor release from the data: ${rel}`);
    await pg.screenshot({ path: path.join(OUT, 'circor.png'), fullPage: true });
    const v2 = await pg.evaluate(id => { const p = __app.patients.find(x => x.id === id); return (p.sites.find(s => s.loc !== p.curLoc) || p.sites[0]).loc }, heart.id);
    await pg.click(`#map3d .b3-m[data-loc="${v2}"]`); await liveReady(pg);
    check(await pg.evaluate(id => __app.patients.find(p => p.id === id).curLoc, heart.id) === v2, `valve switch to ${v2}`);

    await pg.goto(url('#datasets')); await pg.waitForTimeout(1000); await pg.screenshot({ path: path.join(OUT, 'datasets.png'), fullPage: true });
    check(await pg.evaluate(() => /KAUH/.test(document.body.innerText) && /SPRSound/.test(document.body.innerText)), 'datasets page lists SPRSound and KAUH');
    check(await pg.evaluate(() => /CirCor DigiScope/.test(document.body.innerText) && /ODC-By/.test(document.body.innerText)), 'datasets page lists CirCor with its licence');
    check(await pg.evaluate(() => /Chronic bronchitis/.test(document.body.innerText) && /9hdrddjpny/.test(document.body.innerText)), 'datasets page lists the CB/emphysema set with its DOI');
    check(await pg.evaluate(() => /PSG-Audio/.test(document.body.innerText) && /10\.11922\/sciencedb\.00345/.test(document.body.innerText) && /no recordings from this set are published/.test(document.body.innerText)), 'datasets page lists PSG-Audio with licence, DOI and the no-audio rule');
    await pg.goto(url('#discover')); await pg.waitForFunction(() => document.querySelector('#d-device'), null, { timeout: 30000 }); await pg.waitForTimeout(500);
    await pg.screenshot({ path: path.join(OUT, 'discover.png'), fullPage: true });
    check(await pg.evaluate(() => document.querySelectorAll('canvas').length) >= 4, 'discoveries charts rendered');
    const h = await pg.evaluate(() => { const c = document.querySelector('#d-heart'); return c && { chart: !!c.querySelector('#c-heart'), rows: c.querySelectorAll('table tr').length } });
    check(h && h.chart && h.rows > 5, `cardiac validation section rendered (${h ? h.rows : 0} rows, grade chart ${h && h.chart})`);
    // The home trust table must not claim performance a model was never measured on. The trained
    // murmur model has no grade subgroup, so a loud-vs-soft claim there would be borrowed from the
    // rule-based detector, which is a different model.
    await pg.goto(url('')); await pg.waitForTimeout(1200);
    const trust = await pg.evaluate(async () => {
      const M = await (await fetch('data/models.json')).json();
      const ms = M.models || M; const list = Array.isArray(ms) ? ms : Object.values(ms);
      const hm = list.find(x => x && x.id === 'heart_murmur');
      // look for a real murmur-GRADE subgroup (Levine I/VI..VI/VI), not the substring "grad"
      // — "gradient boosting" is the model name and made this check vacuous.
      const hasGrade = !!(hm && /\b(I{1,3}|IV|V|VI)\/VI\b/.test(JSON.stringify(hm)));
      const row = [...document.querySelectorAll('#view table tr')].find(t => /trained model/.test(t.textContent) && /Murmur at a valve/.test(t.textContent));
      return { hasGrade, txt: row ? row.textContent.replace(/\s+/g, ' ') : null };
    });
    check(trust.txt && (trust.hasGrade || !/loud|soft|grade I|III\/VI/i.test(trust.txt)),
      `home trust table claims no grade performance the murmur model lacks (grade data: ${trust.hasGrade})`);
    // the validation summary must never print a metric under the wrong column heading
    await pg.goto(url('#validation')); await pg.waitForTimeout(1200);
    await pg.waitForFunction(() => document.querySelectorAll('#view canvas').length > 3, null, { timeout: 20000 }).catch(() => {});
    // Analyze: a model that failed the gate must never be coloured as passed,
    // and every multi-class model gets a per-class AUC plot against the chance line.
    await pg.goto(url('#analyze')); await pg.waitForTimeout(2500);
    const gapT = await pg.evaluate(async () => {
      const M = await (await fetch('data/models.json')).json();
      const list = Array.isArray(M.models || M) ? (M.models || M) : Object.values(M.models || M);
      const failed = list.filter(m => m && m.gate && !m.gate.deploy).length;
      const tiles = [...document.querySelectorAll('#view .gap')], failedText = tiles.filter(t => /failed validation/.test(t.textContent));
      return { models: list.length, failed, tiles: tiles.length, pass: tiles.filter(t => t.classList.contains('pass')).length,
               caveated: failedText.length, failedAsPass: failedText.filter(t => t.classList.contains('pass')).length,
               auc: [...document.querySelectorAll('canvas[id^="mauc-"]')].filter(c => window.Chart && Chart.getChart(c)).length,
               collapsed: [...document.querySelectorAll('#view canvas[id^="mauc-"],#view canvas[id^="mc-"]')].filter(c => c.width <= 50).length };
    });
    check(gapT.tiles >= 3 && gapT.pass === gapT.models - gapT.failed && gapT.caveated === gapT.failed && !gapT.failedAsPass && gapT.auc === gapT.models && !gapT.collapsed,
      `analyze: accuracy gap shown for ${gapT.tiles} models, the ${gapT.failed} failed ones say so and are never coloured as passed, ${gapT.auc} AUC plots`);
    await pg.goto(url('#validation')); await pg.waitForTimeout(1200);

    // every subgroup with intervals gets a point-and-interval plot, every LR report a
    // post-test probability curve, and no canvas may render collapsed
    const vch = await pg.evaluate(() => {
      const cs = [...document.querySelectorAll('#view canvas')];
      return { forest: cs.filter(c => /^forest/.test(c.id)).length,
               ptp: cs.filter(c => /^ptp-/.test(c.id)).length,
               collapsed: cs.filter(c => c.width <= 50 || c.height <= 50).map(c => c.id),
               caption: /pre-test probability of 20 %/.test(document.body.innerText) };
    });
    check(vch.forest >= 5 && vch.ptp >= 3 && !vch.collapsed.length && vch.caption,
      `validation charts: ${vch.forest} subgroup plots, ${vch.ptp} probability curves, none collapsed`);
    const vs = await pg.evaluate(() => {
      const rows = [...document.querySelectorAll('#view .vrep table tbody tr')].slice(0, 8);
      const specCol = rows.map(t => (t.children[3] || {}).textContent || '');
      return { n: rows.length, mislabelled: specCol.filter(t => /PPV|predictive|precision/i.test(t) && !/no specificity/i.test(t)).length,
               flagged: specCol.filter(t => /no specificity/i.test(t)).length };
    });
    check(vs.n > 0 && vs.mislabelled === 0, `validation summary: no metric shown under the wrong heading (${vs.flagged} row(s) correctly flagged as having no specificity)`);
    await pg.goto(url('#discover')); await pg.waitForFunction(() => document.querySelector('#d-device'), null, { timeout: 30000 }); await pg.waitForTimeout(400);
    const toc = await pg.evaluate(() => { const t = document.querySelector('#dToc'); if (!t) return null;
      const a = [...t.querySelectorAll('a')];
      return { n: a.length, live: a.filter(x => !x.classList.contains('pending')).length, sticky: getComputedStyle(t).position,
               dead: a.filter(x => x.classList.contains('pending') && getComputedStyle(x).pointerEvents !== 'none').length };
    });
    check(toc && toc.n >= 15 && toc.live >= 12 && toc.sticky === 'sticky' && toc.dead === 0,
      `contents rail: ${toc ? toc.n : 0} links, ${toc ? toc.live : 0} live, blocked ones disabled`);
    // the rail scrolls sideways while the page scrolls down: a jump must still end at its section, below the sticky bars
    const jump = await pg.evaluate(async () => { const el = document.querySelector('#d-apnea'); document.querySelector('#dToc a[data-jump="d-apnea"]').click();
      let y = -1; for (let i = 0; i < 40 && y !== scrollY; i++) { y = scrollY; await new Promise(r => setTimeout(r, 250)) }
      return { top: el.getBoundingClientRect().top, bar: document.querySelector('#dToc').getBoundingClientRect().bottom } });
    check(jump.top >= jump.bar - 2 && jump.top < 260, `contents rail: a click on the apnea link ends at that section (${Math.round(jump.top)} px from the top)`);
    const vis = await pg.evaluate(() => {
      const cm = document.querySelector('#d-apnea table.cm');
      const hd = document.querySelector('#c-heardiff');
      const ch = hd && window.Chart && Chart.getChart(hd), labels = ch ? ch.data.labels.map(String) : [];
      return { shaded: cm ? cm.querySelectorAll('td.hm').length : 0,
               diag: cm ? cm.querySelectorAll('td.diag').length : 0,
               dir: /\d+ of \d+ patients fall in a milder class/.test(document.querySelector('#d-apnea') ? document.querySelector('#d-apnea').innerText : ''),
               hd: hd ? hd.width > 50 && hd.height > 50 : false,
               dupLabels: labels.length < 2 || labels.length !== new Set(labels).size };
    });
    check(vis.shaded >= 3 && vis.diag === 4 && vis.dir, `apnea confusion heatmap: ${vis.shaded} shaded cells, direction of error stated`);
    check(vis.hd && !vis.dupLabels, 'HeAR difference plot renders with distinct comparison labels');
    const cb = await pg.evaluate(() => { const c = document.querySelector('#d-cbemph'); return c && { rows: c.querySelectorAll('table tr').length, device: /no stethoscope confound/.test(c.innerText), caveat: /does not say which mode/.test(c.innerText) } });
    check(cb && cb.rows > 8 && cb.device && cb.caveat, `CB/emphysema section rendered (${cb ? cb.rows : 0} rows, device + filter-mode caveats present)`);
    // 12 · apnea / AHI on real nights (PSG-Audio): scored by the page's own code, audio never published
    const ap = await pg.evaluate(() => { const c = document.querySelector('#d-apnea'); return c && { chart: !!c.querySelector('#c-apnea'), rows: c.querySelectorAll('table tr').length,
      same: /same code as an upload/.test(c.innerText), off: /Audio stays off this site/.test(c.innerText), live: !document.querySelector('#dToc a[data-jump="d-apnea"]').classList.contains('pending') } });
    check(ap && ap.chart && ap.rows > 8 && ap.same && ap.off && ap.live, `apnea validation section rendered (${ap ? ap.rows : 0} rows, PSG-Audio, page's own scoring)`);
    // 9 · Google HeAR vs this platform's models (research only): rendered from discover.json['hear'] when present
    const hz = await pg.evaluate(() => { const c = document.querySelector('#d-hear'); return { has: !!(window.__DISC && window.__DISC.hear), c: c && { rows: c.querySelectorAll('tbody tr').length,
      research: /does not run in this page/.test(c.innerText), ci: /\(-?\d\.\d+ to -?\d\.\d+\)/.test(c.innerText) } } });
    check(!hz.has || (hz.c && hz.c.rows >= 1 && hz.c.research && hz.c.ci), hz.has ? `HeAR section rendered (${hz.c ? hz.c.rows : 0} comparisons, CIs shown, research-only note)` : 'HeAR section absent (no discover.json[hear])');
    // 16 · age signal: data-driven, held-out, never claims longevity
    const ag = await pg.evaluate(() => { const c = document.querySelector('#d-age'); return c && { clock: !!c.querySelector('#c-ageclock'), hr: !!c.querySelector('#c-agehr'),
      rows: c.querySelectorAll('table tr').length, honest: /longevity is not measured/.test(c.innerText), pmid: /PMID 34433816/.test(c.innerText) } });
    check(ag && ag.clock && ag.hr && ag.rows > 5 && ag.honest && ag.pmid, `age-signal section rendered (${ag ? ag.rows : 0} rows, longevity caveat ${ag && ag.honest}, refs ${ag && ag.pmid})`);
    await (await pg.$('#d-age')).screenshot({ path: path.join(OUT, 'discover-age.png') });

    // Validation: a physician-readable report per detector, every estimate with a 95 % CI
    await pg.goto(url('#validation')); await pg.waitForSelector('#v-murmur', { timeout: 30000 }); await pg.waitForTimeout(600);
    const va = await pg.evaluate(() => { const cards = [...document.querySelectorAll('#view .card[id^="v-"]')];
      return { n: cards.length, ids: cards.map(c => c.id), ci: cards.filter(c => /95 % CI/.test(c.innerText)).length,
        sections: cards.filter(c => !c.id.startsWith('v-ml')).every(c => /Clinical question/.test(c.innerText) && /Compared against/.test(c.innerText) && /What this means at the bedside/.test(c.innerText) && /Limits/.test(c.innerText)),
        dev: /development data/.test(document.querySelector('#v-resp_spr')?.innerText || ''), ml: !!document.querySelector('#v-ml_murmur') && /Fairness audit/.test(document.body.innerText),
        charts: document.querySelectorAll('#view canvas').length } });
    check(va.n >= 6 && va.ci === va.n && va.sections && va.dev && va.ml && va.charts >= 3, `validation page: ${va.n} reports (${va.ids.join(', ')}), all with 95 % CIs, clinician sections, development data labelled, ML + fairness`);
    await pg.screenshot({ path: path.join(OUT, 'validation.png'), fullPage: true });

    // Longevity: gathered on its own page, with no longevity estimate anywhere
    await pg.goto(url('#longevity')); await pg.waitForSelector('#d-age', { timeout: 30000 }); await pg.waitForTimeout(500);
    const lo = await pg.evaluate(() => ({ none: /Nothing on this platform estimates longevity/.test(document.body.innerText), icc: /ICC = /.test(document.body.innerText),
      refs: /PMID 26598376/.test(document.body.innerText) && /PMID 34433816/.test(document.body.innerText), charts: !!document.querySelector('#c-ageclock') }));
    check(lo.none && lo.icc && lo.refs && lo.charts, 'longevity page: markers with measured reliability, cited evidence, age clock, no longevity estimate');
    const lx = await pg.evaluate(() => ({ age: document.querySelector('#lg-icbhiAge') ? document.querySelector('#lg-icbhiAge').innerText : '', hrv: !!document.querySelector('#c-lgHrv'),
      rows: [...document.querySelectorAll('td b')].map(b => b.textContent), pm: /PMID 31151958/.test(document.body.innerText) && /PMID 2506967/.test(document.body.innerText) }));
    check(/ICBHI/.test(lx.age) && /(no )?age signal/.test(lx.age) && lx.hrv && lx.rows.includes('Wheeze') && lx.pm,
      'longevity extended: ICBHI age-clock replication, HRV-by-age chart, wheeze and breathing-rate evidence with PMIDs');
    check(await pg.evaluate(() => { const g = document.querySelector('#lgSystems'); return !!g && g.querySelectorAll('.card').length === 3 && /Heart/.test(g.innerText) && /Lungs/.test(g.innerText) && /Sleep/.test(g.innerText) && /no signal/.test(g.innerText) }),
      'longevity systems overview: heart, lungs and sleep, each marker with its validation status');
    const hd = await pg.evaluate(() => { const R = VAL.reports.find(r => r.id === 'heard'), c = document.querySelector('#lgHeard'), q = c && Chart.getChart(c); return { n: q ? q.data.labels.length : 0, ok: !!q && q.data.datasets[1].data.every(d => R.extra.some(e => e.value === d.x)), txt: /No recording exists from this survey/.test(document.querySelector('#lg-heard').innerText), old: /no population study|No population study/.test(document.body.innerText) } });
    check(hd.n === 5 && hd.ok && hd.txt && !hd.old, `longevity: ${hd.n} physician-heard findings against survival (NHANES III), values = the validation report, limit stated`);
    await pg.screenshot({ path: path.join(OUT, 'longevity.png'), fullPage: true });

    // Analyze a new recording: the browser must reproduce Python's probabilities, then run end to end on real audio
    await pg.goto(url('#analyze')); await pg.waitForSelector('#anGo', { timeout: 30000 });
    const par = await pg.evaluate(() => { let worst = 0, n = 0; for (const m of MODELS.models) for (const v of m.parity) { const p = modelProba(m, v.x); p.forEach((q, k) => { worst = Math.max(worst, Math.abs(q - v.p[k])) }); n++ }
      return { worst, n, on: MODELS.models.filter(m => m.gate.deploy).map(m => m.id), off: MODELS.models.filter(m => !m.gate.deploy).map(m => m.id) } });
    check(par.n >= 40 && par.worst < 1e-6, `models in the browser reproduce scikit-learn on ${par.n} held-out vectors (max |Δp| ${par.worst.toExponential(1)}); on: ${par.on.join(', ')}; off (failed validation): ${par.off.join(', ')}`);
    const tmp = path.join(OUT, 'tmp'); fs.mkdirSync(tmp, { recursive: true });
    const realClip = (pick) => { const I = JSON.parse(fs.readFileSync(path.join(ROOT, 'web', 'data', 'index.json'))); const p = I.patients.find(pick);
      const s = p.sites.find(x => x.audible) || p.sites.find(x => x.record !== 'Normal') || p.sites[0]; const [file, name] = s.file.split('#');
      const b = JSON.parse(fs.readFileSync(path.join(ROOT, 'web', file)))[name]; const f = path.join(tmp, name); fs.writeFileSync(f, Buffer.from(b, 'base64'));
      return { f, loc: s.loc, age: p.age ?? 6, id: p.pid } };
    const heartClip = realClip(p => p.src === 'circor' && p.murmur === 'Present' && p.audible);
    await pg.setInputFiles('#anFile', heartClip.f); await pg.selectOption('#anType', 'heart'); await pg.selectOption('#anSite', heartClip.loc); await pg.fill('#anAge', String(heartClip.age));
    await pg.click('#anGo'); await pg.waitForFunction(() => window.__analyze && window.__analyze.results.length && document.querySelector('#ar-0'), null, { timeout: 60000 });
    const hr = await pg.evaluate(() => ({ r: window.__analyze.results, txt: document.querySelector('#anOut').innerText }));
    check(hr.r[0].p && Math.abs(hr.r[0].p[0] + hr.r[0].p[1] - 1) < 1e-9 && /not a diagnosis/.test(hr.txt) && /held-out/.test(hr.txt), `heart clip CirCor ${heartClip.id} @${heartClip.loc}: murmur probability ${Math.round(100 * hr.r[0].p[1])} % with held-out accuracy and a not-a-diagnosis notice`);
    const cn = await pg.evaluate(() => { let mx = 0; CNN.parity.forEach(v => { mx = Math.max(mx, Math.abs(cnnWindow(CNN, Float32Array.from(v.z), 0) - v.p)) });
      return { mx, p: window.__analyze.cnn && window.__analyze.cnn.p, card: !!document.querySelector('#cnnBlock'), prev: /Previous murmur model/.test(document.querySelector('#anOut').innerText) } });
    check(cn.mx < 1e-5 && cn.p > 0 && cn.p < 1 && cn.card && cn.prev, `murmur spectrogram network on Analyze: page = PyTorch (max |Δp| ${cn.mx.toExponential(1)}), probability ${Math.round(100 * cn.p)} %, previous model kept for comparison`);
    const br = await pg.evaluate(async () => { const s = () => document.querySelector('#lgBriefBody').innerText; const a = s(); const sel = document.querySelector('#lgBriefLv'); sel.value = 'detailed'; sel.dispatchEvent(new Event('change')); return { a, b: s() } });
    check(/Heart rate \d+ bpm/.test(br.a) && /Next steps/.test(br.a) && br.b.length > br.a.length && /No risk score or biological age/.test(br.b), 'longevity brief on Analyze: short and detailed versions, findings tied to next steps, no risk score');
    await pg.waitForFunction(() => window.__anReady, null, { timeout: 30000 }); await pg.waitForTimeout(400);
    await pg.screenshot({ path: path.join(OUT, 'analyze-heart.png'), fullPage: true });
    const lungClip = realClip(p => p.src === 'sprsound' && p.sites.some(s => s.record === 'DAS'));
    await pg.setInputFiles('#anFile', lungClip.f); await pg.selectOption('#anType', 'lung'); await pg.fill('#anAge', String(lungClip.age));
    await pg.click('#anGo'); await pg.waitForFunction(id => window.__analyze && window.__analyze.type === 'lung' && window.__analyze.done && document.querySelector('#ar-0'), null, { timeout: 60000 });
    const lr = await pg.evaluate(() => ({ r: window.__analyze.results, txt: document.querySelector('#anOut').innerText }));
    // lung sounds by name: one row per sound that passed its pre-set rule in this age group, each with its measured accuracy
    const nm = await pg.evaluate(() => { const c = document.querySelector('#namedCard'), F = window.__analyze.named.snd || []; return { rows: c ? c.querySelectorAll('tbody tr[data-app]').length : 0, n: F.length, names: F.map(f => f.name), ok: F.every(f => SOUNDS.show.children[f.id].reported && f.flag === (f.p >= f.level)), auc: c ? (c.innerText.match(/AUC 0\.\d+/g) || []).length : 0 } });
    check(nm.n >= 1 && nm.rows === nm.n && nm.ok && nm.auc >= nm.n, `sounds by name on a child's recording: ${nm.names.join(', ')}, each with its accuracy`);
    // stridor did not pass its test: it is named as such with its accuracy, never flagged, and a held-out child with stridor can be opened in one click
    await pg.click('#exStridor'); await pg.waitForFunction(() => window.__example && window.__example.snd === 'stridor' && window.__analyze && window.__analyze.done && /stridor/.test(document.querySelector('#anExample').innerText), null, { timeout: 60000 });
    const sd = await pg.evaluate(() => { const r = document.querySelector('#namedCard tr[data-ear="stridor"]'), p = patients.find(q => q.id === window.__example.id), m = MODELS.models.find(q => q.id === 'lung_sound'); return { txt: r ? r.innerText.replace(/\s+/g, ' ') : '', link: r && (r.querySelector('a') || {}).hash, held: m.testPids.includes(p.name.split('-').slice(1).join('-')), flagged: window.__analyze.named.snd.some(f => f.id === 'stridor') } });
    check(sd.held && !sd.flagged && /by your ear/.test(sd.txt) && /AUC 0\.\d+/.test(sd.txt) && /flagged as wheeze or rhonchi/.test(sd.txt) && sd.link === '#map-children-p1-stridor', `stridor example: left to the ear with its accuracy, not flagged (${sd.txt.slice(0, 60)}…)`);
    // experimental (failed-validation) models run only framed by their failure, and only inside their training ages
    const exp = await pg.evaluate(() => MODELS.models.filter(m => !m.gate.deploy && m.override && m.override.on).map(m => m.id));
    const ran = lr.r.filter(x => x.p).map(x => x.id), blocked = lr.r.filter(x => x.ageBlocked).map(x => x.id);
    const boxes = await pg.evaluate(() => document.querySelectorAll('#anOut .expModel').length);
    check(lungClip.age < 12 && ran.includes('lung_pattern_child') && blocked.includes('lung_pattern_adult') && !ran.includes('lung_pattern_adult')
      && boxes === 1 && /Do not use this as a diagnosis/.test(lr.txt) && /outside the ages this model was trained on/.test(lr.txt),
      `lung clip SPRSound ${lungClip.id} (${lungClip.age} y): ran ${ran.join(', ')}; refused by age: ${blocked.join(', ')}; experimental framed by its failure`);
    // the same recording declared as an adult: the children's model must now be refused and the adults' model run
    await pg.fill('#anAge', '40'); await pg.click('#anGo');
    await pg.waitForFunction(() => window.__analyze && window.__analyze.age === 40 && window.__analyze.done && document.querySelector('#ar-0'), null, { timeout: 60000 });
    const ad = await pg.evaluate(() => window.__analyze.results);
    check(ad.find(x => x.id === 'lung_pattern_child').ageBlocked && ad.find(x => x.id === 'lung_pattern_adult').p,
      'same clip at age 40: children\'s pattern model refused by age, adults\' model ran (experimental)');
    await pg.waitForFunction(() => window.__analyze && window.__analyze.done && window.__analyze.age === 40, null, { timeout: 60000 }).catch(() => {});
    const rA = await pg.evaluate(() => rrOf(new Float32Array(SR * 15).map((_, i) => Math.sin(i / 3) * Math.max(0, Math.sin(2 * Math.PI * i / SR / 4)) * .2), 40, 33)), rC = await pg.evaluate(() => rrOf(new Float32Array(SR * 15), 8, 33));
    check(BREATH_TXT.test(rA.note) && rC.v === null && /not validated under 18/.test(rC.note), `breathing rate: adult ${rA.txt} (${rA.v == null ? 'withheld with its reason' : 'breath network'}), child never presented as valid`);
    await pg.fill('#anAge', String(lungClip.age)); await pg.click('#anGo');
    await pg.waitForFunction(a => window.__analyze && window.__analyze.age === a && window.__analyze.done && document.querySelector('#ar-0'), lungClip.age, { timeout: 60000 });
    // ICBHI-trained models: per-cycle sound probabilities, illness models only if they passed their gate, a clinical summary
    await pg.waitForFunction(() => document.querySelector('#icbhiCard') && document.querySelector('#icNote').textContent.length > 50, null, { timeout: 30000 });
    const ic = await pg.evaluate(() => { const S = ICBHI.models.find(m => m.id === 'icbhi_sound'); let mx = 0;
      S.parity.forEach(v => modelProba(S, v.x).forEach((q, k) => { mx = Math.max(mx, Math.abs(q - v.p[k])) }));
      return { mx, n: window.__analyze.icbhi.nCycles, ill: window.__analyze.icbhi.ill, gates: Object.fromEntries(ICBHI.models.filter(m => m.unit === 'recording').map(m => [m.id, m.gate.deploy])),
               note: document.querySelector('#icNote').textContent, chart: !!document.querySelector('#c-icCyc'), txt: document.querySelector('#icbhiCard').innerText } });
    const rh = await pg.evaluate(() => [reliableHr({ hr: 72, cleanFrac: 0.8 }), reliableHr({ hr: 72, cleanFrac: 0.79 }), reliableHr({ hr: null, cleanFrac: 1 }), reliableHr(null)]);
    check(rh[0] === 72 && rh.slice(1).every(v => v === null), 'heart rate is withheld when fewer than 80 % of the beat intervals are regular');
    check(ic.mx < 1e-6 && ic.n > 0 && ic.chart && ic.ill.every(r => r.run === (r.inAge && ic.gates[r.id]) && (r.p != null) === r.run)
      && /not a diagnosis/.test(ic.note) && /Bohadana 2014/.test(ic.txt) && (Object.values(ic.gates).some(Boolean) || /failed validation — not run/.test(ic.txt)),
      `ICBHI models on the upload: ${ic.n} breath cycles scored, page = scikit-learn (max |Δp| ${ic.mx.toExponential(1)}); illness models follow their gate (${Object.entries(ic.gates).map(([k, v]) => k + (v ? ' on' : ' off')).join(', ')}); clinical summary written`);
    await pg.waitForFunction(() => window.__anReady, null, { timeout: 30000 }); await pg.waitForTimeout(400);
    await pg.screenshot({ path: path.join(OUT, 'analyze-lung.png'), fullPage: true });
    await (await pg.$('#icbhiCard')).screenshot({ path: path.join(OUT, 'analyze-icbhi.png') });
    // batch analysis + local validation: 20 real CirCor valve recordings with a labels file (10 murmur, 10 without)
    {
      const I = JSON.parse(fs.readFileSync(path.join(ROOT, 'web', 'data', 'index.json'))); const pos = [], neg = [];
      for (const p of I.patients.filter(p => p.src === 'circor')) for (const st of p.sites) {
        if (st.record === 'Murmur' && pos.length < 10) pos.push({ p, st }); else if (st.record === 'Normal' && p.murmur === 'Absent' && neg.length < 10) neg.push({ p, st }) }
      const files = [], csv = ['file,label,type,age'];
      for (const { p, st } of [...pos, ...neg]) { const [file, name] = st.file.split('#'); const f = path.join(tmp, 'b_' + name);
        fs.writeFileSync(f, Buffer.from(JSON.parse(fs.readFileSync(path.join(ROOT, 'web', file)))[name], 'base64')); files.push(f);
        csv.push(`${'b_' + name},${st.record === 'Murmur' ? 'murmur' : 'no murmur'},heart,${p.age ?? 6}`) }
      const lab = path.join(tmp, 'labels.csv'); fs.writeFileSync(lab, csv.join('\n'));
      await pg.goto(url('#batch')); await pg.waitForSelector('#bFiles');
      await pg.setInputFiles('#bFiles', files); await pg.setInputFiles('#bLabels', lab); await pg.click('#bGo');
      await pg.waitForFunction(() => window.__batch && window.__batch.done, null, { timeout: 180000 });
      const b = await pg.evaluate(() => ({ q: window.__batch.questions, txt: document.querySelector('#bOut').innerText, csv: batchCsv().split('\n').length, sum: document.querySelector('#bSum').textContent }));
      const mq = b.q.find(q => q.id === 'murmur');
      check(b.q.length === 2 && b.q.some(q => q.id === 'murmur-prev') && mq && mq.enough && mq.P === 10 && mq.N === 10 && /Of 100 recordings with a murmur, it flags about/.test(b.txt) && /LR\+/.test(b.txt)
        && /before listening/.test(b.txt) && /Compared with/.test(b.txt) && /Counted per recording/.test(b.txt) && b.csv === 21 && /not a diagnosis/.test(b.sum),
        `batch: 20 labelled CirCor recordings analysed; murmur accuracy measured (10 with / 10 without) and put into words; CSV has ${b.csv - 1} rows`);
      await pg.screenshot({ path: path.join(OUT, 'batch.png'), fullPage: true });
      await pg.setInputFiles('#bFiles', files.slice(0, 4)); await pg.evaluate(() => { window.__batch = null }); await pg.click('#bGo');
      await pg.waitForFunction(() => window.__batch && window.__batch.done, null, { timeout: 120000 });
      const s2 = await pg.evaluate(() => document.querySelector('#bOut').innerText);
      check(/Too few cases to measure/.test(s2) && !/Of 100 recordings with a murmur/.test(s2), 'batch with too few labelled cases shows no percentages and says why');
      // change over time: the four valves of one CirCor child labelled as four dated visits of one patient
      const one = I.patients.find(p => p.src === 'circor' && p.sites.length === 4 && p.ageBand === 'Child'); const vf = [], vcsv = ['file,label,type,age,patient,date'];
      one.sites.forEach((st, i) => { const [file, name] = st.file.split('#'); const f = path.join(tmp, 'v_' + name); fs.writeFileSync(f, Buffer.from(JSON.parse(fs.readFileSync(path.join(ROOT, 'web', file)))[name], 'base64')); vf.push(f);
        vcsv.push(`v_${name},${st.record === 'Murmur' ? 'murmur' : 'no murmur'},heart,${one.age ?? 6},P1,2026-0${i + 1}-15`) });
      const vl = path.join(tmp, 'visits.csv'); fs.writeFileSync(vl, vcsv.join('\n'));
      await pg.setInputFiles('#bFiles', vf); await pg.setInputFiles('#bLabels', vl); await pg.evaluate(() => { window.__batch = null }); await pg.click('#bGo');
      await pg.waitForFunction(() => window.__batch && window.__batch.done, null, { timeout: 120000 });
      const tr = await pg.evaluate(() => ({ n: window.__batch.trends, chart: !!document.querySelector('#bTrendC'), txt: document.querySelector('#bTrend') ? document.querySelector('#bTrend').innerText : '' }));
      check(tr.n === 1 && tr.chart && /Heart rate/.test(tr.txt) && /(within|larger than) measurement noise/.test(tr.txt), `batch change over time: 1 patient, 4 dated recordings, each change judged against measurement noise`);
    }
    // datasets page: ICBHI listed with its licence and the no-audio rule
    await pg.goto(url('#datasets')); await pg.waitForFunction(() => /ICBHI 2017 Respiratory Sound Database \(Rocha/.test(document.body.innerText), null, { timeout: 15000 });
    check(await pg.evaluate(() => /no ICBHI audio is published on this site/.test(document.body.innerText) && /1361-6579\/ab03ea/.test(document.body.innerText)), 'datasets page lists ICBHI with its licence, DOI and the no-audio rule');
    await pg.goto(url('#analyze')); await pg.waitForSelector('#anFile');

    // Home: the 30-second story, every number from the data
    await pg.goto(url('#home')); await pg.waitForSelector('.hero', { timeout: 30000 }); await pg.waitForTimeout(500);
    const ho = await pg.evaluate(() => ({ tracks: document.querySelectorAll('.track').length, rows: document.querySelectorAll('#view table tbody tr').length,
      failed: /failed — experimental/.test(document.body.innerText), validated: /validated/.test(document.body.innerText), pats: +document.querySelector('.kpi b').textContent }));
    check(ho.tracks === 4 && ho.rows >= 7 && ho.failed && ho.validated && ho.pats === await pg.evaluate(() => __app.patients.length),
      `home: 4 clinical tracks, trust table of ${ho.rows} capabilities (validated and failed both shown), live patient count`);
    // every lung sound by name on Home, stridor included: how it sounds, its test result, the children who have it (filtered list) and a real recording (map)
    const homeSnd = await pg.evaluate(() => { const T = document.querySelector('#homeSounds'), r = T && T.querySelector('[data-snd="stridor"]'), a = r ? [...r.querySelectorAll('a')] : []; return { n: T ? T.querySelectorAll('tbody tr').length : 0, txt: r ? r.innerText.replace(/\s+/g, ' ') : '', links: a.map(x => x.getAttribute('href')), truth: patients.filter(p => (p.sites || []).some(s => (s.events || []).some(e => e.type === 'Stridor'))).length } });
    await pg.goto(url('#patients-stridor')); await pg.waitForFunction(() => document.querySelector('#fSnd') && document.querySelector('#fSnd').value === 'stridor', null, { timeout: 20000 }).catch(() => {});
    const sndList = await pg.evaluate(() => [...document.querySelectorAll('tr.click')].map(r => /stridor/i.test(r.innerText)));
    await pg.selectOption('#fSnd', ''); const nAll = await pg.evaluate(() => document.querySelectorAll('tr.click').length);
    await pg.goto(url('#map-children-p1-stridor')); await pg.waitForFunction(() => window.__atlas && window.__atlas.clip === 'p1_stridor', null, { timeout: 20000 }).catch(() => {});
    const sndMap = await pg.evaluate(() => window.__atlas && window.__atlas.view === 'children' && window.__atlas.layer === 'stridor');
    check(homeSnd.n === 7 && /Tested, did not pass/.test(homeSnd.txt) && homeSnd.txt.includes(homeSnd.truth + ' children') && homeSnd.links.join() === '#patients-stridor,#map-children-p1-stridor' && sndList.length === homeSnd.truth && sndList.every(Boolean) && nAll > 400 && sndMap, `stridor on Home: test result, ${homeSnd.truth} children in the filtered list, and a recording on the body map`);
    await pg.goto(url('#home')); await pg.waitForSelector('.hero', { timeout: 30000 });
    // Home strip: one recording, drawn once even if the page is drawn twice; marks = the stored labels; grid = a true time scale
    await pg.evaluate(() => { window.__homeReady = false; renderHome(); renderHome() }); await pg.waitForFunction(() => window.__homeReady, null, { timeout: 30000 }); await pg.waitForTimeout(600);
    const strip = await pg.evaluate(() => { const S = homePick(), W = homeWS.getWrapper(), cmp = S.p.detail.pairs[S.x.loc].cmp, dur = homeWS.getDuration();
      const t = [...W.querySelectorAll('[title^="detector: "],[title^="physician: "]')].map(e => e.title.split(':')[0]);
      return { strips: document.querySelectorAll('#hsPlot > div').length, det: t.filter(x => x === 'detector').length, phy: t.filter(x => x === 'physician').length,
        wantDet: cmp.filter(e => e.ours !== 'Normal').length, wantPhy: cmp.filter(e => e.expert !== 'Normal').length, name: S.p.id, loc: S.x.loc,
        said: document.querySelector('.read .fig').textContent, row: `${S.row.agree} of ${S.row.n}`, box: parseFloat(W.querySelector('.ecg').style.backgroundSize), want: 0.2 * Math.max(150, document.querySelector('#hsPlot').clientWidth / dur) } });
    check(strip.strips === 1 && strip.det === strip.wantDet && strip.phy === strip.wantPhy && strip.said === strip.row && Math.abs(strip.box - strip.want) < 0.5,
      `home strip: drawn once, ${strip.det} detector and ${strip.phy} physician marks as stored, "${strip.said}", one large box = 0.2 s`);
    await pg.screenshot({ path: path.join(OUT, 'home.png'), fullPage: true });
    await pg.click('#hsOpen'); await pg.waitForFunction(() => document.querySelector('.siteBtn[aria-pressed="true"]'), null, { timeout: 30000 });
    const op = await pg.evaluate(() => document.querySelector('.siteBtn[aria-pressed="true"]').dataset.loc);
    check(op === strip.loc, `home strip: "Open this patient" opens on the same recording (${op})`);

    // Tooltips: terms explain themselves on hover, from one glossary
    await pg.goto(url('#validation')); await pg.waitForSelector('#v-murmur', { timeout: 30000 }); await pg.waitForTimeout(400);
    const tp = await pg.evaluate(() => ({ n: document.querySelectorAll('#view .tip').length, keys: [...new Set([...document.querySelectorAll('#view .tip')].map(t => t.dataset.k))] }));
    await pg.hover('#view .tip[data-k="lrn"]'); await pg.waitForTimeout(250);
    const box = await pg.evaluate(() => { const b = document.querySelector('#tipbox'); return { on: b.classList.contains('on'), txt: b.innerText } });
    check(tp.n >= 25 && tp.keys.includes('sens') && tp.keys.includes('auc') && box.on && /odds/.test(box.txt), `tooltips: ${tp.n} terms tagged on the validation page (${tp.keys.length} distinct); hovering LR− explains it`);
    await pg.screenshot({ path: path.join(OUT, 'tooltip.png') });
    await pg.goto(url('#glossary')); await pg.waitForSelector('#glList');
    const gl = await pg.evaluate(() => { const n = document.querySelectorAll('.glrow').length; const q = document.querySelector('#glQ'); q.value = 'hypopnea'; q.dispatchEvent(new Event('input'));
      return { n, shown: [...document.querySelectorAll('.glrow')].filter(r => r.style.display !== 'none').length } });
    check(gl.n >= 60 && gl.shown >= 1 && gl.shown < gl.n, `glossary page: ${gl.n} terms, filter narrows to ${gl.shown}`);

    // one-click example on a held-out patient, the expert label shown beside the model
    await pg.goto(url('#analyze')); await pg.waitForSelector('#exHeart'); await pg.click('#exHeart');
    await pg.waitForFunction(() => window.__example && window.__analyze && window.__analyze.type === 'heart' && document.querySelector('#ar-0'), null, { timeout: 60000 });
    const ex = await pg.evaluate(() => ({ ex: window.__example, p: window.__analyze.results[0].p, held: /held out/.test(document.querySelector('#anExample').innerText) }));
    check(ex.held && ex.ex.truth === 'Murmur' && ex.p, `held-out example ${ex.ex.id}: expert says Murmur, model says ${Math.round(100 * ex.p[1])} % murmur`);
    const an = await pg.evaluate(() => ({ out: document.querySelector('#anOut').innerText, card: document.querySelector('#m-heart_murmur').innerText, shown: hrvGate().pass && hrvGate().bands.includes(hrvBandOf(window.__analyze.age)), band: hrvBandOf(window.__analyze.age), vs: !!MODELS.models[0].vsPrevious }));
    check((an.shown ? /RMSSD \d|too few clean beats/.test(an.out) : (/not shown — /.test(an.out) && !/RMSSD \d/.test(an.out))) && (!an.vs || /Previous version/.test(an.card)),
      `analyze: HRV line follows its validation (${an.band}: ${an.shown ? 'value from the learned beat finder' : 'no number, reason given'}); murmur card ${an.vs ? 'compares with the previous version on the same patients' : 'has no previous version'}`);
    await pg.waitForFunction(() => window.__anReady, null, { timeout: 30000 }); await pg.waitForTimeout(300);
    await pg.screenshot({ path: path.join(OUT, 'analyze-example.png'), fullPage: true });

    // body map: opens on the asked place, plays a real recording; the examination table lists every step; expert labels are words, not codes
    await pg.goto(url('#map-children-p3')); await pg.waitForFunction(() => window.__atlasReady >= 1, null, { timeout: 60000 }).catch(() => {});
    const mp = await pg.evaluate(() => { const P = Atlas.data.views.children.places.p3, t = document.querySelector('#view').innerText; return { ok: window.__atlasReady >= 1 && window.__atlas.place === 'p3' && t.includes(P.under) && t.includes(P.name), n: document.querySelectorAll('.bm-spot').length, reach: /Is one place enough/.test(t) } });
    check(mp.ok && mp.n >= 4 && mp.reach, `body map: right back of a child opens with anatomy, counts and a playing recording (${mp.n} places)`);
    await pg.screenshot({ path: path.join(OUT, 'map.png'), fullPage: true });
    await pg.goto(url('#validation')); await pg.waitForFunction(() => window.__exam, null, { timeout: 20000 }).catch(() => {});
    const xm = await pg.evaluate(() => ({ n: window.__exam || 0, rows: document.querySelectorAll('#examCard tbody tr').length, failed: document.querySelectorAll('#examCard .bm-st.failed').length, ear: document.querySelectorAll('#examCard .bm-st.ear').length }));
    check(xm.n >= 18 && xm.rows === xm.n && xm.failed >= 1 && xm.ear >= 3, `examination table: ${xm.n} steps, ${xm.ear} left to the ear, ${xm.failed} tested and failed`);
    const lp = await pg.evaluate(() => { const p = __app.patients.find(q => q.source === 'kauh' || q.src === 'kauh'); return p && p.id }); await pg.goto(url('#patient-' + lp)); await pg.waitForFunction(() => document.querySelector('#view .kv') && /Expert label/.test(document.querySelector('#view').innerText), null, { timeout: 30000 }).catch(() => {});
    const wd = await pg.evaluate(() => document.querySelector('#view').innerText); check(lp && wd.length > 500 && !/\b(CAS|DAS)\b/.test(wd) && !/I:E ratio 1|I:E 1:/.test(wd), 'patient page: expert labels in words, no I:E ratio');

    // no invented people: recording sites come from the datasets, with live counts
    await pg.goto(url('#doctors')); await pg.waitForTimeout(500);
    const rs = await pg.evaluate(() => ({ dr: /\bDr\.|555-01/.test(document.body.innerText), cards: document.querySelectorAll('#view .card').length,
      sum: [...document.querySelectorAll('#view .kpi b')].filter((_, i) => i % 3 === 0).reduce((a, b) => a + +b.textContent, 0), n: __app.patients.length,
      stamp: /data built \d{4}-\d\d-\d\d/.test(document.querySelector('#dataStamp').textContent), foot: /open datasets/.test(document.querySelector('#footer').textContent) }));
    check(!rs.dr && rs.cards >= 3 && rs.sum === rs.n, `recording sites: ${rs.cards} institutions, ${rs.sum}/${rs.n} patients, no invented doctors`);
    check(rs.stamp && rs.foot, 'live data stamp and generated footer shown');
    await pg.screenshot({ path: path.join(OUT, 'sites.png'), fullPage: true });
  } catch (e) { check(false, e.message) }
  // phone: the menu button opens all pages; no page scrolls sideways
  await pg.setViewportSize({ width: 390, height: 800 }); await pg.goto(url('#validation')); await pg.waitForSelector('#v-murmur', { timeout: 30000 }); await pg.waitForTimeout(400);
  const ph0 = await pg.evaluate(() => ({ hidden: getComputedStyle(document.querySelector('#mainnav')).display === 'none', wide: document.documentElement.scrollWidth > window.innerWidth + 1 }));
  await pg.click('#navToggle'); await pg.waitForTimeout(150);
  const ph1 = await pg.evaluate(() => ({ links: [...document.querySelectorAll('#mainnav a')].filter(a => a.getBoundingClientRect().width > 0).length, exp: document.querySelector('#navToggle').getAttribute('aria-expanded') }));
  check(ph0.hidden && !ph0.wide && ph1.links >= 10 && ph1.exp === 'true', `phone: menu closed by default, opens ${ph1.links} pages; validation page fits the screen width`);
  await pg.setViewportSize({ width: 1360, height: 1000 });
  check(errors.length === 0, 'no page errors' + (errors.length ? ': ' + errors.join(' | ') : ''));
  await close();
})();
