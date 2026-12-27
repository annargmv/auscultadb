// Waveform outlines and beat / breath / wheeze marks of the ten batch recordings → lite/data/strips.json, so the Home strip and the
// batch list draw at once. Computed by the lite page's own code (decodeToSR, annotate) on the playback copies in headless Chromium;
// `named` = lung sounds by name (train_sounds.py), the murmur in words (heart_character.py) and `rr` = breathing rate of the adult lung recordings (breath network), added to their results when the page loads;
// the patient page still computes its marks live, and tests/lite.js checks that both agree.
//   node pipeline/lite_strips.js        (after lite_build.py; rerun after any engine change)
const fs = require('fs'); const path = require('path'); const { open, ROOT } = require('../tests/helpers');
(async () => {
  const { page, url, close } = await open({ port: 8791, root: path.join(ROOT, 'lite') });
  try {
    await page.goto(url('#data')); await page.waitForFunction(() => window.__lite, null, { timeout: 30000 });
    const out = await page.evaluate(async () => {
      const R = {}, r3 = v => Math.round(v * 1000) / 1000;
      for (const c of BR.cases) {
        const blob = await caseBlob(c), { x } = await decodeToSR(blob, 60), N = 260, w = x.length / N, pk = [];
        for (let k = 0; k < N; k++) { let m = 0; for (let i = Math.floor(k * w); i < Math.min(x.length, Math.floor((k + 1) * w)); i++) m = Math.max(m, Math.abs(x[i])); pk.push(m) }
        const mx = Math.max(...pk) || 1, a = await annotate(c, blob), b = c.kind === 'lung' && c.adult ? breathRate(breathNet(x)) : null;
        R[c.id] = { dur: r3(x.length / SR), peaks: pk.map(v => Math.round(100 * v / mx) / 100), marks: a.M.map(m => [m.layer, r3(m.t0), r3(m.t1), m.text || '']), ...(c.kind === 'lung' ? { named: soundOuts(soundFindings(soundNet(x), !!c.adult), !!c.adult).map(o => ({ ...o, level: r3(o.level) })) } : { named: (await measure(x, 'heart', c.adult ? 'adult' : c.ageBand || 'Child')).outs.filter(o => /^Murmur (character|timing)/.test(o.skill)) }), ...(b ? { rr: { rate: r3(b.rate), agree: r3(b.agree), reported: b.reported } } : {}) };
      }
      return R });
    fs.writeFileSync(path.join(ROOT, 'lite', 'data', 'strips.json'), JSON.stringify(out));
    console.log(Object.entries(out).map(([k, v]) => `${k}: ${v.dur} s, ${v.marks.length} marks`).join('\n'));
  } finally { await close() }
})();
