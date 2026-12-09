// The murmur network on local WAV files — the app's own code (lite/engine.js = the full app's cnnMurmur), run in headless
// Chromium, so the number is the one the pages would show. One JSON line per file: {file, p, threshold, flag}.
//   node pipeline/murmur_score.js heart1.wav [heart2.wav …]
const { open } = require('../tests/helpers'); const fs = require('fs'); const path = require('path');
(async () => {
  const files = process.argv.slice(2).map(f => path.resolve(f));
  if (!files.length) { console.error('usage: node pipeline/murmur_score.js FILE.wav …'); process.exit(2) }
  const { page: pg, url, close } = await open({ port: 8796, root: path.join(__dirname, '..', 'lite') });
  await pg.route('**/__wav/**', r => {
    const f = files[+r.request().url().split('/__wav/')[1]];
    f && fs.existsSync(f) ? r.fulfill({ status: 200, contentType: 'audio/wav', body: fs.readFileSync(f) }) : r.fulfill({ status: 404 });
  });
  try {
    await pg.goto(url('#home')); await pg.waitForFunction(() => window.__lite, null, { timeout: 30000 });
    for (let i = 0; i < files.length; i++) {
      const r = await pg.evaluate(async u => {
        await ensureModels('heart'); const x = normalisePeak(parseWav(await (await fetch(u)).arrayBuffer())); const m = cnnMurmur(x);
        return m ? { p: +m.p.toFixed(5), threshold: CNN.threshold, flag: m.p >= CNN.threshold } : { p: null, error: 'recording too short for the network' };
      }, `/__wav/${i}`);
      console.log(JSON.stringify({ file: files[i], ...r }));
    }
  } finally { await close() }
})();
