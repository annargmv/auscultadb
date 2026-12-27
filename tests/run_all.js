// Runs every suite, two browsers at a time (each suite has its own port), and prints one line per suite plus every failure.
//   npm run test:all
const { spawn } = require('child_process'); const path = require('path'); const fs = require('fs'); const ROOT = path.resolve(__dirname, '..');
const PY = fs.existsSync(path.join(ROOT, '.venv/bin/python')) ? path.join(ROOT, '.venv/bin/python') : 'python3';
const run = (name, cmds) => () => new Promise(async res => { const t = Date.now(); let out = '', code = 0;
  for (const [c, ...a] of cmds) code = code || await new Promise(r => { const p = spawn(c, a, { cwd: ROOT }); p.stdout.on('data', d => out += d); p.stderr.on('data', d => out += d); p.on('close', r) });
  const ok = (out.match(/^ok /gm) || []).length, bad = out.split('\n').filter(l => /^FAIL/.test(l));
  console.log(`${code || bad.length ? 'FAIL' : 'pass'}  ${name}: ${ok} checks, ${bad.length} failed, ${Math.round((Date.now() - t) / 1000)} s`); bad.forEach(l => console.log('      ' + l)); if (code && !bad.length) console.log(out.split('\n').slice(-6).join('\n')); res(!code && !bad.length) });
(async () => {
  const quick = [run('data rules', [[PY, 'tests/data_rules.py']]), run('dictation rules', [[PY, 'tests/dictation_rules.py']])];
  const audio = run('synthetic test audio', [[PY, 'tests/make_test_audio.py']]);
  let ok = (await Promise.all(quick.map(f => f()))).every(Boolean); ok = await audio() && ok;
  const Q = [run('full app', [['node', 'tests/e2e.js']]), run('lite app', [['node', 'tests/lite.js']]), run('3D chest maps', [['node', 'tests/body3d.js']]), run('clinical brief', [['node', 'tests/lean.js']]), run('apnea scoring', [['node', 'tests/upload_ahi.js']]), run('CORSA calibration', [['node', 'tests/corsa_calib.js']])];
  await Promise.all([0, 1].map(async () => { while (Q.length) ok = await Q.shift()() && ok }));
  process.exit(ok ? 0 : 1);
})();
