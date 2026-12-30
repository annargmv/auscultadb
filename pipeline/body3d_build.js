// 3D upper body for the chest maps: BodyParts3D meshes (whole-body MRI of a male volunteer; missing details
// completed by medical illustrators from textbooks and atlases, see the paper below) -> web/data/body3d.json. Nothing here is modelled by hand: the parts are cut, reduced and stored,
// and every listening place is computed from the ribs, clavicles, shoulder blades and vertebrae of the same body.
//
//   node pipeline/body3d_build.js          reads raw/bodyparts3d/stl (downloads what is missing), ~1 min
//
// Source: BodyParts3D 3.0, (c) The Database Center for Life Science, CC BY-SA 2.1 Japan; STL copy at a pinned commit.
// The licence passes to web/data/body3d.json, which carries it inside the file.
const fs = require('fs'), path = require('path'), crypto = require('crypto');
const { MeshoptSimplifier: MS } = require('meshoptimizer');
const ROOT = path.resolve(__dirname, '..'), DIR = path.join(ROOT, 'raw/bodyparts3d/stl');
const COMMIT = '2c83c698788cff57f6317bddcf712e7acfbea7d8';
const URL_ = id => `https://raw.githubusercontent.com/Kevin-Mattheus-Moerman/bodyparts3d/${COMMIT}/assets/BodyParts3D_data/stl/${id}.stl`;

// ---- parts (FMA identifiers of the source; names as in its parts list) ----
const RIB = { R: ['FMA7857', 'FMA7882', 'FMA7909', 'FMA7957', 'FMA8066', 'FMA8175', 'FMA8229', 'FMA8283', 'FMA8364', 'FMA8445', 'FMA8531', 'FMA8533'],
  L: ['FMA7987', 'FMA8012', 'FMA8039', 'FMA8148', 'FMA8093', 'FMA8202', 'FMA8256', 'FMA8310', 'FMA8391', 'FMA8472', 'FMA8532', 'FMA8534'] };
const CART = { R: ['FMA7875', 'FMA7886', 'FMA7913', 'FMA7976', 'FMA8070', 'FMA8194', 'FMA8248'], L: ['FMA8005', 'FMA8031', 'FMA8058', 'FMA8167', 'FMA8112', 'FMA8221', 'FMA8275'] };
const T = ['FMA9165', 'FMA9187', 'FMA9209', 'FMA9248', 'FMA9922', 'FMA9945', 'FMA9968', 'FMA9991', 'FMA10014', 'FMA10037', 'FMA10059', 'FMA10081'];
const C = ['FMA12521', 'FMA12522', 'FMA12523', 'FMA12524', 'FMA12525'], L = ['FMA13072', 'FMA13073', 'FMA13074'];
const DISK = ['FMA10458', 'FMA13495', 'FMA13500', 'FMA13501', 'FMA13502', 'FMA13503', 'FMA13504', 'FMA13505', 'FMA13506', 'FMA13507', 'FMA13508', 'FMA13509'];
const LOBE = { RUL: ['FMA7333', 'right upper lobe'], RML: ['FMA7383', 'right middle lobe'], RLL: ['FMA7337', 'right lower lobe'], LUL: ['FMA7370', 'left upper lobe'], LLL: ['FMA7371', 'left lower lobe'] };
const SCAP = { R: 'FMA13395', L: 'FMA13396' }, CLAV = { R: 'FMA13322', L: 'FMA13323' }, HUM = { R: 'FMA23130', L: 'FMA23131' };
const Z0 = 990, ZARM = 1240;             // cut heights (mm above the soles): below the 10th rib space at the side; below the armpit
// name, ids, triangles to keep, clip(x,y,z) = keep this side
const armCut = (x, y) => Math.min(Math.abs(x) - 162, ((Math.abs(x) - 162) * 0.5 - (y - ZARM)) / Math.hypot(0.5, 1));   // > 0 = remove: beside the chest wall (162 mm from the midline) and below a plane across the upper arm
const PARTS = [
  ['skin', ['FMA7163'], 26000], ['ribs', [...RIB.R, ...RIB.L], 17000], ['cartilage', [...CART.R, ...CART.L, 'BP24', 'BP28'], 3600], ['sternum', ['FMA7486', 'FMA7487', 'FMA7488'], 1400],
  ['girdle', [SCAP.R, SCAP.L, CLAV.R, CLAV.L, HUM.R, HUM.L], 6000], ['spine', [...C, ...T, ...L, ...DISK], 11000],
  ...Object.entries(LOBE).map(([k, v]) => [k, [v[0]], 3400]),
  ['heart', ['FMA7274'], 7000], ['aorta', ['FMA3736', 'FMA3768', 'FMA3784'], 1600], ['cava', ['FMA4720', 'FMA10951'], 700], ['airway', ['FMA7394', 'FMA7409'], 5200],
  ['TV', ['FMA7234'], 700], ['PV', ['FMA7246'], 700], ['MV', ['FMA7235'], 700]];

async function get(id) {
  const f = path.join(DIR, id + '.stl'); if (fs.existsSync(f)) return fs.readFileSync(f);
  const r = await fetch(URL_(id)); if (!r.ok) throw new Error(id + ' ' + r.status); const b = Buffer.from(await r.arrayBuffer()); fs.mkdirSync(DIR, { recursive: true }); fs.writeFileSync(f, b); return b;
}
// binary STL -> welded mesh in page axes: X = the body's left, Y = up, Z = front (mm)
function parse(b) {
  const n = b.readUInt32LE(80), pos = [], idx = new Uint32Array(n * 3), map = new Map(); let k = 0;
  for (let t = 0; t < n; t++) for (let v = 0; v < 3; v++) { const o = 84 + t * 50 + 12 + v * 12, x = b.readFloatLE(o), y = b.readFloatLE(o + 4), z = b.readFloatLE(o + 8);
    const key = Math.round(x * 100) + ',' + Math.round(y * 100) + ',' + Math.round(z * 100); let i = map.get(key); if (i === undefined) { i = pos.length / 3; map.set(key, i); pos.push(x, z, -y) } idx[k++] = i }
  return clean({ pos: new Float32Array(pos), idx });
}
const clean = m => { const o = []; for (let i = 0; i < m.idx.length; i += 3) { const [a, b, c] = [m.idx[i], m.idx[i + 1], m.idx[i + 2]]; if (a !== b && b !== c && a !== c) o.push(a, b, c) } return { pos: m.pos, idx: Uint32Array.from(o) } };
const join = ms => { let nv = 0, ni = 0; ms.forEach(m => { nv += m.pos.length; ni += m.idx.length }); const pos = new Float32Array(nv), idx = new Uint32Array(ni); let v = 0, i = 0; for (const m of ms) { pos.set(m.pos, v); for (let k = 0; k < m.idx.length; k++) idx[i + k] = m.idx[k] + v / 3; v += m.pos.length; i += m.idx.length } return { pos, idx } };
// cut with f(x,y,z) > 0 = keep; triangles across the edge are split so the cut is straight
function cut(m, f) {
  const n = m.pos.length / 3, d = new Float32Array(n), pos = Array.from(m.pos), out = [], mid = new Map(); for (let i = 0; i < n; i++) d[i] = f(m.pos[3 * i], m.pos[3 * i + 1], m.pos[3 * i + 2]);
  const E = (a, b) => { const k = a < b ? a * 4294967 + b : b * 4294967 + a; let e = mid.get(k); if (e === undefined) { const t = d[a] / (d[a] - d[b]); e = pos.length / 3; for (let c = 0; c < 3; c++) pos.push(m.pos[3 * a + c] + t * (m.pos[3 * b + c] - m.pos[3 * a + c])); mid.set(k, e) } return e };
  for (let i = 0; i < m.idx.length; i += 3) { const v = [m.idx[i], m.idx[i + 1], m.idx[i + 2]], s = v.map(q => d[q] > 0), c = s.filter(Boolean).length; if (c === 3) out.push(...v); else if (c === 1) { const k = s.indexOf(true), a = v[k], b = v[(k + 1) % 3], e = v[(k + 2) % 3]; out.push(a, E(a, b), E(a, e)) } else if (c === 2) { const k = s.indexOf(false), a = v[k], b = v[(k + 1) % 3], e = v[(k + 2) % 3], p = E(b, a), q = E(e, a); out.push(b, e, q, b, q, p) } }
  return { pos: Float32Array.from(pos), idx: Uint32Array.from(out) };
}
// separate connected pieces, largest first
function pieces(m) {
  const n = m.pos.length / 3, p = new Uint32Array(n).map((_, i) => i), find = a => { while (p[a] !== a) { p[a] = p[p[a]]; a = p[a] } return a };
  for (let i = 0; i < m.idx.length; i += 3) { const a = find(m.idx[i]), b = find(m.idx[i + 1]); if (a !== b) p[a] = b; const c = find(m.idx[i + 2]), e = find(m.idx[i]); if (c !== e) p[c] = e }
  const g = new Map(); for (let i = 0; i < m.idx.length; i += 3) { const r = find(m.idx[i]); if (!g.has(r)) g.set(r, []); g.get(r).push(m.idx[i], m.idx[i + 1], m.idx[i + 2]) }
  return [...g.values()].sort((a, b) => b.length - a.length).map(idx => ({ pos: m.pos, idx: Uint32Array.from(idx) }));
}
const used = m => { const seen = new Uint8Array(m.pos.length / 3); for (const i of m.idx) seen[i] = 1; return seen };
const bbox = m => { const lo = [1e9, 1e9, 1e9], hi = [-1e9, -1e9, -1e9]; for (const i of m.idx) for (let c = 0; c < 3; c++) { const v = m.pos[3 * i + c]; if (v < lo[c]) lo[c] = v; if (v > hi[c]) hi[c] = v } return { lo, hi } };
// a few rounds of Taubin smoothing: removes the stair steps of the scan without shrinking the part
function smooth(m, rounds) {
  const n = m.pos.length / 3, acc = new Float32Array(n * 3), cnt = new Uint16Array(n), edge = new Map(); let p = Float32Array.from(m.pos);
  const border = new Uint8Array(n); for (let i = 0; i < m.idx.length; i += 3) for (let e = 0; e < 3; e++) { const a = m.idx[i + e], b = m.idx[i + (e + 1) % 3], k = a < b ? a * 4294967 + b : b * 4294967 + a; edge.set(k, (edge.get(k) || 0) + 1) }
  for (const [k, c] of edge) if (c === 1) { border[Math.floor(k / 4294967)] = 1; border[k % 4294967] = 1 }
  for (let r = 0; r < rounds; r++) for (const lam of [0.5, -0.53]) { acc.fill(0); cnt.fill(0); for (let i = 0; i < m.idx.length; i += 3) for (let e = 0; e < 3; e++) { const a = m.idx[i + e], b = m.idx[i + (e + 1) % 3]; for (let c = 0; c < 3; c++) { acc[3 * a + c] += p[3 * b + c]; acc[3 * b + c] += p[3 * a + c] } cnt[a]++; cnt[b]++ }
    const q = Float32Array.from(p); for (let i = 0; i < n; i++) if (cnt[i] && !border[i]) for (let c = 0; c < 3; c++) q[3 * i + c] = p[3 * i + c] + lam * (acc[3 * i + c] / cnt[i] - p[3 * i + c]); p = q }
  return { pos: p, idx: m.idx };
}
function normals(m) { const N = new Float32Array(m.pos.length), P = m.pos; for (let i = 0; i < m.idx.length; i += 3) { const [a, b, c] = [3 * m.idx[i], 3 * m.idx[i + 1], 3 * m.idx[i + 2]], u = [0, 1, 2].map(k => P[b + k] - P[a + k]), v = [0, 1, 2].map(k => P[c + k] - P[a + k]), n = [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]]; for (const q of [a, b, c]) for (let k = 0; k < 3; k++) N[q + k] += n[k] }
  for (let i = 0; i < N.length; i += 3) { const l = Math.hypot(N[i], N[i + 1], N[i + 2]) || 1; N[i] /= l; N[i + 1] /= l; N[i + 2] /= l } return N }
// The source skin is one sheet with an outer side and an inner side that follows every muscle, and it has gaps where a muscle
// touches it. Outer envelope: distance to the scanned skin on a 2.5-mm grid; "outside" = reached from the edge of the grid without
// coming closer than GAP to the skin; the body surface = the points at distance GAP from that outside region (closes gaps < 2 x GAP).
// The grid ends at the lower cut, so the open lower end is not an entrance. The arms rest against the chest in the scan: they are cut
// off inside the solid, and at the sides the chest wall follows the rib cage at the thickness measured there on the source (28 mm).
function envelope(m, armCut, cage, h = 2.5, GAP = 9, WALL = 28) {
  const b = bbox(m), pad = GAP + 4 * h, lo = b.lo.map((v, i) => i === 1 ? v : v - pad), n = b.hi.map((v, i) => Math.ceil((v + pad - lo[i]) / h) + 1), [nx, ny, nz] = n, N = nx * ny * nz, INF = 1e9, at = (x, y, z) => x + nx * (y + ny * z);
  const edt = f => { const run = (len, get, set) => { const v = new Int32Array(len), z = new Float32Array(len + 1), g = new Float32Array(len); for (let i = 0; i < len; i++) g[i] = get(i); let k = 0; v[0] = 0; z[0] = -INF; z[1] = INF;
      for (let q = 1; q < len; q++) { let s; do { const r = v[k]; s = (g[q] + q * q - g[r] - r * r) / (2 * q - 2 * r) } while (s <= z[k] && --k > -1); k++; v[k] = q; z[k] = s; z[k + 1] = INF }
      k = 0; for (let q = 0; q < len; q++) { while (z[k + 1] < q) k++; set(q, (q - v[k]) ** 2 + g[v[k]]) } };
    for (let z = 0; z < nz; z++) for (let y = 0; y < ny; y++) { const o = at(0, y, z); run(nx, i => f[o + i], (i, v) => { f[o + i] = v }) }
    for (let z = 0; z < nz; z++) for (let x = 0; x < nx; x++) { const o = at(x, 0, z); run(ny, i => f[o + i * nx], (i, v) => { f[o + i * nx] = v }) }
    for (let y = 0; y < ny; y++) for (let x = 0; x < nx; x++) { const o = at(x, y, 0), st = nx * ny; run(nz, i => f[o + i * st], (i, v) => { f[o + i * st] = v }) } return f };
  const F = new Float32Array(N).fill(1e7), P = m.pos; for (let i = 0; i < m.idx.length; i += 3) { const [a, c, e] = [m.idx[i], m.idx[i + 1], m.idx[i + 2]]; for (const [u, v, w] of [[1, 0, 0], [0, 1, 0], [0, 0, 1], [1 / 3, 1 / 3, 1 / 3], [.5, .5, 0], [.5, 0, .5], [0, .5, .5]]) { const q = [0, 1, 2].map(k => Math.round((P[3 * a + k] * u + P[3 * c + k] * v + P[3 * e + k] * w - lo[k]) / h)); F[at(...q)] = 0 } }
  edt(F); const g2 = (GAP / h) ** 2, G = new Float32Array(N).fill(1e7), st = [0]; G[0] = 0;
  while (st.length) { const i = st.pop(), x = i % nx, y = Math.floor(i / nx) % ny, z = Math.floor(i / nx / ny); for (const [j, ok] of [[i - 1, x > 0], [i + 1, x < nx - 1], [i - nx, y > 0], [i + nx, y < ny - 1], [i - nx * ny, z > 0], [i + nx * ny, z < nz - 1]]) if (ok && G[j] && F[j] > g2) { G[j] = 0; st.push(j) } }
  edt(G); for (let i = 0; i < N; i++) G[i] = Math.sqrt(G[i]) * h - GAP;     // > 0 inside the body
  const Q = new Float32Array(N).fill(1e7), W = cage.pos; for (let i = 0; i < W.length; i += 3) { const q = [0, 1, 2].map(k => Math.round((W[i + k] - lo[k]) / h)); if (q.every((v, k) => v >= 0 && v < n[k])) Q[at(...q)] = 0 } edt(Q);
  for (let i = 0; i < N; i++) { const x = Math.abs(lo[0] + h * (i % nx)), y = lo[1] + h * (Math.floor(i / nx) % ny); G[i] = Math.min(G[i], -armCut(x, y), Math.max(WALL + 1.2 * Math.max(0, 140 - x) + Math.max(0, 1050 - y) - Math.sqrt(Q[i]) * h, (y - ZARM) * 0.9 - (x - 162) * 0.45)) }
  // naive surface nets on the zero level
  const id = new Int32Array(N).fill(-1), pos = [], idx = [], off = [[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0], [0, 0, 1], [1, 0, 1], [0, 1, 1], [1, 1, 1]], ed = [[0, 1], [2, 3], [4, 5], [6, 7], [0, 2], [1, 3], [4, 6], [5, 7], [0, 4], [1, 5], [2, 6], [3, 7]];
  for (let z = 0; z < nz - 1; z++) for (let y = 0; y < ny - 1; y++) for (let x = 0; x < nx - 1; x++) { const c = off.map(o => G[at(x + o[0], y + o[1], z + o[2])]); let k = 0; const s = [0, 0, 0]; for (const [a, e] of ed) if ((c[a] > 0) !== (c[e] > 0)) { const t = c[a] / (c[a] - c[e]); k++; for (let d = 0; d < 3; d++) s[d] += off[a][d] + t * (off[e][d] - off[a][d]) } if (k) { id[at(x, y, z)] = pos.length / 3; pos.push(lo[0] + h * (x + s[0] / k), lo[1] + h * (y + s[1] / k), lo[2] + h * (z + s[2] / k)) } }
  for (let z = 1; z < nz - 1; z++) for (let y = 1; y < ny - 1; y++) for (let x = 1; x < nx - 1; x++) { const a = G[at(x, y, z)] > 0; for (const [dx, dy, dz, q] of [[1, 0, 0, [[0, -1, -1], [0, 0, -1], [0, 0, 0], [0, -1, 0]]], [0, 1, 0, [[-1, 0, -1], [-1, 0, 0], [0, 0, 0], [0, 0, -1]]], [0, 0, 1, [[-1, -1, 0], [0, -1, 0], [0, 0, 0], [-1, 0, 0]]]]) { const e = G[at(x + dx, y + dy, z + dz)] > 0; if (a === e) continue; const v = q.map(o => id[at(x + o[0], y + o[1], z + o[2])]); if (a) idx.push(v[0], v[1], v[2], v[0], v[2], v[3]); else idx.push(v[0], v[2], v[1], v[0], v[3], v[2]) } }
  let vol = 0; for (let i = 0; i < N; i++) if (G[i] > 0) vol++; console.log('envelope grid', n.join('x'), 'body volume', (vol * h ** 3 / 1e6).toFixed(1), 'litres');
  return { pos: Float32Array.from(pos), idx: Uint32Array.from(idx) };
}
// first hit of a ray with a mesh (Moeller-Trumbore), both faces
function ray(m, o, d, far = 1e9) { let best = null; const P = m.pos; for (let i = 0; i < m.idx.length; i += 3) { const a = 3 * m.idx[i], b = 3 * m.idx[i + 1], c = 3 * m.idx[i + 2], e1 = [P[b] - P[a], P[b + 1] - P[a + 1], P[b + 2] - P[a + 2]], e2 = [P[c] - P[a], P[c + 1] - P[a + 1], P[c + 2] - P[a + 2]];
  const h = [d[1] * e2[2] - d[2] * e2[1], d[2] * e2[0] - d[0] * e2[2], d[0] * e2[1] - d[1] * e2[0]], det = e1[0] * h[0] + e1[1] * h[1] + e1[2] * h[2]; if (Math.abs(det) < 1e-9) continue; const s = [o[0] - P[a], o[1] - P[a + 1], o[2] - P[a + 2]], u = (s[0] * h[0] + s[1] * h[1] + s[2] * h[2]) / det; if (u < 0 || u > 1) continue;
  const q = [s[1] * e1[2] - s[2] * e1[1], s[2] * e1[0] - s[0] * e1[2], s[0] * e1[1] - s[1] * e1[0]], v = (d[0] * q[0] + d[1] * q[1] + d[2] * q[2]) / det; if (v < 0 || u + v > 1) continue; const t = (e2[0] * q[0] + e2[1] * q[1] + e2[2] * q[2]) / det; if (t > 1e-3 && t < far && (!best || t < best.t)) best = { t, p: [0, 1, 2].map(k => o[k] + t * d[k]), i } } return best }

(async () => {
  const t0 = Date.now(); await MS.ready; const raw = {}, files = {}, ids = [...new Set(PARTS.flatMap(p => p[1]))];
  await Promise.all(ids.map(async id => { const b = await get(id); files[id] = { bytes: b.length, sha256: crypto.createHash('sha256').update(b).digest('hex') }; raw[id] = parse(b) }));
  console.log(ids.length, 'parts read', ((Date.now() - t0) / 1000).toFixed(0) + ' s');
  const sk = pieces(raw.FMA7163); 
  raw.FMA7163 = envelope(cut(sk[0], (x, y) => y - (Z0 - 60)), armCut, join([...RIB.L, ...RIB.R].map(id => raw[id])));
  const mesh = {}, meta = {};
  for (const [name, list, target] of PARTS) {
    let m = join(list.map(id => raw[id]));
    m = cut(m, (x, y) => y - Z0); if (name === 'girdle') m = cut(m, (x, y) => -armCut(x, y) - 2);
    if (name === 'skin') { m = pieces(m)[0]; m = smooth(m, 6) } else m = smooth(m, 4);
    mesh[name] = m; const N = normals(m), want = target * 3; let [idx, err] = MS.simplify(m.idx, m.pos, 3, Math.min(want, m.idx.length), 0.05, ['LockBorder']);
    if (idx.length > want * 1.15) [idx, err] = MS.simplify(m.idx, m.pos, 3, want, 0.05);
    const map = new Map(), pos = [], nor = [], out = []; for (const i of idx) { let j = map.get(i); if (j === undefined) { j = map.size; map.set(i, j); pos.push(m.pos[3 * i], m.pos[3 * i + 1], m.pos[3 * i + 2]); nor.push(N[3 * i], N[3 * i + 1], N[3 * i + 2]) } out.push(j) }
    if (map.size > 65535) throw new Error(name + ' too many vertices'); meta[name] = { pos, nor, idx: out }; console.log(name.padEnd(9), String(m.idx.length / 3).padStart(7), '->', idx.length / 3, 'triangles, error', (err * MS.getScale(m.pos, 3)).toFixed(2), 'mm');
  }

  // ---- landmarks and listening places (mm, page axes) ----
  const S = mesh.skin, sgn = { L: 1, R: -1 };
  const band = (list, test) => { let lo = 1e9, hi = -1e9; for (const id of list) { const P = raw[id].pos; for (let i = 0; i < P.length; i += 3) if (test(P[i], P[i + 1], P[i + 2])) { if (P[i + 1] < lo) lo = P[i + 1]; if (P[i + 1] > hi) hi = P[i + 1] } } return lo > hi ? null : { lo, hi } };
  // middle of the space under rib n where test() holds: between the lower edge of rib n and the upper edge of rib n + 1
  const space = (side, n, test) => { const r = k => band([RIB[side][k - 1], CART[side][k - 1]].filter(Boolean), test), a = r(n), b = r(n + 1); if (!a || !b) throw new Error(`no space ${side}${n}`); return (a.lo + b.hi) / 2 };
  const clav = s => { const b = bbox(raw[CLAV[s]]); return (b.lo[0] + b.hi[0]) / 2 }, sternEdge = s => { const b = bbox(raw.FMA7487); return s === 'L' ? b.hi[0] : b.lo[0] };
  const front = (side, n, x) => { const y = space(side, n, (X, Y, Z) => Math.abs(X - x) < 4 && Z > 90); return onSkin([x, y, 400], [0, 0, -1]) };
  const cage = raw.FMA8093; // fifth ribs give the middle of the chest between front and back
  const midZ = (bbox(cage).lo[2] + bbox(cage).hi[2]) / 2;
  const sideAt = (side, n, z) => { const y = space(side, n, (X, Y, Z) => Math.abs(Z - z) < 4 && X * sgn[side] > 60); return onSkin([sgn[side] * 60, y, z], [sgn[side], 0, 0]) };
  const back = (x, y) => onSkin([x, y, -200], [0, 0, 1]);
  const NS = normals(S);
  function onSkin(o, d) { const h = ray(S, o, d); if (!h) throw new Error('no skin at ' + o); const n = [0, 1, 2].map(k => (NS[3 * S.idx[h.i] + k] + NS[3 * S.idx[h.i + 1] + k] + NS[3 * S.idx[h.i + 2] + k]) / 3), l = Math.hypot(...n); return { p: h.p, n: n.map(v => v / l) } }
  const scap = {}; for (const s of ['L', 'R']) { const P = raw[SCAP[s]].pos; let low = 1e9, lx = 0; for (let i = 0; i < P.length; i += 3) if (P[i + 1] < low) { low = P[i + 1]; lx = P[i] } let med = 1e9; for (let i = 0; i < P.length; i += 3) med = Math.min(med, Math.abs(P[i])); scap[s] = { low, lx, med } }
  const spin = n => { const b = bbox(raw[T[n - 1]]); return (b.lo[1] + b.hi[1]) / 2 };
  console.log('scapula', scap, 'mid-clavicular', clav('L').toFixed(0), clav('R').toFixed(0), 'sternal edge', sternEdge('L').toFixed(0), sternEdge('R').toFixed(0), 'mid-axillary z', midZ.toFixed(0));
  const par = s => sternEdge(s) + sgn[s] * 8, place = {};
  place.AV = front('R', 2, par('R')); place.PV = front('L', 2, par('L')); place.TV = front('L', 4, par('L')); place.MV = front('L', 5, clav('L'));
  for (const s of ['L', 'R']) { const k = sgn[s], inter = k * (scap[s].med + 12) / 1.6;
    place['A' + s + 'U'] = front(s, 2, clav(s)); place['A' + s + 'M'] = front(s, 4, clav(s)); place['A' + s + 'L'] = front(s, 6, clav(s) + k * 30);
    place['P' + s + 'U'] = back(inter, spin(3)); place['P' + s + 'M'] = back(inter, spin(6)); place['P' + s + 'L'] = back(scap[s].lx, scap[s].low - 35);
    place['X' + s + 'M'] = sideAt(s, 5, midZ); place['A' + s + '5'] = front(s, 5, clav(s));
    // 10th space in the mid-axillary line: rib 11 ends just behind it, so half the height of the 9th space below rib 10
    const rib = k => band([RIB[s][k - 1]], (X, Y, Z) => Math.abs(Z - midZ) < 4 && X * sgn[s] > 60), y10 = rib(10).lo - (rib(9).lo - rib(10).hi) / 2;
    place['X' + s + 'L'] = onSkin([sgn[s] * 60, y10, midZ], [sgn[s], 0, 0]); console.log('10th space, side', s, y10.toFixed(0)) }
  // which lobe lies first under each place, straight in from the skin
  const under = pl => { let best = null; for (const [k] of Object.entries(LOBE)) { const h = ray(mesh[k], pl.p, pl.n.map(v => -v), 120); if (h && (!best || h.t < best.t)) best = { k, t: h.t } } return best };
  for (const [k, v] of Object.entries(place)) { const u = under(v); v.under = u && u.k; v.depth = u && Math.round(u.t);
    if (k[0] === 'X' && !u) { const m = mesh[k[1] === 'L' ? 'LLL' : 'RLL'].pos; let low = 1e9; for (let i = 0; i < m.length; i += 3) if (Math.abs(m[i + 2] - v.p[2]) < 6 && m[i + 1] < low) low = m[i + 1]; v.edge = [k[1] === 'L' ? 'LLL' : 'RLL', Math.round(low - v.p[1])] }   // the resting lung ends this many mm above
    console.log(k, v.p.map(q => q.toFixed(0)).join(' '), '| under:', v.under, v.depth + ' mm', v.edge || '') }
  const centre = m => { const b = bbox(m); return b.lo.map((v, i) => (v + b.hi[i]) / 2) }, valve = { TV: centre(raw.FMA7234), PV: centre(raw.FMA7246), MV: centre(raw.FMA7235) };
  { const P = raw.FMA3736.pos, lo = bbox(raw.FMA3736).lo[1]; let n = 0, c = [0, 0, 0]; for (let i = 0; i < P.length; i += 3) if (P[i + 1] < lo + 6) { n++; for (let k = 0; k < 3; k++) c[k] += P[i + k] } valve.AV = c.map(v => v / n) }  // the release has no aortic valve part: the root of the ascending aorta

  // ---- store: 16-bit positions, 8-bit normals, 16-bit indices, base64 ----
  const all = Object.values(meta).flatMap(m => m.pos), lo = [0, 1, 2].map(k => { let v = 1e9; for (let i = k; i < all.length; i += 3) v = Math.min(v, all[i]); return v }), hi = [0, 1, 2].map(k => { let v = -1e9; for (let i = k; i < all.length; i += 3) v = Math.max(v, all[i]); return v });
  const mid = lo.map((v, i) => (v + hi[i]) / 2), scale = Math.max(...hi.map((v, i) => v - lo[i])) / 2 / 32767, b64 = a => Buffer.from(a.buffer, a.byteOffset, a.byteLength).toString('base64'), r1 = a => a.map((v, i) => +(v - mid[i]).toFixed(1));
  const out = { about: 'Upper body of one adult man, cut and reduced from BodyParts3D for AuscultaDB. Units: mm; X = the body\'s left, Y = up, Z = front.',
    credit: 'BodyParts3D, (c) The Database Center for Life Science, licensed under CC Attribution-Share Alike 2.1 Japan', licence: 'CC BY-SA 2.1 JP (this derived file is under the same licence)', licenceUrl: 'https://creativecommons.org/licenses/by-sa/2.1/jp/deed.en',
    source: 'https://dbarchive.biosciencedbc.jp/en/bodyparts3d/', paper: 'Mitsuhashi N et al., Nucleic Acids Res 2009;37:D782-5, doi 10.1093/nar/gkn613', changes: 'cut below the ribs and across the upper arms, outer envelope of the skin, chest wall under the arms rebuilt from the rib cage, smoothed, triangles reduced',
    scale, lobes: Object.fromEntries(Object.entries(LOBE).map(([k, v]) => [k, v[1]])), places: Object.fromEntries(Object.entries(place).map(([k, v]) => [k, { p: r1(v.p), n: v.n.map(q => +q.toFixed(3)), under: v.under, depth: v.depth, ...(v.edge && { edge: v.edge }) }])), valves: Object.fromEntries(Object.entries(valve).map(([k, v]) => [k, r1(v)])),
    parts: Object.fromEntries(Object.entries(meta).map(([k, m]) => [k, { pos: b64(Int16Array.from(m.pos.map((v, i) => Math.round((v - mid[i % 3]) / scale)))), nor: b64(Int8Array.from(m.nor.map(v => Math.round(v * 127)))), idx: b64(Uint16Array.from(m.idx)) }])) };
  const f = path.join(ROOT, 'web/data/body3d.json'); fs.writeFileSync(f, JSON.stringify(out));
  fs.writeFileSync(path.join(ROOT, 'meta/body3d_sources.json'), JSON.stringify({ source: 'BodyParts3D 3.0 (STL copy)', repository: 'https://github.com/Kevin-Mattheus-Moerman/bodyparts3d', commit: COMMIT, licence: out.licence, files }, null, 1));
  console.log('web/data/body3d.json', (fs.statSync(f).size / 1e6).toFixed(2), 'MB,', Object.values(meta).reduce((s, m) => s + m.idx.length / 3, 0), 'triangles', ((Date.now() - t0) / 1000).toFixed(0) + ' s');
})().catch(e => { console.error(e); process.exit(1) });
