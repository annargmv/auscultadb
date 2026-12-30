"""Lung-sound network: names five added sounds instead of two — fine crackles, coarse crackles, wheeze, rhonchi, stridor —
   and says when in the recording they are → web/data/sounds.json, results → meta/sounds_validation.json.

Data (spectrograms with the page's own cnnSpec, 64 bins × 10 ms: node pipeline/sound_spec.js, node pipeline/hf_spec.js)
  * SPRSound (CC BY 4.0): 6,567 recordings of children, every breath event named by paediatric physicians (Normal, Fine Crackle, Coarse Crackle,
    Wheeze, Rhonchi, Stridor, Wheeze+Crackle).
  * HF_Lung_V1 (CC BY 4.0): 9,765 recordings of adults, wheeze / rhonchi / stridor / crackles marked in time. Its crackles are not split into fine
    and coarse, so there the two names are left out of the training loss.
  * External, never trained on: KAUH (CC BY 4.0, 112 adults, one label per recording, diaphragm mode, the site's MP3 copies — the publisher's download
    page refuses automated access) and the adults of ICBHI 2017 (research licence, analysed only).

Rules fixed BEFORE the first training run
  1. Held-out patients: the 344 children the current sound model was tested on (models.json, testPids) and the HF_Lung authors' test days.
     Recordings without a patient number are only trained on. Everything else is the training part.
  2. One recipe, no tuning, no epoch selection: the breath network's architecture with six outputs (crackles, fine, coarse, wheeze, rhonchi, stridor),
     16 epochs of 6,000 recordings, half children, half adults, half of the draws balanced over the sounds, AdamW, one-cycle rate up to 4e-3.
  3. Score of a recording = 95th percentile of the 40-ms probabilities. Flag level per sound and age group = 90 % specificity on out-of-fold
     predictions of the training part (4 folds by patient / recording day).
  4. A sound is REPORTED in an age group if, on the held-out patients: ≥ 10 patients (days in HF_Lung) have it, AUC ≥ 0.80 and the lower end of
     its patient-bootstrap interval ≥ 0.70. With fewer than 10, the out-of-fold result on the training part is used and named as such.
  5. For adults it is called CONFIRMED ELSEWHERE only if AUC ≥ 0.70 in both external sets (crackles; wheeze and rhonchi together, because neither set
     separates them). Otherwise the page says "held up only in the hospital it was trained on".
  6. Names within a family are used only if they can be told apart on held-out expert events: fine vs coarse crackles, wheeze vs rhonchi:
     AUC ≥ 0.75, lower end ≥ 0.65. Otherwise the page says "crackles" or "wheeze or rhonchi".
  7. The current sound model is compared on the same recordings (crackles; continuous sounds); the network replaces it for an age group and family
     only if the AUC gain has a patient-bootstrap interval above 0 (children: held-out SPRSound; adults: KAUH, external to both).

  .venv/bin/python pipeline/train_sounds.py prep     # normalised spectrograms and labels → build/snd/*.npy (~1 min)
  .venv/bin/python pipeline/train_sounds.py train    # 4 folds and the final network, one thread each, side by side
  .venv/bin/python pipeline/train_sounds.py test
  .venv/bin/python pipeline/train_sounds.py stridor  # only: under which names stridor is flagged (also the last step of 'test')
"""
import json, sys, time, datetime, glob, base64
import numpy as np, torch, torch.nn as nn
from scipy import stats
from paths import ROOT, META, WEB_DATA
from train_breath import norm, fold, boot, auc, NB, HOP
D = ROOT / 'build' / 'snd'; SEED, CH, DIL, EPOCHS, PER, B, NT = 20261228, 48, (1, 2, 4, 8, 16, 32), 16, 6000, 48, 375
OUT = ['crackles', 'fine', 'coarse', 'wheeze', 'rhonchi', 'stridor']
SPR = {'Fine Crackle': (0, 1), 'Coarse Crackle': (0, 2), 'Wheeze+Crackle': (0, 3), 'Wheeze': (3,), 'Rhonchi': (4,), 'Stridor': (5,)}; HF = {'D': (0,), 'Wheeze': (3,), 'Rhonchi': (4,), 'Stridor': (5,)}


class Net(nn.Module):
    def __init__(s):
        super().__init__(); cb = lambda i, o, k, st=1, di=1: nn.Sequential(nn.Conv1d(i, o, k, st, di * (k // 2), di), nn.BatchNorm1d(o))
        s.head = nn.ModuleList([cb(NB, CH, 5, 2), cb(CH, CH, 5, 2)]); s.body = nn.ModuleList([cb(CH, CH, 3, 1, d) for d in DIL]); s.fc = nn.Conv1d(CH, len(OUT), 1); s.drop = nn.Dropout(.15)

    def forward(s, x):
        for l in s.head: x = torch.relu(l(x))
        for l in s.body: x = x + s.drop(torch.relu(l(x)))
        return s.fc(x)


def prep():
    """rows.json, Z.npy (float16, n × 1500 × 64), Y.npy (labels), M.npy (1 = counts in the loss)."""
    src = [('spr', f) for f in sorted(glob.glob(str(D / 'spr_*.jsonl')))] + [('hf', f) for f in sorted(glob.glob(str(ROOT / 'build' / 'hf_breath' / 'index_*.jsonl')))]
    held = set(next(m for m in json.load(open(WEB_DATA / 'models.json'))['models'] if m['id'] == 'lung_sound')['testPids']); rows = []
    for ds, f in src:
        for l in open(f):
            r = json.loads(l); ev = r.pop('ev', None) or r.pop('lab', [])
            if ds == 'spr' and (r['rec'] == 'Poor Quality' or not ev): continue
            g = f"spr:{r['key']}" if ds == 'spr' else f"hf:{r['day']}"
            part = 'test' if (r['key'] in held if ds == 'spr' else r['set'] == 'test') else 'train'
            rows.append({'ds': ds, 'g': g, 'part': part, 'name': r.get('name') or r['f'], 'age': r.get('age'), 'nF': r['nF'], 'offset': r['offset'], 'bin': f.replace('index_', 'spec_').replace('.jsonl', '.i16'), 'ev': ev, 'sound': r.get('sound'), 'mode': r.get('mode'), 'loc': r.get('loc')})
    n = len(rows); Z = np.lib.format.open_memmap(D / 'Z.npy', 'w+', np.float16, (n, 1500, NB)); Y = np.zeros((n, len(OUT), NT), np.uint8); M = np.zeros_like(Y); t = .016 + HOP * np.arange(NT); mm = {}
    for i, r in enumerate(rows):
        F = mm.setdefault(r['bin'], np.memmap(r['bin'], dtype='<i2', mode='r').reshape(-1, NB)); k = min(1500, r['nF']); Z[i, :k] = norm(F[r['offset']:r['offset'] + r['nF']] / 1000.)[:k]; M[i][:, t < k * .01] = 1
        for e in r['ev']:
            m = (t >= e[1]) & (t < e[2]); ids = (SPR if r['ds'] == 'spr' else HF).get(e[0], ())
            for c in ids: Y[i, c, m] = 1
            if e[0] in ('D', 'Wheeze+Crackle'): M[i, 1:3, m] = 0
        del r['bin'], r['offset']
    Z.flush(); np.save(D / 'Y.npy', Y); np.save(D / 'M.npy', M); json.dump(rows, open(D / 'rows.json', 'w')); has = {o: {} for o in OUT}
    for c, o in enumerate(OUT):
        for p in ('train', 'test'):
            for ds in ('spr', 'hf'): q = [j for j, r in enumerate(rows) if r['part'] == p and r['ds'] == ds and Y[j, c].any()]; has[o][f'{ds} {p}'] = [len(q), len({rows[j]['g'] for j in q})]
    print(n, 'recordings;  [recordings, patients or days] with each sound'); [print(' ', o, v) for o, v in has.items()]


def data(): return json.load(open(D / 'rows.json')), np.load(D / 'Z.npy', mmap_mode='r'), np.load(D / 'Y.npy', mmap_mode='r'), np.load(D / 'M.npy', mmap_mode='r')


def folds(rows):
    """fold number 0–3 of every training recording, by patient / day; groups with the rarest sounds are dealt first so that every fold gets some."""
    Y = np.load(D / 'Y.npy', mmap_mode='r'); f = np.full(len(rows), -1); rng = np.random.default_rng(SEED); G = {}
    for i, r in enumerate(rows):
        if r['part'] == 'train': G.setdefault(r['g'], []).append(i)
    key = lambda g: max((6 - k for k, c in enumerate((5, 2, 4, 1, 3, 0)) if any(Y[i, c].any() for i in G[g])), default=0)
    for ds in ('spr', 'hf'):
        gs = [g for g in sorted(G) if g.startswith(ds)]; gs = sorted(rng.permutation(gs), key=key, reverse=True)
        for j, g in enumerate(gs): f[G[g]] = j % 4
    return f


def predict(net, Z, idx):
    net.eval(); out = np.zeros((len(idx), len(OUT), NT), np.float32)
    with torch.no_grad():
        for i in range(0, len(idx), 96): out[i:i + 96] = torch.sigmoid(net(torch.from_numpy(np.asarray(Z[idx[i:i + 96]], np.float32)).transpose(1, 2))).numpy()
    return out


def fit(k):
    """k = 0–3: trained without fold k, predicts fold k; k = 4: the final network, trained on the whole training part, predicts the held-out patients."""
    torch.set_num_threads(1); torch.manual_seed(SEED + k); rng = np.random.default_rng(SEED + k); rows, Z, Y, M = data(); f = folds(rows); tr = np.where((f >= 0) & (f != k))[0]; has = np.array([Y[i].any(1) for i in tr]); ds = np.array([rows[i]['ds'] for i in tr]); w = np.zeros(len(tr))
    for d in ('spr', 'hf'):
        q = ds == d; w[q] += .25 / q.sum(); kinds = [has[:, c] & q for c in ((1, 2, 3, 4, 5) if d == 'spr' else (0, 3, 4, 5))]
        for h in kinds: w[h] += .25 / len(kinds) / h.sum()
    net = Net(); opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-3); steps = PER // B; sch = torch.optim.lr_scheduler.OneCycleLR(opt, 4e-3, EPOCHS * steps); pos = torch.tensor([2., 2., 3., 3., 3., 3.])[:, None]; loss = nn.BCEWithLogitsLoss(pos_weight=pos, reduction='none'); t0 = time.time()
    for ep in range(EPOCHS):
        net.train(); tot = 0
        for i in np.array_split(rng.choice(tr, steps * B, p=w / w.sum()), steps):
            i = np.sort(i); x = torch.from_numpy(Z[i].astype(np.float32)); g = torch.from_numpy(np.cumsum(rng.normal(0, .08, (len(i), 1, NB)), 2).astype(np.float32)); x = x + g * (torch.rand(len(i), 1, 1) < .5); j = rng.integers(0, NB - 8); x[:, :, j:j + rng.integers(1, 9)] = 0
            m = torch.from_numpy(M[i].astype(np.float32)); opt.zero_grad(); l = (loss(net(x.transpose(1, 2)), torch.from_numpy(Y[i].astype(np.float32))) * m).sum() / m.sum(); l.backward(); opt.step(); sch.step(); tot += float(l)
        print(k, ep, 'loss', round(tot / steps, 4), f'{time.time() - t0:.0f}s', flush=True)
    idx = np.where(f == k)[0] if k < 4 else np.array([i for i, r in enumerate(rows) if r['part'] != 'train']); np.savez(D / f'pred_{k}.npz', idx=idx, P=predict(net, Z, idx).astype(np.float16)); torch.save(net.state_dict(), D / f'net_{k}.pt')


if __name__ == '__main__' and sys.argv[1] == 'prep': prep()
if __name__ == '__main__' and sys.argv[1] == 'fit': fit(int(sys.argv[2]))
if __name__ == '__main__' and sys.argv[1] == 'train':
    import subprocess
    P = [subprocess.Popen([sys.executable, __file__, 'fit', str(k)]) for k in (4, 0, 1)]; todo = [2, 3]
    while P or todo:
        time.sleep(3); P = [p for p in P if p.poll() is None]
        while todo and len(P) < 4: P.append(subprocess.Popen([sys.executable, __file__, 'fit', str(todo.pop(0))]))


# ---------- the test: rules 3–7 above, nothing chosen here ----------
FAM = {'cont': (3, 4)}   # wheeze and rhonchi together: the louder of the two in every 40-ms step
def score(P, nF):
    """recording scores: 95th percentile over the recorded part, six sounds + wheeze-or-rhonchi."""
    k = max(1, min(P.shape[1], int((nF * .01 - .016) / HOP) + 1)); q = np.vstack([P[:, :k], P[(3, 4), :k].max(0)[None]]).astype(np.float32); return np.percentile(q, 95, axis=1)


NAMES = [*OUT, 'cont']
def truth(Y, M, r):
    """1 / 0 / nan (the label does not say) per sound for one recording."""
    y = [float(Y[c].any()) for c in range(6)]; kinds = {e[0] for e in r['ev']}
    if r['ds'] == 'hf' or ('Wheeze+Crackle' in kinds and not kinds & {'Fine Crackle', 'Coarse Crackle'}): y[1] = y[2] = float('nan')
    return [*y, float(y[3] or y[4])]


def perf(y, s, g, level=None):
    k = ~np.isnan(y); y, s, g = y[k].astype(int), s[k], g[k]; o = {'recordings': [int(y.sum()), len(y)], 'patients': [int(len(np.unique(g[y == 1]))), int(len(np.unique(g)))]}
    if not 0 < y.sum() < len(y): return o
    o['auc'] = round(auc(y, s), 3); o['ci'] = boot(g, lambda i: auc(y[i], s[i]))
    if level is not None: f = s >= level; o['sens'] = [int((f & (y == 1)).sum()), int(y.sum())]; o['spec'] = [int((~f & (y == 0)).sum()), int((y == 0).sum())]
    return o


def test():
    rows, Z, Y, M = data(); Q = {}; out = {'what': 'Lung-sound network: fine and coarse crackles, wheeze, rhonchi, stridor', 'generated': datetime.date.today().isoformat(), 'seed': SEED, 'data': 'SPRSound and HF_Lung_V1 (both CC BY 4.0); external: KAUH (CC BY 4.0) and ICBHI 2017 adults (analysed only)', 'groups': {}, 'separable': {}, 'external': {}, 'versusCurrent': {}}
    for k in range(5): q = np.load(D / f'pred_{k}.npz'); Q.update({int(i): p for i, p in zip(q['idx'], q['P'])})
    I = np.array(sorted(Q)); S = np.array([score(Q[i], rows[i]['nF']) for i in I]); T = np.array([truth(np.asarray(Y[i]), None, rows[i]) for i in I]); g = np.array([rows[i]['g'] for i in I]); ds = np.array([rows[i]['ds'] for i in I]); te = np.array([rows[i]['part'] == 'test' for i in I]); known = np.array([rows[i]['ds'] == 'hf' or rows[i]['g'] != 'spr:0' for i in I]); lev = {}
    for grp, d in (('children', 'spr'), ('adults', 'hf')):
        G = {'unit': 'patients' if d == 'spr' else 'recording days', 'held': [int((te & (ds == d)).sum()), len(np.unique(g[te & (ds == d)]))], 'train': [int((~te & (ds == d)).sum()), len(np.unique(g[~te & (ds == d)]))], 'sounds': {}}; lev[grp] = {}
        for c, n in enumerate(NAMES):
            a = ~te & (ds == d); neg = S[a, c][T[a, c] == 0]; pos = (T[a, c] == 1).sum()
            if not pos: continue
            lv = float(np.quantile(neg, .9)); lev[grp][n] = round(lv, 4); h = te & (ds == d); H = perf(T[h, c], S[h, c], g[h], lv); a = a & known; O = perf(T[a, c], S[a, c], g[a], lv); use = 'held-out' if H['patients'][0] >= 10 else 'cross-validated'; b = H if use == 'held-out' else O
            G['sounds'][n] = {'level': round(lv, 4), 'heldOut': H, 'crossValidated': O, 'basis': use, 'reported': bool(b['patients'][0] >= 10 and b.get('auc', 0) >= .8 and b['ci'][0] >= .7)}; print(grp, n, G['sounds'][n], flush=True)
        out['groups'][grp] = G
    # 6. names within a family, held-out expert events
    t = .016 + HOP * np.arange(NT); lg = lambda p: np.log(np.clip(p, 1e-4, 1 - 1e-4) / (1 - np.clip(p, 1e-4, 1 - 1e-4)))
    for grp, d, (a, b), (na, nb), nm in (('children', 'spr', (1, 2), ('Fine Crackle', 'Coarse Crackle'), 'fine–coarse'), ('children', 'spr', (3, 4), ('Wheeze', 'Rhonchi'), 'wheeze–rhonchi'), ('adults', 'hf', (3, 4), ('Wheeze', 'Rhonchi'), 'wheeze–rhonchi')):
        E = []
        for i in I[te & (ds == d)]:
            for e in rows[i]['ev']:
                if e[0] in (na, nb):
                    m = (t >= e[1]) & (t < e[2])
                    if m.any(): p = Q[i][:, m].astype(np.float32); E.append((e[0] == nb, float((lg(p[b]) - lg(p[a])).mean()), rows[i]['g']))
        y, s, p = (np.array(v) for v in zip(*E)); y = y.astype(int); o = {'events': [int((1 - y).sum()), int(y.sum())], 'patients': [int(len(np.unique(p[y == 0]))), int(len(np.unique(p[y == 1])))], 'auc': round(auc(y, s), 3), 'ci': boot(p, lambda i: auc(y[i], s[i]))}; o['pass'] = bool(o['auc'] >= .75 and o['ci'][0] >= .65); o['named'] = [round(100 * float((s[y == 0] < 0).mean()), 1), round(100 * float((s[y == 1] >= 0).mean()), 1)]; out['separable'][f'{grp} {nm}'] = o; print(grp, nm, o)
    # where the marks fall: stretches above the flag level in flagged held-out recordings against the experts' events
    from train_breath import events
    for grp, d in (('children', 'spr'), ('adults', 'hf')):
        for c, n in enumerate(OUT):
            if n not in lev[grp]: continue
            tp = fn = ok = bad = 0; lv = lev[grp][n]; name = [k for k, v in (SPR if d == 'spr' else HF).items() if c in v]
            for j in np.where(te & (ds == d))[0]:
                r = rows[I[j]]; ref = [e for e in r['ev'] if e[0] in name]; got = events(Q[I[j]][c].astype(float), lv, .7 * lv) if S[j, c] >= lv else []; hit = [any(b > e[1] and a < e[2] for a, b in got) for e in ref]; tp += sum(hit); fn += len(ref) - sum(hit); q = [any(b > e[1] and a < e[2] for e in ref) for a, b in got]; ok += sum(q); bad += len(q) - sum(q)
            if tp + fn: out['groups'][grp]['sounds'][n]['marks'] = {'expertEvents': tp + fn, 'found': round(100 * tp / (tp + fn), 1), 'marks': ok + bad, 'right': round(100 * ok / max(1, ok + bad), 1)}; print(grp, n, out['groups'][grp]['sounds'][n]['marks'])
    # 5. external adults
    net = Net(); net.load_state_dict(torch.load(D / 'net_4.pt')); net.eval(); torch.set_num_threads(3)
    def run(F, scale):
        with torch.no_grad(): return torch.sigmoid(net(torch.from_numpy(norm(np.asarray(F, np.float64) / scale).astype(np.float32)).T[None])).numpy()[0]
    X = {'KAUH': [], 'ICBHI adults': []}; kn = []; bw = {}; L8 = int(8 / HOP)   # bw: the 8 s to play in the body map (pipeline/atlas_build.py)
    for f in sorted(glob.glob(str(D / 'kauh_*.jsonl'))):
        F = np.memmap(f.replace('.jsonl', '.i16'), dtype='<i2', mode='r').reshape(-1, NB)
        for l in open(f):
            r = json.loads(l)
            if r['mode'] == 'D' and r['age'] >= 18: w = r['sound'].split(); P = run(F[r['offset']:r['offset'] + r['nF']], 1000.); X['KAUH'].append((r['key'], float(any(v in ('C', 'Crep') for v in w)), float('W' in w), *score(P, r['nF'])[[0, 6]])); kn.append(r['name'])
            if r['mode'] == 'D':
                Pw = P if r['age'] >= 18 else run(F[r['offset']:r['offset'] + r['nF']], 1000.); bw[r['name']] = {}
                for nm, q in (('crackles', Pw[0]), ('wheeze', Pw[3:5].max(0))): c = np.convolve(q, np.ones(L8) / L8, 'valid') if len(q) > L8 else np.array([q.mean()]); i = int(np.argmax(c)); bw[r['name']][nm] = [round(i * HOP, 2), round(float(c[i]), 4)]
    json.dump(bw, open(D / 'kauh_best.json', 'w'))
    BI = ROOT / 'build' / 'icbhi_cnn'; Fq = np.memmap(BI / 'spec.f32', dtype='<f4', mode='r').reshape(-1, 64); age = {p['pid']: p['age'] for p in json.load(open(META / 'icbhi_index.json'))['patients']}
    for l in open(BI / 'index.jsonl'):
        r = json.loads(l)
        if (age[r['pid']] or 0) >= 18: P = run(Fq[r['offset']:r['offset'] + r['nF']], 1.); X['ICBHI adults'].append((r['pid'], float(any(c[2] for c in r['cycles'])), float(any(c[3] for c in r['cycles'])), *score(P, r['nF'])[[0, 6]]))
    for n, v in X.items():
        p, y1, y2, s1, s2 = (np.array(q) for q in zip(*v)); out['external'][n] = {'crackles': perf(y1, s1, p, lev['adults']['crackles']), 'cont': perf(y2, s2, p, lev['adults']['cont'])}; print(n, out['external'][n])
    out['confirmed'] = {k: bool(all(out['external'][n][k]['auc'] >= .7 for n in X)) for k in ('crackles', 'cont')}
    # 7. against the current sound model on the same recordings
    LS = next(m for m in json.load(open(WEB_DATA / 'models.json'))['models'] if m['id'] == 'lung_sound'); L = LS['model']
    def current(r):
        x = np.array([np.nan if r.get(k) is None else float(r[k]) for k in LS['features']]); x = np.where(np.isnan(x), L['median'], x); z = (x - np.array(L['mean'])) / np.array(L['scale']); e = np.array(L['coef']) @ z + np.array(L['intercept']); e = np.exp(e - e.max()); return e / e.sum()
    ft = {}
    for f in ('spr.0', 'spr.1', 'kauh'):
        for l in open(META / 'features' / f'{f}.jsonl'): j = json.loads(l); ft[j['name']] = j
    iw, ic, both = 1, 2, [3]; assert LS['classes'][iw].startswith('continuous') and LS['classes'][ic:] == ['crackles', 'both']
    J = [j for j in np.where(te & (ds == 'spr'))[0] if rows[I[j]]['name'] in ft]; cur = np.array([current(ft[rows[I[j]]['name']]) for j in J]); K = np.array([current(ft[n]) for n in kn]); A = np.array([v[1:] for v in X['KAUH']]); kp = np.array([v[0] for v in X['KAUH']])
    for grp, p, sets in (('children', g[J], {'crackles': (T[J, 0], S[J, 0], cur[:, [ic, *both]].sum(1)), 'cont': (T[J, 6], S[J, 6], cur[:, [iw, *both]].sum(1))}), ('adults', kp, {'crackles': (A[:, 0], A[:, 2], K[:, [ic, *both]].sum(1)), 'cont': (A[:, 1], A[:, 3], K[:, [iw, *both]].sum(1))})):
        out['versusCurrent'][grp] = {}
        for n, (y, s, c) in sets.items(): y = y.astype(int); d = {'recordings': [int(y.sum()), len(y)], 'network': round(auc(y, s), 3), 'current': round(auc(y, c), 3), 'ci': boot(p, lambda i: auc(y[i], s[i]) - auc(y[i], c[i]))}; d['gain'] = round(d['network'] - d['current'], 3); d['replaces'] = bool(d['ci'][0] > 0); out['versusCurrent'][grp][n] = d; print(grp, n, d)
    json.dump(out, open(META / 'sounds_validation.json', 'w'), indent=1, ensure_ascii=False)
    b64 = lambda x: base64.b64encode(np.asarray(x, '<f4').tobytes()).decode(); Ls = [fold(l) for l in [*net.head, *net.body]]; i0 = int(I[np.where(te & (ds == 'spr') & (T[:, 3] == 1))[0][0]]); x = Z[i0].astype(np.float32)[:rows[i0]['nF']]
    with torch.no_grad(): pt = torch.sigmoid(net(torch.from_numpy(x).T[None])).numpy()[0]
    show = {grp: {n: {'level': v['level'], 'reported': v['reported'], 'auc': (v['heldOut'] if v['basis'] == 'held-out' else v['crossValidated']).get('auc'), 'basis': v['basis']} for n, v in out['groups'][grp]['sounds'].items()} for grp in out['groups']}
    for grp, q in show.items():   # one sentence of evidence beside each result in the apps
        for n, v in q.items():
            r = out['groups'][grp]['sounds'][n]; r = r['heldOut'] if v['basis'] == 'held-out' else r['crossValidated']
            if 'sens' in r: v['ci'], v['sens'], v['spec'] = r['ci'], r['sens'], r['spec']; fp = r['spec'][1] - r['spec'][0]; v['text'] = f"{'Never seen in training' if v['basis'] == 'held-out' else 'Cross-validated'}: finds {r['sens'][0]} of {r['sens'][1]} recordings with it and leaves {100 * r['spec'][0] / r['spec'][1]:.0f} % of the others unflagged. Of the recordings it flagged, {100 * r['sens'][0] / (r['sens'][0] + fp):.0f} % had it, so listen before you accept it."
    W = {'id': 'sounds', 'generated': out['generated'], 'bins': NB, 'hop': HOP, 'outputs': OUT, 'layers': [{'k': l['k'], 's': l['s'], 'd': l['d'], 'in': l['w'].shape[1], 'out': l['w'].shape[0], 'w': b64(l['w']), 'b': b64(l['b'])} for l in Ls], 'head': 2, 'fc': {'w': b64(net.fc.weight[:, :, 0].detach().numpy()), 'b': b64(net.fc.bias.detach().numpy())},
         'show': show, 'separable': {k: v['pass'] for k, v in out['separable'].items()}, 'confirmed': out['confirmed'], 'replaces': {a: {n: v['replaces'] for n, v in q.items()} for a, q in out['versusCurrent'].items()}, 'source': out['data']}
    json.dump({'z': b64(x), 'nF': len(x), 'p': [[round(float(v), 6) for v in c] for c in pt[:, ::25]]}, open(META / 'sounds_parity.json', 'w'))
    json.dump(W, open(WEB_DATA / 'sounds.json', 'w'), separators=(',', ':')); print('->', META / 'sounds_validation.json', WEB_DATA / 'sounds.json', (WEB_DATA / 'sounds.json').stat().st_size // 1024, 'KB')


def heard_as():
    """Added 2026-12-27 after the test, changes no rule: which names the apps give to recordings in which the experts marked stridor.
    Every recording is scored by a network that never saw its patient (folds for the training part, the final network for the held-out part)."""
    rows, Z, Y, M = data(); Q = {}; V = json.load(open(META / 'sounds_validation.json')); W = json.load(open(WEB_DATA / 'sounds.json')); out = {}
    for k in range(5): q = np.load(D / f'pred_{k}.npz'); Q.update({int(i): p for i, p in zip(q['idx'], q['P'])})
    for grp, d, who in (('children', 'spr', "children's recordings"), ('adults', 'hf', 'recordings of adults')):
        I = [i for i in Q if rows[i]['ds'] == d and np.asarray(Y[i])[5].any()]; S = np.array([score(Q[i], rows[i]['nF']) for i in I]); L = V['groups'][grp]['sounds']
        named = [n for n in ('wheeze', 'rhonchi') if L[n]['reported']]; hit = np.any([S[:, NAMES.index(n)] >= L[n]['level'] for n in named], 0); g = {rows[i]['g'] for i in I}
        out[grp] = {'recordings': len(I), 'patients' if d == 'spr' else 'recordingDays': len(g - {'spr:0'}), 'withoutPatientNumber': sum(rows[i]['g'] == 'spr:0' for i in I), 'named': named, 'flagged': int(hit.sum()),
                    'text': f"Stridor can appear under another name: of {len(I)} {who} in which the experts marked stridor, {int(hit.sum())} are flagged as {' or '.join(named)}."}
    V['stridorHeardAs'] = W['stridorHeardAs'] = out; json.dump(V, open(META / 'sounds_validation.json', 'w'), indent=1, ensure_ascii=False); json.dump(W, open(WEB_DATA / 'sounds.json', 'w'), separators=(',', ':')); print(json.dumps(out, indent=1))


if __name__ == '__main__' and sys.argv[1] == 'test': test()
if __name__ == '__main__' and sys.argv[1] in ('test', 'stridor'): heard_as()
