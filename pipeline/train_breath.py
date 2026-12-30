"""Breath network: when the patient breathes in and out, and where wheeze/rhonchi and crackles are → web/data/breath.json,
   results → meta/breath_validation.json.

Training data: HF_Lung_V1 (Hsu et al., PLoS One 2021, doi 10.1371/journal.pone.0254134; CC BY 4.0) — 9,765 fifteen-second recordings of
279 adult emergency and respiratory-care patients in Taiwan (Littmann 3200 and a multichannel recorder), each labelled by one annotator with
inhalation, exhalation, wheeze / stridor / rhonchi and crackles in time. Spectrograms: the page's own cnnSpec (node pipeline/hf_spec.js).

Rules fixed BEFORE the first training run:
  * split by recording day, because the authors say files of one day are very likely one patient: the authors' test days are the internal test;
    15 % of the training days (seed) are the development set. Epoch, rate estimator and its reliability level are chosen on development only.
  * network: 64 bins × 10-ms frames, normalised per recording like the murmur network; two strided 1-D convolutions, six dilated residual
    ones, four outputs every 40 ms (in, out, wheeze or rhonchi, crackles). 24 epochs, AdamW, one-cycle rate up to 4e-3, both devices weighted equally. No tuning.
  * EXTERNAL test, never seen in training: ICBHI 2017 (research licence, analysed only). Reference breathing rate = 60 / median length of the
    experts' breathing cycles (≥ 3 cycles). A rate is REPORTED only when its reliability check passes.
      - the rate is shown for adults only if, on ICBHI adults: ICC ≥ 0.75, |bias| ≤ 2 /min, ≥ 80 % of reported values within 3 /min and
        ≥ 50 % of recordings get a value; for children the same four conditions on ICBHI children;
      - it replaces the shipped estimator only if its error is smaller on the same recordings (patient bootstrap CI above 0).
  * breath phases are called validated only if the internal test finds inhalations with an event F1 ≥ 0.75 (overlap ≥ 50 %).
  * wheeze and crackles: AUC per ICBHI expert cycle on the 50 held-out patients of the current cycle model, same cycles. The network replaces the
    current model for that sound only if the AUC gain has a patient-bootstrap CI above 0. ICBHI is used for nothing else here.

  .venv/bin/python pipeline/train_breath.py train    # ~10 min on 4 CPUs → build/hf_breath/net.pt
  .venv/bin/python pipeline/train_breath.py test     # → web/data/breath.json + meta/breath_validation.json
"""
import json, sys, time, datetime
import numpy as np, torch, torch.nn as nn
from scipy import stats
from paths import ROOT, META, WEB_DATA
D = ROOT / 'build' / 'hf_breath'; SEED, NB, CH, DIL, EPOCHS, HOP = 20261227, 64, 48, (1, 2, 4, 8, 16, 32), 24, .04
torch.set_num_threads(4); OUT = ['in', 'out', 'wheeze', 'crackles']; KIND = {'I': 0, 'E': 1, 'Wheeze': 2, 'Rhonchi': 2, 'Stridor': 2, 'D': 3}


def norm(B):
    """The page's cnnNorm: per-bin median removed, divided by the recording's interquartile range (lower-rank quantiles)."""
    n = len(B); d = B - np.sort(B, axis=0)[int(.5 * (n - 1))]; s = np.sort(d, axis=None); m = len(s) - 1
    return (d / max(1e-6, s[int(.75 * m)] - s[int(.25 * m)])).astype(np.float32)


class Net(nn.Module):
    def __init__(s):
        super().__init__(); cb = lambda i, o, k, st=1, di=1: nn.Sequential(nn.Conv1d(i, o, k, st, di * (k // 2), di), nn.BatchNorm1d(o))
        s.head = nn.ModuleList([cb(NB, CH, 5, 2), cb(CH, CH, 5, 2)]); s.body = nn.ModuleList([cb(CH, CH, 3, 1, d) for d in DIL]); s.fc = nn.Conv1d(CH, 4, 1); s.drop = nn.Dropout(.15)

    def forward(s, x):
        for l in s.head: x = torch.relu(l(x))
        for l in s.body: x = x + s.drop(torch.relu(l(x)))
        return s.fc(x)


def load():
    rows, Z, Y = [], [], []
    for k in range(3):
        F = np.memmap(D / f'spec_{k}.i16', dtype='<i2', mode='r').reshape(-1, NB)
        for l in open(D / f'index_{k}.jsonl'):
            r = json.loads(l); nT = 375; z = np.zeros((1500, NB), np.float16); n = min(1500, r['nF']); z[:n] = norm(F[r['offset']:r['offset'] + r['nF']] / 1000.)[:n]
            y = np.zeros((4, nT), np.uint8); t = .016 + HOP * np.arange(nT)
            for kind, a, b in r['lab']: y[KIND[kind], (t >= a) & (t < b)] = 1
            rows.append(r); Z.append(z); Y.append(y)
    return rows, np.stack(Z), np.stack(Y)


def split(rows):
    days = sorted({r['day'] for r in rows if r['set'] == 'train'}); rng = np.random.default_rng(SEED); dev = set(rng.permutation(days)[:round(.15 * len(days))])
    return np.array(['test' if r['set'] == 'test' else 'dev' if r['day'] in dev else 'train' for r in rows])


def auc(y, s):
    y = np.asarray(y); r = stats.rankdata(s); p = y.sum(); q = len(y) - p; return float((r[y == 1].sum() - p * (p + 1) / 2) / (p * q)) if p and q else float('nan')


def predict(net, Z):
    net.eval(); out = []
    with torch.no_grad():
        for i in range(0, len(Z), 128): out.append(torch.sigmoid(net(torch.from_numpy(np.asarray(Z[i:i + 128], np.float32)).transpose(1, 2))).numpy())
    return np.concatenate(out)


def train():
    rows, Z, Y = load(); S = split(rows); torch.manual_seed(SEED); rng = np.random.default_rng(SEED); tr, dv = np.where(S == 'train')[0], np.where(S == 'dev')[0]
    dev = np.array([r['dev'] == 'littmann' for r in rows]); w = np.where(dev[tr], .5 / dev[tr].mean(), .5 / (1 - dev[tr].mean())); w /= w.sum()
    print('train', len(tr), 'dev', len(dv), 'test', (S == 'test').sum(), 'littmann share', dev.mean().round(2), flush=True)
    net = Net(); opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-3); B = 48; steps = len(tr) // B; sch = torch.optim.lr_scheduler.OneCycleLR(opt, 4e-3, EPOCHS * steps)
    pos = torch.tensor([1.5, 2., 3., 3.])[:, None]; loss = nn.BCEWithLogitsLoss(pos_weight=pos); best = 0
    for ep in range(EPOCHS):
        net.train(); t0 = time.time(); tot = 0
        for i in np.array_split(rng.choice(tr, steps * B, p=w), steps):
            x = torch.from_numpy(Z[i].astype(np.float32)); g = torch.from_numpy(np.cumsum(rng.normal(0, .08, (len(i), 1, NB)), 2).astype(np.float32)); x = x + g * (torch.rand(len(i), 1, 1) < .5)   # random smooth tilt = another stethoscope
            j = rng.integers(0, NB - 8); x[:, :, j:j + rng.integers(1, 9)] = 0; opt.zero_grad(); l = loss(net(x.transpose(1, 2)), torch.from_numpy(Y[i].astype(np.float32))); l.backward(); opt.step(); sch.step(); tot += float(l)
        P = predict(net, Z[dv]); a = [auc(Y[dv][:, c].ravel()[::5], P[:, c].ravel()[::5]) for c in range(4)]; m = float(np.mean(a)); print(ep, 'loss', round(tot / steps, 4), 'dev AUC', np.round(a, 3), f'{time.time() - t0:.0f}s', flush=True)
        if m > best: best = m; torch.save({'state': net.state_dict(), 'epoch': ep, 'devAuc': a}, D / 'net.pt')
    print('best dev mean AUC', round(best, 4))


def fold(seq):
    """conv + batch norm → one convolution, so the page only needs convolutions."""
    c, b = seq; g = b.weight / torch.sqrt(b.running_var + b.eps); return {'w': (c.weight * g[:, None, None]).detach().numpy(), 'b': (c.bias * g + b.bias - b.running_mean * g).detach().numpy(), 'k': c.kernel_size[0], 's': c.stride[0], 'd': c.dilation[0]}


if __name__ == '__main__' and sys.argv[1:] == ['train']: train()


# ---------- from probabilities to a breathing rate (the page has the same functions: breathEvents, breathRate) ----------
def events(p, hi=.5, lo=.35, gap=.2, least=.24):
    """Stretches where p rises above `hi` and stays above `lo`; gaps < 0.2 s joined, shorter than 0.24 s dropped. Seconds."""
    ev, a = [], None
    for i, v in enumerate(p):
        if a is None and v >= hi:
            a = i
            while a > 0 and p[a - 1] >= lo: a -= 1
        elif a is not None and v < lo: ev.append([a, i]); a = None
    if a is not None: ev.append([a, len(p)])
    out = []
    for e in ev:
        if out and (e[0] - out[-1][1]) * HOP < gap: out[-1][1] = e[1]
        else: out.append(e)
    return [[.016 + a * HOP, .016 + b * HOP] for a, b in out if (b - a) * HOP >= least]


def rate_onsets(P):
    t = [a for a, _ in events(P[0])]; d = np.diff(t); return 60 / float(np.median(d)) if len(d) >= 2 else None


def rate_acf(P, both=True):
    q = (P[0] - P[1] if both else P[0]).astype(float); n = len(q); q = q - q.mean(); L0, L1 = int(1 / HOP), min(int(12 / HOP), n // 2)
    if L1 < L0 + 3 or q.std() < 1e-3: return None
    ac = np.array([np.dot(q[:n - L], q[L:]) / (n - L) for L in range(L0, L1)]); g = ac.max()
    if g <= 0: return None
    for i in range(1, len(ac) - 1):
        if ac[i] >= ac[i - 1] and ac[i] >= ac[i + 1] and ac[i] >= .7 * g: return 60 / ((L0 + i) * HOP)
    return 60 / ((L0 + int(np.argmax(ac))) * HOP)


EST = {'onsets': rate_onsets, 'acf in − out': lambda P: rate_acf(P, True), 'acf in': lambda P: rate_acf(P, False)}
def agree(P):
    """Reliability: how closely two independent readings (inhalation onsets, periodicity of in − out) agree, 0–1."""
    a, b = rate_onsets(P), rate_acf(P, True); return 0. if a is None or b is None else max(0., 1 - abs(a - b) / ((a + b) / 2))


def icc(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float); n = len(a); M = np.c_[a, b]; g = M.mean(); r = M.mean(1); c = M.mean(0)
    ms_r = 2 * ((r - g) ** 2).sum() / (n - 1); ms_c = n * ((c - g) ** 2).sum(); ms_e = ((M - r[:, None] - c + g) ** 2).sum() / (n - 1); return (ms_r - ms_e) / (ms_r + ms_e + 2 * (ms_c - ms_e) / n)


def boot(pid, f, B=1000):
    u = np.unique(pid); ix = {k: np.where(pid == k)[0] for k in u}; rng = np.random.default_rng(SEED); v = []
    for _ in range(B):
        x = f(np.concatenate([ix[k] for k in rng.choice(u, len(u))]))
        if np.isfinite(x): v.append(x)
    return [round(float(q), 3) for q in np.percentile(v, [2.5, 97.5])]


def agreement(ref, est, pid, total):
    d = est - ref; within = float((np.abs(d) <= 3).mean()); r = {'recordings': len(ref), 'of': int(total), 'reportedPct': round(100 * len(ref) / total, 1), 'patients': int(len(np.unique(pid))), 'mae': round(float(np.abs(d).mean()), 2), 'bias': round(float(d.mean()), 2),
        'loa': [round(float(d.mean() - 1.96 * d.std(ddof=1)), 1), round(float(d.mean() + 1.96 * d.std(ddof=1)), 1)], 'within3': round(100 * within, 1), 'icc': round(float(icc(ref, est)), 3), 'iccCi': boot(pid, lambda i: icc(ref[i], est[i]))}
    r['pass'] = bool(r['icc'] >= .75 and abs(r['bias']) <= 2 and r['within3'] >= 80 and r['reportedPct'] >= 50); return r


def f1_events(rows, P, ch, kinds):
    tp = fp = fn = 0
    for r, p in zip(rows, P):
        ref = [[a, b] for k, a, b in r['lab'] if k in kinds]; got = events(p[ch]); used = set()
        for a, b in got:
            best = max(((min(b, d) - max(a, c)) / (max(b, d) - min(a, c)), j) for j, (c, d) in enumerate(ref) if j not in used) if len(used) < len(ref) else (0, -1)
            if best[0] >= .5: tp += 1; used.add(best[1])
            else: fp += 1
        fn += len(ref) - len(used)
    return {'f1': round(2 * tp / (2 * tp + fp + fn), 3), 'sens': round(100 * tp / (tp + fn), 1), 'ppv': round(100 * tp / (tp + fp), 1), 'events': tp + fn}


def test():
    rows, Z, Y = load(); S = split(rows); ck = torch.load(D / 'net.pt'); net = Net(); net.load_state_dict(ck['state']); net.eval(); out = {'what': 'Breath network: breathing rate, breath phases, wheeze and crackles', 'generated': datetime.date.today().isoformat(), 'seed': SEED,
        'data': 'HF_Lung_V1 (Hsu et al., PLoS One 2021), CC BY 4.0; external: ICBHI 2017 (analysed only)', 'split': {k: {'recordings': int((S == k).sum()), 'days': len({r['day'] for r, s in zip(rows, S) if s == k})} for k in ('train', 'dev', 'test')}, 'bestEpoch': ck['epoch'] + 1}
    ref_hf = lambda r: (lambda t: 60 / float(np.median(np.diff(t))) if len(t) >= 4 else None)(sorted(a for k, a, _ in r['lab'] if k == 'I'))
    # development: pick the estimator and the reliability level
    dv = np.where(S == 'dev')[0]; Pd = predict(net, Z[dv]); use = [(ref_hf(rows[i]), p) for i, p in zip(dv, Pd)]; use = [(r, p) for r, p in use if r is not None]; ref = np.array([r for r, _ in use]); mae = {}
    for n, f in EST.items(): e = np.array([np.nan if (v := f(p)) is None else v for _, p in use]); mae[n] = {'mae': round(float(np.nanmean(np.abs(e - ref))), 2), 'missing': int(np.isnan(e).sum())}
    pick = min(mae, key=lambda n: mae[n]['mae'] + .02 * mae[n]['missing']); e = np.array([np.nan if (v := EST[pick](p)) is None else v for _, p in use]); g = np.array([agree(p) for _, p in use]); level = .95; tab = []
    for lv in (.5, .6, .7, .8, .85, .9, .95): k = (g >= lv) & ~np.isnan(e); tab.append({'level': lv, 'reported': round(100 * float(k.mean()), 1), 'within3': round(100 * float((np.abs(e - ref)[k] <= 3).mean()), 1)})
    level = next((t['level'] for t in tab if t['within3'] >= 90), .95); out['dev'] = {'recordings': len(use), 'estimators': mae, 'chosen': pick, 'levels': tab, 'level': level}; print(json.dumps(out['dev']))
    # internal test days
    te = np.where(S == 'test')[0]; Pt = predict(net, Z[te]); R = [rows[i] for i in te]; day = np.array([r['day'] for r in R]); rr = np.array([np.nan if (v := ref_hf(r)) is None else v for r in R]); ee = np.array([np.nan if (v := EST[pick](p)) is None or agree(p) < level else v for p in Pt]); k = ~np.isnan(rr) & ~np.isnan(ee)
    out['internal'] = {'rate': agreement(rr[k], ee[k], day[k], (~np.isnan(rr)).sum()), 'frameAuc': {n: round(auc(Y[te][:, c].ravel()[::5], Pt[:, c].ravel()[::5]), 3) for c, n in enumerate(OUT)}, 'phase': {'in': f1_events(R, Pt, 0, 'I'), 'out': f1_events(R, Pt, 1, 'E')}}
    out['internal']['phase']['pass'] = bool(out['internal']['phase']['in']['f1'] >= .75); rec = lambda c: np.array([Y[i][c].any() for i in te]) * 1
    out['internal']['recordingAuc'] = {n: round(auc(rec(c), np.percentile(Pt[:, c], 95, axis=1)), 3) for c, n in ((2, 'wheeze'), (3, 'crackles'))}; print(json.dumps(out['internal']))
    # external: ICBHI
    from train_lung_cnn import gb_multi, FEATURES; B = ROOT / 'build' / 'icbhi_cnn'; Fq = np.memmap(B / 'spec.f32', dtype='<f4', mode='r').reshape(-1, 64); age = {p['pid']: p['age'] for p in json.load(open(META / 'icbhi_index.json'))['patients']}
    IM = json.load(open(WEB_DATA / 'icbhi_models.json')); SM = next(m for m in IM['models'] if m['id'] == 'icbhi_sound'); held = set(IM['testPids']); feats = {(j := json.loads(l))['name']: j for l in open(FEATURES / 'icbhi.jsonl')}; rec_, cyc = [], []
    for l in open(B / 'index.jsonl'):
        r = json.loads(l); P = predict(net, norm(np.asarray(Fq[r['offset']:r['offset'] + r['nF']], np.float64))[None])[0]; t = .016 + HOP * np.arange(P.shape[1])
        if len(r['cycles']) >= 3: v = EST[pick](P); rec_.append((r['pid'], age[r['pid']], 60 / np.median([b - a for a, b, _, _ in r['cycles']]), v if v is not None and agree(P) >= level else np.nan, v or np.nan, feats[r['name']]['rf'].get('rr') or np.nan, r['dev'], r['name']))
        if r['pid'] in held:
            ex = feats[r['name']]['exp']
            for q, (a, b, c, w) in enumerate(r['cycles']):
                m = (t >= a) & (t < b)
                if m.sum() >= 3 and q < len(ex): f = ex[q]['f']; cyc.append((r['pid'], w, c, *np.percentile(P[2:4, m], 90, axis=1), [float('nan') if f.get(x) is None else float(f[x]) for x in SM['features']], age[r['pid']]))
    pid = np.array([x[0] for x in rec_]); a = np.array([np.nan if x[1] is None else x[1] for x in rec_], float); r0, e1, eall, old = (np.array([x[j] for x in rec_], float) for j in (2, 3, 4, 5)); out['external'] = {}
    for n, g in (('adults', a >= 18), ('children', a < 18)):
        k = g & ~np.isnan(e1); o = {'rate': agreement(r0[k], e1[k], pid[k], g.sum()), 'medianReference': round(float(np.median(r0[g])), 1)}; q = g & ~np.isnan(eall); o['withoutCheck'] = agreement(r0[q], eall[q], pid[q], g.sum()); k2 = k & ~np.isnan(old); d = np.abs(old - r0) - np.abs(e1 - r0); i2 = np.where(k2)[0]
        o['shipped'] = {'mae': round(float(np.abs(old - r0)[k2].mean()), 2), 'reduction': round(float(d[k2].mean()), 2), 'ci': boot(pid[i2], lambda i: d[i2][i].mean()), 'icc': round(float(icc(r0[k2], old[k2])), 3)}; o['replaces'] = bool(o['shipped']['ci'][0] > 0); out['external'][n] = o; print(n, json.dumps(o))
    P0 = gb_multi(SM, [x[5] for x in cyc]); cp = np.array([x[0] for x in cyc]); out['sounds'] = {'cycles': len(cyc), 'patients': int(len(np.unique(cp)))}
    for n, y, s1, s0 in (('wheeze', 1, 3, P0[:, 2] + P0[:, 3]), ('crackles', 2, 4, P0[:, 1] + P0[:, 3])):
        yy = np.array([x[y] for x in cyc]); s = np.array([x[s1] for x in cyc]); o = {'auc': round(auc(yy, s), 3), 'aucCi': boot(cp, lambda i: auc(yy[i], s[i])), 'current': round(auc(yy, s0), 3), 'ci': boot(cp, lambda i: auc(yy[i], s[i]) - auc(yy[i], s0[i]))}; o['gain'] = round(o['auc'] - o['current'], 3); o['replaces'] = bool(o['ci'][0] > 0); out['sounds'][n] = o; print(n, o)
    json.dump(out, open(META / 'breath_validation.json', 'w'), indent=1, ensure_ascii=False)
    # weights for the page (batch norm folded in, float32 base64) + parity vectors
    import base64; b64 = lambda x: base64.b64encode(np.asarray(x, '<f4').tobytes()).decode(); L = [fold(l) for l in [*net.head, *net.body]]; x = Z[te[0]].astype(np.float32); rng = np.random.default_rng(1); pt = predict(net, x[None])[0]
    W = {'id': 'breath', 'generated': out['generated'], 'bins': NB, 'hop': HOP, 'outputs': OUT, 'layers': [{'k': l['k'], 's': l['s'], 'd': l['d'], 'in': l['w'].shape[1], 'out': l['w'].shape[0], 'w': b64(l['w']), 'b': b64(l['b'])} for l in L], 'head': 2, 'fc': {'w': b64(net.fc.weight[:, :, 0].detach().numpy()), 'b': b64(net.fc.bias.detach().numpy())},
         'rate': {'estimator': pick, 'level': level}, 'show': {'rateAdults': out['external']['adults']['rate']['pass'], 'rateChildren': out['external']['children']['rate']['pass'], 'phases': out['internal']['phase']['pass'], 'wheeze': out['sounds']['wheeze']['replaces'], 'crackles': out['sounds']['crackles']['replaces']},
         'source': out['data']}
    json.dump({'z': b64(x), 'nF': len(x), 'p': [[round(float(v), 6) for v in c] for c in pt[:, ::25]]}, open(META / 'breath_parity.json', 'w'))   # tests/lite.js: page = PyTorch
    json.dump(W, open(WEB_DATA / 'breath.json', 'w'), separators=(',', ':')); print('->', META / 'breath_validation.json', WEB_DATA / 'breath.json', (WEB_DATA / 'breath.json').stat().st_size // 1024, 'KB', W['show'])


if __name__ == '__main__' and sys.argv[1:] == ['test']: test()
