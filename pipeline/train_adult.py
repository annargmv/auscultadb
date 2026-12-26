"""Adult heart-sound network: can training on several stethoscopes make the murmur network work on a stethoscope it never saw?
→ meta/adult_network.json (result) and, only if it passes, web/data/cnn_adult.json (weights, same format as cnn_murmur.json).

The children's network (train_cnn.py, CirCor) ranks adults unevenly across the six CinC 2016 databases and its flag level does not
carry over (cinc_validate.py). Data here: CinC 2016 sets a–f (six adult databases, six recording set-ups; abnormal = confirmed cardiac
diagnosis, normal = control) plus CirCor's TRAINING patients. CirCor's held-out children are not touched.

Rules fixed BEFORE the first run:
  * LEAVE ONE DATABASE OUT: six networks, each tested only on the database left out of its training. The mean of the six AUCs
    is the estimate for a new stethoscope. No choice of any kind (epochs, settings, seed) is made on a left-out database: the
    settings below are fixed, training has a fixed length, the weights are the average of the last quarter of the steps;
  * same architecture and input as the children's network, started from its weights;
  * every batch holds the same number of abnormal and normal windows FROM EACH database, so knowing which database a recording
    comes from says nothing about its label (it did sink the disease model);
  * compared with the children's network on the same recordings. Confidence intervals resample patients within each database where
    the patient is known (sets a, b), recordings elsewhere;
  * ADOPTED for adults only if the mean AUC over the six databases is ≥ 0.70 (this project's gate) AND the 95 % CI of the mean
    difference to the children's network lies above 0. Otherwise the children's network stays;
  * what the labels cannot settle is reported beside the result: in set e the patients are ~40 years older than the controls and in
    set c ~45, so age alone separates them (AUC in `ageOnly`); set b also has a murmur heard / not heard mark for each recording.
  * flag level: `flag` = for each left-out database, N normal recordings are drawn (500 draws) and the level is set at their
    ceil(0.9·(N+1))-th smallest score (split-conformal, so the expected specificity is ≥ 90 % whatever the stethoscope).

  python3 pipeline/train_adult.py        # needs build/cnn (circor_spec.js) and build/cinc (cinc_spec.js); ~5 min on 4 cores
"""
import json, math, os, sys, datetime, time
os.environ.setdefault('OMP_NUM_THREADS', '1')
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd, torch, torch.nn as nn
from sklearn.metrics import roc_auc_score
from paths import ROOT, META, WEB_DATA
import train_cnn as T
from cnn_eval import load_net
from beats_validate import subjects, ANN
from cinc_validate import DB
from train_models import auc_ci, prop

SEED, STEPS, PER, LR, WD = 20261227, 900, 6, 1e-3, 1e-3      # PER windows per (database, class) and batch
CINC = ROOT / 'build' / 'cinc'; DBS = 'abcdef'


def load():
    I = [json.loads(l) for l in open(CINC / 'index.jsonl')]; F = {k: np.fromfile(CINC / f'spec_{k}.f32', dtype='<f4').reshape(-1, T.BINS) for k in sorted({r['part'] for r in I})}; S = subjects(); R = []
    for r in I:
        if r['nF'] >= T.WIN: R.append({'name': r['name'], 'db': r['db'], 'y': int(r['y'] == 1), 'subj': S.get(r['name'], r['name']), 'Z': T.norm(F[r['part']][r['offset']:r['offset'] + r['nF']].astype(np.float64))})
    HM = next(m for m in json.loads((WEB_DATA / 'models.json').read_text())['models'] if m['id'] == 'heart_murmur'); test = set(HM['testPids'])
    G = np.fromfile(T.CNN / 'spec.f32', dtype='<f4').reshape(-1, T.BINS)
    for r in map(json.loads, open(T.CNN / 'index.jsonl')):
        y = {'Murmur': 1, 'Normal': 0}.get(r['label'])
        if y is None or r['nF'] < T.WIN or r['pid'] in test: continue
        R.append({'name': r['name'], 'db': 'circor', 'y': y, 'subj': str(r['pid']), 'Z': T.norm(G[r['offset']:r['offset'] + r['nF']].astype(np.float64))})
    return R


def fit(left_out, steps=STEPS):
    torch.set_num_threads(1); torch.manual_seed(SEED); rng = np.random.default_rng(SEED); R = DATA
    net = load_net(json.loads((WEB_DATA / 'cnn_murmur.json').read_text())); net.train()
    pools = [[r for r in R if r['db'] == d and r['y'] == y] for d in list(DBS) + ['circor'] if d != left_out for y in (0, 1)]
    opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=WD); sched = torch.optim.lr_scheduler.OneCycleLR(opt, LR, total_steps=steps); L = nn.BCEWithLogitsLoss(); avg, k = None, 0
    for s in range(steps):
        X, Y = [], []
        for P in pools:
            for i in rng.integers(0, len(P), PER):
                Z = P[i]['Z']; f = rng.integers(0, len(Z) - T.WIN + 1); w = Z[f:f + T.WIN].T * rng.uniform(0.8, 1.25)
                b = rng.integers(0, 5); j = rng.integers(0, T.BINS - b + 1); w = w.copy(); w[j:j + b] = 0; X.append(w); Y.append(P[i]['y'])      # random gain and a masked band of 0–4 bins
        opt.zero_grad(); loss = L(net(torch.from_numpy(np.stack(X).astype(np.float32))[:, None]), torch.tensor(Y, dtype=torch.float32)); loss.backward(); opt.step(); sched.step()
        if s >= steps * 3 // 4: k += 1; sd = {n: v.detach().clone() for n, v in net.state_dict().items()}; avg = sd if avg is None else {n: avg[n] + (sd[n] - avg[n]) / k for n in sd}
    net.load_state_dict(avg); te = [r for r in R if r['db'] == left_out]
    return left_out, (T.score(net, te).tolist() if te else None), {n: v.numpy() for n, v in avg.items()}


def calibration(p, y, subj, Ns=(10, 20, 30, 50), draws=500):
    rng = np.random.default_rng(SEED); neg = {}; [neg.setdefault(subj[i], []).append(i) for i in np.where(y == 0)[0]]; G = list(neg.values()); out = []
    for N in Ns:
        if len(G) < N + 10: continue                                 # at least 10 normal patients left to test on
        sp, se = [], []
        for _ in range(draws):
            o = rng.permutation(len(G)); cal = [p[rng.choice(G[k])] for k in o[:N]]; t = np.sort(cal)[min(N, math.ceil(0.9 * (N + 1))) - 1]
            rest = np.concatenate([G[k] for k in o[N:]]); sp.append(float((p[rest] <= t).mean())); se.append(float((p[y == 1] > t).mean()))
        q = lambda v: {'mean': round(100 * float(np.mean(v)), 1), 'lo': round(100 * float(np.percentile(v, 2.5)), 1), 'hi': round(100 * float(np.percentile(v, 97.5)), 1)}
        out.append({'n': N, 'spec': q(sp), 'sens': q(se)})
    return out


def main():
    global DATA
    t0 = time.time(); DATA = load(); print(len(DATA), 'recordings loaded', round(time.time() - t0), 's', flush=True)
    with ProcessPoolExecutor(4) as pool: res = {d: (p, sd) for d, p, sd in pool.map(fit, list('ebfadc') + ['none'])}       # fork: DATA is shared
    child = load_net(json.loads((WEB_DATA / 'cnn_murmur.json').read_text())); thr = json.loads((WEB_DATA / 'cnn_murmur.json').read_text())['threshold']; rows, boots = [], {}
    D = pd.read_csv(ANN / 'Online_Appendix_training_set.csv'); D.columns = [c.strip() for c in D.columns]; age = dict(zip(D['Challenge record name'], pd.to_numeric(D['Age (year)'], errors='coerce'))); mur = dict(zip(D['Challenge record name'], D['Murmurs (2=None 3=Weak 4=Strong 6=Unclear)']))
    rng = np.random.default_rng(SEED)
    for d in DBS:
        te = [r for r in DATA if r['db'] == d]; y = np.array([r['y'] for r in te]); p1 = np.array(res[d][0]); p0 = T.score(child, te); subj = [r['subj'] for r in te]
        g = {}; [g.setdefault(s, []).append(i) for i, s in enumerate(subj)]; G = list(g.values()); B = []
        while len(B) < 2000:
            i = np.concatenate([G[k] for k in rng.integers(0, len(G), len(G))])
            if 0 < y[i].sum() < len(i): B.append((roc_auc_score(y[i], p1[i]), roc_auc_score(y[i], p0[i])))
        B = np.array(B); boots[d] = B; ci = lambda v: [round(float(np.percentile(v, q)), 3) for q in (2.5, 97.5)]; a = np.array([age.get(r['name'], np.nan) for r in te], float); ok = ~np.isnan(a)
        row = {'db': d, 'what': DB[d], 'recordings': len(te), 'patients': len(G) if d in 'ab' else None, 'abnormal': int(y.sum()), 'auc': round(float(roc_auc_score(y, p1)), 3), 'aucCI': ci(B[:, 0]), 'aucChild': round(float(roc_auc_score(y, p0)), 3), 'aucChildCI': ci(B[:, 1]),
               'delta': round(float(roc_auc_score(y, p1) - roc_auc_score(y, p0)), 3), 'deltaCI': ci(B[:, 0] - B[:, 1]), 'ageOnly': round(float(roc_auc_score(y[ok], a[ok])), 3) if ok.sum() > 20 and 0 < y[ok].sum() < ok.sum() else None,
               'childFlag': {'sens': prop(int(((p0 >= thr) & (y == 1)).sum()), int(y.sum())), 'spec': prop(int(((p0 < thr) & (y == 0)).sum()), int((y == 0).sum()))}, 'flag': calibration(p1, y, subj), 'flagChild': calibration(p0, y, subj)}
        if d == 'b':                                                 # the only set with a murmur mark per recording: heard (3, 4) vs none (2), coronary patients only, so disease and age are held constant
            m = np.array([{2: 0, 3: 1, 4: 1}.get(mur.get(r['name']), -1) for r in te]); k = (y == 1) & (m >= 0); row['murmurHeard'] = {'n': int(k.sum()), 'heard': int((m[k] == 1).sum()), 'auc': auc_ci(m[k], p1[k]), 'aucChild': auc_ci(m[k], p0[k])}
        rows.append(row); print(json.dumps({k: v for k, v in row.items() if k not in ('what', 'flag', 'flagChild')}), flush=True)
    M = np.mean([boots[d] for d in DBS], 0); q = lambda v: [round(float(np.percentile(v, z)), 3) for z in (2.5, 97.5)]; mean = lambda k: round(float(np.mean([r[k] for r in rows])), 3)
    s = {'auc': mean('auc'), 'aucCI': q(M[:, 0]), 'aucChild': mean('aucChild'), 'aucChildCI': q(M[:, 1]), 'delta': round(mean('auc') - mean('aucChild'), 3), 'deltaCI': q(M[:, 0] - M[:, 1])}; s['adopted'] = bool(s['auc'] >= 0.70 and s['deltaCI'][0] > 0)
    out = {'generated': datetime.datetime.now(datetime.timezone.utc).isoformat(), 'seed': SEED, 'steps': STEPS, 'source': 'PhysioNet/CinC 2016 sets a–f + CirCor training patients (ODC-By 1.0)', 'rule': 'adopted if the mean left-out AUC is ≥ 0.70 and the 95 % CI of the mean difference to the children’s network is above 0', 'summary': s, 'byDb': rows}
    (META / 'adult_network.json').write_text(json.dumps(out, indent=1)); print('MEAN', s)
    if s['adopted']:
        sd = res['none'][1]; C = json.loads((WEB_DATA / 'cnn_murmur.json').read_text()); r7 = lambda v: [round(float(x), 7) for x in v.ravel()]
        W = {'id': 'cnn_adult', 'generated': out['generated'], 'seed': SEED, 'framework': f'PyTorch {torch.__version__}', 'input': C['input'], 'conv': [{'out': int(sd[f'conv.{i}.weight'].shape[0]), 'w': r7(sd[f'conv.{i}.weight']), 'b': r7(sd[f'conv.{i}.bias'])} for i in range(3)],
             'fc': {'w': r7(sd['fc.weight']), 'b': round(float(sd['fc.bias'][0]), 7)}, 'threshold': None, 'train': {'recordings': len(DATA), 'databases': 7}, 'test': s}
        net = load_net(W); par = []
        with torch.no_grad():
            for r in [next(r for r in DATA if r['db'] == d) for d in 'ab']: w = np.round(r['Z'][:T.WIN], 6); par.append({'z': [round(float(v), 6) for v in w.ravel()], 'p': float(torch.sigmoid(net(torch.from_numpy(w.T.copy())[None, None])))})
        W['parity'] = par; (WEB_DATA / 'cnn_adult.json').write_text(json.dumps(W, separators=(',', ':'))); print('-> web/data/cnn_adult.json')
    print(round(time.time() - t0), 's')


if __name__ == '__main__':
    main()
