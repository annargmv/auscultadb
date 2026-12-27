"""Heart murmurs: what else can be said besides "murmur present" → meta/heart_character.json, web/data/heart_character.json.

Input: node pipeline/heart_sites.js (the page's own murmur network, beat finder, murmurPhase and heartFeaturesExt on every recording).

A. Character of a murmur, CirCor children (ODC-By 1.0; one expert's description of each systolic murmur)
   Rules fixed BEFORE the first run:
     * patients with a murmur, split as for the murmur models: fit on the training patients, reported on models.json heart_murmur testPids;
     * one recording per patient: the valve where the murmur network is highest; the same 14 measurements for every question, logistic regression
       (C = 0.3, standardised, balanced weights), nothing tuned;
     * questions: loud (grade III/VI) or not · through all of systole or part of it · harsh or blowing · low pitch or medium/high;
     * REPORTED only if the held-out AUC is ≥ 0.75 and the lower end of its bootstrap interval ≥ 0.65.
     * loudest valve: the valve with the highest network probability against the expert's "most audible location" (patients with ≥ 3 valves);
       reported only if the lower end of the interval of its accuracy is above the share of the commonest valve.
B. Adults with diagnosed valve disease, BMD-HS (CC BY-NC-ND 4.0: analysed only; nothing made from it is published except results)
     * the murmur network, trained on children, frozen: highest of the 8 recordings (4 valve areas, lying and sitting) — valve disease vs healthy.
       CONFIRMED if AUC ≥ 0.80 and lower end ≥ 0.70. The healthy group is 20–29 years old, the patients older: age is reported beside it.
     * systolic or diastolic: murmurPhase, loudness in systole minus loudness in diastole at the valve area where the network is highest;
       aortic stenosis / mitral regurgitation alone (systolic murmurs) vs aortic regurgitation / mitral stenosis alone (diastolic). Same rule as A.
     * naming the valve lesion (AS, AR, MR, MS) from all 8 recordings: logistic regression, 5-fold cross-validation × 20. A research question: the licence
       does not allow a model made from these recordings to be shared, so it cannot run on the pages whatever the result.

  .venv/bin/python pipeline/heart_character.py
"""
import csv, glob, json, datetime, warnings
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import RepeatedStratifiedKFold
from paths import ROOT, META, WEB_DATA
from train_breath import auc
warnings.filterwarnings('ignore'); SEED = 20261228; H = ROOT / 'build' / 'heart'
load = lambda s: {(j := json.loads(l))['name']: j for f in sorted(glob.glob(str(H / f'{s}_*.jsonl'))) for l in open(f)}
EXT = ['r50_150', 'r150_300', 'r300_600', 'r600_1000', 'sysCentroid', 'diaCentroid', 'sysFlatness']; FEAT = ['p', 's1', 's2', 's3', 'd1', 'd2', 'd3', *EXT]
def vec(r): return [r['p'], *(r['ph']['db'] if r.get('ph') else [np.nan] * 6), *[(r.get('ext') or {}).get(k) if (r.get('ext') or {}).get(k) is not None else np.nan for k in EXT]]


def ci(y, s, B=2000):
    y, s = np.asarray(y), np.asarray(s, float); rng = np.random.default_rng(SEED); v = []
    for _ in range(B):
        i = rng.integers(0, len(y), len(y))
        if 0 < y[i].sum() < len(y): v.append(auc(y[i], s[i]))
    return [round(float(q), 3) for q in np.percentile(v, [2.5, 97.5])]


def wilson(k, n): z = 1.96; p = k / n; c = (p + z * z / 2 / n) / (1 + z * z / n); h = z * np.sqrt(p * (1 - p) / n + z * z / 4 / n / n) / (1 + z * z / n); return [round(100 * float(c - h), 1), round(100 * float(c + h), 1)]
def fill(X, m): X = np.array(X, float); return np.where(np.isnan(X), m, X)


def main():
    out = {'generated': datetime.date.today().isoformat(), 'seed': SEED, 'rule': {'auc': .75, 'low': .65}, 'features': FEAT}
    # A. CirCor
    R = list(csv.DictReader(open(ROOT / 'raw/circor/the-circor-digiscope-phonocardiogram-dataset-1.0.3/training_data.csv'))); C = load('circor'); held = set(next(m for m in json.load(open(WEB_DATA / 'models.json'))['models'] if m['id'] == 'heart_murmur')['testPids']); P = []
    for r in R:
        v = {l: C[f"{r['Patient ID']}_{l}"] for l in ('AV', 'PV', 'TV', 'MV') if C.get(f"{r['Patient ID']}_{l}", {}).get('p') is not None}
        if r['Murmur'] == 'Present' and v: b = max(v, key=lambda l: v[l]['p']); P.append({'id': r['Patient ID'], 'test': r['Patient ID'] in held, 'best': b, 'x': vec(v[b]), 'v': v, 'r': r})
    Q = {'loud': ('grade III/VI or louder', 'Systolic murmur grading', {'III/VI': 1, 'I/VI': 0, 'II/VI': 0}), 'holo': ('through all of systole', 'Systolic murmur timing', {'Holosystolic': 1, 'Early-systolic': 0, 'Mid-systolic': 0, 'Late-systolic': 0}),
         'harsh': ('harsh, not blowing', 'Systolic murmur quality', {'Harsh': 1, 'Blowing': 0}), 'low': ('low pitch', 'Systolic murmur pitch', {'Low': 1, 'Medium': 0, 'High': 0})}; out['character'] = {}; W = {}
    for k, (name, col, mp) in Q.items():
        A = [(p['x'], mp[p['r'][col]], p['test']) for p in P if p['r'][col] in mp]; X = np.array([a[0] for a in A], float); y = np.array([a[1] for a in A]); te = np.array([a[2] for a in A]); m = np.nanmedian(X[~te], 0); X = fill(X, m); sc = StandardScaler().fit(X[~te]); lr = LogisticRegression(C=.3, class_weight='balanced', max_iter=5000).fit(sc.transform(X[~te]), y[~te]); s = lr.predict_proba(sc.transform(X))[:, 1]
        o = {'name': name, 'train': [int(y[~te].sum()), int((~te).sum())], 'test': [int(y[te].sum()), int(te.sum())], 'auc': round(auc(y[te], s[te]), 3), 'ci': ci(y[te], s[te]), 'networkAlone': round(auc(y[te], X[te][:, 0]), 3)}
        o['pass'] = bool(o['auc'] >= .75 and o['ci'][0] >= .65); hit = (s[te] >= .5) == y[te]; o['correct'] = [int(hit.sum()), int(te.sum()), *wilson(int(hit.sum()), int(te.sum()))]; o['sens'] = [int(((s[te] >= .5) & (y[te] == 1)).sum()), int(y[te].sum())]; o['spec'] = [int(((s[te] < .5) & (y[te] == 0)).sum()), int((1 - y[te]).sum())]
        out['character'][k] = o; W[k] = {'median': [round(float(v), 5) for v in m], 'mean': [round(float(v), 6) for v in sc.mean_], 'scale': [round(float(v), 6) for v in sc.scale_], 'coef': [round(float(v), 6) for v in lr.coef_[0]], 'intercept': round(float(lr.intercept_[0]), 6), 'pass': o['pass'], 'name': name, 'test': {q: o[q] for q in ('auc', 'ci', 'sens', 'spec')}, 'check': {'x': [None if np.isnan(v) else float(v) for v in A[0][0]], 'p': round(float(s[0]), 6)}}; print(k, o)
    L = [p for p in P if len(p['v']) >= 3 and p['r']['Most audible location'] in p['v']]; hit = [p['best'] == p['r']['Most audible location'] for p in L if p['test']]; com = max(np.unique([p['r']['Most audible location'] for p in L if p['test']], return_counts=True)[1]) / len(hit)
    allh = [p['best'] == p['r']['Most audible location'] for p in L]; out['loudestValve'] = {'patients': len(hit), 'right': int(sum(hit)), 'pct': round(100 * float(np.mean(hit)), 1), 'ci': wilson(int(sum(hit)), len(hit)), 'commonestValvePct': round(100 * float(com), 1), 'all': [int(sum(allh)), len(allh)]}; out['loudestValve']['pass'] = bool(out['loudestValve']['ci'][0] > out['loudestValve']['commonestValvePct']); print(out['loudestValve'])
    # B. adults with valve disease
    D = load('bmd'); T = [r for r in csv.DictReader(open(ROOT / 'raw/bmdhs/train.csv')) if r['N'] in '01' and r['N']]; meta = {r['patient_id']: r for r in csv.DictReader(open(ROOT / 'raw/bmdhs/additional_metadata.csv'))}; G = []
    for r in T:
        q = {(n.split('_')[2], n.split('_')[3]): D[n] for n in (r[f'recording_{i}'] for i in range(1, 9)) if n in D and D[n].get('p') is not None}
        if q: G.append({'id': r['patient_id'], 'dis': {k: int(r[k]) for k in ('AS', 'AR', 'MR', 'MS')}, 'n': int(r['N']), 'q': q, 'age': int(meta[r['patient_id']]['Age'][:2]) + 5})
    y = np.array([1 - g['n'] for g in G]); mx = np.array([max(v['p'] for v in g['q'].values()) for g in G]); age = np.array([g['age'] for g in G]); thr = json.load(open(WEB_DATA / 'cnn_murmur.json')).get('threshold')
    o = {'adults': len(G), 'diseased': int(y.sum()), 'recordings': sum(len(g['q']) for g in G), 'auc': round(auc(y, mx), 3), 'ci': ci(y, mx), 'ageAlone': round(auc(y, age), 3)}; yg = (age < 30); o['under30'] = {'n': [int(y[yg].sum()), int(yg.sum())], 'auc': round(auc(y[yg], mx[yg]), 3), 'ci': ci(y[yg], mx[yg])}; o['confirmed'] = bool(o['auc'] >= .8 and o['ci'][0] >= .7); o['childrenLevel'] = thr
    if thr: o['atChildrenLevel'] = {'found': [int((mx[y == 1] >= thr).sum()), int(y.sum())], 'falseAlarm': [int((mx[y == 0] >= thr).sum()), int((1 - y).sum())]}
    o['byDisease'] = {}
    for k, f in {'AS alone': (1, 0, 0, 0), 'AR alone': (0, 1, 0, 0), 'MR alone': (0, 0, 1, 0), 'MS alone': (0, 0, 0, 1)}.items(): e = np.array([tuple(g['dis'].values()) == f for g in G]); u = e | (y == 0); o['byDisease'][k] = {'n': int(e.sum()), 'auc': round(auc(e[u] * 1, mx[u]), 3), 'median': round(float(np.median(mx[e])), 2)}
    m2 = np.array([sum(g['dis'].values()) > 1 for g in G]); u = m2 | (y == 0); o['byDisease']['two or more'] = {'n': int(m2.sum()), 'auc': round(auc(m2[u] * 1, mx[u]), 3), 'median': round(float(np.median(mx[m2])), 2)}
    o['byArea'] = {a: round(auc(y[k], v[k]), 3) for a in ('Aor', 'Pul', 'Tri', 'Mit') for v in [np.array([max([g['q'][x]['p'] for x in g['q'] if x[1] == a], default=np.nan) for g in G])] for k in [~np.isnan(v)]}
    o['byPosture'] = {a: round(auc(y[k], v[k]), 3) for a in ('sup', 'sit') for v in [np.array([max([g['q'][x]['p'] for x in g['q'] if x[0] == a], default=np.nan) for g in G])] for k in [~np.isnan(v)]}
    where = {}
    for k in ('AS', 'AR', 'MR', 'MS'):
        c = {a: 0 for a in ('Aor', 'Pul', 'Tri', 'Mit')}
        for g in G:
            if g['dis'][k] and sum(g['dis'].values()) == 1: c[max(g['q'], key=lambda x: g['q'][x]['p'])[1]] += 1
        where[k] = c
    o['loudestArea'] = where; out['adults'] = o; print(json.dumps(o))
    sd = []
    for g in G:
        d = tuple(g['dis'].values())
        if d in ((1, 0, 0, 0), (0, 0, 1, 0), (0, 1, 0, 0), (0, 0, 0, 1)):
            q = [v for v in g['q'].values() if v.get('ph')]
            if q: b = max(q, key=lambda v: v['p'])['ph']['db']; sd.append((int(d in ((1, 0, 0, 0), (0, 0, 1, 0))), np.mean(b[:3]) - np.mean(b[3:])))
    a, b = zip(*sd); out['phase'] = {'adults': len(sd), 'systolic': int(sum(a)), 'auc': round(auc(a, b), 3), 'ci': ci(a, b), 'systolicMeasured': [int(sum(1 for x, v in sd if x and v > 0)), int(sum(a))], 'diastolicMeasured': [int(sum(1 for x, v in sd if not x and v <= 0)), len(sd) - int(sum(a))]}; out['phase']['pass'] = bool(out['phase']['auc'] >= .75 and out['phase']['ci'][0] >= .65); print(out['phase'])
    # the same measure in the children of CirCor: reported beside the test above, not part of its rule (few diastolic murmurs)
    kd = [(p['r']['Diastolic murmur timing'] in ('', 'nan'), np.mean(b[:3]) - np.mean(b[3:])) for p in P for b in [p['v'][p['best']].get('ph') and p['v'][p['best']]['ph']['db']] if b]; out['phase']['children'] = {'systolicOnly': [int(sum(1 for a, v in kd if a and v > 0)), int(sum(1 for a, _ in kd if a))], 'withDiastolic': [int(sum(1 for a, v in kd if not a and v <= 0)), int(sum(1 for a, _ in kd if not a))]}; print(out['phase']['children'])
    S = [g for g in G if not g['n']]; X = np.array([np.concatenate([np.nanmean([vec(g['q'][x]) for x in g['q'] if x[1] == a] or [[np.nan] * len(FEAT)], 0) for a in ('Aor', 'Pul', 'Tri', 'Mit')]) for g in S]); out['lesion'] = {'adults': len(S), 'rule': 'as A', 'model': 'logistic regression, C = 0.03, 5-fold × 20'}
    for k in ('AS', 'AR', 'MR', 'MS'):
        yy = np.array([g['dis'][k] for g in S]); s = np.zeros(len(S)); n = np.zeros(len(S))
        for tr, te in RepeatedStratifiedKFold(n_splits=5, n_repeats=20, random_state=SEED).split(X, yy): m = np.nan_to_num(np.nanmedian(X[tr], 0)); f = make_pipeline(StandardScaler(), LogisticRegression(C=.03, class_weight='balanced', max_iter=5000)).fit(fill(X[tr], m), yy[tr]); s[te] += f.predict_proba(fill(X[te], m))[:, 1]; n[te] += 1
        q = {'n': [int(yy.sum()), len(S)], 'auc': round(auc(yy, s / n), 3), 'ci': ci(yy, s / n)}; q['pass'] = bool(q['auc'] >= .75 and q['ci'][0] >= .65); out['lesion'][k] = q; print(k, q)
    json.dump(out, open(META / 'heart_character.json', 'w'), indent=1); json.dump({'features': FEAT, 'questions': W, 'loudestValve': out['loudestValve'], 'phase': out['phase'], 'source': 'CirCor DigiScope 1.0.3 (ODC-By 1.0)'}, open(WEB_DATA / 'heart_character.json', 'w'), separators=(',', ':')); print('->', META / 'heart_character.json')


main()
