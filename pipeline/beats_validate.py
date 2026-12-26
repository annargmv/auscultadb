"""Heart rate, HRV and S1 detection in ADULTS against hand-corrected beat marks → meta/beats_adult_validation.json.

Why again: the first adult test (cinc_validate.py, set a against the simultaneous ECG) failed — ICC 0.328 — but the reference
itself was doubtful there: one R-peak detector on a poorly recorded ECG gave resting rates of 104–157 /min with heart sounds at
52–80. That result stays published. This script adds two better references for the SAME frozen beat finder:
  1. PRIMARY   the hand-corrected S1 / systole / S2 / diastole marks PhysioNet publishes for all six CinC 2016 databases
               (annotations/hand_corrected; made with Springer's algorithm and corrected by hand). Recordings with a marked noisy
               stretch "(N … N)" or fewer than 5 marked beats are excluded and counted.
  2. SECONDARY the ECG of set a, only where two independent R-peak detectors (wfdb gqrs and xqrs) agree on at least 90 % of beats
               within 150 ms (the bSQI rule of Li, Mark & Clifford 2008) — decided from the ECG alone, without the heart sounds.
Nothing is trained or tuned here; the beat finder was trained on CirCor children.

Rules fixed BEFORE the first result (the pass marks are those of cinc_validate.py and eph_validate.py, unchanged):
  * heart rate passes if ICC(2,1) ≥ 0.90 and |bias| ≤ 3 bpm; RMSSD passes if ICC(2,1) ≥ 0.75 and |bias| ≤ 10 ms;
  * one value per recording from the page's interval rule (hrvFromTimes) applied to both beat series;
  * confidence intervals resample PATIENTS where the database identifies them (sets a and b), recordings elsewhere (stated);
  * S1 detection: matched within ±50 ms, sensitivity and PPV pooled over recordings, per database;
  * overall = all databases together; each database is reported, including those that fail.

Added after the first result (2026-12-26), as a second analysis: a QUALITY CHECK that withholds a heart rate the recording does not support.
The page already drops beat intervals more than 20 % off the median (hrvFromTimes → cleanFrac, the share kept). The level
cleanFrac ≥ 0.80 was chosen on CirCor CHILDREN (meta/features/seg_validate.jsonl: 98.7 % of rates within 5 /min of the experts,
6 % of recordings withheld) and then applied once to the adults here, with the same pass marks.

  python3 pipeline/beats_validate.py
"""
import json, re, datetime
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd, scipy.io as sio
from paths import ROOT, META, FEATURES
from hrv_discover import icc21
from cinc_validate import times_rule, SRC, DB

ANN = ROOT / 'raw' / 'cinc2016' / 'annotations'; TOL = 0.05; SEED = 20261226
CLEAN_MIN = 0.80
clean = lambda v: re.sub(r"[\[\]'\" ]", '', str(v.ravel()[0] if hasattr(v, 'ravel') and v.size else v))


def subjects():
    D = pd.read_csv(ANN / 'Online_Appendix_training_set.csv'); D.columns = [c.strip() for c in D.columns]; S = {}
    for r, db, orig, sid in zip(D['Challenge record name'], D['Database'].str[-1], D['Original record name'], D['Subject ID']):
        S[r] = 'a' + re.match(r'C\d+', str(orig)).group() if db == 'a' else f'b{int(sid)}' if db == 'b' else r
    return S


def expert(name):
    """hand-corrected marks of one recording → S1 onsets in seconds, or the reason for leaving it out."""
    f = ANN / 'hand_corrected' / f'training-{name[0]}_StateAns' / f'{name}_StateAns.mat'
    if not f.exists(): return None, 'no hand-corrected file'
    A = sio.loadmat(f)['state_ans']; st = [(float(clean(a)), clean(b)) for a, b in A if clean(a) not in ('', '[]')]
    if any('N' in s for _, s in st): return None, 'noisy stretch marked'
    s1 = [t / 2000 for t, s in st if s == 'S1']
    return (np.array(s1), None) if len(s1) >= 5 else (None, 'fewer than 5 marked beats')


def ecg_ref(name):
    """R peaks of set a, kept only if gqrs and xqrs agree on ≥ 90 % of beats within 150 ms."""
    import wfdb; from wfdb import processing; from scipy.signal import butter, filtfilt
    try:
        rec = wfdb.rdrecord(str(SRC / 'training-a' / name), channel_names=['ECG']); fs = rec.fs
        b, a = butter(2, [0.5 / (fs / 2), 40 / (fs / 2)], 'band'); f = filtfilt(b, a, rec.p_signal[:, 0]); f = f / max(1e-9, np.percentile(np.abs(f), 99)); best = (0, None)
        for s in (f, -f):
            g = np.asarray(processing.gqrs_detect(sig=s, fs=fs)) / fs; x = np.asarray(processing.xqrs_detect(sig=s, fs=fs, verbose=False)) / fs
            if len(g) < 8 or len(x) < 8: continue
            m = sum(np.min(np.abs(x - t)) <= 0.15 for t in g); q = m / (len(g) + len(x) - m)
            if q > best[0]: best = (float(q), x.tolist())
        return name, best
    except Exception: return name, (0, None)


def match(ref, det):
    det = np.asarray(det); used = set(); tp = 0
    for t in ref:
        if not len(det): break
        j = int(np.argmin(np.abs(det - t)))
        if abs(det[j] - t) <= TOL and j not in used: used.add(j); tp += 1
    return tp, len(ref) - tp, len(det) - tp


def clean_frac(t):
    rr = np.diff(np.asarray(t, float)); return round(float((np.abs(rr - np.median(rr)) <= 0.2 * np.median(rr)).mean()), 2) if len(rr) >= 4 else 0.0       # = hrvFromTimes().cleanFrac


def summary(R, a, b, icc_min, bias_max, B=1000):
    R = [r for r in R if r[a] is not None and r[b] is not None]
    if len(R) < 10: return {'n': len(R), 'tooFew': True}
    x, y = np.array([r[a] for r in R], float), np.array([r[b] for r in R], float); d = x - y; icc = icc21(x, y)
    g = {}; [g.setdefault(r['subj'], []).append(i) for i, r in enumerate(R)]; G = list(g.values()); rng = np.random.default_rng(SEED); v = []
    for _ in range(B): i = np.concatenate([G[k] for k in rng.integers(0, len(G), len(G))]); v.append(icc21(x[i], y[i]))
    return {'n': len(R), 'units': len(G), 'icc': round(icc, 3), 'iccCI': [round(float(np.percentile(v, q)), 3) for q in (2.5, 97.5)], 'bias': round(float(d.mean()), 1), 'loa': [round(float(d.mean() + s * 1.96 * d.std(ddof=1)), 1) for s in (-1, 1)],
            'medianAbs': round(float(np.median(np.abs(d))), 2), 'within5': round(100 * float((np.abs(d) <= 5).mean()), 1), 'pass': bool(icc >= icc_min and abs(d.mean()) <= bias_max)}


def main():
    S = subjects(); I = [json.loads(l) for l in open(ROOT / 'build' / 'cinc' / 'index.jsonl')]; out_n, R = {}, []
    for r in I:
        s1, why = expert(r['name'])
        if why: out_n.setdefault(r['db'], {}).setdefault(why, 0); out_n[r['db']][why] += 1; continue
        det = r['s1'] or []; tp, fn, fp = match(s1, [t for t in det if s1[0] - TOL <= t <= s1[-1] + TOL]); h, v = times_rule(det); he, ve = times_rule(s1)
        R.append({'name': r['name'], 'db': r['db'], 'y': r['y'], 'subj': S.get(r['name'], r['name']), 'tp': tp, 'fn': fn, 'fp': fp, 'hr': h, 'hrRef': he, 'rmssd': v, 'rmssdRef': ve, 'cf': clean_frac(det)})
    def gate(Q): G = [r for r in Q if r['cf'] >= CLEAN_MIN]; return {'reportedPct': round(100 * len(G) / len(Q), 1), 'heartRate': summary(G, 'hr', 'hrRef', 0.90, 3), 'rmssd': summary(G, 'rmssd', 'rmssdRef', 0.75, 10)}
    def block(Q): tp, fn, fp = (sum(r[k] for r in Q) for k in ('tp', 'fn', 'fp')); return {'recordings': len(Q), 's1Sens': round(100 * tp / (tp + fn), 1), 's1Ppv': round(100 * tp / (tp + fp), 1), 'heartRate': summary(Q, 'hr', 'hrRef', 0.90, 3), 'rmssd': summary(Q, 'rmssd', 'rmssdRef', 0.75, 10), 'checked': gate(Q)}
    out = {'generated': datetime.datetime.now(datetime.timezone.utc).isoformat(), 'source': 'PhysioNet/CinC 2016, hand-corrected state annotations (annotations/hand_corrected), ODC-By 1.0', 'rule': 'heart rate: ICC(2,1) ≥ 0.90 and |bias| ≤ 3 bpm; RMSSD: ICC(2,1) ≥ 0.75 and |bias| ≤ 10 ms',
           'overall': block(R), 'byDb': [{'db': d, 'what': DB[d], 'excluded': out_n.get(d, {}), 'patientsIdentified': d in 'ab', **block([r for r in R if r['db'] == d])} for d in 'abcdef' if any(r['db'] == d for r in R)]}
    names = [r['name'] for r in I if r['db'] == 'a' and (SRC / 'training-a' / f"{r['name']}.dat").exists()]; byn = {r['name']: r for r in I}
    with ProcessPoolExecutor(4) as pool: E = dict(pool.map(ecg_ref, names, chunksize=8))
    P = [];
    for n, (q, t) in E.items():
        if q < 0.90: continue
        h, v = times_rule(byn[n]['s1'] or []); he, ve = times_rule(t); P.append({'subj': S[n], 'hr': h, 'hrRef': he, 'rmssd': v, 'rmssdRef': ve, 'cf': clean_frac(byn[n]['s1'] or [])})
    out['cleanMin'] = CLEAN_MIN; out['ecg'] = {'records': len(names), 'usable': len(P), 'rule': 'two R-peak detectors agree on ≥ 90 % of beats within 150 ms', 'heartRate': summary(P, 'hr', 'hrRef', 0.90, 3), 'rmssd': summary(P, 'rmssd', 'rmssdRef', 0.75, 10), 'checked': gate(P)}
    pts = [r for r in R if r['hr'] and r['hrRef']]; rng = np.random.default_rng(SEED); out['points'] = [[round(pts[i]['hrRef'], 1), round(pts[i]['hr'], 1), pts[i]['db'], int(pts[i]['cf'] >= CLEAN_MIN)] for i in sorted(rng.choice(len(pts), min(600, len(pts)), replace=False))]
    (META / 'beats_adult_validation.json').write_text(json.dumps(out, indent=1))
    rows = {}; ref = {r['name']: r['hrRef'] for r in R}                            # one line per recording, for the batch pages; hrRef is null where the marks were not usable
    for r in I: h = times_rule(r['s1'] or [])[0]; rows[r['name']] = {'name': r['name'], 'hr': h and round(h, 1), 'hrRef': ref.get(r['name']) and round(ref[r['name']], 1), 'cf': clean_frac(r['s1'] or [])}
    for n, (q, t) in E.items():
        if q >= 0.90 and n in rows: rows[n]['hrEcg'] = round(times_rule(t)[0], 1)
    (FEATURES / 'beats_adult.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows.values()))
    for b in [out['overall']] + out['byDb']: print(b.get('db', 'ALL'), b['recordings'], 'S1', b['s1Sens'], b['s1Ppv'], 'HR', {k: b['heartRate'].get(k) for k in ('n', 'icc', 'iccCI', 'bias', 'loa', 'within5', 'pass')}, 'RMSSD', {k: b['rmssd'].get(k) for k in ('n', 'icc', 'bias', 'pass')}, b.get('excluded', '')); print('     with the quality check:', b['checked']['reportedPct'], '% reported, HR', {k: b['checked']['heartRate'].get(k) for k in ('n', 'icc', 'iccCI', 'bias', 'loa', 'within5', 'pass')}, 'RMSSD', {k: b['checked']['rmssd'].get(k) for k in ('n', 'icc', 'bias', 'pass')})
    print('ECG', {k: out['ecg'][k] for k in ('records', 'usable')}, out['ecg']['heartRate'], out['ecg']['rmssd'], out['ecg']['checked'])


if __name__ == '__main__':
    main()
