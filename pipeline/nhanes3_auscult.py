"""What a physician hears and how long people live: NHANES III (1988–1994) chest and heart auscultation with deaths through 2019.
→ meta/nhanes3_auscultation.json (read by the Longevity pages, the batch work list and the Validation page).

Why: no open sound database has survival follow-up, so a sound-based longevity model cannot be trained. NHANES III is the link that
was missing: the survey's physicians listened to every participant with a stethoscope and recorded decreased breath sounds, added
sounds (rales, wheezes, rhonchi), heart murmurs with grade and an irregular pulse; NCHS linked the participants to death records.
Public domain (US government). Files and sha256: meta/nhanes3_files.json (written here).

Rules fixed BEFORE any outcome was looked at (only the codebook's frequency counts had been read):
  * cohort: age 40–79 at the examination, eligible for mortality linkage, chest and heart auscultation both recorded, pulse 40–140 /min,
    and complete covariates. Follow-up from the examination in months; outcome death from any cause.
  * findings tested (5): added sounds (either side), decreased breath sounds (either side), systolic murmur (any grade), diastolic murmur
    (any grade), irregular pulse. Each in its own Cox model; p-values Holm-corrected over the five.
  * PRIMARY model per finding: age, age², sex, race/ethnicity, smoking (current, former), BMI, BMI², systolic pressure, diabetes, resting
    pulse, stratified by examining physician (the codebook warns of observer bias; one physician did a third of the examinations).
    "Associated with survival" is claimed only if the Holm-corrected p is < 0.05 in the primary model.
  * always shown beside it: age and sex only; primary + already known disease (heart failure, heart attack, asthma, chronic bronchitis,
    emphysema); for the two lung findings primary + measured FEV1 and FEV1/FVC; survey-weighted version with clustered errors.
  * years: difference in expected years lived within the 20 years after the examination, for the cohort's average person with and without the finding
    (primary model, 300 bootstrap samples of persons). An association, not an effect of removing the finding.
  * added value: Cox model fitted in survey phase 1 (1988–91) and scored in phase 2 (1991–94), never at random: base = age, sex, smoking, BMI,
    resting pulse; plus = base + the five findings. "Hearing adds information" only if the bootstrap CI of the C-index gain is above 0.
  * next test: share with airflow obstruction (FEV1/FVC < 0.70, pre-bronchodilator, ≥ 2 acceptable manoeuvres) with and without the lung
    findings, and how many of them had never been told of asthma, bronchitis or emphysema. Descriptive, 95 % Wilson intervals.
  * murmur grades I–II and III–VI are described separately; not a sixth test.
Added AFTER the first run, with its results known (for the patient card; no rule above was changed):
  * personal curve: the "plus" model exactly as fitted in phase 1 (so the phase-2 numbers describe what runs), with its baseline by year. A finding
    with < 20 people in phase 1 is left out of the personal curve. Calibration in phase 2: predicted against observed 10-year deaths by fifth.

  python3 pipeline/nhanes3_auscult.py
"""
import json, re, datetime, hashlib, warnings
import numpy as np, pandas as pd
from concurrent.futures import ProcessPoolExecutor
from lifelines import CoxPHFitter, KaplanMeierFitter
from lifelines.utils import concordance_index
from paths import META, ROOT
warnings.filterwarnings('ignore')
RAW = ROOT / 'raw' / 'nhanes3'; SEED, YEARS = 20261227, 20
EXAM = ['SEQN', 'DMARETHN', 'HSSEX', 'HSAGEIR', 'SDPPHASE', 'SDPPSU6', 'SDPSTRA6', 'WTPFEX6', 'PEPTECH', 'PEP6DR', 'PEP6E', 'PEPMNK1R', 'PEP7', 'PEP7A1R', 'PEP7A1L',
        'PEP7A2R', 'PEP7A2L', 'PEP8', 'PEP8A', 'PEP8B', 'BMPBMI', 'BMPHT', 'SPPFEV1', 'SPPFVC', 'SPPMANEU']
ADULT = ['SEQN', 'HAR1', 'HAR3', 'HAC1C', 'HAC1E', 'HAC1F', 'HAC1G', 'HAF10', 'HAD1', 'HAL6']
F = {'added': 'added lung sounds (rales, wheezes, rhonchi)', 'decreased': 'decreased breath sounds', 'systolic': 'systolic murmur', 'diastolic': 'diastolic murmur', 'irregular': 'irregular pulse'}
BASE = ['age', 'age2', 'female', 'black', 'mexican', 'other', 'smoke_now', 'smoke_former', 'bmi', 'bmi2', 'sbp', 'diabetes', 'hr10']
KNOWN = ['chf', 'mi', 'asthma', 'bronchitis', 'emphysema']


def columns(sas, names):
    """Column positions from the INPUT block of the CDC's own SAS program (the last 'NAME start[-end]' occurrence)."""
    t = (RAW / sas).read_text(errors='replace'); t = t[t.index('INPUT'):]
    out = {}
    for n in names:
        m = re.search(rf'^\s+{n}\s+(\d+)(?:-(\d+))?\s*$', t, re.M); assert m, n
        a = int(m[1]); out[n] = (a - 1, int(m[2] or a))
    return out


def fwf(dat, sas, names):
    c = columns(sas, names)
    return pd.read_fwf(RAW / dat, colspecs=[c[n] for n in names], names=names, header=None, dtype=float)


def cohort():
    E, A = fwf('exam.dat', 'exam.sas', EXAM), fwf('adult.dat', 'adult.sas', ADULT)
    M = pd.read_fwf(RAW / 'NHANES_III_MORT_2019_PUBLIC.dat', colspecs=[(0, 6), (14, 15), (15, 16), (16, 19), (45, 48)], names=['SEQN', 'elig', 'dead', 'cause', 'months'], header=None, na_values=['.', '...'])
    D = E.merge(A, on='SEQN').merge(M.astype(float), on='SEQN'); n0 = len(D)
    yes = lambda s, no=2: s.map({1: 1.0, no: 0.0})
    D['age'] = (D.HSAGEIR - 60) / 10; D['age2'] = D.age ** 2; D['female'] = (D.HSSEX == 2) * 1.0
    D['black'] = (D.DMARETHN == 2) * 1.0; D['mexican'] = (D.DMARETHN == 3) * 1.0; D['other'] = (D.DMARETHN == 4) * 1.0
    D['smoke_now'] = np.where(D.HAR1.isin([1, 2]), ((D.HAR1 == 1) & (D.HAR3 == 1)) * 1.0, np.nan); D['smoke_former'] = np.where(D.HAR1.isin([1, 2]), ((D.HAR1 == 1) & (D.HAR3 == 2)) * 1.0, np.nan)
    D['bmi'] = (D.BMPBMI.where(D.BMPBMI < 100) - 27) / 5; D['bmi2'] = D.bmi ** 2; D['sbp'] = (D.PEPMNK1R.where(D.PEPMNK1R < 300) - 130) / 10
    D['diabetes'] = D.HAD1.map({1: 1.0, 2: 0.0, 3: 0.0}); D['hr10'] = D.PEP6DR.where(D.PEP6DR < 200) / 10
    for k, v in dict(chf='HAC1C', mi='HAF10', asthma='HAC1E', bronchitis='HAC1F', emphysema='HAC1G', wheezeSaid='HAL6').items(): D[k] = yes(D[v])
    two = lambda a, b: np.where(D[a].isin([1, 2]) & D[b].isin([1, 2]), ((D[a] == 2) | (D[b] == 2)) * 1.0, np.nan)
    D['added'] = two('PEP7A2R', 'PEP7A2L'); D['decreased'] = two('PEP7A1R', 'PEP7A1L')
    D['sysGrade'] = D.PEP8A.where(D.PEP8A <= 6); D['diaGrade'] = D.PEP8B.where(D.PEP8B <= 6)
    D['systolic'] = (D.sysGrade > 0).where(D.sysGrade.notna()) * 1.0; D['diastolic'] = (D.diaGrade > 0).where(D.diaGrade.notna()) * 1.0; D['irregular'] = yes(D.PEP6E)
    ok = (D.SPPFEV1 < 8888) & (D.SPPFVC < 88888) & (D.SPPMANEU >= 2) & (D.SPPMANEU < 88)
    D['fev1h'] = np.where(ok, D.SPPFEV1 / 1000 / (D.BMPHT / 100) ** 2, np.nan); D['ratio'] = np.where(ok, D.SPPFEV1 / D.SPPFVC, np.nan)
    D['T'] = D.months / 12; D['E'] = (D.dead == 1) * 1.0
    steps = [('adults with an interview and an examination file', n0)]
    for txt, m in (('age 40–79', D.HSAGEIR.between(40, 79)), ('eligible for the death-record linkage', (D.elig == 1) & (D['T'] > 0)), ('chest and heart auscultation recorded', D[['added', 'decreased', 'systolic', 'diastolic']].notna().all(axis=1)),
                   ('pulse recorded, 40–140 /min', D.hr10.between(4, 14) & D.irregular.notna()), ('all covariates complete', D[BASE + KNOWN].notna().all(axis=1))):
        D = D[m.reindex(D.index)]; steps.append((txt, len(D)))
    return D.reset_index(drop=True), steps


REFS = [   # shown with the results (PubMed-checked 2026-12-27; published Nov 2025 – Dec 2026)
    {'cite': 'Dy ABC, et al. Lung function trajectories in young to mid-adult life predict premature mortality. Thorax, Dec 2026', 'doi': '10.1136/thorax-2025-224542', 'pmid': '43167081', 'why': 'Why spirometry is the next test: in 1,325 adults, a persistently low FEV1/FVC between 25 and 50 years carried 2.6 times the hazard of premature death.'},
    {'cite': 'Ekelund S, et al. Identifying undiagnosed COPD using machine learning-based classification. Respir Care, 2026', 'doi': '10.1177/19433654261429455', 'pmid': '41873608', 'why': 'States that about 80 % of people with COPD are undiagnosed; its model on NHANES 2007–2012 found 72 % of them, with many false alarms.'},
    {'cite': 'Kelshiker MA, et al. Triple cardiovascular disease detection with an artificial intelligence-enabled stethoscope (TRICORDER). Lancet, Feb 2026', 'doi': '10.1016/S0140-6736(25)02156-7', 'pmid': '41619752', 'why': 'Randomised trial in 205 UK practices: giving practices an AI stethoscope did not raise the number of heart-failure diagnoses (rate ratio 0.94, 0.86–1.02). A flag alone is not enough; it has to lead to a test.'},
    {'cite': 'Pleym K, et al. Cost-effectiveness of in-hospital motivational smoking cessation counselling and proactive referral. Addiction, 2026', 'doi': '10.1111/add.70460', 'pmid': '42098913', 'why': 'Counselling with arranged follow-up: 49.5 % had stopped smoking at 6 months against 24.5 % with brief advice.'},
    {'cite': 'Padrós-Valls R, et al. Nocturnal respiratory rate and variability predict long-term mortality in stable outpatients with cardiovascular risk factors. JACC Adv, Nov 2026', 'doi': '10.1016/j.jacadv.2026.103436', 'pmid': '43050815', 'why': 'In 5,679 adults, a high and variable breathing rate during sleep carried 2.8 times the 3-year hazard of death (adjusted, 1.88–4.15). Measured over a night, not during auscultation.'}]


def cox(D, cols, strata=None, weights=None):
    c = CoxPHFitter(); use = D[cols + ['T', 'E'] + ([strata] if strata else []) + ([weights, 'psu'] if weights else [])]
    c.fit(use, 'T', 'E', strata=[strata] if strata else None, weights_col=weights, cluster_col='psu' if weights else None, robust=bool(weights)); return c


def hr(c, k):
    s = c.summary.loc[k]; return {'hr': round(float(s['exp(coef)']), 2), 'ci': [round(float(s['exp(coef) lower 95%']), 2), round(float(s['exp(coef) upper 95%']), 2)], 'p': float(s['p'])}


def years(D, k):
    """Expected years lived in the first 20 years, average person of the cohort, with and without finding k (no strata: one baseline)."""
    c = cox(D, BASE + [k]); X = D[BASE + [k]].mean().to_frame().T; t = np.linspace(0, YEARS, 241); out = []
    for v in (0, 1):
        X[k] = v; s = c.predict_survival_function(X, times=t).iloc[:, 0].values; out += [float(((s[1:] + s[:-1]) / 2 * np.diff(t)).sum()), float(s[-1])]
    return out


def boot_years(a):
    D, k, seed = a; rng = np.random.default_rng(seed); r = []
    for _ in range(75):
        try: y = years(D.iloc[rng.integers(0, len(D), len(D))].reset_index(drop=True), k); r.append(y[2] - y[0])
        except Exception: pass
    return r


def wilson(k, n):
    z, p = 1.96, k / n; d = 1 + z * z / n; m, h = (p + z * z / 2 / n) / d, z * np.sqrt(p * (1 - p) / n + z * z / 4 / n / n) / d; return [round(100 * (m - h), 1), round(100 * (m + h), 1)]


def main():
    D, steps = cohort(); D['psu'] = D.SDPSTRA6 * 10 + D.SDPPSU6; D['w'] = D.WTPFEX6 / D.WTPFEX6.mean(); D['examiner'] = D.PEPTECH
    D['fev'] = (D.fev1h - D.fev1h.mean()) / D.fev1h.std(); D['obst'] = (D.ratio < .70).where(D.ratio.notna()) * 1.0
    print(steps, 'deaths', int(D.E.sum()), 'median follow-up', round(float(KaplanMeierFitter().fit(D['T'], 1 - D.E).median_survival_time_), 1))
    out = {'what': 'Physician-heard findings and survival, NHANES III adults 40–79 with deaths through 2019', 'generated': datetime.date.today().isoformat(), 'seed': SEED,
           'cohort': {'steps': steps, 'n': len(D), 'deaths': int(D.E.sum()), 'followYears': round(float(KaplanMeierFitter().fit(D['T'], 1 - D.E).median_survival_time_), 1), 'maxYears': round(float(D['T'].max()), 1),
                      'physicians': int(D.examiner.nunique()), 'largestShare': round(100 * float(D.examiner.value_counts(normalize=True).iloc[0]), 0)}, 'findings': []}
    with ProcessPoolExecutor(4) as ex:
        for k, name in F.items():
            pos = D[D[k] == 1]; r = {'id': k, 'name': name, 'n': len(pos), 'deaths': int(pos.E.sum()), 'pct': round(100 * float(D[k].mean()), 1)}
            r['ageSex'] = hr(cox(D, ['age', 'age2', 'female', k]), k); r['primary'] = hr(cox(D, BASE + [k], 'examiner'), k); r['known'] = hr(cox(D, BASE + KNOWN + [k], 'examiner'), k)
            r['weighted'] = hr(cox(D, BASE + [k], None, 'w'), k)
            if k in ('added', 'decreased'):
                S = D[D.fev.notna()].copy(); S['ratio10'] = S.ratio * 10; r['spirometry'] = {**hr(cox(S, BASE + ['fev', 'ratio10', k], 'examiner'), k), 'n': len(S)}
            y = years(D, k); b = sum(ex.map(boot_years, [(D, k, SEED + 10 * i + len(k)) for i in range(4)]), [])
            r['years'] = {'without': round(y[0], 1), 'with': round(y[2], 1), 'lost': round(y[0] - y[2], 1), 'ci': [round(float(-np.percentile(b, 97.5)), 1), round(float(-np.percentile(b, 2.5)), 1)], 'alive20Without': round(100 * y[1]), 'alive20With': round(100 * y[3])}
            out['findings'].append(r)
    ps = sorted(out['findings'], key=lambda r: r['primary']['p']); run = 0
    for i, r in enumerate(ps): run = max(run, min(1, r['primary']['p'] * (len(ps) - i))); r['pHolm'] = run; r['associated'] = bool(run < .05)
    for r in out['findings']: print(r['id'], r['n'], r['deaths'], 'age-sex', r['ageSex'], 'primary', r['primary'], 'holm', round(r['pHolm'], 5), 'known', r['known'], 'weighted', r['weighted'], 'spiro', r.get('spirometry'), r['years'])
    # murmur grade, pulse
    G = D.copy(); G['soft'] = G.sysGrade.between(1, 2) * 1.0; G['loud'] = (G.sysGrade >= 3) * 1.0; c = cox(G, BASE + ['soft', 'loud'], 'examiner')
    out['murmurGrade'] = [{'grade': 'I–II', 'n': int(G.soft.sum()), **hr(c, 'soft')}, {'grade': 'III–VI', 'n': int(G.loud.sum()), **hr(c, 'loud')}]; out['pulse'] = hr(cox(D, BASE, 'examiner'), 'hr10'); print(out['murmurGrade'], out['pulse'])
    # added value across survey phases
    b0 = ['age', 'age2', 'female', 'smoke_now', 'smoke_former', 'bmi', 'bmi2', 'hr10']; b1 = b0 + list(F); tr, te = D[D.SDPPHASE == 1], D[D.SDPPHASE == 2].copy()
    m0, m1 = cox(tr, b0), cox(tr, b1); te['s0'], te['s1'] = m0.predict_partial_hazard(te), m1.predict_partial_hazard(te); C = lambda x, s: concordance_index(x['T'], -x[s], x.E); rng = np.random.default_rng(SEED); d = []
    for _ in range(500): x = te.iloc[rng.integers(0, len(te), len(te))]; d.append(C(x, 's1') - C(x, 's0'))
    ci = [round(float(q), 4) for q in np.percentile(d, [2.5, 97.5])]
    out['added'] = {'train': len(tr), 'test': len(te), 'testDeaths': int(te.E.sum()), 'cBase': round(C(te, 's0'), 4), 'cHeard': round(C(te, 's1'), 4), 'gain': round(C(te, 's1') - C(te, 's0'), 4), 'ci': ci, 'adds': bool(ci[0] > 0)}; print(out['added'])
    few = [k for k in F if tr[k].sum() < 20]; bp = b0 + [k for k in F if k not in few]; mp = cox(tr, bp) if few else m1; te['sp'] = mp.predict_partial_hazard(te)
    r10 = 1 - mp.predict_survival_function(te, times=[10]).iloc[0].values; te['q'] = pd.qcut(r10, 5, labels=False); te['r10'] = r10
    s0 = mp.predict_survival_function(pd.DataFrame([{c: 0. for c in bp}]), times=list(range(YEARS + 1))).iloc[:, 0].values
    ex_ = {c: 0. for c in bp} | {'age': .5, 'age2': .25, 'female': 1., 'hr10': 7.8, 'bmi': .2, 'bmi2': .04, 'smoke_now': 1., 'added': 1.}
    out['person'] = {'vars': bp, 'coef': {c: float(mp.params_[c]) for c in bp}, 's0': [float(v) for v in s0], 'leftOut': few, 'mean': {**{c: round(float(D[c].mean()), 3) for c in ('female', 'smoke_now', 'smoke_former', 'hr10')}, 'bmi': 5 * round(float(D.bmi.mean()), 3) + 27}, 'n1': {k: int(tr[k].sum()) for k in F}, 'c': round(C(te, 'sp'), 4),
        'transform': 'age (y − 60)/10 and its square; bmi (BMI − 27)/5 and its square; hr10 pulse/10; the rest 0/1', 'check': {'x': ex_, 's': [float(v) for v in mp.predict_survival_function(pd.DataFrame([ex_]), times=[10, 20]).iloc[:, 0].values]},
        'calibration10': [{'pred': round(float(g.r10.mean()), 3), 'obs': round(1 - float(KaplanMeierFitter().fit(g['T'], g.E).predict(10)), 3), 'n': len(g)} for _, g in te.groupby('q')]}; print({k: v for k, v in out['person'].items() if k not in ('s0', 'coef')}); print({k: round(float(np.exp(v)), 2) for k, v in out['person']['coef'].items()})
    # what the next test finds
    S = D[D.obst.notna()]; told = S[['asthma', 'bronchitis', 'emphysema']].max(axis=1); rows = []
    for name, m in (('added sounds heard', S.added == 1), ('decreased breath sounds', S.decreased == 1), ('either lung finding', (S.added == 1) | (S.decreased == 1)), ('no lung finding', (S.added == 0) & (S.decreased == 0))):
        n, k = int(m.sum()), int(S[m].obst.sum()); u = int(((S.obst == 1) & m & (told == 0)).sum()); rows.append({'group': name, 'n': n, 'obstructed': k, 'pct': round(100 * k / n, 1), 'ci': wilson(k, n), 'neverTold': u, 'neverToldPct': round(100 * u / max(1, k), 1)})
    e = (S.added == 1) | (S.decreased == 1); out['nextTest'] = {'n': len(S), 'rows': rows, 'sens': round(100 * float(S[S.obst == 1].pipe(lambda x: ((x.added == 1) | (x.decreased == 1)).mean())), 1), 'spec': round(100 * float((~e[S.obst == 0]).mean()), 1),
        'saidWheeze': {'n': int((S.wheezeSaid == 1).sum()), 'pct': round(100 * float(S[S.wheezeSaid == 1].obst.mean()), 1)}}; print(json.dumps(out['nextTest'], ensure_ascii=False))
    # survival curves for the chart: average person, with and without each associated finding (primary covariates)
    t = list(range(0, YEARS + 1)); out['curves'] = {'years': t}
    for k in F:
        c = cox(D, BASE + [k]); X = D[BASE + [k]].mean().to_frame().T; s = []
        for v in (0, 1): X[k] = v; s.append([round(100 * float(q), 1) for q in c.predict_survival_function(X, times=t).iloc[:, 0].values])
        out['curves'][k] = s
    out['averagePerson'] = {'age': round(float(D.HSAGEIR.mean()), 1), 'female': round(100 * float(D.female.mean())), 'smokers': round(100 * float(D.smoke_now.mean()))}
    json.dump({f: {'bytes': (RAW / f).stat().st_size, 'sha256': hashlib.sha256((RAW / f).read_bytes()).hexdigest()} for f in ('exam.dat', 'adult.dat', 'exam.sas', 'adult.sas', 'NHANES_III_MORT_2019_PUBLIC.dat')}, open(META / 'nhanes3_files.json', 'w'), indent=1)
    json.dump(out, open(META / 'nhanes3_auscultation.json', 'w'), indent=1, ensure_ascii=False); print('->', META / 'nhanes3_auscultation.json')


if __name__ == '__main__': main()
