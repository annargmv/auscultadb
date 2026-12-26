"""Does resting heart rate carry the same information about survival in another country? NHANES model, frozen, on CODE-15% (Brazil)
→ meta/code15_validation.json

The Longevity model (longevity_train.py) was built and tested on NHANES, a sample of the US population. CODE-15% holds one resting ECG and up
to 7.7 years of mortality follow-up for patients of a public telehealth network in Minas Gerais, Brazil (2010–2016): other country,
other health system, heart rate from the ECG instead of a pulse count. It has no wheeze, BMI or smoking, so only the heart-rate part of the
model can be tested: B = Cox(age, sex, heart rate) against A = Cox(age, sex), both fitted on NHANES 1999–2006 exactly as in longevity_train.py
and applied here without refitting.

Rules fixed BEFORE the first result:
  * cohort: the first exam of each patient (the one that carries follow-up), age 40–79 and heart rate 40–140 /min as in NHANES;
  * REPLICATES if both hold: (1) the frozen B ranks survival better than the frozen A here, 95 % CI of the C-index difference above 0; (2) heart
    rate refitted here with age and sex has a hazard ratio per 10 beats/min whose 95 % CI lies above 1;
  * sensitivity analyses, reported whatever they show: without atrial fibrillation; only ECGs read as normal; without the first year of
    follow-up (acute illness raises the heart rate shortly before death);
  * calibration of the frozen B at 3 years (median follow-up is 3.5) by tenth of risk: reported, not a pass mark — the level of risk differs between a US
    population sample and patients sent for an ECG;
  * dose–response: hazard ratio by band of heart rate against 60–69 /min, adjusted for age and sex, the same bands in both cohorts.
An association in both countries is not proof that lowering the heart rate prolongs life.

  python3 pipeline/code15_validate.py        # ~2 min; needs meta/code15_hr.csv.gz (code15_prep.py) and meta/nhanes_cohort.csv
"""
import json, datetime
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd
from lifelines import CoxPHFitter, KaplanMeierFitter
from lifelines.utils import concordance_index
from paths import META
from longevity_train import cohort as nhanes, risk_at

SEED, B, HOR = 20261228, 200, 36
BANDS = [('<60', 0, 60), ('60–69', 60, 70), ('70–79', 70, 80), ('80–89', 80, 90), ('≥90', 90, 999)]


def code15():
    D = pd.read_csv(META / 'code15_hr.csv.gz'); n0 = len(D); D = D[D.age.between(40, 79)]; n1 = len(D); D = D[D.hr.between(40, 140) & (D.timey > 0)].copy()
    D['female'] = (~D.is_male.astype(bool)).astype(int); D['hr10'] = D.hr / 10; D['T'] = D.timey * 12; D['E'] = D.death.astype(bool).astype(int); D['bpm'] = D.hr
    return D, {'patients': n0, 'aged40to79': n1, 'analysed': len(D), 'deaths': int(D.E.sum()), 'medianFollowUpYears': round(float(D.timey.median()), 1), 'medianHr': float(D.hr.median()), 'medianAge': float(D.age.median()), 'femalePct': round(100 * float(D.female.mean()), 1)}


def _boot(a):
    s, T, E, x, z = a; i = np.random.default_rng(s).integers(0, len(T), len(T)); return concordance_index(T[i], -x[i], E[i]) - concordance_index(T[i], -z[i], E[i])


def per10(D):
    c = CoxPHFitter().fit(D[['age', 'female', 'hr10', 'T', 'E']], 'T', 'E'); s = c.summary.loc['hr10']; r = lambda v: round(float(np.exp(v)), 3)
    return {'n': int(len(D)), 'deaths': int(D.E.sum()), 'hr': r(s['coef']), 'lo': r(s['coef lower 95%']), 'hi': r(s['coef upper 95%'])}


def bands(D):
    X = D[['age', 'female', 'T', 'E']].copy(); names = [b for b in BANDS if b[0] != '60–69']
    for k, (_, lo, hi) in enumerate(names): X[f'b{k}'] = ((D.bpm >= lo) & (D.bpm < hi)).astype(int)
    s = CoxPHFitter().fit(X, 'T', 'E').summary; r = lambda v: round(float(np.exp(v)), 2); o = {n[0]: {'hr': r(s.loc[f'b{k}', 'coef']), 'lo': r(s.loc[f'b{k}', 'coef lower 95%']), 'hi': r(s.loc[f'b{k}', 'coef upper 95%'])} for k, n in enumerate(names)}
    return [{'band': n, 'n': int(((D.bpm >= lo) & (D.bpm < hi)).sum()), 'deaths': int(D.E[(D.bpm >= lo) & (D.bpm < hi)].sum()), **(o.get(n) or {'hr': 1.0, 'lo': None, 'hi': None})} for n, lo, hi in BANDS]


def main():
    N = nhanes(); N['bpm'] = N.BPXPLS; tr = N[N.cycle <= 2005]; D, flow = code15(); print(flow, flush=True)
    fA, fB = CoxPHFitter().fit(tr[['age', 'female', 'T', 'E']], 'T', 'E'), CoxPHFitter().fit(tr[['age', 'female', 'hr10', 'T', 'E']], 'T', 'E')
    D['lA'] = fA.predict_log_partial_hazard(D[['age', 'female']]).values; D['lB'] = fB.predict_log_partial_hazard(D[['age', 'female', 'hr10']]).values
    T, E, x, z = D['T'].values, D.E.values, D.lB.values, D.lA.values; cA, cB = concordance_index(T, -z, E), concordance_index(T, -x, E)
    with ProcessPoolExecutor(4) as pool: d = list(pool.map(_boot, [(SEED + k, T, E, x, z) for k in range(B)], chunksize=5))
    dC = {'value': round(cB - cA, 4), 'ci': [round(float(np.percentile(d, q)), 4) for q in (2.5, 97.5)]}
    D['risk'] = risk_at(fB, D[['age', 'female', 'hr10']], HOR); D['dec'] = pd.qcut(D.risk, 10, labels=False); cal = []
    for _, g in D.groupby('dec'): km = KaplanMeierFitter().fit(g['T'], g.E); cal.append({'pred': round(float(g.risk.mean()), 4), 'obs': round(float(1 - km.survival_function_at_times(HOR).iloc[0]), 4), 'n': int(len(g))})
    L = D[D['T'] > 12].copy(); L['T'] -= 12; main10 = per10(D)
    out = {'generated': datetime.datetime.now(datetime.timezone.utc).isoformat(), 'source': 'CODE-15% (Ribeiro et al., Zenodo doi 10.5281/zenodo.4916206), CC BY 4.0; read from the Hugging Face mirror dronefreak/CODE-15', 'cohort': flow,
           'frozen': {'trainedOn': 'NHANES 1999–2006', 'cAgeSex': round(cA, 4), 'cWithHr': round(cB, 4), 'delta': dC, 'calibration': cal, 'horizonMonths': HOR},
           'per10': main10, 'per10Nhanes': per10(N), 'sensitivity': {'noAF': per10(D[~D.AF.astype(bool)]), 'normalEcg': per10(D[D.normal_ecg.astype(bool)]), 'afterFirstYear': per10(L)},
           'bands': {'brazil': bands(D), 'us': bands(N)}, 'replicates': bool(dC['ci'][0] > 0 and main10['lo'] > 1)}
    (META / 'code15_validation.json').write_text(json.dumps(out, indent=1, ensure_ascii=False)); print(json.dumps({k: v for k, v in out.items() if k not in ('source', 'generated')}, ensure_ascii=False))


if __name__ == '__main__':
    main()
