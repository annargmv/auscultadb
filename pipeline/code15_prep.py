"""CODE-15% → resting heart rate from the ECG of 233,647 patients with mortality follow-up → meta/code15_hr.csv.gz

Data: Ribeiro et al., CODE-15%, Zenodo doi 10.5281/zenodo.4916206, CC BY 4.0 (Telehealth Network of Minas Gerais, Brazil,
2010–2016). The Zenodo host is not on this environment's network allowlist, so the tracings are read from the Hugging Face
mirror dronefreak/CODE-15 (unofficial; its card states that every file was checked against Zenodo's MD5 and every sample read
back for equality). 18 parquet shards of 2.5 GB: each is downloaded, reduced to one heart rate per patient, and deleted.

Only each patient's FIRST exam is used: it is the one that carries `death` and `timey` (years to death or end of follow-up).

Heart rate: 8 independent leads (I, II, V1–V6), 5–25 Hz, squared slope summed over leads, 80-ms moving average, peaks at least
0.30 s apart and above 30 % of the typical beat height; rate = 60 / median interval. A second, independent estimate comes from
the autocorrelation of the same trace. Nothing here looks at death.

Quality rule fixed before the first run: the extraction is usable only if ≥ 95 % of exams labelled sinus tachycardia (ST)
measure > 95 /min and ≥ 95 % of exams labelled sinus bradycardia (SB) measure < 60 /min.

  python3 pipeline/code15_prep.py            # ~10 min, needs huggingface.co; resumable per shard (build/code15/hr_XX.csv)
"""
import json, os, sys, time, datetime
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import numpy as np, pandas as pd
from scipy.signal import butter, sosfiltfilt, find_peaks
from paths import ROOT, META

REPO, N_SHARDS, FS = 'dronefreak/CODE-15', 18, 400
WORK = ROOT / 'build' / 'code15'; LEADS = [0, 1, 6, 7, 8, 9, 10, 11]
SOS = butter(2, [5, 25], 'band', fs=FS, output='sos')
META_COLS = ['exam_id', 'patient_id', 'age', 'is_male', 'nn_predicted_age', 'normal_ecg', 'death', 'timey', '1dAVb', 'RBBB', 'LBBB', 'SB', 'AF', 'ST']


def heart_rates(X, a0, a1):
    """X (n, 8, 4096) → (rate from peaks, rate from autocorrelation, beats) per exam."""
    Y = sosfiltfilt(SOS, X, axis=-1); D = np.diff(Y, axis=-1, prepend=Y[..., :1]) ** 2
    D /= np.percentile(D, 99, axis=-1, keepdims=True) + 1e-12; E = D.sum(1)
    k = int(0.08 * FS); c = np.cumsum(np.pad(E, ((0, 0), (k, 0))), axis=-1); E = (c[:, k:] - c[:, :-k]) / k
    out = []
    for e, s, t in zip(E, a0, a1):
        e = e[max(0, s) + 80:max(0, t) - 80]                       # drop 0.2 s at both ends of the recorded part (filter edges, padding)
        if len(e) < 5 * FS: out.append((np.nan, np.nan, 0)); continue
        w = int(1.2 * FS); ref = np.median([e[i:i + w].max() for i in range(0, len(e) - w + 1, w)])
        p, _ = find_peaks(e, height=0.3 * ref, distance=int(0.30 * FS)); hr = 60 * FS / np.median(np.diff(p)) if len(p) >= 4 else np.nan
        z = e - e.mean(); n = 1 << int(np.ceil(np.log2(2 * len(z)))); F = np.fft.rfft(z, n); ac = np.fft.irfft(F * np.conj(F), n)[:int(2.0 * FS)]
        ac /= np.arange(len(z), len(z) - len(ac), -1); lo = int(0.30 * FS); q, _ = find_peaks(ac[lo:]); q = q + lo
        ha = 60 * FS / q[ac[q] >= 0.75 * ac[q].max()][0] if len(q) and ac[q].max() > 0 else np.nan
        out.append((hr, ha, len(p)))
    return out


def group(args):
    import pyarrow.parquet as pq
    path, g = args; f = pq.ParquetFile(path); T = f.read_row_group(g)
    M = T.select(META_COLS + ['active_start', 'active_end', 'is_empty']).to_pandas(); keep = np.where(M.death.notna() & ~M.is_empty)[0]
    if not len(keep): return M.iloc[:0]
    S = T.column('signal').take(keep).combine_chunks(); flat = S.storage if hasattr(S, 'storage') else S
    X = flat.flatten().flatten().to_numpy(zero_copy_only=False).reshape(len(keep), 12, 4096)[:, LEADS].astype(np.float32)
    M = M.iloc[keep].reset_index(drop=True); R = heart_rates(X, M.active_start.values, M.active_end.values)
    M['hr'], M['hr_ac'], M['beats'] = [np.round([r[i] for r in R], 1) for i in range(3)]
    return M.drop(columns=['active_start', 'active_end', 'is_empty'])


def fetch(i):
    from huggingface_hub import hf_hub_download
    return hf_hub_download(REPO, f'data/train-{i:05d}-of-{N_SHARDS:05d}.parquet', repo_type='dataset', token=os.environ.get('HF_TOKEN', 'proxy-injected'), local_dir=str(WORK))


def main():
    import pyarrow.parquet as pq
    WORK.mkdir(parents=True, exist_ok=True); todo = [i for i in range(N_SHARDS) if not (WORK / f'hr_{i:02d}.csv').exists()]; t0 = time.time()
    with ThreadPoolExecutor(1) as dl, ProcessPoolExecutor(4) as pool:
        nxt = dl.submit(fetch, todo[0]) if todo else None
        for k, i in enumerate(todo):
            path = nxt.result(); nxt = dl.submit(fetch, todo[k + 1]) if k + 1 < len(todo) else None      # the next shard downloads while this one is measured
            D = pd.concat(pool.map(group, [(path, g) for g in range(pq.ParquetFile(path).metadata.num_row_groups)]))
            D.to_csv(WORK / f'hr_{i:02d}.csv', index=False); os.remove(path); print(f'shard {i + 1}/{N_SHARDS}: {len(D)} patients, {time.time() - t0:.0f} s', flush=True)
    D = pd.concat([pd.read_csv(WORK / f'hr_{i:02d}.csv') for i in range(N_SHARDS)]).sort_values('exam_id')
    ok = D.hr.between(30, 220); st, sb = D[D.ST & ok], D[D.SB & ok]
    Q = {'generated': datetime.datetime.now(datetime.timezone.utc).isoformat(), 'patients': int(len(D)), 'uniquePatients': int(D.patient_id.nunique()), 'measured': int(ok.sum()),
         'stAbove95': round(100 * float((st.hr > 95).mean()), 1), 'nST': int(len(st)), 'sbBelow60': round(100 * float((sb.hr < 60).mean()), 1), 'nSB': int(len(sb)),
         'agreeWithin5': round(100 * float(((D.hr - D.hr_ac).abs() <= 5)[ok & ~D.AF].mean()), 1), 'medianHr': float(D.hr[ok].median())}
    Q['usable'] = bool(Q['stAbove95'] >= 95 and Q['sbBelow60'] >= 95); print(json.dumps(Q, indent=1))
    D = D[['age', 'is_male', 'hr', 'death', 'timey', 'AF', 'normal_ecg']].reset_index(drop=True); D['timey'] = D.timey.round(3)      # what the validation needs; exam and patient numbers are left out
    D.to_csv(META / 'code15_hr.csv.gz', index=False, compression={'method': 'gzip', 'mtime': 0}); (META / 'code15_quality.json').write_text(json.dumps(Q, indent=1))
    if not Q['usable']: sys.exit('heart-rate extraction failed its quality rule')


if __name__ == '__main__':
    main()
