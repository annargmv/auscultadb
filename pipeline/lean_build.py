"""Lean presentation version → lean/ (a separate static site; web/ is untouched).

A short brief for a clinician: only the skills that at least mostly work, a batch of 10 real recordings with each
output shown next to its own validation, and conclusions written from the numbers. Every number is read from an existing
result file — nothing is typed in:
  web/data/cnn_murmur.json, models.json, discover.json (hrv)   validated on held-out children / KAUH adults
  meta/cinc2016_validation.json                                adult heart sounds + simultaneous ECG (PhysioNet/CinC 2016)
  meta/respdbtr_validation.json                                adult COPD patients, GOLD 0–4 (RespiratoryDatabase@TR)

Batch selection (fixed before looking at any output, seed 20261121): within each group one recording is drawn at random;
every output is shown whatever it is.
  3 adult heart  CinC set a normal (with ECG), set a abnormal (valve / murmur, with ECG), set c abnormal (AS or MR, ~75 y)
  2 child heart  CirCor, patients the murmur network never saw: one with a murmur (a murmur valve), one without
  4 adult lung   KAUH diaphragm mode: healthy, asthma, COPD, heart failure
  1 adult lung   RespiratoryDatabase@TR, GOLD 4, one random channel of 12
Audio: base64 MP3 bundles (8 kHz, 32 kbps), like web/audio. Licences: CirCor and CinC ODC-By 1.0; KAUH and TR CC BY 4.0.

  python3 pipeline/lean_build.py
"""
import base64, json, math, shutil, subprocess, tempfile, datetime
from pathlib import Path
import numpy as np, pandas as pd
from paths import ROOT, META, FEATURES, WEB_DATA
from encode_audio import FFMPEG

SEED = 20261121; OUT = ROOT / 'lean'; rng = np.random.default_rng(SEED)
WEB = ROOT / 'web'; CINC = ROOT / 'raw' / 'cinc2016' / 'cinc'; TR = ROOT / 'raw' / 'respdbtr' / 'RespiratoryDatabase@TR'
pct = lambda v: f"{v:.0f} %" if v >= 10 else f"{v:.1f} %"


def near(p, t):
    """Percentage with one decimal when rounding would make it look equal to the flag level."""
    return f"{100 * p:.1f} %" if t is not None and round(100 * p) == round(100 * t) else f"{round(100 * p)} %"


def ci(a): return f"{a['value']} ({a['lo']}–{a['hi']})"


def auc_words(v):
    return 'excellent' if v >= 0.9 else 'good' if v >= 0.8 else 'moderate' if v >= 0.7 else 'weak' if v >= 0.6 else 'close to chance'


def logreg(m, x):
    mo = m['model']; z = []
    v = [(mo['median'][i] if (x[i] is None or (isinstance(x[i], float) and math.isnan(x[i]))) else x[i]) for i in range(len(x))]
    v = [(v[i] - mo['mean'][i]) / mo['scale'][i] for i in range(len(v))]
    for k in range(len(mo['coef'])): z.append(sum(c * q for c, q in zip(mo['coef'][k], v)) + mo['intercept'][k])
    mx = max(z); e = [math.exp(q - mx) for q in z]; s = sum(e); return [q / s for q in e]


def mp3_from_wav(src):
    with tempfile.TemporaryDirectory() as d:
        o = Path(d) / 'a.mp3'
        subprocess.run([FFMPEG, '-loglevel', 'error', '-y', '-i', str(src), '-ar', '8000', '-ac', '1', '-b:a', '32k', str(o)], check=True)
        return base64.b64encode(o.read_bytes()).decode()


def pick(seq): seq = sorted(seq, key=str); return seq[int(rng.integers(0, len(seq)))]


def main():
    (OUT / 'data' / 'brief.json').unlink(missing_ok=True); shutil.rmtree(OUT / 'audio', ignore_errors=True)   # keep other pages' data (onepager.json)
    (OUT / 'data').mkdir(parents=True, exist_ok=True); (OUT / 'audio').mkdir(parents=True)
    I = json.loads((WEB_DATA / 'index.json').read_text()); P = {p['key']: p for p in I['patients']}
    MJ = json.loads((WEB_DATA / 'models.json').read_text()); HM = next(m for m in MJ['models'] if m['id'] == 'heart_murmur'); LS = next(m for m in MJ['models'] if m['id'] == 'lung_sound')
    CN = json.loads((WEB_DATA / 'cnn_murmur.json').read_text()); thr = CN['threshold']; T = CN['test']
    SEG = json.loads((WEB_DATA / 'discover.json').read_text())['hrv']['segmenter']
    CV = json.loads((META / 'cinc2016_validation.json').read_text()); TV = json.loads((META / 'respdbtr_validation.json').read_text()); EP = json.loads((META / 'eph_validation.json').read_text())
    ext = LS['external']; kc = next(c for c in ext['perClass'] if c['class'].startswith('continuous')); kf = next(f for f in ext['flags'] if f['class'].startswith('continuous'))
    cdb = {r['db']: r for r in CV['murmur']['all']}; ecg = CV['ecg']; hrA, hrvA = EP['heartRate'], EP['rmssd']; hrC = ecg['heartRate']; hrR = EP['recordLevel']['heartRate']
    band = {b['band']: b for b in SEG['byBand']}
    BT = json.loads((META / 'beats_adult_validation.json').read_text()); bo, be = BT['overall'], BT['ecg']; bc, ec = bo['checked'], be['checked']; nPass = sum(1 for d in BT['byDb'] if d['checked']['heartRate'].get('pass'))
    BR_ = {json.loads(l)['name']: json.loads(l) for l in open(FEATURES / 'beats_adult.jsonl')}
    RC = json.loads((META / 'code15_validation.json').read_text()); AN = json.loads((META / 'adult_network.json').read_text()); an = AN['summary']; anDb = {r['db']: r for r in AN['byDb']}

    # validation sentences, one per skill, used beside every output of that skill
    V = {
        'murmur_child': f"{T['patients']} children never seen in training: AUC {T['auc']['value']} ({auc_words(T['auc']['value'])}); at this flag it finds {pct(T['sens']['value'])} of murmurs and leaves {pct(T['spec']['value'])} of normal valves unflagged.",
        'hr_child': f"Against experts' beat marks ({SEG['seg']['hr']['n']:,} recordings): ICC {SEG['seg']['hr']['icc']}, {pct(SEG['seg']['hr']['within5bpm'])} within 5 bpm.",
        'hrv_child': f"Against experts' beats: ICC {band['Child']['icc']} in children, bias {band['Child']['bias']} ms; not valid in infants.",
        'hr_adult': f"{bc['heartRate']['n']:,} adult recordings against hand-corrected beat marks: ICC {bc['heartRate']['icc']}, {bc['heartRate']['within5']} % within 5 bpm; {ec['heartRate']['n']} against an ECG: 95 % of differences between {ec['heartRate']['loa'][0]} and {ec['heartRate']['loa'][1]} bpm. Withheld when the beats are too irregular to trust ({100 - bc['reportedPct']:.0f} % of recordings).",
        'hrv_adult': (f"Adult RMSSD against an ECG: ICC {hrvA['icc']} (EPHNOGRAM, bias {hrvA['bias']} ms) and {ec['rmssd']['icc']} (CinC set a, bias {ec['rmssd']['bias']} ms). {'Passes' if hrvA['pass'] and ec['rmssd']['pass'] else 'Does not meet'} the rule set beforehand (ICC ≥ 0.75, bias ≤ 10 ms), so it is {'' if hrvA['pass'] and ec['rmssd']['pass'] else 'not '}shown for adults." if hrvA else 'RMSSD could not be measured on enough adult recordings.'),
        'wheeze_adult': f"{ext['n']} KAUH patients (12–90 y), model frozen beforehand: AUC {kc['auc']['value']} ({auc_words(kc['auc']['value'])}); finds {pct(kf['sens']['value'])} of wheeze or rhonchi, leaves {pct(kf['spec']['value'])} of others unflagged.",
    }
    for db in 'ac':
        r = cdb.get(db)
        if r: V[f'murmur_adult_{db}'] = f"Adults in this database ({r['recordings']} recordings, never trained on): AUC {r['auc']['value']} ({auc_words(r['auc']['value'])}); at the children's flag it finds {pct(r['sens']['value'])} of abnormal and leaves {pct(r['spec']['value'])} of normal unflagged." + (f" Age alone separates its groups just as well (median {r['ageOnly']['medianAbnormal']:.0f} against {r['ageOnly']['medianNormal']:.0f} years), so part of this may be age." if r.get('ageOnly') and r['ageOnly']['auc'] >= r['auc']['value'] else '')
    k = '' if an['adopted'] else 'Child'; V['murmur_adult'] = f"{'Adult network, each database left out of training in turn' if an['adopted'] else 'Trained on children, tested unchanged on'}{',' if an['adopted'] else ''} {len(AN['byDb'])} adult databases{' tested' if an['adopted'] else ''}: mean AUC {an['auc' + k]:.2f} ({auc_words(an['auc' + k])}), from {min(r['auc' + k] for r in AN['byDb']):.2f} to {max(r['auc' + k] for r in AN['byDb']):.2f} depending on the stethoscope and the patients."

    cases = []
    # ---- adult heart, CinC
    R = [json.loads(l) for l in open(FEATURES / 'cinc2016.jsonl')]; pairs = {p['name']: p for p in ecg['pairs']}
    for db, y, title in (('a', -1, 'Adult heart — normal'), ('a', 1, 'Adult heart — valve disease or murmur'), ('c', 1, 'Adult heart — aortic stenosis or mitral regurgitation')):
        pool = [r for r in R if r['db'] == db and r['y'] == y and r['cnnP'] is not None and (db != 'a' or r['name'] in pairs and pairs[r['name']]['hrPcg'] and pairs[r['name']]['hrEcg'])]
        r = pick([q['name'] for q in pool]); r = next(q for q in pool if q['name'] == r)
        cid = f"cinc-{r['name']}"; (OUT / 'audio' / f'{cid}.json').write_text(json.dumps({f"{r['name']}.mp3": mp3_from_wav(CINC / f'training-{db}' / f"{r['name']}.wav")}))
        outs = [{'skill': 'Murmur network', 'value': near(r['cnnP'], None), 'flag': False, 'flagText': 'no flag level for adults', 'validation': V[f'murmur_adult_{db}']}]   # the flag level is the children's; adults need one per stethoscope
        bt = BR_.get(r['name'])                  # beats of this recording: ours, the hand-corrected reference and, where two R-peak detectors agree, the ECG
        if bt and bt['hr']:
            ok = bt['cf'] >= BT['cleanMin']; ref = ([f"hand-marked beats {round(bt['hrRef'])}"] if bt['hrRef'] else []) + ([f"ECG {round(bt['hrEcg'])}"] if bt.get('hrEcg') else [])
            outs.append({'skill': 'Heart rate', 'value': f"{round(bt['hr'])} bpm" if ok else 'withheld', 'ref': ' · '.join(ref) + ' bpm' if ref else None, 'validation': V['hr_adult'], **({} if ok else {'withheld': True})})
        if db == 'a':
            pp = pairs[r['name']]
            if hrvA and hrvA['pass'] and pp['rmssdPcg'] is not None: outs.append({'skill': 'HRV (RMSSD)', 'value': f"{pp['rmssdPcg']} ms", 'ref': f"ECG {pp['rmssdEcg']} ms" if pp['rmssdEcg'] is not None else None, 'validation': V['hrv_adult']})
        cases.append({'id': cid, 'group': 'heart', 'adult': True, 'positive': y == 1, 'title': title, 'who': CV_DB_WHO[db], 'reference': 'Confirmed cardiac diagnosis (Challenge label: abnormal)' if y == 1 else 'Normal (Challenge label)',
                      'source': 'PhysioNet/CinC 2016, set ' + db, 'licence': 'ODC-By 1.0', 'file': f"{r['name']}.mp3", 'dur': r['dur'], 'outputs': outs})
    # ---- child heart, CirCor (held-out patients only)
    test = set(HM['testPids']); per = SEG['perRecording']
    import train_cnn as TC, cnn_eval as CE
    net = CE.load_net(CN); idx = {json.loads(l)['name']: json.loads(l) for l in open(TC.CNN / 'index.jsonl')}; F = np.fromfile(TC.CNN / 'spec.f32', dtype='<f4').reshape(-1, TC.BINS)
    for mur, title in (('Present', 'Child heart — murmur'), ('Absent', 'Child heart — no murmur')):
        pool = [p for p in I['patients'] if p['src'] == 'circor' and p['pid'] in test and p.get('ageBand') == 'Child' and p['murmur'] == mur]
        p = P[pick([q['key'] for q in pool])]
        sites = [s for s in p['sites'] if (s['record'] == 'Murmur') == (mur == 'Present') and s['name'] in idx and idx[s['name']]['nF'] >= TC.WIN and s['name'] in per]
        s = sorted(sites, key=lambda q: 'AV PV TV MV'.split().index(q['loc']))[0]
        rr = idx[s['name']]; prob = float(TC.score(net, [{**rr, 'Z': TC.norm(F[rr['offset']:rr['offset'] + rr['nF']].astype(np.float64))}])[0])
        h = per[s['name']]; cid = f"circor-{s['name']}"
        b = json.loads((WEB / 'audio' / f"{p['key']}.json").read_text()); fn = f"{s['name']}.mp3"; (OUT / 'audio' / f'{cid}.json').write_text(json.dumps({fn: b[fn]}))
        outs = [{'skill': 'Murmur network', 'value': near(prob, thr), 'level': thr, 'flag': prob >= thr, 'flagText': 'flagged' if prob >= thr else 'not flagged', 'validation': V['murmur_child']},
                {'skill': 'Heart rate', 'value': f"{round(h['hr'])} bpm", 'validation': V['hr_child']}]
        if h.get('rmssd') is not None: outs.append({'skill': 'HRV (RMSSD)', 'value': f"{h['rmssd']} ms", 'validation': V['hrv_child']})
        m_ = next((q for q in (p.get('sys') or {}, p.get('dia') or {}) if q.get('timing')), {})   # systolic description, or the diastolic one when the murmur is diastolic
        ref = ('Murmur at this valve (expert)' + (f": {m_['timing'].lower()}, grade {m_['grading']}" + (f", {m_['quality'].lower()}" if m_.get('quality') else '') if m_ else '')) if mur == 'Present' else 'No murmur (expert)'
        cases.append({'id': cid, 'group': 'heart', 'adult': False, 'positive': mur == 'Present', 'title': title, 'who': f"Child, {p.get('age')} y band, {'male' if p.get('sex') == 'M' else 'female'} · {s['site']}",
                      'reference': ref, 'source': 'CirCor DigiScope (PhysioNet)', 'licence': 'ODC-By 1.0', 'file': fn, 'dur': None, 'outputs': outs})
    # ---- adult lung, KAUH (diaphragm mode; the breath-sound model was frozen before seeing KAUH)
    K = [json.loads(l) for l in open(FEATURES / 'kauh.jsonl')]; K = [k for k in K if k['mode'] == 'D']
    for dx, title in (('Healthy adult (control)', 'Adult lungs — healthy'), ('Asthma', 'Adult lungs — asthma'), ('COPD', 'Adult lungs — COPD'), ('Heart failure', 'Adult lungs — heart failure')):
        k = pick([q['name'] for q in K if q['disease'] == dx]); k = next(q for q in K if q['name'] == k)
        pr = logreg(LS, [k.get(f) for f in LS['features']]); pc = pr[1]   # the "continuous sound" class: the probability the external AUC and the flag level refer to
        cid = f"kauh-{k['name']}"; b = json.loads((WEB / 'audio' / f"{k['key']}.json").read_text()); fn = f"{k['name']}.mp3"; (OUT / 'audio' / f'{cid}.json').write_text(json.dumps({fn: b[fn]}))
        lab = {'CAS': 'continuous sound (wheeze / rhonchi)', 'DAS': 'crackles', 'Normal': 'normal', 'CAS & DAS': 'wheeze and crackles'}.get(k['label'], k['label'])
        cases.append({'id': cid, 'group': 'lung', 'adult': k['age'] >= 18, 'positive': k['label'] in ('CAS', 'CAS & DAS'), 'title': title if k['age'] >= 18 else title.replace('Adult lungs', "Child's lungs"), 'who': f"{'Adult' if k['age'] >= 18 else 'Child'}, {k['age']} y, {'male' if P[k['key']].get('sex') == 'M' else 'female'} · {P[k['key']]['sites'][0]['site'].split(' · ')[0]}",
                      'reference': f"Expert label: {lab} · diagnosis {dx if dx.isupper() else dx.lower()}", 'source': 'KAUH (Fraiwan et al., Mendeley)', 'licence': 'CC BY 4.0', 'file': fn, 'dur': k.get('dur'),
                      'outputs': [{'skill': 'Wheeze / rhonchi', 'value': near(pc, kf['threshold']), 'level': kf['threshold'], 'flag': pr[1] >= kf['threshold'], 'flagText': 'flagged' if pr[1] >= kf['threshold'] else 'not flagged', 'validation': V['wheeze_adult']}]})
    # ---- adult lung, COPD GOLD 4 (RespiratoryDatabase@TR)
    TRf = [json.loads(l) for l in open(FEATURES / 'respdbtr.jsonl')]; g4 = [p['pid'] for p in TV['perPatient'] if p['gold'] == 4]
    pid = pick(g4)
    rows = sorted([r for r in TRf if r['pid'] == pid], key=lambda r: r['name']); r = rows[int(rng.integers(0, len(rows)))]
    cid = f"tr-{r['name']}"; (OUT / 'audio' / f'{cid}.json').write_text(json.dumps({f"{r['name']}.mp3": mp3_from_wav(TR / f"{r['name']}.wav")}))
    pa = TV['pAbn']
    cases.append({'id': cid, 'group': 'lung', 'adult': True, 'positive': None, 'title': 'Adult lungs — COPD, GOLD 4', 'who': f"Adult with COPD · channel {r['ch']} of 12", 'reference': 'GOLD stage 4 (pulmonologists: spirometry, chest X-ray, auscultation)',
                  'source': 'RespiratoryDatabase@TR (Altan et al., Mendeley)', 'licence': 'CC BY 4.0', 'file': f"{r['name']}.mp3", 'dur': r['dur'],
                  'outputs': [{'skill': 'Wheeze / rhonchi', 'value': near(r['p'][1], kf['threshold']), 'level': kf['threshold'], 'flag': bool(r['flags'][1]), 'flagText': 'flagged' if r['flags'][1] else 'not flagged', 'validation': V['wheeze_adult']},
                              {'skill': 'COPD severity', 'value': 'not measured', 'validation': f"No relation to GOLD stage in {TV['patients']} COPD patients (ρ {pa['rho']}, p {pa['p']:.2f}), so severity is not reported."}]})

    # ---- skills table (only what at least mostly works) and what is not ready
    skills = [
        {'skill': 'Murmur at a heart valve (children)', 'evidence': f"{T['patients']} held-out children", 'result': f"AUC {T['auc']['value']}", 'status': 'works'},
        {'skill': 'Murmur in adults with valve disease', 'evidence': f"{cdb['a']['recordings']} + {cdb['c']['recordings']} adult recordings (external; in the {cdb['c']['recordings']}, age alone separates the groups as well)" if 'a' in cdb and 'c' in cdb else 'adult recordings',
         'result': (f"AUC {cdb['a']['auc']['value']:.2f} (prolapse, benign murmurs) to {cdb['c']['auc']['value']:.2f} (aortic stenosis / mitral regurgitation)" if 'a' in cdb and 'c' in cdb else ''), 'status': 'works' if CV['murmur']['transfers'] else 'partly'},
        {'skill': 'Heart rate from heart sounds (children)', 'evidence': f"{SEG['seg']['hr']['n']:,} held-out recordings vs experts", 'result': f"ICC {SEG['seg']['hr']['icc']}", 'status': 'works'},
        {'skill': 'Heart rate from heart sounds (adults)', 'evidence': f"{bc['heartRate']['n']:,} recordings vs hand-corrected beats; {ec['heartRate']['n']} vs ECG", 'result': f"ICC {bc['heartRate']['icc']}; {ec['heartRate']['icc']:.2f} vs ECG", 'status': 'works' if bc['heartRate']['pass'] and ec['heartRate']['pass'] else 'partly'},
        {'skill': 'Heart-rate variability, RMSSD (children, adolescents)', 'evidence': f"{band['Child']['n'] + band['Adolescent']['n']} held-out recordings vs experts", 'result': f"ICC {band['Child']['icc']} / {band['Adolescent']['icc']}", 'status': 'works'},
        {'skill': 'Heart-rate variability, RMSSD (adults)', 'evidence': f"{hrvA['n']} 30-s windows vs ECG" if hrvA else '—', 'result': f"ICC {hrvA['icc']}, bias {hrvA['bias']} ms" if hrvA else '—', 'status': 'works' if hrvA and hrvA['pass'] else 'fails'},
        {'skill': 'Wheeze / rhonchi (adults)', 'evidence': f"{ext['n']} KAUH patients, 12–90 y (external)", 'result': f"AUC {kc['auc']['value']}", 'status': 'partly'},
    ]
    skills = [s for s in skills if s['status'] != 'fails']
    lm = next(m for m in MJ['models'] if m['id'] == 'lung_pattern_adult')
    fa, ff = cdb.get('a'), cdb.get('f'); c20 = [q for r in AN['byDb'] for q in r['flag' if an['adopted'] else 'flagChild'] if q['n'] == 20]
    notReady = ([f"A murmur flag for adults: the flag level was set on children's recordings; on adult sets it flagged {pct(fa['sens']['value'])} of abnormal recordings in one database (set a) and {100 - ff['spec']['value']:.0f} % of normal ones in another (set f). Each stethoscope needs its own flag level. With a level set from 20 normal recordings, normal hearts were left alone in {min(q['spec']['mean'] for q in c20):.0f}–{max(q['spec']['mean'] for q in c20):.0f} % of cases, but only {min(q['sens']['mean'] for q in c20):.0f}–{max(q['sens']['mean'] for q in c20):.0f} % of abnormal hearts were flagged.",
                 (f"A network trained on the adult databases as well: tested on each database left out in turn, its mean AUC was {an['auc']} against {an['aucChild']} for the children's network (difference {an['delta']}, 95 % CI {an['deltaCI'][0]} to {an['deltaCI'][1]}). It is not used." if not an['adopted'] else 'The adult network is used on Analyze for adults.')] if fa and ff else []) + [f"Crackles: the rule finds few crackles in adults, and the breath-sound model's crackle AUC on KAUH adults is {next(c for c in ext['perClass'] if c['class'] == 'crackles')['auc']['value']}.",
                f"COPD severity from breath sounds: no relation to GOLD stage in {TV['patients']} patients (ρ {pa['rho']}, p {pa['p']:.2f}).",
                f"Naming a disease from breath sounds: the adults' model reached AUC {lm['test']['macroAuc']} on held-out patients and failed its gate.",
                "Sleep apnea severity (AHI) from breath sounds: in a 10-patient pilot it found under half of the scored events."]
    if not (hrvA and hrvA['pass']): notReady.insert(0, V['hrv_adult'])
    out = {'generated': datetime.datetime.now(datetime.timezone.utc).isoformat(), 'seed': SEED, 'threshold': thr, 'skills': skills, 'notReady': notReady, 'cases': cases,
           'ecgPoints': EP['points'], 'ecgSource': f"EPHNOGRAM, {EP['subjects']} healthy men at rest, {len(EP['points'])} 30-s windows",
           'beatsAdult': {'cleanMin': BT['cleanMin'], 'overall': bo, 'byDb': [{'db': d['db'], 'what': d['what'], 'recordings': d['recordings'], 'heartRate': d['heartRate'], 'checked': d['checked']} for d in BT['byDb']], 'databasesPassed': nPass, 'ecg': be, 'points': BT['points']},
           'replication': RC, 'adultNet': AN,
           'adultMurmur': [{'db': r['db'], 'what': r['what'], 'n': r['recordings'], 'abnormal': r['abnormal'], 'auc': r['auc'], 'ageOnly': r.get('ageOnly')} for r in CV['murmur']['all']],
           'copd': {'byGold': TV['pAbn']['medianByGold'], 'rho': pa['rho'], 'p': pa['p'], 'n': TV['patients']},
           'sources': [
               'CirCor DigiScope 1.0.3 — Oliveira et al., IEEE JBHI 2022; PhysioNet; ODC-By 1.0',
               'PhysioNet/CinC Challenge 2016 — Liu et al., Physiol Meas 2016;37:2181, doi 10.1088/0967-3334/37/12/2181; ODC-By 1.0',
               'KAUH lung sounds — Fraiwan et al., Mendeley Data jwyy9np4gv v3; CC BY 4.0',
               'RespiratoryDatabase@TR — Altan, Kutlu et al., Mendeley Data 10.17632/p9z4h98s6j.2; CC BY 4.0',
               'CODE-15 % — Ribeiro et al., Zenodo, doi 10.5281/zenodo.4916206; CC BY 4.0 (heart rate and mortality only; no ECG in this brief)',
               'EPHNOGRAM 1.0.0 — Kazemnejad et al., PhysioNet, doi 10.13026/tjtq-5911; ODC-By 1.0 (analysis only; no EPHNOGRAM audio in this brief)']}
    out['validation'] = V
    out['evidence'] = {
        'murmurChild': {'patients': T['patients'], 'recordings': T['recordings'], 'auc': T['auc'], 'sens': T['sens']['value'], 'spec': T['spec']['value']},
        'murmurAdult': {'recordings': CV['n'], 'databases': len(CV['murmur']['all']), 'valveAuc': {d: cdb[d]['auc'] for d in 'ac' if d in cdb}},
        'hrAdult': {'men': EP['subjects'], 'windows': hrA['n'], 'bias': hrA['bias'], 'loa': hrA['loa'], 'session': {'n': hrR['n'], 'icc': hrR['icc'], 'loa': hrR['loa']}, 'checked': bc['heartRate'], 'ecgChecked': ec['heartRate'], 'withheldPct': round(100 - bc['reportedPct'], 1)},
        'hrChild': {'recordings': SEG['seg']['hr']['n'], 'icc': SEG['seg']['hr']['icc'], 'within5': SEG['seg']['hr']['within5bpm']},
        'wheezeAdult': {'adults': ext['n'], 'auc': kc['auc'], 'sens': kf['sens']['value'], 'spec': kf['spec']['value']},
        'copd': {'patients': TV['patients'], 'channels': TV['channels']},
        'totalTested': T['recordings'] + CV['n'] + hrA['n'] + ext['n'] + TV['channels']}
    (OUT / 'data' / 'brief.json').write_text(json.dumps(out, ensure_ascii=False, indent=1))
    print(len(cases), 'cases ->', OUT); [print(' ', c['id'], c['title'], [(o['skill'], o['value'], o.get('flagText')) for o in c['outputs']]) for c in cases]


CV_DB_WHO = {'a': 'Adult (MIT heart sounds database) · recorded with simultaneous ECG', 'c': 'Older adult, ~75 y (Thessaloniki; diagnosis by echocardiography)'}

if __name__ == '__main__':
    main()
