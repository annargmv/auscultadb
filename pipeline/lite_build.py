"""AuscultaDB Lite → lite/ (a lighter, focused version of the full app; web/ is untouched).

Same batch of 10 recordings and the same validation lines as the clinical brief (pipeline/lean_build.py → lean/data/brief.json),
plus what the app needs to analyse a recording itself: the murmur network, the learned beat finder and the breath-sound model,
run by lite/engine.js (the full app's own analysis code, copied by pipeline/lite_engine.js).
For KAUH lung recordings the detected continuous-sound segments (full app's precomputed findings) are added for the player.

  python3 pipeline/lean_build.py && node pipeline/lite_engine.js && python3 pipeline/lite_build.py && node pipeline/lite_strips.js && npm run test:lite
"""
import json, shutil
from paths import ROOT, FEATURES, WEB_DATA
from disease_train import KAU
from nhanes3_auscult import REFS as HEARD_REFS
from atlas_build import KZ

LITE = ROOT / 'lite'; LEAN = ROOT / 'lean'


def main():
    (LITE / 'data').mkdir(parents=True, exist_ok=True); shutil.rmtree(LITE / 'audio', ignore_errors=True); shutil.copytree(LEAN / 'audio', LITE / 'audio')
    B = json.loads((LEAN / 'data' / 'brief.json').read_text())
    I = json.loads((WEB_DATA / 'index.json').read_text()); P = {p['key']: p for p in I['patients']}
    K = {json.loads(l)['name']: json.loads(l) for l in open(FEATURES / 'kauh.jsonl')}
    for c in B['cases']:
        c['kind'] = c['group']
        if c['id'].startswith('kauh-'):
            k = K[c['id'][5:]]; p = P[k['key']]; c['ageYears'] = k['age']; z = next(s['zone'] for s in p['sites'] if s['loc'] == k['loc']); c['place'] = KZ[z][0] if k['age'] >= 18 and len(KZ[z]) == 1 else {'L': 'p1', 'R': 'p3'}.get(z[1]) if k['age'] < 18 else None
            sh = json.loads((WEB_DATA / 'd' / f"{p['shard']}.json").read_text())[k['key']]
            F = (sh['pairs'].get(k['loc']) or {}).get('findings', [])
            c['regions'] = [{'t0': a, 't1': b, 'label': f['type']} for f in F if f['type'] in ('wheeze', 'rhonchus') for a, b in f.get('events', [])]
        elif c['id'].startswith('circor-'):
            c['ageBand'] = 'Child'; c['place'] = c['id'].split('_')[-1]
    MO = json.loads((WEB_DATA / 'models.json').read_text())
    ls = next(m for m in MO['models'] if m['id'] == 'lung_sound')
    (LITE / 'data' / 'lung_sound.json').write_text(json.dumps(ls, separators=(',', ':')))
    for f in ('cnn_murmur.json', 'segmenter.json', 'breath.json', 'heart_character.json') + (('sounds.json',)): shutil.copy(WEB_DATA / f, LITE / 'data' / f)
    for f in ('atlas.js', 'body3d.js'): shutil.copy(ROOT / 'web' / f, LITE / f)
    [shutil.copy(f, LITE / 'data' / f.name) for f in [*sorted(WEB_DATA.glob('atlas*.json')), WEB_DATA / 'exam.json', WEB_DATA / 'body3d.json']]   # body map (pipeline/atlas_build.py) on the 3D body (pipeline/body3d_build.js)
    # disease atlas (pipeline/disease_train.py) and longevity model (pipeline/longevity_train.py): copied as computed
    DM = json.loads((ROOT / 'meta' / 'disease_model.json').read_text()); oof = DM['populations']['adults']['batchOof']
    for c in B['cases']:
        key = K[c['id'][5:]]['key'] if c['id'].startswith('kauh-') else c['id'][3:].split('_')[0] if c['id'].startswith('tr-') else None
        if key in oof: c['diseaseOof'] = oof[key]
        if c['id'].startswith('kauh-'): c['diagnosisClass'] = KAU.get(K[c['id'][5:]]['disease'], 'Other')
        elif c['id'].startswith('tr-'): c['diagnosisClass'] = 'COPD'
    for pop in DM['populations'].values(): pop.pop('batchOof', None)
    KC = json.loads((ROOT / 'meta' / 'kauh_cohort.json').read_text()); KS = KC['subjects'] if isinstance(KC, dict) and 'subjects' in KC else KC
    B['adultCounts'] = {'kauh': sum(1 for x in KS if (x.get('age') or 0) >= 18), 'kauhAll': len(KS),
                        'kauhAges': [min(x['age'] for x in KS if x.get('age') is not None), max(x['age'] for x in KS if x.get('age') is not None)]}
    B['disease'] = DM; B['longevity'] = json.loads((ROOT / 'meta' / 'longevity_model.json').read_text())
    # what a physician heard and survival (pipeline/nhanes3_auscult.py), breathing rate and phases (pipeline/train_breath.py)
    B['heard'] = json.loads((ROOT / 'meta' / 'nhanes3_auscultation.json').read_text()) | {'refs': HEARD_REFS}
    BV = json.loads((ROOT / 'meta' / 'breath_validation.json').read_text()); ra, rc = BV['external']['adults'], BV['external']['children']; ph = BV['internal']['phase']; r = ra['rate']
    B['breath'] = {'adults': ra, 'children': rc, 'phase': ph, 'internal': BV['internal']['rate'], 'split': BV['split'], 'sounds': BV['sounds'], 'level': BV['dev']['level']}
    B['validation']['breath_adult'] = (f"{r['of']} recordings of adults at other hospitals, against experts' breathing cycles: ICC {r['icc']} ({r['iccCi'][0]}–{r['iccCi'][1]}), {r['within3']:.0f} % within 3 breaths/min. "
                                       f"Withheld when two ways of counting disagree ({100 - r['reportedPct']:.0f} % of recordings).")
    B['validation']['breath_child'] = f"Not valid in children: ICC {rc['rate']['icc']} against experts' breathing cycles ({rc['rate']['recordings']} recordings)."
    # murmur character (pipeline/heart_character.py): only what passed its rule
    HC = json.loads((ROOT / 'meta' / 'heart_character.json').read_text()); lo, pi, ph_ = HC['character']['loud'], HC['character']['low'], HC['phase']
    B['heartCharacter'] = {k: HC[k] for k in ('character', 'loudestValve', 'adults', 'phase', 'lesion')}
    B['validation']['character_child'] = (f"{lo['test'][1]} children with a murmur, never seen in training, against the expert's description. Loud means grade III or more: {lo['sens'][0]} of {lo['sens'][1]} loud and {lo['spec'][0]} of {lo['spec'][1]} softer murmurs named right (AUC {lo['auc']}). "
                                          f"Low pitch: {pi['sens'][0]} of {pi['sens'][1]}, others {pi['spec'][0]} of {pi['spec'][1]}.")
    B['validation']['timing_adult'] = f"{ph_['adults']} adults with one valve lesion (BMD-HS, diagnosis given with the dataset): {ph_['systolicMeasured'][0]} of {ph_['systolicMeasured'][1]} systolic lesions were louder in systole, but only {ph_['diastolicMeasured'][0]} of {ph_['diastolicMeasured'][1]} diastolic ones were louder in diastole. A diastolic murmur can be missed."
    # lung sounds by name (pipeline/train_sounds.py): one sentence of evidence per sound and age group
    SV = json.loads((ROOT / 'meta' / 'sounds_validation.json').read_text()); show = json.loads((WEB_DATA / 'sounds.json').read_text())['show']; X = SV['external']
    ext = lambda n: ' Other hospitals: ' + '; '.join(f"{k} AUC {v[n]['auc']}" for k, v in X.items()) + '.'
    B['validation']['sounds'] = {g: {n: f"AUC {v['auc']}. {v['text']}" + (ext('crackles') if n == 'crackles' else ext('cont').replace('hospitals:', 'hospitals (wheeze and rhonchi together):') if n in ('cont', 'wheeze', 'rhonchi') else '') if g == 'adults' else f"AUC {v['auc']}. {v['text']}" for n, v in q.items() if v['reported']} for g, q in show.items()}
    B['sounds'] = {k: SV[k] for k in ('groups', 'separable', 'external', 'versusCurrent', 'confirmed', 'stridorHeardAs')}
    if r['pass']: B['skills'].insert(6, {'skill': 'Breathing rate (adults)', 'evidence': f"{r['of']} recordings from other hospitals vs experts' breathing cycles", 'result': f"ICC {r['icc']}; {r['within3']:.0f} % within 3/min", 'status': 'works'})
    b_ = lambda g, n: (lambda v: v['heldOut'] if v['basis'] == 'held-out' else v['crossValidated'])(SV['groups'][g]['sounds'][n]); kids, big = show['children'], show['adults']
    names = [n for n in ('coarse', 'wheeze', 'rhonchi', 'fine', 'stridor') if kids[n]['reported']]
    at = next(i for i, s in enumerate(B['skills']) if s['skill'].startswith('Wheeze'))
    B['skills'].insert(at, {'skill': 'Lung sounds by name (children): ' + ', '.join({'coarse': 'coarse crackles', 'fine': 'fine crackles'}.get(n, n) for n in names), 'evidence': f"{b_('children', 'wheeze')['patients'][1]} held-out children, marks by physicians; most flags for rare sounds are false alarms", 'result': 'AUC ' + ' / '.join(str(b_('children', n)['auc']) for n in names), 'status': 'partly'})
    if big['rhonchi']['reported']: B['skills'].insert(at + 1, {'skill': 'Rhonchi (adults)', 'evidence': f"{b_('adults', 'rhonchi')['recordings'][1]:,} held-out recordings from intensive care; the flag finds {b_('adults', 'rhonchi')['sens'][0]} of {b_('adults', 'rhonchi')['sens'][1]}", 'result': f"AUC {b_('adults', 'rhonchi')['auc']}", 'status': 'partly'})
    B['skills'].insert(1, {'skill': 'Murmur in words (children): loud or soft, low or high', 'evidence': f"{lo['test'][1]} held-out children with a murmur vs the expert's description", 'result': f"AUC {lo['auc']} / {pi['auc']}", 'status': 'works'})
    AT = json.loads((WEB_DATA / 'atlas.json').read_text())['views']; B['reach'] = {'murmur': {k: AT['heart']['reach']['murmur'][k] for k in ('n', 'only')}, 'crackles': {k: AT['children']['reach']['crackles'][k] for k in ('n', 'only')}}
    B['notReady'].append(f"Lung sounds that did not reach the level set in advance: fine crackles in children (AUC {b_('children', 'fine')['auc']}), stridor ({b_('children', 'stridor')['auc']} in children, {b_('adults', 'stridor')['auc']} in adults), wheeze told apart from rhonchi in adults ({b_('adults', 'wheeze')['auc']}), crackles in adults ({b_('adults', 'crackles')['auc']}).")
    hx = HC['character']; B['notReady'].append(f"Murmur, harsh or blowing (AUC {hx['harsh']['auc']}), its length (AUC {hx['holo']['auc']}) and the valve where it is loudest: below the level set in advance.")
    B['notReady'].append(f"Breathing rate in children: ICC {rc['rate']['icc']} against experts' cycles. Start of expiration: the network finds inhalation well (F1 {ph['in']['f1']}) but not exhalation (F1 {ph['out']['f1']}), so no I:E ratio is given.")
    B['sources'] += ['HF_Lung_V1 — Hsu et al., PLoS One 2021, doi 10.1371/journal.pone.0254134; CC BY 4.0 (training of the breath and lung-sound networks; example recordings on the body map)',
                     'SPRSound — Shanghai Jiao Tong University, CC BY 4.0 (training of the lung-sound network; example recordings on the body map)',
                     'BMD-HS — Ali et al., Comput Methods Programs Biomed Update 2026, doi 10.1016/j.cmpbup.2026.100237; CC BY-NC-ND 4.0 (testing the murmur network in adults; no audio in this app)',
                     'ICBHI 2017 — Rocha et al., Physiol Meas 2019, doi 10.1088/1361-6579/ab03ea; research use only (testing; no audio in this app)',
                     'NHANES III 1988–94 with linked deaths to 2019 — CDC / National Center for Health Statistics; US public domain (physician examination and survival)',
                     'NHANES 1999–2012 with linked deaths to 2019 — CDC / National Center for Health Statistics; US public domain (pulse and survival)']
    (LITE / 'data' / 'lite.json').write_text(json.dumps(B, ensure_ascii=False, separators=(',', ':')))
    print(len(B['cases']), 'cases ->', LITE, '| regions:', {c['id']: len(c.get('regions', [])) for c in B['cases'] if 'regions' in c})


if __name__ == '__main__':
    main()
