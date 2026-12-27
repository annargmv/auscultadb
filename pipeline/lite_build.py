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

LITE = ROOT / 'lite'; LEAN = ROOT / 'lean'


def main():
    (LITE / 'data').mkdir(parents=True, exist_ok=True); shutil.rmtree(LITE / 'audio', ignore_errors=True); shutil.copytree(LEAN / 'audio', LITE / 'audio')
    B = json.loads((LEAN / 'data' / 'brief.json').read_text())
    I = json.loads((WEB_DATA / 'index.json').read_text()); P = {p['key']: p for p in I['patients']}
    K = {json.loads(l)['name']: json.loads(l) for l in open(FEATURES / 'kauh.jsonl')}
    for c in B['cases']:
        c['kind'] = c['group']
        if c['id'].startswith('kauh-'):
            k = K[c['id'][5:]]; p = P[k['key']]; c['ageYears'] = k['age']
            sh = json.loads((WEB_DATA / 'd' / f"{p['shard']}.json").read_text())[k['key']]
            F = (sh['pairs'].get(k['loc']) or {}).get('findings', [])
            c['regions'] = [{'t0': a, 't1': b, 'label': f['type']} for f in F if f['type'] in ('wheeze', 'rhonchus') for a, b in f.get('events', [])]
        elif c['id'].startswith('circor-'):
            c['ageBand'] = 'Child'
    MO = json.loads((WEB_DATA / 'models.json').read_text())
    ls = next(m for m in MO['models'] if m['id'] == 'lung_sound')
    (LITE / 'data' / 'lung_sound.json').write_text(json.dumps(ls, separators=(',', ':')))
    for f in ('cnn_murmur.json', 'segmenter.json', 'breath.json'): shutil.copy(WEB_DATA / f, LITE / 'data' / f)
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
    if r['pass']: B['skills'].insert(6, {'skill': 'Breathing rate (adults)', 'evidence': f"{r['of']} recordings from other hospitals vs experts' breathing cycles", 'result': f"ICC {r['icc']}; {r['within3']:.0f} % within 3/min", 'status': 'works'})
    B['notReady'].append(f"Breathing rate in children: ICC {rc['rate']['icc']} against experts' cycles. Start of expiration: the network finds inhalation well (F1 {ph['in']['f1']}) but not exhalation (F1 {ph['out']['f1']}), so no I:E ratio is given.")
    B['sources'] += ['HF_Lung_V1 — Hsu et al., PLoS One 2021, doi 10.1371/journal.pone.0254134; CC BY 4.0 (training of the breath network; no audio in this app)',
                     'ICBHI 2017 — Rocha et al., Physiol Meas 2019, doi 10.1088/1361-6579/ab03ea; research use only (testing; no audio in this app)',
                     'NHANES III 1988–94 with linked deaths to 2019 — CDC / National Center for Health Statistics; US public domain (physician examination and survival)',
                     'NHANES 1999–2012 with linked deaths to 2019 — CDC / National Center for Health Statistics; US public domain (pulse and survival)']
    (LITE / 'data' / 'lite.json').write_text(json.dumps(B, ensure_ascii=False, separators=(',', ':')))
    print(len(B['cases']), 'cases ->', LITE, '| regions:', {c['id']: len(c.get('regions', [])) for c in B['cases'] if 'regions' in c})


if __name__ == '__main__':
    main()
