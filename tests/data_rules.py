"""Fast checks of the published data itself — standard library only, runs in a second.
  npm run test:data
They catch the mistakes a page test cannot see: a page file built from an older result, a child listed as an adult, an interval of
zero width, a flag that does not follow from the number shown beside it, ICBHI or PSG-Audio (never to be published) in a page."""
import json, re, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent; J = lambda p: json.loads((ROOT / p).read_text()); fails = 0


def check(ok, msg):
    global fails
    print(('ok   ' if ok else 'FAIL ') + msg); fails += not ok


L, LEAN = J('lite/data/lite.json'), J('lean/data/brief.json')
for key, src in (('disease', 'meta/disease_model.json'), ('longevity', 'meta/longevity_model.json'), ('replication', 'meta/code15_validation.json'), ('adultNet', 'meta/adult_network.json')):
    check(L[key]['generated'] == J(src)['generated'], f'lite.json holds the current {src}')
check(L['beatsAdult']['overall'] == J('meta/beats_adult_validation.json')['overall'], 'lite.json holds the current meta/beats_adult_validation.json')
check(L['generated'] == LEAN['generated'], 'the lite app and the clinical brief were built from the same run')

bad = [c['id'] for c in L['cases'] if c['adult'] and (c.get('ageBand') or (c.get('ageYears') is not None and c['ageYears'] < 18))]
check(not bad, f'nobody under 18 is listed as an adult {bad}')
bad = [c['id'] for c in L['cases'] if ('Adult' in c['title'] or 'Adult' in c['who']) != c['adult']]
check(not bad, f'titles say adult only for adults {bad}')

pct = lambda v: float(re.match(r'[\d.]+', v).group()); outs = [(c['id'], o) for c in L['cases'] for o in c['outputs']]
bad = [(i, o['value'], o['level']) for i, o in outs if o.get('level') is not None and abs(pct(o['value']) - 100 * o['level']) > 1 and (pct(o['value']) > 100 * o['level']) != o['flag']]
check(not bad and any(o.get('level') is not None for _, o in outs), f'every flag follows from the probability and the level shown with it {bad}')
check(all(o.get('validation') for _, o in outs), f'every one of the {len(outs)} outputs carries its validation')
pts = L['beatsAdult']['points']; rep = sum(p[3] for p in pts); check(all(len(p) == 4 for p in pts) and 0.7 < rep / len(pts) < 0.9, f'heart-rate chart: {rep} of {len(pts)} points marked as reported')


def intervals(x, path=''):
    if isinstance(x, dict):
        if {'value', 'lo', 'hi'} <= set(x) and isinstance(x['value'], (int, float)): yield path, x
        for k, v in x.items(): yield from intervals(v, f'{path}/{k}')
    elif isinstance(x, list):
        for i, v in enumerate(x): yield from intervals(v, f'{path}[{i}]')


I = list(intervals(L)); bad = [p for p, x in I if not (x['lo'] <= x['value'] <= x['hi']) or x['lo'] == x['hi']]
check(not bad and len(I) > 20, f'{len(I)} confidence intervals contain their estimate and have a width {bad[:4]}')

H, B = L['heard'], L['breath']; k = {f['id']: f for f in H['findings']}
check(H['cohort']['n'] == J('meta/nhanes3_auscultation.json')['cohort']['n'] and all(f['associated'] == (f['pHolm'] < .05) for f in H['findings']) and set(H['person']['vars']) & set(k) == set(k) - set(H['person']['leftOut']), 'survival figures in Lite = the NHANES III result; findings too rare for the curve are left out of it')
check(B['adults']['rate']['pass'] and not B['children']['rate']['pass'] and J('web/data/breath.json')['show'] == {'rateAdults': True, 'rateChildren': False, 'phases': True, 'wheeze': False, 'crackles': False}, 'breath network: only what passed its test is switched on (adult rate, inhalation)')
check(not any(o['flag'] for c in L['cases'] if c['adult'] for o in c['outputs'] if o['skill'] == 'Murmur network'), "no adult murmur is flagged with the children's flag level")
names = [p.name for d in ('web/audio', 'lite/audio', 'lean/audio') for p in (ROOT / d).glob('*.json')]
bad = [n for n in names if re.match(r'(icbhi|psg|\d{3}_\d)', n, re.I)]
check(not bad and len(names) > 100, f'no research-only audio among the {len(names)} published bundles {bad}')
V = J('web/data/index.json'); check(len(V['patients']) == len({p['key'] for p in V['patients']}), f"{len(V['patients'])} browsable patients, no duplicates")
sys.exit(1 if fails else 0)
