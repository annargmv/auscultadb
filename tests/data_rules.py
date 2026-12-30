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
# lung sounds by name, murmur character, body map, examination table
SV, SW = J('meta/sounds_validation.json'), J('web/data/sounds.json'); base = lambda v: v['heldOut'] if v['basis'] == 'held-out' else v['crossValidated']
bad = [(g, n) for g, q in SV['groups'].items() for n, v in q['sounds'].items() if v['reported'] != (base(v)['patients'][0] >= 10 and base(v).get('auc', 0) >= .8 and base(v)['ci'][0] >= .7) or SW['show'][g][n]['reported'] != v['reported']]
check(not bad and set(L['validation']['sounds']) == {'children', 'adults'} and all(set(L['validation']['sounds'][g]) == {n for n, v in q['sounds'].items() if v['reported']} for g, q in SV['groups'].items()), f'a lung sound is named only where it passed its pre-set rule {bad}')
HC, HW = J('meta/heart_character.json'), J('web/data/heart_character.json')
check(all(q['pass'] == (q['auc'] >= .75 and q['ci'][0] >= .65) == HW['questions'][k]['pass'] for k, q in HC['character'].items()), 'murmur character follows its pre-set rule')
AT, clips = J('web/data/atlas.json'), {v: J(f'web/data/atlas_{v}.json') for v in ('heart', 'children', 'adults')}; C = [(v, c) for v, q in AT['views'].items() for p in q['places'].values() for c in p['clips']]
bad = [c['id'] for v, c in C if c['id'] not in clips[v] or not re.search('CirCor|SPRSound|KAUH|HF_Lung', c['source']) or re.search('ICBHI|BMD|PSG', c['source'])]
check(not bad and len(C) >= 20 and sum(map(len, clips.values())) == len({(v, c['id']) for v, c in C}), f'body map: all {len(C)} recordings are there and come from sets that may be republished {bad[:3]}')
check(all((ROOT / 'web' / 'data' / f).read_bytes() == (ROOT / 'lite' / 'data' / f).read_bytes() for f in ('atlas.json', 'body3d.json', 'exam.json', 'sounds.json', 'heart_character.json')) and all((ROOT / 'web' / f).read_bytes() == (ROOT / 'lite' / f).read_bytes() for f in ('atlas.js', 'body3d.js')), 'both apps show the same body map, 3D body, examination table and sound models')
B3 = J('web/data/body3d.json'); AT3 = dict(re.findall(r"(\w+):'(\w+)'", re.search(r'const AT=\{(.+?)\};', (ROOT / 'web' / 'body3d.js').read_text()).group(1)))
lobe = lambda t: 'left upper lobe' if t.startswith('Lingula') else re.search(r'(left|right) (upper|middle|lower)', t.lower()).group(0) + ' lobe'
on = lambda k: B3['places'][AT3[k]]; bad = [k for V in AT['views'].values() for k in V['places'] if AT3.get(k) not in B3['places']] + [k for k, q in AT['views']['adults']['places'].items() if B3['lobes'][on(k)['under'] or on(k)['edge'][0]] != lobe(q['under'])]
check(not bad and set(B3['valves']) == {'AV', 'PV', 'TV', 'MV'} <= set(B3['places']) and 'Share Alike 2.1 Japan' in B3['credit'], f'3D body: every place of the body map lies on the model, the lobe computed under it agrees with the text, and the file carries its licence {bad}')
V = J('web/data/index.json'); check(len(V['patients']) == len({p['key'] for p in V['patients']}), f"{len(V['patients'])} browsable patients, no duplicates")
sys.exit(1 if fails else 0)
