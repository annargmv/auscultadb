"""The physical examination of heart and lungs, step by step: what is computed from the sound, what is left to the examiner's ear, what failed and what is missing.
Every number is read from the result files; nothing is typed in. Also counts how often the rule-based detector's names (fine / coarse, wheeze / rhonchi) match the
physicians' names — the reason the pages no longer print them.
→ web/data/exam.json (shown by both apps), meta/exam_review.json (with the naming table)

  .venv/bin/python pipeline/exam_review.py        after train_sounds.py test, heart_character.py, atlas_build.py
"""
import collections as C, datetime, json, re
from paths import META, WEB_DATA

J = lambda p: json.loads(p.read_text())
EV = {'Fine Crackle': 'fine_crackle', 'Coarse Crackle': 'coarse_crackle', 'Wheeze': 'wheeze', 'Rhonchi': 'rhonchus'}


def naming():   # chest sites of the browsable children where the physicians used one name and the detector found the family: did it use the same name?
    I = J(WEB_DATA / 'index.json'); sh = {}; out = {}
    for fam in (('fine_crackle', 'coarse_crackle'), ('wheeze', 'rhonchus')):
        for p in (p for p in I['patients'] if p['src'] == 'sprsound'):
            q = sh.setdefault(p['shard'], J(WEB_DATA / 'd' / f"{p['shard']}.json"))[p['key']]
            for s in p['sites']:
                e = {EV[x['type']] for x in s['events'] if x['type'] in EV} & set(fam); d = {f['type'] for f in (q['pairs'].get(s['loc']) or {}).get('findings', [])} & set(fam)
                if len(e) == 1: k = out.setdefault(next(iter(e)), C.Counter(sites=0, found=0, sameName=0, otherName=0, both=0)); k['sites'] += 1; k['found'] += bool(d); k['sameName'] += d == e; k['both'] += len(d) == 2; k['otherName'] += len(d) == 1 and d != e
    return {k: dict(v) for k, v in out.items()}


def main():
    S, H, A, B, BR, N = J(META / 'sounds_validation.json'), J(META / 'heart_character.json'), J(WEB_DATA / 'atlas.json'), J(META / 'beats_adult_validation.json'), J(META / 'breath_validation.json'), naming()
    M = J(WEB_DATA / 'cnn_murmur.json')['test']; AD = J(META / 'adult_network.json'); seg = J(WEB_DATA / 'discover.json')['hrv']['segmenter']['seg']; ck = B['ecg']['checked']['heartRate']; of = lambda v: f'{v[0]} of {v[1]}'; R = []
    tidy = lambda t: re.sub(r'(?<![\w.–])-(?=\d)', '−', t).replace(' %', '\u00a0%')
    row = lambda part, step, status, found, missing: R.append({'part': part, 'step': step, 'status': status, 'found': tidy(found), 'missing': tidy(missing)})
    ch, ad = S['groups']['children']['sounds'], S['groups']['adults']['sounds']; base = lambda v: v['heldOut'] if v['basis'] == 'held-out' else v['crossValidated']
    def snd(n, name):
        t = []
        for g, q in (('children', ch), ('adults in intensive care', ad)):
            if n not in q: continue
            v = q[n]; b = base(v); t.append(f"{g}: AUC {b['auc']} ({b['ci'][0]}–{b['ci'][1]}), {'reported' if v['reported'] else 'did not pass'}" + ('' if v['basis'] == 'held-out' else ', cross-validated (few cases)'))
        return f"{name} — " + '; '.join(t) + '.'
    ph, lo, ha, ho, pi = H['phase'], *(H['character'][k] for k in ('loud', 'harsh', 'holo', 'low')); lv = H['loudestValve']; bm = H['adults']; le = H['lesion']; rc = A['views']['children']['reach']; rm = A['views']['heart']['reach']['murmur']
    pc = lambda a, b: round(100 * a / b)
    # ---- heart
    row('Heart', 'Heart rate', 'measured', f"Adults: 95 % of rates within {ck['loa'][0]} to {ck['loa'][1]} bpm of the ECG when the beats are regular; {100 - B['overall']['checked']['reportedPct']:.0f} % of recordings are withheld.", 'An irregular rhythm is withheld, not named.')
    row('Heart', 'Rhythm', 'ear', 'You choose “irregular rhythm”; the next test is an ECG.', 'No open set of heart sounds with atrial fibrillation confirmed by ECG is used here.')
    row('Heart', 'First and second sound', 'partly', f"{seg['s1Sens']} % of first sounds found within 50 ms of the expert's mark. How loud each is at every valve area is on the body map.", 'A split second sound is not measured.')
    row('Heart', 'Third and fourth sound', 'ear', 'You choose it; next are an echocardiogram and a natriuretic peptide.', 'No open dataset labels them. The older rule for a third sound is marked as not validated.')
    row('Heart', 'Murmur: is there one?', 'measured', f"Children: AUC {M['auc']['value']}, {M['sens']['value']:.0f} % found, {M['spec']['value']:.0f} % of normal valves unflagged. Adults with diagnosed valve disease: AUC {bm['auc']} ({bm['ci'][0]}–{bm['ci'][1]}).", f"Pure mitral stenosis is often missed (AUC {bm['byDisease']['MS alone']['auc']}). In that adult set age alone reaches {bm['ageAlone']}; under 30 years the network keeps {bm['under30']['auc']}. Adults need a flag level per stethoscope: the children's level flagged {of(bm['atChildrenLevel']['falseAlarm'])} healthy adults.")
    row('Heart', 'Murmur: systole or diastole?', 'partly', f"Adults with one lesion: {of(ph['systolicMeasured'])} systolic and {of(ph['diastolicMeasured'])} diastolic lesions placed right.", f"In children it is not shown: {ph['children']['systolicOnly'][1] - ph['children']['systolicOnly'][0]} of {ph['children']['systolicOnly'][1]} purely systolic murmurs would be called diastolic.")
    row('Heart', 'Murmur: loudness and pitch', 'measured', f"Children: grade III or more, AUC {lo['auc']}; low pitch, AUC {pi['auc']}.", 'Not tested in adults. The two are nearly one signal: soft murmurs are the low ones.')
    row('Heart', 'Murmur: harsh or blowing, how long', 'failed', f"Harsh against blowing: AUC {ha['auc']}. All of systole against part of it: AUC {ho['auc']}.", 'Below the level set before the test, so not shown. Judge by ear.')
    row('Heart', 'Murmur: where is it loudest?', 'failed', f"The network named the loudest valve area in {of([lv['right'], lv['patients']])} children; always naming the commonest one gives {lv['commonestValvePct']:.0f} %.", 'Read the place from the body map and your own ear.')
    row('Heart', 'Which valve is diseased?', 'research', f"{le['adults']} adults, one hospital, cross-validated: aortic stenosis {le['AS']['auc']}, mitral regurgitation {le['MR']['auc']}, mitral stenosis {le['MS']['auc']}, aortic regurgitation {le['AR']['auc']} (AUC).", 'Not in the app: one dataset, no test in another hospital, and a licence that forbids sharing what is built from it.')
    row('Heart', 'All four places', 'measured', f"Of {rm['n']} children with a murmur, {rm['only']} had it at one place only; the best single place finds {max(rm['one'].values())}.", 'Neck and axilla: no open recordings, so where a murmur is carried to is not covered.')
    # ---- lungs
    r = BR['external']['adults']['rate']; p = BR['internal']['phase']
    row('Lungs', 'Breathing rate', 'measured', f"Adults: {r['within3']:.0f} % within 3 breaths/min of the experts; {100 - r['reportedPct']:.0f} % withheld.", f"Children did not pass (ICC {BR['external']['children']['rate']['icc']}).")
    row('Lungs', 'Inspiration and expiration', 'partly', f"Inspiration is found well (F1 {p['in']['f1']}).", f"Expiration is not (F1 {p['out']['f1']}), so prolonged expiration and the I:E ratio are not reported. The I:E ratio was removed from the patient page.")
    row('Lungs', 'Breath sounds: quiet or bronchial', 'ear', 'You choose “decreased” or “bronchial”; both have a next test.', 'Loudness depends on the pressure of the stethoscope and the chest wall; the open data hold too few examples of bronchial breathing to test.')
    ppv = lambda v: f"{100 * base(v)['sens'][0] / (base(v)['sens'][0] + base(v)['spec'][1] - base(v)['spec'][0]):.0f} %"; vc = S['versusCurrent']; xk = S['external']['KAUH']; xi = S['external']['ICBHI adults']; rare = lambda n, g=ch: f"Of the children's recordings flagged for it, {ppv(g[n])} had it: a flag means listen again."
    lim = {'crackles': f"The earlier sound model reaches {vc['children']['crackles']['current']} in children; 0.80 was required. In adults of other hospitals the network reached {xk['crackles']['auc']} and {xi['crackles']['auc']}: crackles in adults are for the ear.",
           'fine': 'Not named by the app. Adult recordings do not say fine or coarse at all.', 'coarse': f"Rare in children. {rare('coarse')}", 'wheeze': f"{rare('wheeze')} In adults the earlier wheeze measure stays (AUC {vc['adults']['cont']['current']} in KAUH adults).",
           'rhonchi': f"{rare('rhonchi')} In adults the flag finds only {base(ad['rhonchi'])['sens'][0]} of {base(ad['rhonchi'])['sens'][1]}. In other hospitals wheeze and rhonchi together reached AUC {xk['cont']['auc']} and {xi['cont']['auc']}; {'confirmed' if S['confirmed']['cont'] else '0.70 was required in both, so it is not confirmed there'}.",
           'stridor': f"Only {S['stridorHeardAs']['children']['patients']} children with a patient number had it, {base(ch['stridor'])['patients'][0]} of them in the part it was tested on; 10 were required. Recorded on the chest; no open recordings over the neck, where it is loudest. {S['stridorHeardAs']['children']['text']}"}
    for n, name in (('crackles', 'Crackles, any kind'), ('fine', 'Fine crackles'), ('coarse', 'Coarse crackles'), ('wheeze', 'Wheeze'), ('rhonchi', 'Rhonchi'), ('stridor', 'Stridor')):
        q = [n in g and g[n]['reported'] for g in (ch, ad)]; t = snd(n, name).split(' — ', 1)[1]; row('Lungs', name, 'measured' if all(q) and S['confirmed']['cont' if n in ('wheeze', 'rhonchi') else 'crackles'] else 'partly' if any(q) else 'failed', t[0].upper() + t[1:], lim[n])
    row('Lungs', 'Pleural rub', 'ear', 'You choose it; next is a chest X-ray.', 'No dataset labels it. The older rule is marked as not validated.')
    row('Lungs', 'All places, side against side', 'measured', f"Of {rc['crackles']['n']} children with crackles, {rc['crackles']['only']} had them at one of four places only; the best single place finds {pc(max(rc['crackles']['one'].values()), rc['crackles']['n'])} %.", 'No open set recorded the same adults at several places.')
    f, w = N['fine_crackle'], N['wheeze']
    fixed = [f"The older detector's names were wrong: where physicians wrote “fine crackles” and it found crackles, it said “fine” in {f['sameName']} of {f['found']} places; where they wrote “wheeze”, it said “wheeze” in {w['sameName']} of {w['found']}. It now says “crackles” and “wheeze or rhonchi”; the exact name comes from the physicians or from the tested network.",
             'Expert labels were shown as CAS and DAS. They now appear in words, with the physicians’ own names.', 'The I:E ratio was shown although the start of expiration is not found reliably. It was removed.',
             'Third heart sound, diastolic murmur, stridor and prolonged expiration from the older rules are now marked as not validated.',
             'The older detector\'s name for a continuous sound was “wheeze or rhonchi”, also in children with stridor. It now says “wheeze, rhonchi or stridor”, because it cannot tell them apart.']
    out = {'generated': datetime.date.today().isoformat(), 'rows': R, 'fixed': fixed}; (WEB_DATA / 'exam.json').write_text(json.dumps(out, ensure_ascii=False, separators=(',', ':'))); (META / 'exam_review.json').write_text(json.dumps(out | {'naming': N}, ensure_ascii=False, indent=1))
    st = {'measured': 'measured', 'partly': 'measured in part', 'ear': 'by ear', 'failed': 'tested, did not pass', 'research': 'research only'}; cell = lambda t: t.replace('|', '/')
    md = ['# The examination of heart and lungs, reviewed step by step', '', f"Written by `pipeline/exam_review.py` from the result files on {out['generated']}; do not edit by hand. Shown in both apps (Validation page, Lite: Conclusions).", '']
    for part in ('Heart', 'Lungs'): md += [f'## {part}', '', '| Step | Who decides | What we know | Limits |', '|---|---|---|---|'] + [f"| {r['step']} | {st[r['status']]} | {cell(r['found'])} | {cell(r['missing']) or '—'} |" for r in R if r['part'] == part] + ['']
    (META.parent / 'docs' / 'CLINICAL_REVIEW.md').write_text('\n'.join(md + ['## Corrected in this review', ''] + [f'- {t}' for t in fixed]) + '\n')
    for r in R: print(f"{r['part']:6}{r['status']:9}{r['step']}: {r['found']} | {r['missing']}")
    print(*fixed, sep='\n'); print(N)


if __name__ == '__main__': main()
