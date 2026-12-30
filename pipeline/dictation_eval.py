"""Test of speech-to-notes (pipeline/dictation.py) → meta/dictation_eval.json (research; nothing on the pages).

No public set of clinicians dictating auscultation findings exists, so the notes are WRITTEN FROM REAL EXPERT LABELS and
SPOKEN BY A SYNTHETIC VOICE (Piper, en_US-lessac-medium) — synthetic audio is allowed in tests only (rule 1). A clean
synthetic voice is easier than a clinician in a ward: this measures whether the chain works, not how well it works in clinic.

Rules fixed BEFORE any result was seen:
  * patients: the first 20 murmur and first 20 normal patients of audio_llm_probe.sample() (CirCor held-out, seed 20261209);
  * note text: murmur patients → their CirCor expert annotation (grade, pitch, quality, timing, most audible location) in one
    sentence; normal patients → "No murmur" sentence; every note ends with a lung sentence ("lungs clear"). Wording variants
    (VARIANTS) are drawn with the seed, so the model does not see one fixed phrasing;
  * truth = what the note says (fields not spoken are "not stated");
  * scored twice: from the spoken note (end to end) and from the note text (extraction alone), so speech errors and
    extraction errors can be told apart; word error rate of the transcript against the note text;
  * a field is CORRECT if it equals what was said, MISSED if it is "not stated" although it was said, WRONG if it holds a
    different value (after the word-by-word check in dictation.verify);
  * pass rule: end to end, murmur present/absent correct in ≥ 38 of 40 notes AND ≤ 2 % of filled fields wrong.

  python3 pipeline/dictation_eval.py [model_key]     # resumable: build/dictation/<model>.jsonl
  python3 pipeline/dictation_eval.py --report
"""
import sys, csv, json, random, datetime, subprocess
from pathlib import Path
from paths import ROOT, META
import audio_llm_probe as P

SEED = 20261209; N = 20; OUT = ROOT / 'build' / 'dictation'; VOICE = ROOT / 'build' / 'tts' / 'en_US-lessac-medium.onnx'
CSV = next((ROOT / 'raw' / 'circor').rglob('training_data.csv'))
GRADE_SAY = {'I/VI': ['grade one out of six', 'one over six'], 'II/VI': ['grade two out of six', 'two over six'], 'III/VI': ['grade three out of six', 'three over six']}
LOC_SAY = {'AV': [('aortic area', 'aortic area'), ('right upper sternal border', 'aortic area')], 'PV': [('pulmonic area', 'pulmonic area'), ('left upper sternal border', 'pulmonic area')],
           'TV': [('tricuspid area', 'tricuspid area'), ('left lower sternal border', 'tricuspid area')], 'MV': [('mitral area', 'mitral area'), ('apex', 'mitral area')]}
TIMING_SAY = {'Holosystolic': 'holosystolic', 'Early-systolic': 'early systolic', 'Mid-systolic': 'mid systolic', 'Late-systolic': 'late systolic'}
VARIANTS = {'normal': ['No murmur. Normal first and second heart sounds.', 'Heart sounds normal, no murmur heard.'],
            'lungs': ['Lungs clear.', 'Lungs are clear to auscultation.', 'Clear lungs bilaterally.']}
FIELDS = ['murmur', 'timing', 'grade', 'location', 'pitch', 'quality', 'lungs']


def notes():
    S, _, _ = P.sample(); pos = [r for r in S if r['siteTruth'] == 'Murmur'][:N]; neg = [r for r in S if r['siteTruth'] == 'Normal'][:N]
    lab = {r['Patient ID']: r for r in csv.DictReader(open(CSV))}; rng = random.Random(SEED); out = []
    for r in pos + neg:
        L = lab[r['pid']]; truth = {f: 'not stated' for f in FIELDS}; truth['location'] = []
        if r['siteTruth'] == 'Murmur' and L['Systolic murmur timing'] in TIMING_SAY:
            say_loc, loc = rng.choice(LOC_SAY.get(L['Most audible location'], LOC_SAY[r['loc']]))
            g = L['Systolic murmur grading']; words = [rng.choice(GRADE_SAY[g])] if g in GRADE_SAY else []
            words += [f"{L['Systolic murmur pitch'].lower()} pitched"] if L['Systolic murmur pitch'] in ('Low', 'Medium', 'High') else []
            words += [L['Systolic murmur quality'].lower()] if L['Systolic murmur quality'] in ('Blowing', 'Harsh', 'Musical') else []
            text = f"{' '.join(words)} {TIMING_SAY[L['Systolic murmur timing']]} murmur, loudest at the {say_loc}.".strip().capitalize()
            truth.update(murmur='present', timing='systolic', location=[loc], grade=g if g in GRADE_SAY else 'not stated',
                         pitch=L['Systolic murmur pitch'].lower() if L['Systolic murmur pitch'] in ('Low', 'Medium', 'High') else 'not stated',
                         quality=L['Systolic murmur quality'].lower() if L['Systolic murmur quality'] in ('Blowing', 'Harsh', 'Musical') else 'not stated')
        else:
            text = rng.choice(VARIANTS['normal']); truth['murmur'] = 'absent'
        text += ' ' + rng.choice(VARIANTS['lungs']); truth['lungs'] = 'clear'
        out.append({'name': r['name'], 'pid': r['pid'], 'label': r['siteTruth'], 'text': text, 'truth': truth})
    return out


def wer(ref, hyp):
    import re
    W = {'one': '1', 'two': '2', 'three': '3', 'four': '4', 'five': '5', 'six': '6'}   # the transcription prompt asks for digits
    a, b = [[W.get(w, w) for w in re.findall(r"[a-z0-9]+", t.lower())] for t in (ref, hyp)]
    D = list(range(len(b) + 1))
    for i in range(1, len(a) + 1):
        prev, D[0] = D[0], i
        for j in range(1, len(b) + 1):
            prev, D[j] = D[j], min(D[j] + 1, D[j - 1] + 1, prev + (a[i - 1] != b[j - 1]))
    return D[len(b)] / max(1, len(a))


def score(G, T):
    out = {}
    for f in FIELDS:
        g, t = G[f], T[f]
        if f == 'location': g, t = sorted(g), sorted(t); empty = not g
        else: empty = g == 'not stated'
        out[f] = 'correct' if g == t else 'missed' if empty else 'wrong'
    return out


def run(key):
    import dictation as D
    OUT.mkdir(parents=True, exist_ok=True); path = OUT / f'{key}.jsonl'
    done = {json.loads(l)['name'] for l in open(path)} if path.exists() else set()
    M = D.Model(key)
    with open(path, 'a') as fo:
        for i, n in enumerate(notes()):
            if n['name'] in done: continue
            wav = OUT / 'audio' / f"{n['name']}.wav"; wav.parent.mkdir(exist_ok=True)
            subprocess.run([str(ROOT / '.venv' / 'bin' / 'piper'), '--model', str(VOICE), '--output_file', str(wav)], input=n['text'], text=True, capture_output=True, check=True)
            tr = M.transcribe(D.load16(wav)); F, raw = M.extract(tr); G, warn = D.verify(F, tr)
            Ft, _ = M.extract(n['text']); Gt, warnT = D.verify(Ft, n['text'])
            rec = {**n, 'transcript': tr, 'wer': round(wer(n['text'], tr), 4), 'unchecked': F, 'checked': G, 'warnings': warn, 'score': score(G, n['truth']),
                   'scoreUnchecked': score({**F, 'location': F['location']}, n['truth']), 'textOnly': Gt, 'scoreTextOnly': score(Gt, n['truth'])}
            fo.write(json.dumps(rec) + '\n'); fo.flush()
            print(f"{i + 1}/{2 * N} {n['name']} WER {rec['wer']:.2f} murmur {G['murmur']} ({n['truth']['murmur']}) wrong={[f for f, v in rec['score'].items() if v == 'wrong']}", flush=True)


def report():
    res = {}
    for path in sorted(OUT.glob('*.jsonl')):
        R = [json.loads(l) for l in open(path)]
        if not R: continue
        def tally(k):
            c = {f: {'correct': 0, 'missed': 0, 'wrong': 0} for f in FIELDS}
            for r in R:
                for f, v in r[k].items(): c[f][v] += 1
            filled = sum(c[f]['correct'] + c[f]['wrong'] for f in FIELDS); wrong = sum(c[f]['wrong'] for f in FIELDS)
            return {'byField': c, 'filled': filled, 'wrong': wrong, 'wrongShare': round(wrong / max(1, filled), 4)}
        e2e, unc, txt = tally('score'), tally('scoreUnchecked'), tally('scoreTextOnly'); mur = e2e['byField']['murmur']['correct']
        for r in R: r['wer'] = round(wer(r['text'], r['transcript']), 4)          # recomputed with the current normalisation
        res[path.stem] = {'notes': len(R), 'meanWer': round(sum(r['wer'] for r in R) / len(R), 4), 'endToEnd': e2e, 'beforeWordCheck': unc, 'textOnly': txt,
                          'murmurCorrect': mur, 'passed': bool(len(R) == 2 * N and mur >= 38 and e2e['wrongShare'] <= 0.02),
                          'warnings': sum(len(r['warnings']) for r in R),
                          # never spoken in any note: anything filled here is invented (reported, not part of the pre-set rule)
                          'unspokenFilled': {k: {'before': sum(r['unchecked'][k] != 'not stated' for r in R), 'after': sum(r['checked'][k] != 'not stated' for r in R)}
                                             for k in ('wheeze', 'crackles')}, 'examples': [{k: r[k] for k in ('text', 'transcript', 'checked')} for r in R[:3]]}
        print(path.stem, {k: v for k, v in res[path.stem].items() if k not in ('examples', 'endToEnd', 'beforeWordCheck', 'textOnly')}, 'wrong e2e', e2e['wrong'], 'of', e2e['filled'], '| before check', unc['wrong'], '| text only', txt['wrong'])
    out = {'generated': datetime.datetime.now(datetime.timezone.utc).isoformat(), 'seed': SEED, 'voice': 'Piper en_US-lessac-medium (synthetic, test only)',
           'rule': 'end to end: murmur present/absent correct in >= 38 of 40 and <= 2 % of filled fields wrong', 'models': res}
    (META / 'dictation_eval.json').write_text(json.dumps(out, indent=1)); print('->', META / 'dictation_eval.json')


if __name__ == '__main__':
    report() if '--report' in sys.argv else run(sys.argv[1] if len(sys.argv) > 1 else 'gemma4_e4b')
