"""Zero-shot test of audio language models from Hugging Face on heart sounds → meta/audio_llm_probe.json (research only).

Question: can a general audio-language model hear a murmur without being trained for it? MedGemma 2 4B is the medical
version (its audio training is medical speech — dictations and clinician–patient conversations, per its model card);
Gemma 4 E4B is its open base model with the same architecture and no medical training. Both load through hf_models.py.

Rules fixed BEFORE any result was seen (rule 4):
  * recordings: CirCor patients held out from every model here (models.json heart_murmur testPids); one valve recording per
    patient — a murmur valve for patients with a murmur, a valve labelled normal for patients without — drawn at random
    (seed 20261209); N_PER_CLASS murmur and N_PER_CLASS normal patients, also drawn at random with the same seed;
  * audio: the original 4 kHz WAV, peak-normalised, resampled to 16 kHz (polyphase), first 30 s (the models' maximum);
  * prompt, fixed, the same for every model: the text below, audio after the text (the model card's order), no examples;
  * score = P("Yes") / (P("Yes") + P("No")) from the first answer token — no sampling, nothing tuned;
  * comparator: the shipped murmur network on the same recordings; ΔAUC with a bootstrap over patients (2,000, seed fixed).
    "Better than the network" only if the 95 % CI of ΔAUC is above 0; "above chance" only if the AUC's CI is above 0.5;
  * whatever the result, nothing changes on the pages: it is reported as research.

  python3 pipeline/audio_llm_probe.py gemma4_e4b        # resumable: per-recording scores in build/audio_llm/<key>.jsonl
  python3 pipeline/audio_llm_probe.py medgemma2_e4b     # after the terms are accepted on its Hugging Face page
  python3 pipeline/audio_llm_probe.py --report          # → meta/audio_llm_probe.json from whatever has been scored
"""
import sys, json, time, random, datetime, collections
import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly
from paths import ROOT, META, FEATURES, WEB_DATA

SEED, N_PER_CLASS, MAX_S = 20261209, 60, 30
OUT = ROOT / 'build' / 'audio_llm'; RAW = ROOT / 'raw' / 'circor'
AREA = {'AV': 'aortic area', 'PV': 'pulmonary area', 'TV': 'tricuspid area', 'MV': 'mitral area'}
PROMPT = ('This is a heart sound recording made with a digital stethoscope at the {area} of a {age} patient. '
          'Is a heart murmur present? Answer Yes or No.')


def sample():
    HM = next(m for m in json.loads((WEB_DATA / 'models.json').read_text())['models'] if m['id'] == 'heart_murmur'); test = set(HM['testPids'])
    by = collections.defaultdict(list)
    for l in open(FEATURES / 'circor_ext.jsonl'):
        r = json.loads(l)
        if r['pid'] in test and r['siteTruth'] in ('Murmur', 'Normal'): by[r['pid']].append(r)
    rng = random.Random(SEED); pos, neg = [], []
    for pid in sorted(by):
        m = [r for r in by[pid] if r['siteTruth'] == 'Murmur']
        (pos if m else neg).append(rng.choice(m or by[pid]))
    rng.shuffle(pos); rng.shuffle(neg)
    return pos[:N_PER_CLASS] + neg[:N_PER_CLASS], len(pos), len(neg)


def audio(name):
    f = next(RAW.rglob(f'training_data/{name}.wav'))
    sr, x = wavfile.read(f); x = x.astype(np.float32); x /= (np.abs(x).max() + 1e-9)
    if sr != 16000:
        from math import gcd
        g = gcd(sr, 16000); x = resample_poly(x, 16000 // g, sr // g).astype(np.float32)
    return x[:16000 * MAX_S]


def run(key):
    import torch, hf_models
    S, npos, nneg = sample(); OUT.mkdir(parents=True, exist_ok=True); path = OUT / f'{key}.jsonl'
    done = {json.loads(l)['name'] for l in open(path)} if path.exists() else set()
    print(f'{len(S)} recordings ({npos} murmur / {nneg} normal held-out patients available); {len(done)} already scored', flush=True)
    proc, model = hf_models.load(key); tok = proc.tokenizer
    yes, no = tok.encode('Yes', add_special_tokens=False)[0], tok.encode('No', add_special_tokens=False)[0]
    with open(path, 'a') as fo:
        for i, r in enumerate(S):
            if r['name'] in done: continue
            t0 = time.time(); x = audio(r['name'])
            text = PROMPT.format(area=AREA[r['loc']], age=(r.get('ageBand') or 'paediatric').lower())
            inp = proc.apply_chat_template([{'role': 'user', 'content': [{'type': 'text', 'text': text}, {'type': 'audio', 'audio': x}]}],
                                           tokenize=True, return_dict=True, return_tensors='pt', add_generation_prompt=True)
            with torch.no_grad(): lg = model(**inp).logits[0, -1].float()
            p = float(torch.softmax(lg[[yes, no]], 0)[0]); top = tok.decode([int(lg.argmax())])
            fo.write(json.dumps({'name': r['name'], 'pid': r['pid'], 'label': r['siteTruth'], 'ageBand': r.get('ageBand'), 'sec': round(len(x) / 16000, 1),
                                 'pYes': round(p, 6), 'top': top, 'runSec': round(time.time() - t0, 1)}) + '\n'); fo.flush()
            print(f"{i + 1}/{len(S)} {r['name']} {r['siteTruth']:6s} P(yes) {p:.3f} top {top!r} {time.time() - t0:.0f} s", flush=True)


def report():
    import train_cnn as T, cnn_eval as CE
    from train_models import auc_ci
    S, npos, nneg = sample(); res = {}
    J = json.loads((WEB_DATA / 'cnn_murmur.json').read_text()); net = CE.load_net(J)
    idx = {json.loads(l)['name']: json.loads(l) for l in open(T.CNN / 'index.jsonl')}; F = np.fromfile(T.CNN / 'spec.f32', dtype='<f4').reshape(-1, T.BINS)
    for path in sorted(OUT.glob('*.jsonl')):
        R = [json.loads(l) for l in open(path)]; R = [r for r in R if r['name'] in idx and idx[r['name']]['nF'] >= T.WIN]
        if len(R) < 20: continue
        y = np.array([r['label'] == 'Murmur' for r in R], int); p = np.array([r['pYes'] for r in R])
        pc = np.asarray(T.score(net, [{**idx[r['name']], 'Z': T.norm(F[idx[r['name']]['offset']:idx[r['name']]['offset'] + idx[r['name']]['nF']].astype(np.float64))} for r in R]))
        rng = np.random.default_rng(SEED); d = []
        from sklearn.metrics import roc_auc_score
        for _ in range(2000):
            b = rng.integers(0, len(y), len(y))
            if 0 < y[b].sum() < len(b): d.append(roc_auc_score(y[b], p[b]) - roc_auc_score(y[b], pc[b]))
        a, an = auc_ci(y, p), auc_ci(y, pc); ci = [round(float(np.percentile(d, 2.5)), 3), round(float(np.percentile(d, 97.5)), 3)]
        res[path.stem] = {'n': int(len(y)), 'murmur': int(y.sum()), 'auc': a, 'networkSameRecordings': an, 'deltaAuc': {'value': round(a['value'] - an['value'], 3), 'ci': ci},
                          'aboveChance': bool(a['lo'] > 0.5), 'betterThanNetwork': bool(ci[0] > 0), 'saysYesShare': round(float((p > 0.5).mean()), 3),
                          'topTokens': dict(collections.Counter(r['top'] for r in R).most_common(5)), 'secondsPerRecording': round(float(np.median([r['runSec'] for r in R])), 1),
                          'perRecording': [{'name': r['name'], 'label': r['label'], 'pYes': r['pYes'], 'network': round(float(c), 5)} for r, c in zip(R, pc)]}
        print(path.stem, {k: v for k, v in res[path.stem].items() if k != 'perRecording'})
    out = {'generated': datetime.datetime.now(datetime.timezone.utc).isoformat(), 'seed': SEED, 'prompt': PROMPT, 'perClass': N_PER_CLASS,
           'available': {'murmur': npos, 'normal': nneg}, 'models': res}
    (META / 'audio_llm_probe.json').write_text(json.dumps(out, indent=1)); print('->', META / 'audio_llm_probe.json')


if __name__ == '__main__':
    report() if '--report' in sys.argv else run(sys.argv[1])
