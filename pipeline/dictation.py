"""Clinician's spoken auscultation note → transcript → structured findings, beside the murmur network's result.

The clinician listens with the stethoscope and says what they hear ("Soft systolic murmur at the left sternal border, lungs
clear"). A Hugging Face audio-language model turns the speech into text and the text into fixed fields — speech-to-notes is
what MedGemma 2 4B was trained for (medical dictation). Hearing the murmur itself stays with the murmur network.

  python3 pipeline/dictation.py NOTE.wav [--recording HEART.wav] [--model medgemma2_e4b|gemma4_e4b] [--json]

Steps:
  1. transcribe: the model card's transcription prompt, greedy decoding, audio 16 kHz ≤ 30 s;
  2. extract: the transcript (never the audio) → one JSON object with the fixed FIELDS below, greedy decoding;
  3. verify (code, not the model): every value must be backed by words in the transcript (EVIDENCE); a value without them is
     reset to "not stated" and listed as a warning — the model can leave a field empty, never invent one;
  4. compare: with --recording, the murmur network (pipeline/murmur_score.js, the app's own code) on the stethoscope
     recording; clinician and network agreeing or disagreeing is stated in words. Not a diagnosis.
The default model is MedGemma 2 4B; until its terms are accepted on Hugging Face, Gemma 4 E4B (same architecture) is used and
the output says so. Dictation audio can contain names: it stays on this machine and never goes into web/ or lite/.
"""
import sys, re, json, subprocess, argparse
from pathlib import Path
import numpy as np
from paths import ROOT

FIELDS = {
    'murmur': ['present', 'absent', 'not stated'],
    'timing': ['systolic', 'diastolic', 'continuous', 'not stated'],
    'grade': ['I/VI', 'II/VI', 'III/VI', 'IV/VI', 'V/VI', 'VI/VI', 'not stated'],
    'location': ['aortic area', 'pulmonic area', 'tricuspid area', 'mitral area', 'left sternal border'],   # list, may be empty
    'pitch': ['low', 'medium', 'high', 'not stated'],
    'quality': ['blowing', 'harsh', 'musical', 'rumbling', 'not stated'],
    'lungs': ['clear', 'abnormal', 'not stated'],
    'wheeze': ['present', 'absent', 'not stated'],
    'crackles': ['present', 'absent', 'not stated'],
}
TRANSCRIBE = ('Transcribe the following speech segment in its original language. Follow these specific instructions for '
              'formatting the answer:\n* Only output the transcription, with no newlines.\n* When transcribing numbers, write '
              'the digits, i.e. write 1.7 and not one point seven, and write 3 instead of three.')
EXTRACT = ('You turn a clinician\'s spoken auscultation note into structured fields. Use only what the note says; when the note '
           'does not say something, write "not stated" (or [] for location). Do not infer or add findings.\n'
           'Allowed values:\n' + '\n'.join(f'- {k}: {" | ".join(v)}' + (' (a list)' if k == 'location' else '') for k, v in FIELDS.items()) +
           '\n- heart_rate: a number in beats per minute, or null\n'
           'Location: right upper sternal border = aortic area; left upper sternal border = pulmonic area; left lower sternal border '
           '= tricuspid area; apex = mitral area. Grades out of six use Roman numerals (2/6 = II/VI). Holosystolic, early, mid or '
           'late systolic and ejection murmurs are systolic.\n'
           'Answer with the JSON object only.\nNote: "{text}"')

NUM = {'one': 1, 'two': 2, 'three': 3, 'four': 4, 'five': 5, 'six': 6, 'i': 1, 'ii': 2, 'iii': 3, 'iv': 4, 'v': 5, 'vi': 6}
ROMAN = ['I/VI', 'II/VI', 'III/VI', 'IV/VI', 'V/VI', 'VI/VI']
NEG = r'(?:no|without|absent|negative for|denies|free of)'
EVIDENCE = {   # value → regular expression that must match the (lower-case) transcript
    ('murmur', 'present'): r'\bmurmurs?\b', ('murmur', 'absent'): rf'\b{NEG}\b[^.;]{{0,40}}\bmurmurs?\b|\bmurmurs?\b[^.;]{{0,15}}\b(?:absent|none)\b',
    ('timing', 'systolic'): r'systolic|ejection', ('timing', 'diastolic'): r'diastolic', ('timing', 'continuous'): r'continuous|machinery',
    ('pitch', 'low'): r'\blow\b', ('pitch', 'medium'): r'\bmedium\b|\bmid[- ]pitch', ('pitch', 'high'): r'\bhigh\b',
    ('quality', 'blowing'): r'blowing', ('quality', 'harsh'): r'harsh', ('quality', 'musical'): r'musical|vibratory', ('quality', 'rumbling'): r'rumbl',
    ('lungs', 'clear'): r'\bclear\b|normal breath sounds|vesicular', ('lungs', 'abnormal'): r'wheez|crackl|crepitation|rales|rhonch|reduced|diminished|decreased',
    ('wheeze', 'present'): r'wheez', ('wheeze', 'absent'): rf'\b{NEG}\b[^.;]{{0,40}}wheez',
    ('crackles', 'present'): r'crackl|crepitation|rales', ('crackles', 'absent'): rf'\b{NEG}\b[^.;]{{0,40}}(?:crackl|crepitation|rales)',
    ('location', 'aortic area'): r'aortic|right upper sternal|second right intercostal', ('location', 'pulmonic area'): r'pulmon|left upper sternal|second left intercostal',
    ('location', 'tricuspid area'): r'tricuspid|left lower sternal', ('location', 'mitral area'): r'mitral|\bapex\b|apical',
    ('location', 'left sternal border'): r'left sternal border|\blsb\b',
}


def grade_in(text):
    """Grades actually spoken: 'grade 2', '2/6', 'two out of six', 'II/VI' → {'II/VI', …}."""
    t = text.lower(); out = set()
    for m in re.finditer(r'\b(one|two|three|four|five|six|[1-6]|i{1,3}|iv|vi?)\s*(?:/|over|out of)\s*(?:six|6|vi)\b', t): out.add(ROMAN[NUM.get(m.group(1), int(m.group(1)) if m.group(1).isdigit() else 0) - 1])
    for m in re.finditer(r'\bgrade\s+(one|two|three|four|five|six|[1-6]|i{1,3}|iv|vi?)\b', t): out.add(ROMAN[NUM.get(m.group(1), int(m.group(1)) if m.group(1).isdigit() else 0) - 1])
    return out


def affirmed(pattern, t):
    """True if the finding is mentioned at least once without a negation earlier in the same clause ('no murmur' does not count)."""
    for m in re.finditer(pattern, t):
        clause = re.split(r'[.;,]', t[:m.start()])[-1]
        if not re.search(rf'\b{NEG}\b', clause): return True
    return False


def normalise(F):
    """Map the model's wording onto the allowed values; anything else becomes 'not stated'."""
    out = {}
    for k, allowed in FIELDS.items():
        v = F.get(k)
        if k == 'location':
            v = v if isinstance(v, list) else ([v] if isinstance(v, str) else [])
            m = []
            for s in v:
                s = str(s).lower(); hit = next((a for a in allowed if a.split()[0] in s), None) or ('mitral area' if 'apex' in s else 'aortic area' if 'right upper' in s else 'pulmonic area' if 'left upper' in s else 'tricuspid area' if 'left lower' in s else None)
                if hit and hit not in m: m.append(hit)
            out[k] = m; continue
        s = str(v if v is not None else 'not stated').strip()
        if k == 'grade':
            g = re.match(r'^\s*(i{1,3}|iv|vi?|[1-6])\s*(?:/\s*(?:vi|6))?\s*$', s.lower())
            out[k] = ROMAN[NUM.get(g.group(1), int(g.group(1)) if g.group(1).isdigit() else 0) - 1] if g else 'not stated'; continue
        s = s.lower()
        if k == 'timing' and any(w in s for w in ('holosystolic', 'pansystolic', 'ejection', 'systolic')) and 'diastolic' not in s: s = 'systolic'
        out[k] = next((a for a in allowed if a.lower() == s), 'not stated')
    hr = F.get('heart_rate'); out['heart_rate'] = float(hr) if isinstance(hr, (int, float)) and 20 <= hr <= 300 else None
    return out


def verify(F, text):
    """Keep only values the transcript supports; return (checked fields, warnings)."""
    t = text.lower(); G = dict(F); warn = []
    for k in FIELDS:
        if k == 'location':
            keep = [v for v in F[k] if re.search(EVIDENCE[(k, v)], t)]
            for v in F[k]:
                if v not in keep: warn.append(f'location "{v}" is not in what was said — removed')
            G[k] = keep; continue
        v = F[k]
        if v == 'not stated': continue
        if k == 'grade': ok = v in grade_in(text)
        elif (k, v) in (('murmur', 'present'), ('wheeze', 'present'), ('crackles', 'present')): ok = affirmed(EVIDENCE[(k, v)], t)
        else: ok = bool(re.search(EVIDENCE[(k, v)], t))
        if not ok: G[k] = 'not stated'; warn.append(f'{k} "{v}" is not in what was said — reset to "not stated"')
    if F['heart_rate'] is not None and not re.search(rf'\b{int(F["heart_rate"])}\b', t): G['heart_rate'] = None; warn.append('heart rate not in what was said — removed')
    if G['murmur'] == 'absent':                       # a murmur that is absent has no timing, grade or location
        for k in ('timing', 'grade', 'pitch', 'quality'): G[k] = 'not stated'
        G['location'] = []
    return G, warn


def first_json(s):
    a = s.find('{'); b = s.rfind('}')
    if a < 0 or b <= a: return {}
    try: return json.loads(s[a:b + 1])
    except json.JSONDecodeError:
        try: return json.loads(re.sub(r',\s*}', '}', s[a:b + 1]).replace("'", '"'))
        except json.JSONDecodeError: return {}


class Model:
    def __init__(self, key=None):
        import hf_models
        self.key = key or ('medgemma2_e4b' if hf_models.access('medgemma2_e4b')['status'] == 'ok' else 'gemma4_e4b')
        self.proc, self.model = hf_models.load(self.key); self.tok = self.proc.tokenizer

    def _gen(self, content, n):
        import torch
        inp = self.proc.apply_chat_template([{'role': 'user', 'content': content}], tokenize=True, return_dict=True, return_tensors='pt', add_generation_prompt=True)
        with torch.no_grad(): out = self.model.generate(**inp, max_new_tokens=n, do_sample=False)
        return self.proc.decode(out[0][inp['input_ids'].shape[1]:], skip_special_tokens=True).strip()

    def transcribe(self, x16):
        return self._gen([{'type': 'text', 'text': TRANSCRIBE}, {'type': 'audio', 'audio': x16[:16000 * 30]}], 160).replace('\n', ' ')

    def extract(self, text):
        raw = self._gen([{'type': 'text', 'text': EXTRACT.replace('{text}', text)}], 220)
        return normalise(first_json(raw)), raw


def load16(path):
    from scipy.io import wavfile
    from scipy.signal import resample_poly
    from math import gcd
    sr, x = wavfile.read(path); x = x.astype(np.float32)
    if x.ndim > 1: x = x.mean(1)
    x /= (np.abs(x).max() + 1e-9)
    if sr != 16000: g = gcd(sr, 16000); x = resample_poly(x, 16000 // g, sr // g).astype(np.float32)
    return x


def network(recording):
    out = subprocess.run(['node', str(ROOT / 'pipeline' / 'murmur_score.js'), str(recording)], capture_output=True, text=True, check=True).stdout
    return json.loads([l for l in out.splitlines() if l.startswith('{')][-1])


def sentence(G, net=None):
    s = []
    if G['murmur'] == 'present':
        d = ' '.join(x for x in (G['grade'] if G['grade'] != 'not stated' else '', G['pitch'] + '-pitched' if G['pitch'] != 'not stated' else '',
                                  G['quality'] if G['quality'] != 'not stated' else '', G['timing'] if G['timing'] != 'not stated' else '') if x)
        s.append(f"Clinician: {d + ' ' if d else ''}murmur" + (f" at the {', '.join(G['location'])}" if G['location'] else '') + '.')
    elif G['murmur'] == 'absent': s.append('Clinician: no murmur.')
    else: s.append('Clinician: murmur not mentioned.')
    parts = [{'clear': 'lungs clear', 'abnormal': 'lungs abnormal', 'not stated': ''}[G['lungs']]]
    parts += [f'{k} heard' for k in ('wheeze', 'crackles') if G[k] == 'present'] + [f'no {k}' for k in ('wheeze', 'crackles') if G[k] == 'absent']
    parts = [p for p in parts if p]
    if parts: s.append('; '.join(parts)[0].upper() + '; '.join(parts)[1:] + '.')
    if net and net.get('p') is not None:
        s.append(f"Murmur network on the recording: {net['p'] * 100:.0f} % ({'above' if net['flag'] else 'below'} its flag level of {net['threshold'] * 100:.0f} %).")
        if G['murmur'] in ('present', 'absent'):
            agree = (G['murmur'] == 'present') == net['flag']
            s.append('The clinician and the network agree.' if agree else
                     'The clinician and the network disagree — listening again, or an echocardiogram, can settle it.')
    s.append('Decision support for research and teaching, not a diagnosis.')
    return ' '.join(s)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('note'); ap.add_argument('--recording'); ap.add_argument('--model'); ap.add_argument('--json', action='store_true')
    a = ap.parse_args(); M = Model(a.model)
    text = M.transcribe(load16(a.note)); F, raw = M.extract(text); G, warn = verify(F, text)
    net = network(a.recording) if a.recording else None
    out = {'model': M.key, 'transcript': text, 'findings': G, 'warnings': warn, 'network': net, 'summary': sentence(G, net)}
    if M.key != 'medgemma2_e4b': out['note'] = 'MedGemma 2 terms not accepted yet — Gemma 4 E4B (same architecture, no medical training) used instead.'
    print(json.dumps(out, indent=1) if a.json else f"[{M.key}] {text}\n{json.dumps(G)}\n" + ('\n'.join('warning: ' + w for w in warn) + '\n' if warn else '') + out['summary'])


if __name__ == '__main__':
    main()
