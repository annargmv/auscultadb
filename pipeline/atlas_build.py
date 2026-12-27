"""Body map: for every place a stethoscope is put, what lies under it, what the experts heard there, and a real recording to hear it.
→ web/data/atlas.json (places, counts, texts, clip list), web/data/atlas_<view>.json (the clips, 32 kbps MP3 as base64)

Counts are the experts' labels, never a model's output:
  heart      CirCor DigiScope (ODC-By 1.0), 941 children and adolescents, four valve areas, murmur described by one expert
  children   SPRSound (CC BY 4.0), four places (left / right, back / side); a child counts once per place
  adults     KAUH (CC BY 4.0), 110 adults, one place each; HF_Lung_V1 (CC BY 4.0), 15-s recordings of adults in intensive and respiratory care with a
             named place (front and sides). The KAUH counts are people, the HF_Lung counts are recordings: the two are never added up.
The patients were recorded because they were ill, so the shares describe these hospitals, not the public.

Clips: one per place and sound, chosen by a fixed rule — the recording in which the experts marked the sound for the longest part, without another added
sound (most graded and longest annotated murmur for the heart); KAUH has no time marks, so the 8 s where the lung-sound network
(pipeline/train_sounds.py) scores highest are played. At most 8 s, one clip per person where there is a choice.

  .venv/bin/python pipeline/atlas_build.py       (needs raw/sprsound, raw/circor, raw/hf_lung, build/snd)
"""
import base64, csv, glob, json, subprocess, collections as C, datetime
import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly
from paths import ROOT, META, WEB_DATA, SPR_RAW, WEB_AUDIO
from encode_audio import FFMPEG
CC = ROOT / 'raw/circor/the-circor-digiscope-phonocardiogram-dataset-1.0.3'; HF = ROOT / 'raw/hf_lung'; D = ROOT / 'build' / 'snd'; SEED = 20261228; CLIP = 8.
SPR = {'Fine Crackle': ('fine',), 'Coarse Crackle': ('coarse',), 'Wheeze': ('wheeze',), 'Rhonchi': ('rhonchi',), 'Stridor': ('stridor',), 'Wheeze+Crackle': ('wheeze', 'crackles')}

# What lies under each place (surface anatomy, standard examination teaching; sources in REFS). x, y = position on a 200 × 230 torso drawing.
PLACES = {
 'heart': [
  ('AV', 'Aortic area', 'front', 84, 62, '2nd right intercostal space, beside the sternum', 'Aortic valve, heard over the ascending aorta', 'The second heart sound is louder than the first.', 'Aortic stenosis: harsh, rises and falls in systole, carried to the neck.'),
  ('PV', 'Pulmonary area', 'front', 116, 62, '2nd left intercostal space, beside the sternum', 'Pulmonary valve and trunk', 'The second heart sound splits in inspiration.', 'Innocent flow murmur; pulmonary stenosis; atrial septal defect (fixed split of the second sound).'),
  ('TV', 'Tricuspid area', 'front', 114, 104, '4th to 5th left intercostal space, beside the sternum', 'Tricuspid valve and right ventricle', 'The first heart sound is louder than the second.', 'Tricuspid regurgitation, louder in inspiration; ventricular septal defect; innocent vibratory murmur. Aortic regurgitation is heard one space higher, leaning forward.'),
  ('MV', 'Mitral area (apex)', 'front', 138, 118, '5th left intercostal space, mid-clavicular line', 'Mitral valve and tip of the left ventricle', 'The first heart sound is louder than the second.', 'Mitral regurgitation: blowing, all through systole, carried to the axilla. Mitral stenosis: low rumble in diastole, with the bell, lying on the left side. Third and fourth heart sounds.')],
 'children': [
  ('p1', 'Left back', 'back', 74, 118, 'Left side of the back; the dataset does not give the height', 'Mostly the left lower lobe', 'Soft, longer in inspiration.', 'Crackles of pneumonia and bronchiolitis.'),
  ('p2', 'Left side', 'back', 36, 134, 'Left side of the chest', 'Left upper and lower lobe', 'Soft, longer in inspiration.', 'Wheeze heard on one side only: think of an inhaled object.'),
  ('p3', 'Right back', 'back', 126, 118, 'Right side of the back; the dataset does not give the height', 'Mostly the right lower lobe', 'Soft, longer in inspiration.', 'Crackles of pneumonia and bronchiolitis.'),
  ('p4', 'Right side', 'back', 164, 134, 'Right side of the chest', 'Right middle and lower lobe', 'Soft, longer in inspiration.', 'Wheeze heard on one side only: think of an inhaled object.')],
 'adults': [
  ('bLU', 'Left upper back', 'back', 74, 66, 'Above and beside the upper shoulder blade', 'Left upper lobe; the lower lobe begins just below', 'Breath sounds louder and harsher near the spine.', 'Crackles at the top: tuberculosis, sarcoidosis.'),
  ('bRU', 'Right upper back', 'back', 126, 66, 'Above and beside the upper shoulder blade', 'Right upper lobe; the lower lobe begins just below', 'Breath sounds louder and harsher near the spine.', 'Crackles at the top: tuberculosis, sarcoidosis.'),
  ('bLM', 'Left middle back', 'back', 74, 104, 'Between the shoulder blade and the spine', 'Left lower lobe, upper part', 'Soft, longer in inspiration.', 'Bronchial breathing here means solid lung, as in pneumonia.'),
  ('bRM', 'Right middle back', 'back', 126, 104, 'Between the shoulder blade and the spine', 'Right lower lobe, upper part', 'Soft, longer in inspiration.', 'Bronchial breathing here means solid lung, as in pneumonia.'),
  ('bLL', 'Left base', 'back', 74, 146, 'Below the shoulder blade', 'Left lower lobe, base', 'Soft; the first place to become quiet when fluid collects.', 'Fine crackles at both bases: heart failure, lung fibrosis. On one side: pneumonia, fluid.'),
  ('bRL', 'Right base', 'back', 126, 146, 'Below the shoulder blade', 'Right lower lobe, base', 'Soft; the first place to become quiet when fluid collects.', 'Fine crackles at both bases: heart failure, lung fibrosis. On one side: pneumonia, fluid.'),
  ('fRU', 'Right upper front', 'front', 70, 62, '2nd right intercostal space, mid-clavicular line', 'Right upper lobe', 'Louder than at the bases.', 'Wheeze is heard widely in asthma; at one place only it needs an explanation.'),
  ('fLU', 'Left upper front', 'front', 130, 62, '2nd left intercostal space, mid-clavicular line', 'Left upper lobe', 'Louder than at the bases; heart sounds mix in.', 'Wheeze is heard widely in asthma; at one place only it needs an explanation.'),
  ('fRM', 'Right middle front', 'front', 68, 108, '5th right intercostal space, mid-clavicular line', 'Right middle lobe — heard only from the front and the side', 'Soft.', 'Middle-lobe pneumonia is missed when only the back is examined.'),
  ('fLM', 'Left middle front', 'front', 134, 112, '5th left intercostal space, mid-clavicular line', 'Lingula, over the heart', 'Heart sounds are loud here.', 'Crackles in time with the heartbeat come from the lung moved by the heart.'),
  ('fRL', 'Right lower front', 'front', 64, 140, 'Lower right chest', 'Edge of the right lower and middle lobe; the liver begins below', 'Quiet.', 'No breath sounds: a raised diaphragm or fluid.'),
  ('sR10', 'Right side, low', 'front', 42, 158, '10th right intercostal space, mid-axillary line', 'Lowest edge of the right lower lobe', 'Quiet, present only in a deep breath.', 'Lost early when fluid collects.'),
  ('sL10', 'Left side, low', 'front', 158, 158, '10th left intercostal space, mid-axillary line', 'Lowest edge of the left lower lobe', 'Quiet, present only in a deep breath.', 'Lost early when fluid collects.')]}
KZ = {'PLU': ['bLU'], 'PRU': ['bRU'], 'PLM': ['bLM'], 'PRM': ['bRM'], 'PLL': ['bLL'], 'PRL': ['bRL'], 'PBL': ['bLL', 'bRL'], 'ARU': ['fRU'], 'ALU': ['fLU'], 'ARM': ['fRM'], 'ARL': ['fRL']}
HL = {'L1': 'fRU', 'L2': 'fRM', 'L4': 'sR10', 'L5': 'fLU', 'L6': 'fLM', 'L8': 'sL10'}
# How each sound is described at the bedside, and what it is a sign of; measured values are added from the experts' marks below.
SOUNDS = {
 'normal': ('Normal breath sounds', 'Soft rustle like wind in leaves, longer in inspiration, fading early in expiration.', 'Air moving in the larger airways, filtered by healthy lung.', ''),
 'fine': ('Fine crackles', 'Many short, high clicks late in inspiration, like Velcro pulled apart. Coughing does not clear them.', 'Small airways snapping open.', 'Lung fibrosis, heart failure, pneumonia.'),
 'coarse': ('Coarse crackles', 'Fewer, longer, lower popping or bubbling sounds, early in inspiration and also in expiration. Coughing can change them.', 'Air passing through secretions in larger airways.', 'Bronchitis, bronchiectasis, COPD, pneumonia that is clearing.'),
 'crackles': ('Crackles', 'Short, separate clicks or pops. The dataset does not say whether they were fine or coarse.', 'Airways opening, or air passing through secretions.', 'Heart failure, pneumonia, lung fibrosis, bronchitis.'),
 'wheeze': ('Wheeze', 'A high, musical, continuous note, mostly in expiration.', 'Narrowed airway walls vibrating.', 'Asthma, COPD. At one place only: an inhaled object or a tumour.'),
 'rhonchi': ('Rhonchi', 'A low, snoring, continuous note. Coughing can clear it.', 'Secretions and collapse in large airways.', 'Bronchitis, COPD, secretions in a weak or ventilated patient.'),
 'stridor': ('Stridor', 'A loud, harsh, high note, mostly in inspiration, loudest over the neck.', 'Narrowing of the larynx or trachea.', 'Croup, swelling, a foreign body, narrowing after a breathing tube. In a breathless patient it is an emergency.'),
 'bronchial': ('Bronchial breathing', 'Hollow, loud, as long in expiration as in inspiration, away from the trachea.', 'Solid lung carries the sound of the large airways to the chest wall.', 'Pneumonia with consolidation.'),
 'noMurmur': ('Normal heart sounds', 'Two short sounds with silence between them: “lub” when the valves to the ventricles close, “dub” when the valves to the arteries close.', 'Valves closing.', ''),
 'harsh': ('Harsh systolic murmur', 'A rough, sawing noise between the first and the second heart sound.', 'Fast, turbulent flow through a narrow opening.', 'Aortic or pulmonary stenosis, ventricular septal defect.'),
 'blowing': ('Blowing systolic murmur', 'A soft, high, breath-like noise between the first and the second heart sound.', 'Blood leaking back through a valve, or fast normal flow.', 'Mitral or tricuspid regurgitation; innocent flow murmur.'),
 'musical': ('Musical systolic murmur', 'A humming, vibrating note between the first and the second heart sound.', 'A structure vibrating in the flow.', 'Innocent vibratory murmur of childhood.'),
 'diastolic': ('Diastolic murmur', 'A noise after the second heart sound.', 'Blood leaking back through the aortic or pulmonary valve, or flow through a narrow mitral valve.', 'Aortic regurgitation, mitral stenosis. A diastolic murmur always needs an echocardiogram.')}
REFS = {'lung': [['Bohadana, Izbicki and Kraman. Fundamentals of lung auscultation. N Engl J Med 2014', 'https://doi.org/10.1056/NEJMra1302901']],
 'heart': [['Davidsen et al. Heart murmurs in the general population: the Tromsø Study. Heart, December 2025', 'https://doi.org/10.1136/heartjnl-2024-325499'], ['Ford, Lara and Park. Heart murmurs in children: evaluation and management. Am Fam Physician 2022', 'https://pubmed.ncbi.nlm.nih.gov/35289571/'],
           ['Klocko and Hanifin. Cardiac auscultation: using physiologic maneuvers. JAAPA 2019', 'https://doi.org/10.1097/01.JAA.0000604856.33701.ad']]}


def spr_wav(p):   # SPRSound headers carry an odd block alignment: read the samples after the data tag
    b = open(p, 'rb').read(); i = b.find(b'fmt ') + 8; ch, sr = int.from_bytes(b[i + 2:i + 4], 'little'), int.from_bytes(b[i + 4:i + 8], 'little'); bits = int.from_bytes(b[i + 14:i + 16], 'little'); j = b.find(b'data'); x = b[j + 8:]; assert bits == 16, bits
    x = np.frombuffer(x[:len(x) // 2 * 2], '<i2').astype(np.float32); return sr, x[::ch] if ch > 1 else x


def mp3(x, sr):
    x = np.asarray(x, np.float32); x = x - x.mean(); x = x if sr == 8000 else resample_poly(x, 8000 // np.gcd(8000, sr), sr // np.gcd(8000, sr)); m = np.percentile(np.abs(x), 99.9) or 1; x = np.clip(.9 * x / m, -1, 1); f = min(400, len(x) // 10); x[:f] *= np.linspace(0, 1, f); x[-f:] *= np.linspace(1, 0, f)
    return subprocess.run([FFMPEG, '-loglevel', 'error', '-f', 'f32le', '-ar', '8000', '-ac', '1', '-i', '-', '-b:a', '32k', '-f', 'mp3', '-'], input=x.astype('<f4').tobytes(), capture_output=True, check=True).stdout


def best(ev, dur, L=CLIP):   # start of the window with the longest marked time
    if dur <= L: return 0.
    c = np.arange(0, dur - L + .01, .25); return float(c[int(np.argmax([sum(max(0, min(b, a0 + L) - max(a, a0)) for a, b in ev) for a0 in c]))])


def coverage(P, places):   # P: one set of places per person in whom the finding was heard, all places recorded → how many are found at one place, and with the best next places
    n = len(P); one = {l: sum(l in q for q in P) for l in places}; order, left = [], list(P)
    while left and len(order) < len(places): l = max((l for l in places if l not in [o[0] for o in order]), key=lambda l: sum(l in q for q in left)); left = [q for q in left if l not in q]; order.append([l, n - len(left)])
    return {'n': n, 'one': one, 'only': sum(len(q) == 1 for q in P), 'order': order, 'sets': C.Counter('+'.join(l for l in places if l in q) for q in P)}


def main():
    out = {'generated': datetime.date.today().isoformat(), 'seed': SEED, 'views': {}, 'sounds': {k: dict(zip(('name', 'like', 'why', 'sign'), v)) for k, v in SOUNDS.items()}}; audio = {v: {} for v in PLACES}; rng = np.random.default_rng(SEED)
    for v, P in PLACES.items(): out['views'][v] = {'places': {p[0]: dict(zip(('name', 'side', 'x', 'y', 'where', 'under', 'normal', 'listen'), p[1:])) | {'counts': {}, 'clips': []} for p in P}}
    def add(view, place, sound, x, sr, t0, marks, who, src, lic):
        k = f'{place}_{sound}'; audio[view][k] = base64.b64encode(mp3(x[int(t0 * sr):int((t0 + CLIP) * sr)], sr)).decode(); L = min(CLIP, len(x) / sr - t0)
        out['views'][view]['places'][place]['clips'].append({'id': k, 'sound': sound, 'who': who, 'source': src, 'licence': lic, 'dur': round(L, 2), 'marks': [[m, round(max(0, a - t0), 2), round(min(L, b - t0), 2)] for m, a, b in marks if b > t0 + .02 and a < t0 + L]})
    age = lambda a: 'age not given' if a is None else f'{a:.0f} y' if a >= 2 else f'{12 * a:.0f} months'
    # ---- heart
    V = out['views']['heart']; R = list(csv.DictReader(open(CC / 'training_data.csv'))); T = lambda pid, l: [(float(a), float(b), int(c)) for a, b, c in (q.split() for q in open(CC / 'training_data' / f'{pid}_{l}.tsv'))]; LOC = ('AV', 'PV', 'TV', 'MV'); W = {}
    have = {(r['Patient ID'], l): (CC / 'training_data' / f"{r['Patient ID']}_{l}.wav").exists() for r in R for l in LOC}; band = lambda r: (r['Age'] if r['Age'] and r['Age'] != 'nan' else 'age not given').lower(); seg = {}
    def cover(pid, l): s = seg.setdefault((pid, l), T(pid, l)); return sum(b - a for a, b, c in s if c) / max(1e-6, s[-1][1])
    M = [r for r in R if r['Murmur'] == 'Present']; V['people'] = sum(1 for r in R if any(have[r['Patient ID'], l] for l in LOC) and r['Murmur'] != 'Unknown'); V['withMurmur'] = len(M)
    for l in LOC:
        q = [r for r in R if have[r['Patient ID'], l] and r['Murmur'] != 'Unknown']; at = [r for r in q if l in r['Murmur locations'].split('+')]; loud = [r for r in at if r['Most audible location'] == l]; c = V['places'][l]['counts']; c['people'] = len(q); c['murmur'] = len(at); c['loudest'] = len(loud)
        c['also'] = {o: [sum(o in r['Murmur locations'].split('+') for r in loud if have[r['Patient ID'], o]), sum(have[r['Patient ID'], o] for r in loud)] for o in LOC if o != l}; c['quality'] = dict(C.Counter(r['Systolic murmur quality'] for r in loud if r['Systolic murmur quality'] not in ('', 'nan'))); c['loud3'] = [sum(r['Systolic murmur grading'] == 'III/VI' for r in loud), sum(r['Systolic murmur grading'] in ('I/VI', 'II/VI', 'III/VI') for r in loud)]
    V['reach'] = {'murmur': coverage([{l for l in LOC if l in r['Murmur locations'].split('+')} for r in M if all(have[r['Patient ID'], l] for l in LOC) and any(l in r['Murmur locations'] for l in LOC)], LOC)}; print('reach', V['reach'])
    ratio = {l: [] for l in LOC}   # first minus second heart sound, dB, healthy hearts, the expert's own timing
    N = [r for r in R if r['Murmur'] == 'Absent' and r['Outcome'] == 'Normal']
    for r in N:
        for l in LOC:
            if not have[r['Patient ID'], l]: continue
            s = [q for q in seg.setdefault((r['Patient ID'], l), T(r['Patient ID'], l)) if q[2] in (1, 3)]
            if len(s) < 10: continue
            sr, x = wavfile.read(CC / 'training_data' / f"{r['Patient ID']}_{l}.wav"); x = x.astype(float); x -= x.mean(); e = {k: np.median([np.mean(x[int(a * sr):int(b * sr)] ** 2) for a, b, c in s if c == k] or [np.nan]) for k in (1, 3)}
            if e[1] > 0 and e[3] > 0: ratio[l].append(10 * np.log10(e[1] / e[3]))
    for l in LOC: V['places'][l]['counts']['s1s2'] = {'n': len(ratio[l]), 'db': round(float(np.median(ratio[l])), 1), 'q': [round(float(v), 1) for v in np.percentile(ratio[l], [25, 75])]}; print(l, V['places'][l]['counts'])
    used = set(); G = {'I/VI': 1, 'II/VI': 2, 'III/VI': 3}
    def heart(l, r, sound, note):
        s = seg.setdefault((r['Patient ID'], l), T(r['Patient ID'], l)); sr, x = wavfile.read(CC / 'training_data' / f"{r['Patient ID']}_{l}.wav"); ev = [(a, b) for a, b, c in s if c]; used.add(r['Patient ID']); t0 = best(ev, len(x) / sr)
        add('heart', l, sound, x, sr, t0, [('s1' if c == 1 else 's2', a, b) for a, b, c in s if c in (1, 3)], f"{band(r).capitalize()}, {r['Sex'].lower()}. {note}", 'CirCor DigiScope 1.0.3', 'ODC-By 1.0')
    for l in LOC:
        q = [r for r in N if have[r['Patient ID'], l] and cover(r['Patient ID'], l) >= .85]; heart(l, q[int(rng.integers(len(q)))], 'noMurmur', 'No murmur at any valve, normal outcome')
        for ql in ('Harsh', 'Blowing', 'Musical'):
            q = [r for r in M if r['Most audible location'] == l and have[r['Patient ID'], l] and r['Systolic murmur quality'] == ql and r['Patient ID'] not in used and r['Diastolic murmur timing'] in ('', 'nan')]
            if q: r = max(q, key=lambda r: (G.get(r['Systolic murmur grading'], 0), cover(r['Patient ID'], l))); heart(l, r, ql.lower(), f"Loudest here, grade {r['Systolic murmur grading']}, {r['Systolic murmur timing'].lower()}, {r['Systolic murmur pitch'].lower()} pitch")
        q = [r for r in M if r['Diastolic murmur timing'] not in ('', 'nan') and l == r['Most audible location'] and have[r['Patient ID'], l]]
        if q: r = max(q, key=lambda r: cover(r['Patient ID'], l)); heart(l, r, 'diastolic', f"{r['Diastolic murmur timing']}, grade {r['Diastolic murmur grading']}" + ('' if r['Systolic murmur timing'] in ('', 'nan') else '; a systolic murmur is present as well'))
    # ---- children's lungs
    V = out['views']['children']; S = [r for r in json.load(open(META / 'spr_full_index.json'))['recs'] if r['rec'] != 'Poor Quality' and r['ev'] and r['key'] != '0']; dis = {}
    for f in sorted(glob.glob(str(META / 'features' / 'spr.*.jsonl'))):
        for l in open(f): j = json.loads(l); dis[j['key']] = j['disease']
    V['people'] = len({r['key'] for r in S}); kinds = lambda r: {s for e in r['ev'] for s in SPR.get(e['type'], ())}; per = {}
    for r in S: per.setdefault(r['key'], set()).update(kinds(r))
    V['anywhere'] = {s: sum(s in k for k in per.values()) for s in ('fine', 'coarse', 'wheeze', 'rhonchi', 'stridor')}; V['anywhere']['none'] = sum(not k for k in per.values()); used = set()
    V['had'] = {s: C.Counter(dis.get(k) for k, v in per.items() if s in v and dis.get(k)).most_common(5) for s in ('fine', 'coarse', 'wheeze', 'rhonchi', 'stridor')}
    PL = ('p1', 'p2', 'p3', 'p4'); at = {}
    for r in S: at.setdefault(r['key'], {}).setdefault(r['loc'], set()).update(kinds(r))
    full = [q for q in at.values() if all(l in q for l in PL)]; V['reach'] = {n: coverage([z for z in ({l for l in PL if q[l] & k} for q in full) if z], PL) for n, k in (('crackles', {'fine', 'coarse', 'crackles'}), ('wheeze', {'wheeze', 'rhonchi'}))}; print('reach', len(full), V['reach'])
    for l in PL:
        at = {}
        for r in S:
            if r['loc'] == l: at.setdefault(r['key'], set()).update(kinds(r))
        c = V['places'][l]['counts']; c['people'] = len(at); c.update({s: sum(s in k for k in at.values()) for s in ('fine', 'coarse', 'wheeze', 'rhonchi', 'stridor')}); print(l, c)
        for s, types in (('normal', ()), ('fine', ('Fine Crackle',)), ('coarse', ('Coarse Crackle',)), ('wheeze', ('Wheeze',)), ('rhonchi', ('Rhonchi',)), ('stridor', ('Stridor',))):
            if s == 'normal': q = [r for r in S if r['loc'] == l and not kinds(r) and not per[r['key']] and len(r['ev']) >= 3 and dis.get(r['key']) == 'Control Group'] or [r for r in S if r['loc'] == l and not per[r['key']]]; r = q[int(rng.integers(len(q)))]; ev = [(e['start'], e['end']) for e in r['ev']]
            else:
                q = [r for r in S if r['loc'] == l and kinds(r) == {s} and r['key'] not in used]
                if not q: continue
                r = max(q, key=lambda r: sum(e['end'] - e['start'] for e in r['ev'] if e['type'] in types) / max(e['end'] for e in r['ev'])); ev = [(e['start'], e['end']) for e in r['ev'] if e['type'] in types]
            used.add(r['key']); sr, x = spr_wav(SPR_RAW / r['dir'] / (r['name'] + '.wav')); add('children', l, s, x, sr, best(ev, len(x) / sr), [] if s == 'normal' else [(s, a, b) for a, b in ev], f"Child, {age(r['age'])}, {(dis.get(r['key']) or 'diagnosis not given').replace('Control Group', 'control group')}", 'SPRSound', 'CC BY 4.0')
    # ---- adults' lungs
    V = out['views']['adults']; K = [p for p in json.load(open(META / 'kauh_cohort.json')) if p['age'] >= 18]; ks = lambda p: ({'crackles'} if any(w in ('C', 'Crep') for w in p['sound'].split()) else set()) | ({'wheeze'} if 'W' in p['sound'].split() else set()) | ({'bronchial'} if 'B' in p['sound'].split() or p['sound'] == 'Bronchial' else set())
    V['people'] = len(K); V['had'] = {s: C.Counter(p['disease'] for p in K if s in ks(p)).most_common(6) for s in ('crackles', 'wheeze', 'bronchial')}; V['anywhere'] = {s: sum(s in ks(p) for p in K) for s in ('crackles', 'wheeze', 'bronchial')} | {'none': sum(not ks(p) for p in K)}
    for p in K:
        for z in KZ.get(p['sites'][next(iter(p['sites']))]['zone'], ()): c = V['places'][z]['counts'].setdefault('kauh', C.Counter()); c['people'] += 1; [c.update([s]) for s in ks(p)]
    H = []
    for f in sorted(glob.glob(str(ROOT / 'build' / 'hf_breath' / 'index_*.jsonl'))):
        for l in open(f):
            r = json.loads(l); z = r['f'].split('-')[-1].split('_')[0]
            r['k'] = {{'D': 'crackles', 'Wheeze': 'wheeze', 'Rhonchi': 'rhonchi', 'Stridor': 'stridor'}[e[0]] for e in r['lab'] if e[0] not in 'IE'}; r['z'] = HL.get(z) if r['f'].startswith('trunc') else None; H.append(r)
    for r in H:
        if r['z']: c = V['places'][r['z']]['counts'].setdefault('hf', {'recordings': 0, 'days': set()}); c['recordings'] += 1; c['days'].add(r['day']); [c.__setitem__(s, c.get(s, 0) + 1) for s in r['k']]
    for z, p in V['places'].items():
        if 'hf' in p['counts']: p['counts']['hf']['days'] = len(p['counts']['hf']['days'])
        print(z, p['counts'])
    # in which part of the breath the sound was marked (HF_Lung marks inhalation and exhalation as well)
    ph = {s: [0., 0.] for s in ('crackles', 'wheeze', 'rhonchi', 'stridor')}; NM = {'D': 'crackles', 'Wheeze': 'wheeze', 'Rhonchi': 'rhonchi', 'Stridor': 'stridor'}
    for r in H:
        I = [[e[1:] for e in r['lab'] if e[0] == k] for k in 'IE']
        for e in r['lab']:
            if e[0] in NM: [ph[NM[e[0]]].__setitem__(j, ph[NM[e[0]]][j] + sum(max(0, min(b, e[2]) - max(a, e[1])) for a, b in I[j])) for j in (0, 1)]
    for s, (a, b) in ph.items():
        t = [sum(e[2] - e[1] for r in H if s in r['k'] for e in r['lab'] if e[0] == k) for k in 'IE']; out['sounds'][s]['breath'] = [round(100 * a / t[0]), round(100 * b / t[1])]; print(s, '% of the time of inhalation / exhalation, recordings with the sound', out['sounds'][s]['breath'])
    # pitch: where the marked stretch stands out most above the rest of the same recording (31-Hz steps, 125–2,000 Hz)
    pit = {}
    def pitch(F, ev, s):
        t = .016 + .01 * np.arange(len(F)); on = np.zeros(len(F), bool)
        for a, b in ev: on |= (t >= a) & (t < b)
        if on.sum() < 20 or (~on).sum() < 50: return
        d = np.percentile(F[on], 80, 0) - np.percentile(F[~on], 80, 0); d = d[3:]; pit.setdefault(s, []).append(31.25 * (4 + int(np.argmax(d))))
    for f in sorted(glob.glob(str(D / 'spr_*.jsonl'))):
        F = np.memmap(f.replace('.jsonl', '.i16'), dtype='<i2', mode='r').reshape(-1, 64)
        for l in open(f):
            r = json.loads(l); q = {SPR[e[0]][0] for e in r['ev'] if e[0] in SPR}
            if len(q) == 1 and 'Wheeze+Crackle' not in {e[0] for e in r['ev']}: pitch(F[r['offset']:r['offset'] + r['nF']] / 1000., [e[1:] for e in r['ev'] if e[0] in SPR], q.pop())
    for s, v in pit.items(): out['sounds'][s]['pitch'] = {'median': round(float(np.median(v))), 'q': [round(float(x)) for x in np.percentile(v, [25, 75])], 'recordings': len(v)}; print(s, out['sounds'][s]['pitch'])
    # clips: KAUH, the network's best 8 s; HF_Lung for rhonchi, stridor and the front
    pr = json.load(open(D / 'kauh_best.json')); used = set()
    for z in V['places']:
        for s in ('normal', 'crackles', 'wheeze', 'bronchial'):
            q = [p for p in K if z in KZ.get(p['sites'][next(iter(p['sites']))]['zone'], ()) and (ks(p) == ({s} if s != 'normal' else set())) and p['key'] not in used]
            if not q: continue
            nm = lambda p: p['sites'][next(k for k in p['sites'] if k.endswith('-D'))]['name']; p = max(q, key=lambda p: pr[nm(p)][s][1]) if s in ('crackles', 'wheeze') else q[int(rng.integers(len(q)))]; used.add(p['key']); b = json.load(open(WEB_AUDIO / f"{p['key']}.json"))[nm(p) + '.mp3']
            x = np.frombuffer(subprocess.run([FFMPEG, '-loglevel', 'error', '-i', '-', '-f', 'f32le', '-ar', '8000', '-ac', '1', '-'], input=base64.b64decode(b), capture_output=True, check=True).stdout, '<f4'); add('adults', z, s, x, 8000, pr[nm(p)][s][0] if s in ('crackles', 'wheeze') else 2., [], f"Adult, {age(p['age'])}, {p['disease'].replace(' (control)', '').replace(' (adult)', '').lower().replace('copd', 'COPD')}", 'KAUH (Fraiwan et al.)', 'CC BY 4.0')
    days = set(); left = {'crackles': 9, 'wheeze': 9, 'rhonchi': 2, 'stridor': 1}   # rhonchi and stridor: one or two places are enough to learn the sound
    for z in sorted(V['places'], key=lambda z: -V['places'][z]['counts'].get('hf', {}).get('stridor', 0)):
        for s, code in (('crackles', 'D'), ('wheeze', 'Wheeze'), ('rhonchi', 'Rhonchi'), ('stridor', 'Stridor')):
            q = [r for r in H if r['z'] == z and r['k'] == {s}]
            if not q or not left[s] or any(c['sound'] == s for c in V['places'][z]['clips']): continue
            q = [r for r in q if (r['day'], s) not in days] or q; r = max(q, key=lambda r: sum(e[2] - e[1] for e in r['lab'] if e[0] == code)); days.add((r['day'], s)); left[s] -= 1; sr, x = wavfile.read(HF / r['set'] / r['f']); ev = [(e[1], e[2]) for e in r['lab'] if e[0] == code]; add('adults', z, s, x.astype(np.float32), sr, best(ev, len(x) / sr), [(s, a, b) for a, b in ev], 'Adult in intensive or respiratory care', 'HF_Lung_V1', 'CC BY 4.0')
    for v in audio: (WEB_DATA / f'atlas_{v}.json').write_text(json.dumps(audio[v], separators=(',', ':'))); print(v, len(audio[v]), 'clips', (WEB_DATA / f'atlas_{v}.json').stat().st_size // 1024, 'KB')
    out['refs'] = REFS; (WEB_DATA / 'atlas.json').write_text(json.dumps(out, ensure_ascii=False, separators=(',', ':'))); print('->', WEB_DATA / 'atlas.json')


if __name__ == '__main__': main()
