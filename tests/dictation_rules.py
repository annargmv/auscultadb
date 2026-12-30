"""Fast check of the speech-to-notes safety rules (pipeline/dictation.py) — no model needed, runs in a second.
  npm run test:dictation
The model may leave a field empty but must never keep a value the clinician did not say; negated findings must not count."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'pipeline'))
from dictation import normalise, verify, affirmed, grade_in, sentence, EVIDENCE

fails = 0
def check(ok, msg):
    global fails
    print(('ok   ' if ok else 'FAIL ') + msg); fails += not ok

t = 'Soft grade two out of six blowing holosystolic murmur at the left sternal border, loudest at the apex. Lungs clear, no crackles.'
G, w = verify(normalise({'murmur': 'Present', 'timing': 'Holosystolic', 'grade': '2/6', 'location': ['left sternal border', 'apex', 'aortic area'],
                         'pitch': 'high', 'quality': 'blowing', 'lungs': 'clear', 'wheeze': 'absent', 'crackles': 'absent', 'heart_rate': 88}), t)
check(G['murmur'] == 'present' and G['timing'] == 'systolic' and G['grade'] == 'II/VI', 'spoken murmur, timing and grade kept and normalised')
check(G['location'] == ['left sternal border', 'mitral area'], 'unspoken location removed, "apex" read as mitral area')
check(G['pitch'] == 'not stated' and G['heart_rate'] is None and G['wheeze'] == 'not stated', 'unspoken pitch, heart rate and wheeze reset')
check(G['crackles'] == 'absent', 'spoken "no crackles" kept as absent')
G, w = verify(normalise({'murmur': 'present', 'timing': 'systolic', 'grade': 'II/VI', 'location': ['mitral area']}), 'No murmur. Normal heart sounds.')
check(G['murmur'] == 'not stated' and G['timing'] == 'not stated' and G['location'] == [], '"no murmur" never becomes "murmur present"')
G, w = verify(normalise({'murmur': 'absent', 'timing': 'systolic'}), 'No murmur heard, but a soft systolic click.')
check(G['murmur'] == 'absent' and G['timing'] == 'not stated', 'an absent murmur carries no timing, grade or location')
check(not affirmed(EVIDENCE[('wheeze', 'present')], 'no wheezes or crackles'), '"no wheezes" is not a wheeze')
check(affirmed(EVIDENCE[('wheeze', 'present')], 'no murmurs; wheezes throughout'), 'a negation in another clause does not cancel a finding')
check(grade_in('three over six') == {'III/VI'} and grade_in('grade II') == {'II/VI'} and grade_in('2/6') == {'II/VI'}, 'grades read from words, digits and Roman numerals')
s = sentence(verify(normalise({'murmur': 'absent', 'lungs': 'clear'}), 'No murmur. Lungs clear.')[0], {'p': 0.8, 'threshold': 0.59, 'flag': True})
check('disagree' in s and 'not a diagnosis' in s, 'clinician vs network disagreement is stated; "not a diagnosis" always present')
sys.exit(1 if fails else 0)
