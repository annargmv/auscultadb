# The examination of heart and lungs, reviewed step by step

Written by `pipeline/exam_review.py` from the result files on 2026-12-27; do not edit by hand. Shown in both apps (Validation page, Lite: Conclusions).

## Heart

| Step | Who decides | What we know | Limits |
|---|---|---|---|
| Heart rate | measured | Adults: 95 % of rates within −0.7 to 0.8 bpm of the ECG when the beats are regular; 19 % of recordings are withheld. | An irregular rhythm is withheld, not named. |
| Rhythm | by ear | You choose “irregular rhythm”; the next test is an ECG. | No open set of heart sounds with atrial fibrillation confirmed by ECG is used here. |
| First and second sound | measured in part | 94.6 % of first sounds found within 50 ms of the expert's mark. How loud each is at every valve area is on the body map. | A split second sound is not measured. |
| Third and fourth sound | by ear | You choose it; next are an echocardiogram and a natriuretic peptide. | No open dataset labels them. The older rule for a third sound is marked as not validated. |
| Murmur: is there one? | measured | Children: AUC 0.91, 70 % found, 94 % of normal valves unflagged. Adults with diagnosed valve disease: AUC 0.934 (0.881–0.976). | Pure mitral stenosis is often missed (AUC 0.667). In that adult set age alone reaches 0.851; under 30 years the network keeps 0.916. Adults need a flag level per stethoscope: the children's level flagged 11 of 21 healthy adults. |
| Murmur: systole or diastole? | measured in part | Adults with one lesion: 18 of 19 systolic and 7 of 18 diastolic lesions placed right. | In children it is not shown: 14 of 132 purely systolic murmurs would be called diastolic. |
| Murmur: loudness and pitch | measured | Children: grade III or more, AUC 0.912; low pitch, AUC 0.932. | Not tested in adults. The two are nearly one signal: soft murmurs are the low ones. |
| Murmur: harsh or blowing, how long | tested, did not pass | Harsh against blowing: AUC 0.633. All of systole against part of it: AUC 0.653. | Below the level set before the test, so not shown. Judge by ear. |
| Murmur: where is it loudest? | tested, did not pass | The network named the loudest valve area in 30 of 57 children; always naming the commonest one gives 51 %. | Read the place from the body map and your own ear. |
| Which valve is diseased? | research only | 87 adults, one hospital, cross-validated: aortic stenosis 0.831, mitral regurgitation 0.771, mitral stenosis 0.831, aortic regurgitation 0.678 (AUC). | Not in the app: one dataset, no test in another hospital, and a licence that forbids sharing what is built from it. |
| All four places | measured | Of 117 children with a murmur, 12 had it at one place only; the best single place finds 106. | Neck and axilla: no open recordings, so where a murmur is carried to is not covered. |

## Lungs

| Step | Who decides | What we know | Limits |
|---|---|---|---|
| Breathing rate | measured | Adults: 83 % within 3 breaths/min of the experts; 28 % withheld. | Children did not pass (ICC 0.358). |
| Inspiration and expiration | measured in part | Inspiration is found well (F1 0.85). | Expiration is not (F1 0.483), so prolonged expiration and the I:E ratio are not reported. The I:E ratio was removed from the patient page. |
| Breath sounds: quiet or bronchial | by ear | You choose “decreased” or “bronchial”; both have a next test. | Loudness depends on the pressure of the stethoscope and the chest wall; the open data hold too few examples of bronchial breathing to test. |
| Crackles, any kind | tested, did not pass | Children: AUC 0.759 (0.715–0.797), did not pass; adults in intensive care: AUC 0.609 (0.538–0.752), did not pass. | The earlier sound model reaches 0.735 in children; 0.80 was required. In adults of other hospitals the network reached 0.643 and 0.608: crackles in adults are for the ear. |
| Fine crackles | tested, did not pass | Children: AUC 0.741 (0.694–0.782), did not pass. | Not named by the app. Adult recordings do not say fine or coarse at all. |
| Coarse crackles | measured in part | Children: AUC 0.9 (0.822–0.954), reported. | Rare in children. Of the children's recordings flagged for it, 7 % had it: a flag means listen again. |
| Wheeze | measured in part | Children: AUC 0.816 (0.749–0.873), reported; adults in intensive care: AUC 0.644 (0.58–0.818), did not pass. | Of the children's recordings flagged for it, 28 % had it: a flag means listen again. In adults the earlier wheeze measure stays (AUC 0.771 in KAUH adults). |
| Rhonchi | measured in part | Children: AUC 0.961 (0.905–0.992), reported; adults in intensive care: AUC 0.802 (0.753–0.851), reported. | Of the children's recordings flagged for it, 10 % had it: a flag means listen again. In adults the flag finds only 50 of 296. In other hospitals wheeze and rhonchi together reached AUC 0.8 and 0.69; 0.70 was required in both, so it is not confirmed there. |
| Stridor | tested, did not pass | Children: AUC 0.808 (0.678–0.878), did not pass, cross-validated (few cases); adults in intensive care: AUC 0.572 (0.522–0.695), did not pass, cross-validated (few cases). | Only 9 children with a patient number had it, 6 of them in the part it was tested on; 10 were required. Recorded on the chest; no open recordings over the neck, where it is loudest. Stridor can appear under another name: of 31 children's recordings in which the experts marked stridor, 23 are flagged as wheeze or rhonchi. |
| Pleural rub | by ear | You choose it; next is a chest X-ray. | No dataset labels it. The older rule is marked as not validated. |
| All places, side against side | measured | Of 187 children with crackles, 57 had them at one of four places only; the best single place finds 67 %. | No open set recorded the same adults at several places. |

## Corrected in this review

- The older detector's names were wrong: where physicians wrote “fine crackles” and it found crackles, it said “fine” in 11 of 48 places; where they wrote “wheeze”, it said “wheeze” in 8 of 27. It now says “crackles” and “wheeze or rhonchi”; the exact name comes from the physicians or from the tested network.
- Expert labels were shown as CAS and DAS. They now appear in words, with the physicians’ own names.
- The I:E ratio was shown although the start of expiration is not found reliably. It was removed.
- Third heart sound, diastolic murmur, stridor and prolonged expiration from the older rules are now marked as not validated.
- The older detector's name for a continuous sound was “wheeze or rhonchi”, also in children with stridor. It now says “wheeze, rhonchi or stridor”, because it cannot tell them apart.
