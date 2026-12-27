# AuscultaDB

Respiratory and cardiac sound database and analysis platform built on open, real recordings:
- **SPRSound** — 191 browsable children, 6,567 recordings analysed;
- **KAUH** — 112 adolescents and adults, 12–90 y;
- **CirCor DigiScope** — 120 browsable paediatric heart-sound patients, all 941 used to validate the cardiac detectors;
- **Chronic bronchitis / emphysema** (Mendeley 9hdrddjpny) — 234 recordings on the same stethoscope as KAUH, for a device-matched disease comparison (Discoveries only).

What it does:
- patient and doctor pages;
- a chest map to listen by site (or by stethoscope filter mode), and a heart map to listen by valve;
- anomaly findings with type and location;
- a live player with a cycle-aligned "ghost" of the baseline;
- a breathing-flow graph with apnea/hypopnea and AHI (AASM rules);
- a Discoveries page of cohort analyses, including a held-out validation of the murmur detector against expert annotations.
- a biological-age test (Discoveries 16): can auscultation support an "age gap" longevity marker, as ECG can? Held-out
  result: breath sounds carry essentially no age signal; heart rate tracks age band; heart rate for age does not predict
  CirCor's clinical outcome. No open auscultation set has survival data, so longevity itself is not measured.
  Rebuild with `npm run build:age`. References: Lima et al., Nat Commun 2021 (PMID 34433816); Zhang et al., CMAJ 2016
  (PMID 26598376).
- a **Validation** page written for clinicians: one STARD-style report per detector (clinical question, intended use,
  who was tested, reference standard, exact rule, sensitivity / specificity / PPV / NPV / likelihood ratios with 95 % CIs,
  subgroups, bedside meaning, limits, and whether the test data were independent of tuning), plus two research
  machine-learning models trained on one patient split and scored on another, with a subgroup fairness audit.
  Statistics come from **Seismometer** (Epic Systems, open source, BSD-3-Clause, https://github.com/epic-open-source/seismometer).
  Rebuild with `npm run build:validation`.
- an **Analyze a recording** page: upload one breath- or heart-sound recording; the browser runs the platform's own
  analysis, then trained models report which labelled pattern it resembles (murmur at this valve; breath-sound type),
  each with its held-out accuracy, calibration and robustness to compressed audio. **It does not diagnose.** Models
  that fail a held-out gate are marked as failed — today both "which disease" models (children's
  pneumonia / bronchitis / asthma / healthy, and adults' healthy / asthma / heart failure) fail it. By the owner's
  choice they still run, as **experimental**: every output is shown with its failed held-out numbers beside it. The file never
  leaves the browser. Rebuild with `npm run build:models`.
- **Model and longevity update:** the murmur model gained richer systole-vs-diastole measurements (held-out AUC
  0.804 → 0.825, a small, borderline gain on the same patients). Heart-rate variability from heart sounds was checked against the
  CirCor experts' hand-marked beats with a pre-set rule (ICC ≥ 0.75, |bias| ≤ 10 ms). The original beat finder
  **failed** (ICC 0.52). A learned beat finder, trained on the experts' segmentation of other patients, **passed** on
  349 held-out patients (ICC 0.85, bias −1.7 ms; 95 % of expert S1 sounds found within 50 ms), so RMSSD is shown for
  children and adolescents. Infants did not pass (ICC 0.30) and get no number. Sleep apnea severity is listed as a mortality-linked marker (Punjabi et al., PLoS Med 2009) with the acoustic
  AHI's measured limits. Rebuild with `npm run build:hrv` then `npm run build:models` (CirCor raw from PhysioNet, ODC-By).
- a **Home** page that tells the project in 30 seconds — live numbers, four clinical questions and a
  "What you can trust today" table — plus **hover tooltips** on every clinical and statistical term (one glossary,
  also browsable on the **Glossary** page), and one-click **held-out examples** on the Analyze page.
- a **Longevity** page: the markers with a published mortality link that sound could carry, how reliably this platform
  measures each one, and the biological-age test. It states plainly that nothing here estimates longevity.
- an apnea / AHI validation on real nights (Discoveries 12): the page's own flow scoring run unchanged on a pilot of
  **PSG-Audio** (Korompili et al., *Scientific Data* 2021, doi 10.1038/s41597-021-00977-w; data doi 10.11922/sciencedb.00345,
  **CC BY 4.0**), overnight polysomnograms with synchronised tracheal and ambient microphones from Sismanoglio – Amalia Fleming
  General Hospital, Athens. Read from the public Hugging Face mirror `dust-systems/psg-audio`. Rebuild with `npm run build:apnea`
  (downloads ~0.7 GB per patient-hour, keeps only the two microphones at 8 kHz in `raw/psg_audio/`). **No PSG-Audio audio is
  published** — overnight bedroom audio can contain speech; only the statistics reach `web/`.
- a **murmur spectrogram network** (PyTorch) that replaced the feature-based murmur model: held-out AUC 0.91 vs 0.825
  on the same 349 CirCor children (difference +0.086, 95 % CI 0.048 to 0.129); the weights run in the browser.
  Rebuild with `npm run build:cnn` (`pip install torch`).
- a **Batch analysis** page: many recordings analysed at once in the browser; with a labels CSV it measures each validated
  model on your own recordings (sensitivity, specificity, PPV/NPV, likelihood ratios, AUC with 95 % CIs, per patient when
  IDs are given) and writes each number out in words, including the post-test probability for a chosen pre-test estimate.
- models trained on **ICBHI 2017** (Rocha et al., *Physiol Meas* 2019): a breath-cycle sound model (normal / crackles /
  wheezes / both) and illness-pattern models inside each age group, run on the Analyze page with a plain-language
  explanation and a copyable clinical summary. Illness models run only if they pass the same gate as the other models,
  including beating age alone and stethoscope alone. ICBHI is licensed for research: **no ICBHI audio is published**.
  Rebuild with `npm run build:icbhi` (needs `raw/icbhi`, e.g. a clone of `github.com/aashnajoshi/Respiratory_Sound_Dataset`).

*Decision support for research and teaching — not a diagnosis.*

New to the code? Start with [`ONBOARDING.md`](ONBOARDING.md).

**AuscultaDB Lite** (`lite/`, `npm run build:lite`): the app with only the validated measurements, a batch of 10 recordings
with each finding beside its validation, a longevity page and conclusions. **Your patients** takes one recording or a folder and gives a work
list in the order the patients need attention; the clinician listens and confirms, and sees the next test and what that finding meant for
survival in 7,923 US adults followed for up to 31 years (NHANES III). Files stay in the browser.

**Lean clinical brief** (`lean/`, built by `python3 pipeline/lean_build.py`): a one-page version for clinicians with only the
skills that held up, 10 example recordings each shown with its own validation, and adult external tests on PhysioNet/CinC
2016 (ODC-By 1.0, Liu et al. 2016), EPHNOGRAM (ODC-By 1.0, Kazemnejad et al., PhysioNet) and RespiratoryDatabase@TR
(CC BY 4.0, Altan et al., Mendeley 10.17632/p9z4h98s6j.2).

## Quick start
```bash
npm install
npx playwright install chromium   # for tests and the precompute step
npm run serve                     # open http://localhost:8000
npm test                          # end-to-end check; screenshots in tests/out/
npm run test:ahi                  # apnea/AHI scoring on synthetic audio (sensitivity + specificity)
npm run test:corsa                # CORSA crackle calibration (known IDW in, measured IDW out)
```
`web/` is prebuilt, so the site runs straight away without downloading any dataset.

## Getting the data (only needed to rebuild)
| Dataset | How to get it | Put it in |
|---|---|---|
| SPRSound | `npm run fetch:sprsound` (git clone, ~1.2 GB) | `raw/sprsound/` |
| KAUH | Download "Audio Files.zip" and "Data_annotation.xlsx" from https://data.mendeley.com/datasets/jwyy9np4gv/3 | `raw/kauh/` |
| CirCor | `pip install physionet && npm run fetch:circor` (ODC-By) | `raw/circor/` |
| BMD-HS | `git clone https://github.com/sani002/BMD-HS-Dataset` (CC BY-NC-ND 4.0: analysis only), then `npm run build:sounds` | `raw/bmdhs/` |
| HF_Lung_V1 | `git clone https://gitlab.com/techsupportHF/HF_Lung_V1` (CC BY 4.0), then `npm run build:breath` | `raw/hf_lung/` |
| NHANES III | Download the examination and adult household files (.dat, .sas) from https://wwwn.cdc.gov/nchs/nhanes/nhanes3/ and the 2019 NHANES III public-use mortality file from https://ftp.cdc.gov/pub/Health_Statistics/NCHS/datalinkage/linked_mortality/ (public domain; names and sha256 in `meta/nhanes3_files.json`), then `npm run build:nhanes3` | `raw/nhanes3/` |
| BodyParts3D (3D body) | `npm run build:body3d` downloads the parts it needs (CC BY-SA 2.1 Japan) | `raw/bodyparts3d/` |
| CB / emphysema | Download both zips from https://data.mendeley.com/datasets/9hdrddjpny/1 (CC BY 4.0) and unzip | `raw/cbemph/` |

Then:
```bash
python3 -m venv .venv && . .venv/bin/activate   # Debian's system pip cannot build lifelines' dependency
pip install -r requirements.txt   # ffmpeg on PATH, or the imageio-ffmpeg wheel it installs
npm run build                     # index → KAUH prep → MP3 → precompute → merge → discoveries
```
`npm run build:features` recomputes the per-recording features behind Discoveries. It is slow (every SPRSound recording); the results are already in `meta/features/`.

### Adding just CirCor
A full `npm run build` re-precomputes every dataset and needs all of `raw/`. To add the heart sounds
on their own, once `raw/circor/` is in place:
```bash
python3 pipeline/circor_prep.py          # cohort + validation index
node pipeline/circor_validate.js         # score the cardiac detectors on all 941 patients (~45 min)
python3 pipeline/encode_audio.py         # playback MP3s (needs ffmpeg)
node pipeline/precompute.js circor       # run the page's analysis on the original WAVs
python3 pipeline/merge.py --add circor   # append to web/data, leaving the other datasets alone
```

## Licences and citations
- **Code:** yours to licence.
- **SPRSound** — CC BY 4.0. Q. Zhang et al., "SPRSound: Open-Source SJTU Paediatric Respiratory Sound Database," *IEEE TBioCAS* 16(5):867–881, 2022. https://github.com/SJTU-YONGFU-RESEARCH-GRP/SPRSound
- **KAUH** — CC BY 4.0. M. Fraiwan, L. Fraiwan, B. Khassawneh, A. Ibnian, "A dataset of lung sounds recorded from the chest wall using an electronic stethoscope," *Data in Brief* 35:106913, 2021. https://data.mendeley.com/datasets/jwyy9np4gv/3
- **Chronic bronchitis / emphysema** — CC BY 4.0. M. Fraiwan, N. S. Haider, B. Khassawneh, "Respiratory Sound Dataset of Chronic Bronchitis and Emphysema Patients," *Mendeley Data* v1, 2026. doi:10.17632/9hdrddjpny.1
- **CirCor DigiScope** — ODC-By 1.0 (Open Data Commons Attribution). J. Oliveira et al., "The CirCor DigiScope Dataset: From Murmur Detection to Murmur Classification," *IEEE J. Biomed. Health Inform.* 26(6):2524–2535, 2022. https://physionet.org/content/circor-heart-sound/1.0.3/
- **ICBHI 2017 Respiratory Sound Database** — research use (ICBHI challenge); analysed only, audio not published. B. M. Rocha et al., "An open access database for the evaluation of respiratory sound classification algorithms," *Physiological Measurement* 40:035001, 2019. doi:10.1088/1361-6579/ab03ea
- **PSG-Audio** — CC BY 4.0; analysed only, audio not published (see above).
- **NHANES and NCHS Linked Mortality Files** — public domain (US government work). National Center for Health Statistics, National Health and Nutrition Examination Survey 1999–2012 and NHANES Public-use Linked Mortality Files (follow-up through 31 Dec 2019). https://wwwn.cdc.gov/nchs/nhanes/ · https://www.cdc.gov/nchs/data-linkage/mortality-public.htm. Used for the lite app's Longevity model (`pipeline/nhanes_prep.py`, `pipeline/longevity_train.py`).
- **NHANES III (1988–94) with linked mortality to 2019** — public domain. National Center for Health Statistics. Physician's auscultation, spirometry and survival (`pipeline/nhanes3_auscult.py`). https://wwwn.cdc.gov/nchs/nhanes/nhanes3/
- **BMD-HS** — CC BY-NC-ND 4.0. Ali et al., *Comput Methods Programs Biomed Update*, 2026, doi:10.1016/j.cmpbup.2026.100237. Tests the murmur network in adults; no audio and no model built from it is published.
- **HF_Lung_V1** — CC BY 4.0. F.-S. Hsu et al., "Benchmarking of eight recurrent neural network variants for breath phase and adventitious sound detection on a self-developed open-access lung sound database—HF_Lung_V1," *PLoS One* 16:e0254134, 2021. doi:10.1371/journal.pone.0254134. Trains the breath and lung-sound networks; example recordings are played on the body map.
- **CODE-15 %** — CC BY 4.0. Ribeiro et al., *CODE-15%: a large scale annotated dataset of 12-lead ECGs*, Zenodo, doi 10.5281/zenodo.4916206. Only each patient's heart rate, age, sex and follow-up are used (`meta/code15_hr.csv.gz`); read from a copy on the Hugging Face Hub (`dronefreak/CODE-15`) because Zenodo is not reachable from the build machine, and checked against the dataset's own ECG labels (`meta/code15_quality.json`).
- **PhysioNet/CinC 2016, EPHNOGRAM** — ODC-By 1.0; **RespiratoryDatabase@TR** — CC BY 4.0 (see CLAUDE.md, adult external tests).
- **BodyParts3D** (3D body on the chest maps and the body map, both apps) — BodyParts3D, © The Database Center for Life Science, CC BY-SA 2.1 Japan. N. Mitsuhashi et al., *Nucleic Acids Res* 37:D782–5, 2009, doi:10.1093/nar/gkn613. `web/data/body3d.json` is a cut and reduced copy under the same licence.
- **Libraries** (loaded from CDN, pinned): wavesurfer.js 7.12.12 (BSD-3-Clause), Meyda 5.6.3 (MIT), Chart.js 4.6.1 (MIT), three.js 0.187.0 (MIT).

`web/audio` and `web/data` contain derived copies of the CC BY and ODC-By recordings and labels. Keep the attribution when you share the site.

Daily retraining of the disease and longevity models: `python3 pipeline/daily_train.py` (see `docs/DISEASE_GAPS.md` for why disease prediction fails on today's open data).

See `CLAUDE.md` for the architecture and the code map, and `OPEN_WORK.md` for what is not done yet and how to finish it.
