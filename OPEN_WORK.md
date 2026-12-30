# Open work — what is not done, what is missing, and how to do it

Last updated 2026-12-27. Every item: **status**, **what is missing**, **steps to apply it**. Items are ordered by how soon
they can start. Rules from `CLAUDE.md` apply to all of them: real public data only, licence checked first, fit on one set
and report on another, and nothing is shown on the pages unless it passes its gate.

---

## A. Ready to start as soon as one thing is provided

### 1. Google HeAR embeddings for breath sounds (CLAUDE.md task 3, Discoveries 9) — **done 2026-11-19**
- `pipeline/hear_embed.py` (ICBHI: one 2-s window per expert cycle; CirCor: up to four 2-s windows per valve recording,
  16 kHz; ~50 min each on CPU) → `build/hear/*.npz` (also on the remote store) → `pipeline/hear_probe.py` (linear probe,
  rules fixed beforehand) → `meta/hear_probe.json`, `discover.json['hear']`.
- **Result (2026-11-19, same frozen held-out patients):** ICBHI crackles AUC 0.618 vs current cycle model
  0.611 (Δ +0.006, CI -0.034 to 0.053: no clear difference); **wheezes 0.737 vs 0.68
  (Δ +0.057, CI 0.006 to 0.117: better)**; CirCor murmur 0.814 vs the murmur network 0.91 (Δ -0.096:
  worse) and vs the feature model 0.825 (no clear difference). The embedding names the ICBHI device in
  89 % of held-out cycles (commonest 67 %), but within one device the wheeze AUC holds. Discoveries 9 and
  report `hear` on Validation. Every probe chose C = 0.01 (edge of the fixed grid; not widened afterwards).
- **Still open:** HeAR cannot run in the page (303 M parameters). To use the wheeze gain: distil it into a small network
  that runs in the browser and validate that network on the same held-out patients (replacement rule as for the CNNs);
  SPRSound / KAUH comparison needs their audio back (`raw/sprsound` re-clone; KAUH from Mendeley) — push them to the remote.

### 2. MedGemma to draft the written report (CLAUDE.md task 4) — **tested; replaced by a fixed template (2026-11-19)**
- **Done:** `pipeline/medgemma_draft.py` runs `google/medgemma-4b-it` offline (CPU, bf16, ~1 min per draft) on the page's own
  structured findings — never the audio, the expert label or the diagnosis. Checks per draft: every number appears in the
  input; it says "not a diagnosis"; no diagnosis named; no phrasing that implies a clinician listened; **every finding named
  in a sentence exists at every site that sentence names**. Results in `meta/medgemma_drafts.json`
  (`--recheck` re-scores stored drafts).
- **Result (12 drafts, 4 each SPRSound / KAUH / CirCor):** all numbers traceable, but **3 of 12 put a finding at the wrong
  site or contradict themselves**, and 1 more lists rates without saying which filter mode they come from (found by
  reading, not by the check). The first run, before heart recordings were limited to cardiac findings, had 5 of 12 wrong.
- **Decision (owner, 2026-11-19): use a fixed template instead.** The patient page has a **Written summary** card
  (`writtenSummary(p)`): every site's precomputed findings in fixed sentences, stored values copied unrounded, heart
  recordings report cardiac findings only, ends with "not a diagnosis" and a pointer to the Validation page. Scored with
  the same checks on the same 12 patients (`node pipeline/summary_export.js && python3 pipeline/medgemma_draft.py --template`):
  **template 12 / 12 pass, MedGemma 9 / 12** (3 misattributions). MedGemma drafts stay off the pages.

### 3. Remove or approve network hosts added during research — **done 2026-11-18**
- Removed `pubs.aip.org`, `bigr.nl`, `www.longevity-ai.com`, `longevity-ai.com`; added `cdn-lfs-us-1.hf.co` and
  `cas-server.xethub.hf.co` (Hugging Face uploads for the remote data store). `download.pytorch.org` still not approved —
  PyPI torch works.

### Remote data store — **done 2026-11-18**
- `pipeline/remote.py` keeps `raw/` and the expensive `build/` folders on a private Hugging Face dataset repository
  (9.7 GB, 13,307 files, sha256 manifest). Large downloads in items 4–7 no longer depend on this machine's disk: push what
  you fetch, `free` it locally, `pull` it when needed. See CLAUDE.md "Remote data store".

---

## B. Needs data that is not on this machine

### 4. Apnea flow proxy: noise-floor correction (CLAUDE.md task 5, Discoveries 12)
- **Status:** measured problem (misses 55 % of scored events, under-counts AHI by 26/h; detection tracks the noise
  headroom). Fix not written.
- **Missing:** new PSG-Audio patients — one set to fit the correction, a second to report on (the 10 pilot patients are
  already used for the reported numbers). Disk: the HF mirror's EDF files are ~0.7 GB per patient-hour before
  decimation; ~8 GB free now.
- **To apply:** make room with `python3 pipeline/remote.py free build/cnn build/icbhi_cnn` (stored on the private remote,
  restored with `pull`); download 10 + 10 new
  patients a few at a time with `pipeline/psg_audio_prep.py`, keeping only the 8-kHz microphones; add the floor
  subtraction as an *additive* option in `computeFlow` (low percentile of band RMS); fit on set A, report on set B with
  `psg_audio_validate.js` / `psg_audio_discover.py`; keep `npm run test:ahi` passing.
- **Also possible:** PSG-Audio's flow channel gives a true overnight breathing rate to test the candidate breathing-rate
  estimator (item 8). The pilot prep kept only the two 8-kHz microphones, so the flow (and the `.rml` breath timing) must be
  downloaded again from the HF mirror for the same 10 patients; `raw/psg_audio` itself is on the remote (`pull raw/psg_audio`).

### 5. Healthy sleepers and children for apnea specificity (CLAUDE.md task 7)
- **Status:** blocked — no open dataset found with breath sound recorded alongside a scored sleep study in healthy adults
  or children (PSG-Audio is ~89 % severe OSA, adults only).
- **Missing:** a dataset. Search PhysioNet / NSRR for sets with a tracheal or ambient microphone channel (NSRR sets need a
  data-use agreement — licence check first).

### 6. Make all 860 SPRSound children browsable (CLAUDE.md task 6)
- **Status:** 191 browsable. Blocked by two things.
- **Missing:** (a) the SPRSound audio (`raw/sprsound`, 1.2 GB GitHub clone, deleted earlier); (b) room on the claude.ai
  artifact — it holds at most 511 files and the site has 477; one audio file per patient would add ~670.
- **To apply:** change the audio layout from one bundle per patient to multi-patient bundles (e.g. 10 patients per file;
  `fetchAudioBytes` and `merge.py write_patients`); `npm run fetch:sprsound`; write `pipeline/select_cohort.py` (same schema
  as `meta/cohort_spr.json`); `node pipeline/precompute.js` for the new children (hours); `merge.py`; republish.

### 7. Better crackle detection (CLAUDE.md task 2)
- **Status:** weak everywhere — shipped rule finds 9 % of ICBHI crackle cycles; ICBHI cycle model AUC 0.61; the PyTorch
  lung network (2026-11-18) did not improve crackles (0.606).
- **Missing:** more and better-labelled crackle data. SPRSound has event-level crackle timings (CC BY) but its audio is not
  on disk; HF_Lung_V1 (CC BY 4.0) is now used for the breath network; its crackle output did not beat the current model on ICBHI.
- **To apply:** re-clone SPRSound (item 6 step); train the spectrogram network on SPRSound events + ICBHI cycles with the
  existing frozen held-out patients; replace the cycle model only if the ΔAUC CI is above 0 (same rule as now).

### 8. Breathing-rate estimator (clinical audit item 3) — **adults done 2026-12-27** (breath network, `breath_rate` report); children and the stored rates are open
- **Status:** measured, not fixed. Shipped MAE 5.7/min vs ICBHI experts; a candidate (envelope autocorrelation) reached 4.9
  but the gain's CI included 0, so it was not adopted. It looks much better in children (3.7 vs 8.4/min, 32 recordings).
- **Missing:** a second labelled set to confirm the candidate.
- **To apply:** score the frozen candidate (`pipeline/rr_validate.py`) on PSG-Audio flow-derived breathing rate (item 4) or
  on more child recordings; adopt only if confirmed there. `scoreFlow` relies on the rate, so rerun `npm run test:ahi`.

### 9. Lung illness models (all failed their gate)
- **Status:** SPRSound/KAUH pattern models run as "experimental" by the owner's choice; ICBHI illness models are off.
  Diagnosis is confounded with age and stethoscope in every set here.
- **Missing:** diagnosed recordings with ages and devices balanced across diagnoses, ideally several hundred per class.
- **To apply:** add such a dataset (licence first), retrain with the same gate (beat age-only and stethoscope-only).
  Do not lower the gate.

- **Update 2026-11-23:** all lung databases pooled per population (`pipeline/disease_train.py`, retrained daily) — fails in
  children (0.63) and adults (database-only beats it). What would fix it: `docs/DISEASE_GAPS.md`.

### 10. Heart sounds in adults; S3 — **tested 2026-11-21 (CinC 2016, EPHNOGRAM)**
- Murmur network on adults: AUC 0.531–1.0 by database; the pre-set transfer rule failed (set a). The flag level does not carry
  over between stethoscopes. **Tried 2026-12-26:** a network trained on the adult databases too was no better (mean AUC 0.705 vs 0.711, not
  adopted); a flag level set from 20 normal recordings keeps 91–92 % of normal hearts unflagged but flags only 18–38 % of abnormal ones.
  **Missing:** adult recordings with murmur labels (not disease labels), several stethoscopes, and healthy adults of the same age as
  the patients. The six CinC sets are now used up for training decisions; a new test set is needed for the next attempt.
- Adult heart rate — **solved 2026-12-26** with a quality check (ICC 0.993; 19 % of recordings withheld). Irregular rhythms are withheld, not measured.
  HRV still fails against the ECG in adults (0.64 and 0.734). **To apply:** a beat finder trained on adult beats, tested on a new set.
- S3: still no labelled set.
- **Update 2026-12-27 (BMD-HS):** murmur network 0.934 for valve disease against healthy adults, but all healthy adults are 20–29 y; pure mitral stenosis is missed.

### 10b. Lung sounds that did not pass: fine crackles, crackles in adults, wheeze in adults, stridor
- **Status 2026-12-27:** tested with one fixed recipe (`pipeline/train_sounds.py`), below the pre-set level; the pages leave them to the listener.
- **Missing:** new patients to test on (the held-out children and days are used), adult recordings that separate fine from coarse crackles, stridor recorded over the neck,
  labelled pleural rub and bronchial breathing, third and fourth heart sounds.
- **To apply:** choose a better recipe by cross-validation inside the training part only (sampling rate above 8 kHz where the source has it: fine crackles lose their sharp edge at 8 kHz),
  then test once on a new set. Also needed: a flag level with fewer false alarms for rare sounds, because 9 in 10 flags for rhonchi or coarse crackles are wrong.

### 11. Longevity as an outcome
- **Status:** the platform reports markers and references only; no risk score or biological age (no follow-up in any
  open auscultation dataset; no adult acoustic age signal in KAUH or ICBHI).
- **Missing:** recordings linked to years of follow-up (deaths, cardiovascular events).
- **To apply:** only with such a cohort (likely a research collaboration and ethics approval); pre-register the analysis.

- **Update 2026-11-23:** a survival model on NHANES (public domain) links the two findings a recording gives — resting heart
  rate and wheeze — to 5-year mortality (lite Longevity page). It is population evidence, not a test of sound-derived values;
  recordings with follow-up are still missing.
- **Update 2026-12-26:** the heart-rate part replicates in 134,528 Brazilian adults (CODE-15 %). Recordings with follow-up are still missing.

### 11b. Audio language models from Hugging Face — **Gemma 4 and MedGemma 2 tested: both at chance (2026-12-27)**
- Gemma 4 E4B zero-shot on 120 held-out CirCor patients: AUC 0.551, not above chance (network 0.849). MedGemma 2 4B on the
  same recordings: AUC 0.493 (0.389–0.597), also chance.
- The remaining route is fine-tuning its audio encoder on CirCor training patients — a
  development study with the same held-out patients and the network as the bar to beat.

### 11c. Speech-to-notes (clinician's spoken auscultation note) — **built; passed with Gemma 4 and MedGemma 2 (2026-12-27)**
- `pipeline/dictation.py` + word-by-word check; synthetic-voice test passed with Gemma 4 (40/40 murmur, 0 of 272
  fields wrong) and MedGemma 2 (40/40, 0 of 273). Without the check MedGemma 2 filled 6 wrong fields.
- **Missing:** real dictations — e.g. clinicians at one site reading out what they hear, with consent, recorded beside the
  stethoscope recording; then the same pre-set rule. In the pages it needs a server
  (the model is 16 GB) — the optional API path of the serverless design.

### 12. Breath sounds across the lifespan (Discoveries 10, CLAUDE.md task 8)
- **Status:** replaced by the ICBHI age-clock replication (no adult age signal). A true curve needs healthy people of all
  ages on one stethoscope — ICBHI's healthy patients are all children.
- **Missing:** healthy adults recorded on the same device as healthy children.

---

### Lean clinical brief — **done 2026-11-21**
- `lean/` + `pipeline/lean_build.py` + `npm run test:lean`; see CLAUDE.md. Rebuild after any validation result changes.

---

## C. Engineering work, no blocker — just time

### 13. Dark mode
- **Status:** not started. **Missing:** colour tokens — the page has ~310 hard-coded colours (`#fff` ×31, chart colours,
  chips, canvas drawing in JS).
- **To apply:** move every colour to CSS variables on `:root`, add `@media (prefers-color-scheme: dark)` values, re-check
  contrast (WCAG 4.5:1) and Chart.js / canvas colours in both themes, add an e2e screenshot in dark mode. A day of careful
  work; do it as its own change so a contrast regression is easy to find.

### 14. Remaining accessibility warnings (axe) — **done 2026-11-18**
- wavesurfer scroll areas get `tabindex=0`, `role=region` and a name after each waveform loads (`wsA11y`); empty `<th>`
  cells carry visually hidden labels (`.sr-only`); the tooltip box is mounted in an `<aside aria-label="Term definitions">`
  outside `#view`, so it sits in a landmark and survives re-renders.

### 15. First-load size
- `index.json` is ~690 KB because it lists every site of every patient. Split it into a small list summary and per-patient
  site details loaded with the shard; keep `version` as the cache key.

### 16. Breathing phase detection (Pal & Barney 2024)
- Could be implemented, but no dataset here has inspiration/expiration timings to validate it. Needs phase-annotated
  recordings first.

### 17. Continuous integration — **done**
- `.github/workflows/test.yml` ran green on the pull request and on the merge to `main` (2026-11-18, runs 1 and 2).
- 2026-12-26: the workflow now runs every suite (full app, lite, brief, apnea, CORSA, data rules, dictation rules), one job each. Not yet
  run on GitHub.
