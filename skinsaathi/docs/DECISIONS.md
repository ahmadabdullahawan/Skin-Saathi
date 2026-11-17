# SkinSaathi: Decision Log

One entry per decision: what we chose, why, what the evidence was, and what we rejected.
Failed experiments are included on purpose. Newest entries go at the bottom.

## D1. Split by group, not by photo
**Chose:** HAM10000 by `lesion_id`; PAD-UFES-20 by `patient_id`. Stratified by diagnosis where possible. Seed 42.
**Why:** The same lesion or patient appears in several near-identical photos. A random split would put one in training and its twin in testing, and the score would look better than the model really is (leakage).
**Evidence:** 26% of HAM10000 lesions (1,956 of 7,470) have more than one photo, up to 6. PAD-UFES-20 has 2,298 photos from 1,373 patients. Automatic tests check that no group appears in two splits.
**Rejected:** Random per-photo split.

## D2. Headline metric is macro F1 and per-class recall, not accuracy
**Chose:** Macro F1 (every class counts equally) plus recall for the cancers.
**Why:** The data is very imbalanced. Always answering "nv" would score 66.9% accuracy on HAM10000 and be useless.
**Evidence:** Imbalance is 58x in HAM10000 and 16x in PAD-UFES-20.

## D3. Train on Kaggle; keep images off this machine
**Chose:** Kaggle GPU mounts the datasets; only metadata and small result files live locally.
**Why:** No local GPU, and the connection is about 300 kB/s. Downloading 5 GB of images was not realistic.

## D4. Use the official PAD-UFES-20 metadata
**Chose:** The `metadata.csv` from the Mendeley zip, replacing the Kaggle-mirror copy.
**Why:** It is the original source. We compared the two: identical except `FALSE` vs `False` casing. The Kaggle copy was deleted.

## D5. Use the Kaggle mirror for PAD images, but prove it is identical
**Chose:** Fingerprint (size + MD5) every official image locally. The Stage 2 job checks every mirror image against that list and exits before training if any is missing or different.
**Why:** The mirror is a third-party upload. The check turns "probably the same" into "proven byte-for-byte the same" and avoided uploading 3.5 GB.
**Evidence:** The check passed for all 2,298 images.
**Rejected:** Uploading the zip. It stays as the fallback: the script accepts any attached copy that passes the check.

## D6. Stage 1 checkpoint: v1 over v2
**Chose:** v1 (PLAN.md settings: LR 1e-3, full inverse-frequency class weights).
**Why:** The two were statistically tied, but v1 caught more of the cancer classes, and this is a screening tool where a miss costs more than a false alarm.
**Evidence (val):** Macro F1 0.721 vs 0.710. BCC recall 0.79 vs 0.74, akiec 0.76 vs 0.67, bkl 0.77 vs 0.66. v2 had better melanoma precision (0.57 vs 0.49) and accuracy (0.835 vs 0.812). Melanoma recall was the same, 0.71.
**Tried in v2:** lower LR, stronger weight decay, label smoothing, softened class weights, stronger augmentation. It stopped early at epoch 12, before the LR schedule decayed.

## D7. Stage 2 settings deviate from PLAN.md
**Chose:** LR 2e-4, 40 epochs, freeze only the first 3 blocks (train from stage 3 onward).
**Why:** The plan's settings (LR 1e-4, 20 epochs, train only the last 3 stages) underfit: training and validation loss were almost equal and the score was still rising at the last epoch.
**Evidence (val macro F1):** 0.553 with the plan's settings, 0.632 after the change.

## D8. Keep the two-stage pipeline, but do not oversell it
**Chose:** Keep Stage 1 in the pipeline and report the control honestly.
**Why:** The pipeline scored highest and was steadier late in training, but the gap is inside the noise.
**Evidence (val macro F1):** 0.632 with Stage 1, 0.610 with ImageNet only (same settings). README wording: "Stage 1 pretraining gave at most a small gain, and our validation set is too small to tell."

## D9. Lock the model at 224 px, no test-time augmentation
**Chose:** `stage2_v2`, 224 px, single view.
**Why:** Both improvement attempts failed.
**Evidence (val):** 320 px: macro F1 0.585, accuracy 0.661 (worse; a possible cause is that Stage 1 learned at 224, not tested). Test-time augmentation over 4 flips: accuracy 0.706 but macro F1 0.624, calibration error 0.077 vs 0.056, no gain on BCC/SCC/MEL recall, 4x slower.
**Rule adopted:** Stop tuning against the validation set. Repeated tuning fits noise in 245 photos.

## D10. Calibrate with temperature scaling
**Chose:** One temperature, T = 1.6375, fitted on the PAD validation split. Saved in `model/checkpoints/stage2_v2/temperature.json`.
**Why:** The model was overconfident: mean confidence 0.79 but accuracy 0.69. The abstention rule only works if the confidence number is honest. Scaling never changes which class is picked.
**Evidence:** ECE 0.150 to 0.053 (0.056 when tested on held-out folds).

## D11. Abstention threshold 0.75
**Chose:** `CONFIDENCE_THRESHOLD=0.75`, applied to calibrated confidence.
**Why:** PLAN.md names no target accuracy, so the rule was: the lowest threshold with zero cancers called benign on validation (0.72), plus a margin because that cutoff rests on one photo.
**Evidence (val):** At 0.75 the app answers 33% of photos, 88.9% of those are right, 0 cancers called benign. At 0.70 it answers 42% at 84% accuracy with 1 cancer called benign.
**Rejected:** 0.70 (one cancer called benign); 0.80 and up (accuracy barely moves, coverage drops).

## D12. Test set scored once
**Chose:** `evaluate.py test` refuses to run a second time; `get_logits` refuses the test split for everything else.
**Result (test, 219 photos, 137 patients):** Macro F1 0.631 (95% interval 0.50 to 0.71; val was 0.632). Accuracy 0.699. App answers 45% of photos and is right 81.8% of the time (73% to 91%). ECE 0.130 to 0.045. Without abstention 5 cancers or precancers were called benign; with it, 1.
**Honest reading:** The model held up on unseen data and calibration carried over. Answering accuracy was lower than the 88.9% seen on validation, so that figure was optimistic. SCC recall is 0.31.
**Intervals:** From resampling patients, not photos, because one patient's photos are not independent.

## D13. Deferred: metadata as model input, and SCC resampling
**Chose:** Do neither now.
**Why:** Metadata fusion conflicts with the design where the rule engine owns urgency, has 35% missing fields, and includes a `biopsed` column that leaks the label (every BCC, SCC and MEL is biopsied). SCC resampling is unlikely to give a measurable gain on 17 validation photos.

## D14. Behaviour decisions made in conversation (not in PLAN.md)
**Chose:** On ABSTAIN, show a fixed "see a doctor" message with no RAG explanation. Only the four red flags drive urgency; other questionnaire answers are context only.
**Why:** PLAN.md is silent on both. Revisit if the user wants either changed.

## D15. Never commit weights, datasets, or secrets
**Chose:** Model weights, datasets and `.env` files stay out of Git.
**Incident:** The ignore rule only covered `model/checkpoints/*.pt`, and moving files into per-run subfolders exposed six 16 MB weight files just before a commit. Caught in review; the rule is now `model/checkpoints/**/*.pt` and verified. Nothing was committed.

## D16. Rule engine: four flags, capped adjustment, never below baseline
**Chose:** `backend/services/rules.py`. Baseline urgency from the predicted class alone (mel 3; scc, bcc, ack 2; nev, sek 0; abstain 2, per D14). One red flag adds 1, two or more add 2, capped at level 3. Only the four flags named in PLAN.md section 5 (recent change, bleeding or not healing, rapid growth, cancer history) move the level; other questionnaire answers are context only, confirming D14.
**Why:** PLAN.md requires history can only raise urgency, and mel/bcc/scc/ack can never reach level 0, at any confidence. A fixed cap and a monotone adjustment are the simplest rule that provably satisfies both, and plain code (no learned model) keeps every output traceable to a rule.
**Evidence:** 36 tests in `backend/tests/test_rules.py`, including an exhaustive check over all 16 red-flag combinations for every class: no combination lowers urgency below baseline, adding a flag to an existing set never lowers the level, and mel/bcc/scc/ack never come out at level 0. All pass.

## D17. Questionnaire content drives its own answer schema; Urdu deferred
**Chose:** `backend/content/questionnaire_en.json` is the single source of truth for question IDs and text. `backend/services/questionnaire.py` builds a pydantic model from that file at import time (one required field per question), instead of hand-writing a schema that duplicates the field names. English only for now; Urdu translation and the language toggle are parked until the English content is settled.
**Why:** PLAN.md section 5 lists 7 questions, 4 of which are the rule engine's red flags; 3 are context only (itch/pain, duration, age group, sun exposure — the plan folds the last two into one line, split here for clarity). Deriving the schema from the content file, rather than writing both by hand, means a question can't be added to one and forgotten in the other.
**Evidence:** 8 tests in `backend/tests/test_questionnaire.py`, including one that asserts the content file's `red_flag: true` questions equal `rules.RED_FLAGS` exactly, and one that feeds a built answers model straight into `compute_urgency`. All pass.
**Deferred:** Urdu content and RTL toggle (user's call, to be done later).
