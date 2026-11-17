# Changelog

All notable changes to SkinSaathi. Format follows [Keep a Changelog](https://keepachangelog.com/).
Dates are when the work was done. For the reasoning see [docs/DECISIONS.md](docs/DECISIONS.md).

## [Unreleased]

### Added
- Project board, decision log and this changelog (`docs/BOARD.md`, `docs/DECISIONS.md`, `CHANGELOG.md`; commit 92c1245).
- `backend/services/rules.py`: the urgency rule engine (model class + questionnaire red flags -> urgency level 0-3), plus `backend/tests/test_rules.py` (36 tests, exhaustive over all red-flag combinations) and `backend/pytest.ini`. See D16.
- Questionnaire content, English only for now (Urdu deferred): `backend/content/questionnaire_en.json` (8 questions from PLAN.md section 5) and `backend/services/questionnaire.py`, which derives a pydantic answers model from that content file and extracts the rule engine's red flags from it. `backend/tests/test_questionnaire.py` (8 tests) checks the content's red-flag questions match `rules.RED_FLAGS` exactly, so content and rule engine cannot silently drift apart. See D17.

### Changed
- Pushed the model phase to GitHub. The remote already had a web-created root `README.md` (b590765); merged it in (12ea9ae) with no conflicts.

## 2026-09-21: Model phase (commits b59dae8, 96761ff, 5e53d25)

### Added
- PAD-UFES-20 split by `patient_id` (1,834 / 245 / 219 photos) with leakage tests; 11 tests pass.
- `make_pad_manifest.py`: size and MD5 fingerprint of all 2,298 official PAD images.
- `eda.py`: class balance, missing values, label-quality and warning-sign summaries for both datasets.
- Kaggle training: `train_stage1.py` (HAM10000, 7 classes), `stage2/train_stage2.py` (PAD-UFES-20, 6 classes, image check before training), plus control and 320 px variants.
- `calibrate.py`: temperature scaling, ECE, reliability diagram, optional test-time augmentation.
- `threshold.py`: coverage vs accuracy sweep for the abstention threshold.
- `evaluate.py`: final evaluation with patient-level bootstrap intervals; refuses to score the test split twice.
- Run results kept under `model/checkpoints/<run>/` and `model/results/stage2_v2/`.

### Changed
- `CONFIDENCE_THRESHOLD` in `backend/.env.example`: 0.70 to **0.75**, with the reasoning in the comment.
- Stage 2 settings moved away from PLAN.md (LR 2e-4, 40 epochs, unfreeze from stage 3) after the first run underfit. See D7.
- `calibrate.py` and `threshold.py` take `SKIN_RUN` and `SKIN_TTA` environment variables; outputs go to `model/results/<run>/`.
- PAD-UFES-20 metadata: the official Mendeley file replaced the Kaggle-mirror copy (same content).

### Fixed
- `.gitignore` did not cover model weights in checkpoint subfolders (`model/checkpoints/*.pt` became `model/checkpoints/**/*.pt`). Caught before commit.

### Results
- Stage 1 (val): macro F1 0.721, accuracy 0.812.
- Stage 2 (val): macro F1 0.632 (locked model). Without Stage 1: 0.610.
- Rejected: 320 px images (0.585), test-time augmentation (0.624), Stage 1 v2 (0.710).
- Calibration: temperature 1.6375, ECE 0.150 to 0.053.
- **Final test (sealed, scored once):** macro F1 0.631, accuracy 0.699; app answers 45% of photos, 81.8% of those right; ECE 0.130 to 0.045.

## 2026-09-20: Foundations (commit fce4dc1)

### Added
- Environment setup, `PLAN.md`, and `docs/ARCHITECTURE.md` (Markdown with Mermaid diagrams).
- HAM10000 split by `lesion_id` (7,995 / 1,028 / 992 photos) with leakage tests.

## Earlier

- `af34a9c` first push.
