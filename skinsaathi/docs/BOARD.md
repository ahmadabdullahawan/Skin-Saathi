# SkinSaathi: Project Board

What is done, what is next, and where to find it. Updated at the end of each step.
For the reasoning behind each choice see [DECISIONS.md](DECISIONS.md); for dated changes see [../CHANGELOG.md](../CHANGELOG.md).

_Last updated: 2026-11-17_

## Now

Model phase is **finished**. Rule engine is built. Questionnaire content (English) is built; Urdu deferred. Next up: out-of-scope image tests, then RAG.

## Done

| Phase | What | Result | Where |
|---|---|---|---|
| 5. Questionnaire | English content (8 questions) + pydantic answer schema derived from it | 8 tests pass, incl. a check that content's red flags match the rule engine exactly | `backend/content/questionnaire_en.json`, `backend/services/questionnaire.py`, `backend/tests/test_questionnaire.py` |
| 5. Rule engine | Model class + red flags -> urgency level (0-3) | 36 tests pass, incl. exhaustive check: history never lowers urgency, mel/bcc/scc/ack never level 0 | `backend/services/rules.py`, `backend/tests/test_rules.py` |
| 0. Setup | Environment (Python 3.12), plan, architecture doc | Repo + docs | `PLAN.md`, `docs/ARCHITECTURE.md` |
| 1. Data | HAM10000 split by `lesion_id` | 7,995 / 1,028 / 992 photos, leakage tests | `model/src/splits.py` |
| 1. Data | PAD-UFES-20 split by `patient_id` | 1,834 / 245 / 219 photos, leakage tests | `model/src/splits.py`, `model/splits/` |
| 1. Data | Fingerprint of all 2,298 official PAD images (size + MD5) | Lets Kaggle prove its copy is identical | `model/src/make_pad_manifest.py` |
| 1. Data | EDA of both datasets | Imbalance 58x (HAM) and 16x (PAD); found label-quality gap | `model/src/eda.py` |
| 2. Stage 1 | EfficientNet-B0 on HAM10000 (Kaggle GPU) | Val macro F1 **0.721** (v1, kept), 0.710 (v2, tuned) | `model/kaggle/train_stage1.py` |
| 3. Stage 2 | Fine-tune on PAD-UFES-20 | Val macro F1 **0.632** (locked model `stage2_v2`) | `model/kaggle/stage2/` |
| 3. Stage 2 | Control run without Stage 1 | 0.610: Stage 1 benefit is small, unproven | `model/kaggle/stage2_control/` |
| 3. Stage 2 | 320 px images; test-time augmentation | Both **rejected** (0.585; 0.624) | `model/kaggle/stage2_320/`, `model/src/compare_tta.py` |
| 4. Calibration | Temperature scaling | T = 1.6375; ECE 0.150 to 0.053 | `model/src/calibrate.py` |
| 4. Abstention | Threshold sweep and choice | **0.75** | `model/src/threshold.py`, `backend/.env.example` |
| 4. Final test | One-shot sealed test | Macro F1 **0.631**, 81.8% right when answering | `model/src/evaluate.py`, `model/results/stage2_v2/` |
| 5. Publish | Model phase pushed to GitHub | Merged a web-created root `README.md`; no conflicts | branch `main` |

## Next

| # | Task | Notes |
|---|---|---|
| 1 | Out-of-scope image tests | PLAN.md Phase 4 asks for these (blurry, not skin, etc.). **Not done yet.** |
| 2 | RAG explanation | Choose 3 sources and **check each site's terms first**. Needs the user's OpenAI key in `backend/.env` (never committed, never pasted in chat). Also needs `chromadb`, which failed to install (see Known limits). |
| 3 | FastAPI service | Pipeline: quality check, model, temperature, abstention, rules, RAG. |
| 4 | Frontend | Result page with urgency, confidence or abstention message, sources, disclaimer. |
| 5 | Model card and honest limitations in README | See the limits table below. |
| 6 | Fix README file layout | It lists files (`train_ham.py`, `train_pad.py`) that do not match what was built. |
| 7 | Report results by skin tone | PLAN.md limitation 2. PAD-UFES-20 has a Fitzpatrick column, but it is blank for 35% of rows. |
| 8 | Decide which README is the real one | GitHub now has two: a root `README.md` (created in the web editor, 188 lines) and `skinsaathi/README.md` (out of date, see task 7). |

## Later, only if time allows

| Idea | Why it is parked |
|---|---|
| Urdu questionnaire + language toggle | User chose to do English first. See D17. |
| Use questionnaire answers as model inputs | Could help a lot, but conflicts with the design where the rule engine owns urgency. The `biopsed` column would leak the label and must be excluded. Label it a "v2 experiment". |
| Resample or reweight SCC | SCC has 159 training photos and looks like BCC; expected gain is small and not measurable on 17 validation photos. |

## Known limits (state these in the README)

| Limit | Evidence |
|---|---|
| SCC is weak | Test recall 0.31; mostly confused with BCC. ROC-AUC 0.74. |
| Melanoma numbers are unreliable | 5 test photos and 4 validation photos. |
| Stage 1 pretraining did not clearly help | 0.632 with it vs 0.610 without, within noise. |
| Phone photos differ from dermatoscope photos | HAM10000 is dermoscopic, PAD-UFES-20 is smartphone. |
| Labels are not equally certain | BCC, SCC, MEL are all biopsy-confirmed; most ACK, NEV, SEK labels are clinical judgement only. |
| Skin tones are under-represented | Not yet measured. |
| All intervals are wide | Test set is 219 photos from 137 patients. |
| `chromadb` won't install yet | Its dependency `chroma-hnswlib` needs to compile, which needs Microsoft Visual C++ Build Tools (not installed on this machine). Blocks the RAG step until resolved. |
