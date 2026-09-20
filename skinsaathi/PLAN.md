# SkinSaathi: Project Plan (Portfolio Version)

> Instructions for Claude Code: read this whole file before doing anything. Work through the phases in order. Ask before deviating from a decision marked **[FIXED]**. Never commit datasets, model weights, `.env` files, or API keys.

---

## 1. What This Project Is

A web app that takes a phone photo of a skin lesion, plus a short history questionnaire, and returns **screening and referral guidance** for skin cancer and pre-cancer.

**Framing [FIXED]:** "A prototype screening and referral pipeline for skin cancer triage, with a documented gap to real-world use in Pakistan." It is NOT a diagnostic device. The app never says "you have melanoma". It says "this pattern is associated with X, please see a dermatologist."

**Output the user sees:**
- Predicted lesion category and confidence, OR an explicit "not sure, please see a doctor" (abstention)
- Urgency level (from the model output combined with the history answers)
- Plain-language explanation grounded in retrieved medical sources
- Warning signs for that lesion type
- Sources cited
- Fixed disclaimer, shown in English and Urdu

**Portfolio goal:** rigorous and honest evaluation, visible safety design, a working deployed demo, and a clear README with limitations.

---

## 2. Core Design Decisions [FIXED]

1. **Two-stage transfer learning** with EfficientNet-B0: HAM10000 (dermoscopic), then PAD-UFES-20 (smartphone photos).
2. **Leakage-safe splits:** HAM10000 split by `lesion_id`, PAD-UFES-20 split by `patient_id`. Never random by image.
3. **Calibrate before thresholding:** temperature scaling on the PAD-UFES-20 validation set, then choose the abstention threshold.
4. **Abstention:** low confidence, or an out-of-scope image, leads to "see a doctor", never a guess.
5. **History can only raise urgency, never lower it.**
6. **Asymmetric referral:** for mel, bcc, scc, and akiec the output is NEVER "monitor at home", at any confidence.
7. **RAG only explains.** It never chooses the urgency level. Urgency comes from the rule engine.
8. **Privacy:** uploaded images are processed in memory and never stored. Say this in the UI.

---

## 3. Classes and Datasets

### Final output classes (6)

| Code | Meaning | Risk group |
|---|---|---|
| NEV | Common mole | Benign |
| SEK | Benign keratosis (seborrheic) | Benign |
| ACK | Actinic keratosis | Pre-malignant |
| BCC | Basal cell carcinoma | Malignant |
| SCC | Squamous cell carcinoma | Malignant |
| MEL | Melanoma | Malignant |

Plus an **ABSTAIN** outcome (not a trained class).

### HAM10000 (Stage 1)
- 10,015 dermoscopic images, 7 classes: nv, mel, bkl, bcc, akiec, vasc, df
- Heavily imbalanced (nv is about 67%). Use class-weighted loss. Do not rely on accuracy.
- Split by `lesion_id` (duplicates of the same lesion exist).
- Source: Kaggle `kmader/skin-cancer-mnist-ham10000`
- Stage 1 trains all 7 classes (more pretraining signal). df and vasc are dropped at Stage 2.

### PAD-UFES-20 (Stage 2)
- 2,298 smartphone images, about 1,373 patients, 6 classes: NEV, MEL, BCC, SCC, ACK, SEK
- Has clinical metadata (age, Fitzpatrick skin type, itch, bleed, grew, changed, cancer history)
- Split by `patient_id`. Stratify by class where possible.
- Source: Mendeley Data (free download). Check whether a Kaggle mirror exists, otherwise download manually and place in `model/data/pad_ufes_20/`.
- Rare classes (MEL, SCC) have very few samples. Report confidence intervals and state that per-class numbers for these are unstable.

### Class mapping HAM to PAD
nv to NEV, mel to MEL, bcc to BCC, akiec to ACK, bkl to SEK. df and vasc dropped. SCC exists only in PAD.

---

## 4. Model Training

### Stage 1: HAM10000
- EfficientNet-B0, ImageNet weights, 7-class head
- LR 1e-3, up to 30 epochs, batch 32, AdamW, cosine schedule, early stopping on val macro F1
- Weighted cross-entropy
- Augmentation: flips, rotation, color jitter, random resized crop
- Save best checkpoint to `model/checkpoints/stage1_best.pt`
- **Gate:** check macro F1 and per-class recall on the HAM validation split. If weak, fix (class weights, augmentation, LR) before Stage 2.

### Stage 2: PAD-UFES-20
- Load Stage 1 backbone, attach a fresh 6-class head
- Freeze early layers. Train the last 3 MBConv blocks and the head.
- LR 1e-4, up to 20 epochs, batch 16
- Aggressive augmentation (brightness, contrast, blur, crop, rotation), since these are phone photos
- Weighted loss or weighted sampling
- Save to `model/checkpoints/stage2_best.pt`

### Calibration and abstention
1. Fit a temperature scalar on the PAD validation logits. Save it with the checkpoint.
2. Report a reliability diagram and ECE before and after calibration.
3. Sweep confidence thresholds from 0.5 to 0.99 and plot coverage vs. accuracy.
4. Choose the threshold that meets the target accuracy on attempted predictions. Do not tune it to make numbers look good. Report the abstention rate honestly.
5. Store as `CONFIDENCE_THRESHOLD` in env config.

### Evaluation (report all)
- Macro F1, per-class precision and recall (especially MEL, BCC, SCC)
- Confusion matrix
- ROC-AUC per class
- Coverage vs. accuracy curve, abstention rate
- Bootstrap confidence intervals
- Calibration: reliability diagram and ECE

### Extra stress tests
- **Out-of-scope images:** rashes, fungal infections, blank skin, non-skin photos. Measure how often abstention fires. If it fails, report that as a limitation.
- **Skin-tone evaluation:** Fitzpatrick17k and/or DDI (check access requirements), reported by skin tone, for the classes that overlap. A poor result is still a valid finding.
- **Image quality check:** reject blurry, dark, or tiny images before inference.

---

## 5. History Questionnaire and Rule Engine

Questions (yes/no or short choice, available in English and Urdu):
1. Has it changed in size, shape, or color recently?
2. Does it bleed, ooze, or not heal?
3. Is it growing quickly?
4. Does it itch or hurt?
5. How long has it been there? (under 1 month / 1 to 6 months / over 6 months)
6. Any previous skin cancer, or in your family?
7. Age group. Long sun exposure (outdoor work)?

### Urgency levels
| Level | Meaning |
|---|---|
| 0 | Monitor. Recheck if it changes. |
| 1 | See a doctor routinely (within about a month) |
| 2 | See a dermatologist soon (within about 2 weeks) |
| 3 | See a dermatologist as soon as possible |

### Baseline level from the model
- MEL: 3
- SCC, BCC, ACK: 2
- NEV, SEK (confident): 0
- ABSTAIN: 2

### History adjustment
- Red flags: recent change, bleeding or non-healing, rapid growth, prior skin cancer or family history
- 1 red flag: +1. Two or more: +2. Cap at 3.
- **Never subtract.** Add a unit test that proves no combination of answers lowers the level.
- Add a unit test that MEL, SCC, BCC, ACK can never output level 0.

Rules must be plain, readable Python (no learned model), each rule traceable to a warning sign in the medical sources.

---

## 6. RAG Explanation (Simplified)

**Purpose:** generate a plain-language explanation of the predicted class, using only vetted text.

- **Sources:** 3 collections, for example NCI, NHS, and one of DermNet or AAD. Check each site's terms before ingesting. Keep attribution and links.
- **Ingestion (`scripts/ingest_rag.py`):** fetch pages, keep only clinically relevant paragraphs (appearance, warning signs, when to see a doctor), drop statistics and policy text, chunk, tag with `relevant_classes` and `source`, embed, store in ChromaDB.
- **Embeddings:** OpenAI `text-embedding-3-small`
- **Retrieval:** per class, query the highest-priority source first. Grade chunks with GPT-4o-mini as RELEVANT / PARTIAL / IRRELEVANT. If not enough relevant chunks, try the next source (maximum 3 tries). Use the best PARTIAL as fallback.
- **Generation:** GPT-4o (or a cheaper model if quality is fine) writes the explanation from the accepted chunks ONLY. The prompt forbids diagnosis language, and the response must include the sources.
- **Safety text:** referral advice, disclaimers, and urgency wording are fixed, pre-written strings (English and Urdu), not LLM-generated.
- **Faithfulness check:** manually review 30 to 50 generated explanations against their retrieved chunks. Report the percentage that make no claims outside the chunks. This is a required deliverable.
- **Fallback:** if RAG fails or the grader rejects everything, return a static pre-written description for the class.

Classes covered: MEL, BCC, SCC, ACK, NEV, SEK.

---

## 7. Backend (FastAPI)

- `POST /analyze`: multipart image plus questionnaire JSON
- Pipeline: quality check, preprocess, model inference, temperature scaling, abstention check, rule engine (urgency), RAG explanation, response
- Response fields: `status` (predicted / abstained / rejected_image), `class`, `confidence`, `urgency_level`, `urgency_text_en`, `urgency_text_ur`, `explanation`, `warning_signs`, `sources`, `disclaimer`
- Images are held in memory only. Nothing is written to disk or logged.
- Config via env: `OPENAI_API_KEY`, `CONFIDENCE_THRESHOLD`, `MODEL_PATH`, `CORS_ORIGINS`
- CPU inference. Keep the model small (EfficientNet-B0 is fine).
- Deploy to Railway (or similar).

## 8. Frontend (Next.js 14, TypeScript, Tailwind, shadcn/ui)

- Upload or camera capture, with client-side image compression
- Questionnaire step, English/Urdu toggle with RTL support for Urdu
- Result page: urgency badge, confidence bar (or an abstention message), explanation, warning signs, sources, persistent disclaimer
- Mobile-first, works on low-end phones
- Deploy to Vercel

---

## 9. Repository Structure

```
skinsaathi/
├── model/
│   ├── src/            dataset.py, train_ham.py, train_pad.py, evaluate.py, calibrate.py, threshold.py
│   ├── kaggle/         stage1 notebook or script + kernel-metadata.json
│   ├── notebooks/      EDA and evaluation
│   ├── checkpoints/    (git-ignored)
│   ├── results/        metrics, plots, reliability diagrams
│   └── data/           (git-ignored)
├── backend/
│   ├── main.py
│   ├── routes/analyze.py
│   ├── services/       quality_check, classifier, rules, rag, grader, agent, llm
│   ├── content/        fixed English/Urdu safety text
│   ├── scripts/ingest_rag.py
│   └── tests/          test_rules.py (never-lower and never-monitor tests)
├── frontend/
├── docs/               MODEL_CARD.md, DEPLOYMENT_PATH.md, LIMITATIONS.md
├── PLAN.md
└── README.md
```

---

## 10. Order of Work

Each phase has a gate. Do not move past a gate that failed without telling me.

**Phase 0: Setup.** Repo, `.gitignore`, virtual environment, Kaggle CLI configured (see section 11).
**Phase 1: Data.** Download HAM10000 and PAD-UFES-20. EDA. Build the leakage-safe splits. Write tests that no `lesion_id` or `patient_id` appears in two splits.
**Phase 2: Stage 1.** Train on Kaggle GPU, download the checkpoint. *Gate: macro F1 and per-class recall reviewed.*
**Phase 3: Stage 2.** Fine-tune on PAD-UFES-20. Evaluate.
**Phase 4: Calibration and abstention.** Temperature scaling, reliability diagram, threshold sweep. Run out-of-scope tests.
**Phase 5 (can start in parallel from Phase 2):** Rule engine with unit tests. Questionnaire content in English and Urdu. RAG ingestion, grader, agent, and faithfulness review.
**Phase 6: Skin-tone evaluation** on Fitzpatrick17k or DDI.
**Phase 7: Integration.** Wire the model, rules, and RAG into FastAPI. End-to-end tests.
**Phase 8: Frontend** and deployment.
**Phase 9: Docs.** Model card, limitations, deployment-path document, README with results, and a short demo video.

If something has to be cut, simplify the RAG first. Never cut the evaluation or the safety tests.

---

## 11. Kaggle Workflow

Claude Code runs on the local machine. Training runs on a Kaggle GPU. They connect through the **Kaggle CLI**.

**One-time setup**
1. `pip install kaggle`
2. On kaggle.com: Settings, API, create a token. Put the credentials where the CLI expects them (`%USERPROFILE%\.kaggle\kaggle.json` on Windows) or set the environment variables the Kaggle docs describe. Never commit or paste the key.
3. Verify the account phone number on Kaggle (required for GPU and internet in notebooks).
4. Accept the terms on the HAM10000 dataset page.

**Data download (local)**
```
kaggle datasets download -d kmader/skin-cancer-mnist-ham10000 -p model/data/ham10000 --unzip
```

**Training on Kaggle GPU**
1. Write the training script to `model/kaggle/train_stage1.py`, with paths reading from `/kaggle/input/...` and saving outputs to `/kaggle/working/`.
2. Write `model/kaggle/kernel-metadata.json`:
```json
{
  "id": "YOUR_KAGGLE_USERNAME/skinsaathi-stage1",
  "title": "skinsaathi-stage1",
  "code_file": "train_stage1.py",
  "language": "python",
  "kernel_type": "script",
  "is_private": true,
  "enable_gpu": true,
  "enable_internet": true,
  "dataset_sources": ["kmader/skin-cancer-mnist-ham10000"]
}
```
3. Push: `kaggle kernels push -p model/kaggle`
4. Poll: `kaggle kernels status YOUR_KAGGLE_USERNAME/skinsaathi-stage1`
5. Download results: `kaggle kernels output YOUR_KAGGLE_USERNAME/skinsaathi-stage1 -p model/checkpoints/`

Internet must be enabled in the kernel so torchvision can download the ImageNet weights. Watch Kaggle's weekly GPU quota.

---

## 12. Honest Limitations (state in README, model card, and UI)

1. HAM10000 is dermoscopic. Phone photos look different. Fine-tuning reduces this gap but does not remove it.
2. Neither dataset represents Pakistani skin tones well. Skin-tone results are reported separately.
3. PAD-UFES-20 is small, and MEL and SCC counts are very low, so per-class metrics have wide confidence intervals.
4. The model covers skin cancer and pre-cancer only. It does NOT cover the conditions most common in Pakistan (fungal infections, scabies, eczema, cutaneous leishmaniasis). Such images may be mislabeled. Abstention on these is tested but not guaranteed.
5. The confidence threshold is chosen empirically, not clinically validated.
6. Self-reported history is noisy, and the rules are based on published warning signs, not clinical trials.
7. This is a portfolio prototype. It has not been reviewed by dermatologists and is not a medical device.

## 13. Path to Real Deployment (goes in `docs/DEPLOYMENT_PATH.md`)

A short document, not code. Cover: dermatologist-in-the-loop review, collection of local Pakistani data with ethics approval, a condition list set by clinicians, Urdu and audio for low-literacy users, low-bandwidth or WhatsApp delivery, health-worker-assisted photo capture, privacy and consent, DRAP regulatory review, and prospective validation before real use.
