# SKINSATHI: Architecture

This document explains what SkinSaathi is and how it works, starting with the plain-language idea and ending with the details of each part. Read top to bottom, and stop at the level of detail you need.

| Level | Section | Question it answers |
|---|---|---|
| 1 | [What it is](#1-what-it-is) | What does a person get out of it? |
| 2 | [The big picture](#2-the-big-picture) | What are the main parts? |
| 3 | [One request, step by step](#3-one-request-step-by-step) | What happens between "photo uploaded" and "result shown"? |
| 4 | [The image model](#4-the-image-model) | How is the AI trained and made trustworthy? |
| 5 | [The rule engine](#5-the-rule-engine) | How is urgency decided? |
| 6 | [The explanation system (RAG)](#6-the-explanation-system-rag) | Where does the written explanation come from? |
| 7 | [The API](#7-the-api) | What goes in and out of the backend? |
| 8 | [Safety guarantees](#8-safety-guarantees) | What can the system never do, and how is that enforced? |
| 9 | [Privacy](#9-privacy) | What happens to the photo? |
| 10 | [Repository map and deployment](#10-repository-map-and-deployment) | Where does everything live? |
| 11 | [Known limits](#11-known-limits) | What does it not do? |

---

## 1. What it is

SkinSaathi is a web app that helps someone decide **whether and how urgently to see a doctor about a skin spot**. In much of Pakistan, especially outside big cities, a dermatologist is hard to reach, and skin cancer is often noticed late.

**The person does two things:**
1. Takes or uploads a phone photo of the spot.
2. Answers a few short questions (has it changed? does it bleed? how long has it been there?).

**They get back:**
- what kind of spot it most resembles, and how confident the system is, **or** an honest "I'm not sure, please see a doctor"
- an **urgency level**, from "keep an eye on it" to "see a dermatologist as soon as possible"
- a plain-language explanation taken from trusted medical sources, with the sources listed
- the warning signs to watch for
- a fixed disclaimer in English and Urdu

**What it is not:** a diagnosis. It never says "you have melanoma". It says "this pattern is associated with melanoma; please see a dermatologist." It is a screening and referral aid.

---

## 2. The big picture

There are three ideas to hold onto. Everything else is detail.

1. **A model looks at the photo** and guesses which of six lesion types it resembles, but only if it is confident.
2. **A set of plain rules decides urgency.** It combines the model's guess with the person's answers. There is no AI in this step, so it is predictable and testable.
3. **A retrieval system writes the explanation**, using only text from trusted medical sources. It explains; it never decides.

```mermaid
flowchart LR
    P["Person with a phone"] --> FE["Web app<br/>Next.js on Vercel"]
    FE -->|"photo + answers"| BE["API<br/>FastAPI on Railway"]

    subgraph BRAIN["Inside the API"]
        Q["1. Image quality check"]
        M["2. Image model<br/>EfficientNet-B0"]
        R["3. Rule engine<br/>decides urgency"]
        K["4. Explanation system<br/>retrieves trusted text"]
    end

    BE --> Q --> M --> R --> K
    K -->|"result"| FE
    FE --> P
```

**Who decides what:**

| Question | Decided by | Why |
|---|---|---|
| Is the photo usable? | Image quality check (OpenCV) | Blurry or dark photos give unreliable results |
| What does the lesion look like? | The image model | This is what a trained model is good at |
| Is the model sure enough to answer? | A confidence threshold | Guessing on unclear images is unsafe |
| How urgent is it? | The rule engine | Safety-critical logic must be readable and testable |
| What is the explanation? | The explanation system (RAG) | It must come from vetted sources, not the model's memory |
| Referral advice and disclaimer text | Fixed, pre-written strings | Safety wording is never generated |

---

## 3. One request, step by step

This is everything that happens when someone presses "Analyze".

```mermaid
flowchart TD
    A["Person uploads photo<br/>and answers questions"] --> B["Frontend compresses the image<br/>and sends it to POST /analyze"]
    B --> C{"Quality check<br/>blur, brightness, size"}
    C -->|"fails"| X["status = rejected_image<br/>'Please retake the photo'"]
    C -->|"passes"| D["Preprocess image<br/>resize and normalize"]
    D --> E["Model inference<br/>raw scores for 6 classes"]
    E --> F["Temperature scaling<br/>turn scores into honest confidence"]
    F --> G{"Top confidence above<br/>threshold?"}

    G -->|"no"| H["status = abstained<br/>no class, baseline urgency 2"]
    G -->|"yes"| I["status = predicted<br/>class + confidence"]

    H --> J["Rule engine<br/>baseline + answers = urgency"]
    I --> J

    J --> K{"Was a class predicted?"}
    K -->|"yes"| L["Explanation system<br/>retrieve trusted text and write explanation"]
    K -->|"no"| M["Fixed 'see a doctor' text"]

    L --> N["Add fixed urgency wording,<br/>warning signs, sources, disclaimer"]
    M --> N
    N --> O["Return JSON to the frontend"]
    O --> P["Result page"]
```

| Step | What happens | Where it lives |
|---|---|---|
| Quality check | Rejects photos that are too small, too dark, or too blurry (Laplacian variance) | `backend/services/quality_check.py` |
| Preprocess | Resize to the model's input size and normalize | `backend/services/classifier.py` |
| Inference | EfficientNet-B0 produces one raw score per class | `backend/services/classifier.py` |
| Temperature scaling | Divides the raw scores by a saved number so confidence is realistic | `backend/services/classifier.py` |
| Abstention | If the top confidence is below `CONFIDENCE_THRESHOLD`, output "abstained" | `backend/services/classifier.py` |
| Rule engine | Baseline urgency from the class, adjusted by the answers | `backend/services/rules.py` |
| Explanation | Retrieve, grade, and write (see section 6) | `backend/services/rag.py`, `grader.py`, `llm.py` |
| Safety text | English and Urdu strings that are never LLM-generated | `backend/content/` |

**Worked examples**

| Photo result | Answers | Baseline | Red flags | Final urgency |
|---|---|---|---|---|
| Basal cell carcinoma, confident | It bleeds | 2 | 1 (bleeding) | **3** |
| Common mole, confident | No flags | 0 | 0 | **0** (monitor, recheck if it changes) |
| Common mole, confident | It changed recently and is growing fast | 0 | 2 | **2** |
| Not sure (abstained) | No flags | 2 | 0 | **2** |
| Melanoma, confident | No flags | 3 | 0 | **3** |

The mole with two red flags shows the main design idea: **answers can raise urgency but never lower it.**

---

## 4. The image model

### 4.1 What the model is

**EfficientNet-B0** is a small, well-known image-recognition network. "Small" matters, because it must run on a CPU server without a GPU. It takes one image and outputs one score per class.

**The six classes it can name:**

| Code | Meaning | Risk group |
|---|---|---|
| NEV | Common mole | Benign |
| SEK | Seborrheic keratosis | Benign |
| ACK | Actinic keratosis | Pre-malignant |
| BCC | Basal cell carcinoma | Malignant |
| SCC | Squamous cell carcinoma | Malignant |
| MEL | Melanoma | Malignant |

There is also an **ABSTAIN** outcome. It is not a class the model is trained on; it is what the system says when the model isn't sure.

### 4.2 Two-stage training

The model learns in two rounds because the best-known dataset (HAM10000) is not the kind of photo people will upload.

```mermaid
flowchart TD
    IN["EfficientNet-B0<br/>starts with ImageNet knowledge<br/>general 'what images look like'"]

    subgraph S1["Stage 1: learn what skin lesions look like"]
        H["HAM10000<br/>10,015 dermoscope images<br/>7 classes"] --> T1["Train on Kaggle GPU<br/>weighted loss for rare classes"]
        T1 --> C1["stage1_best.pt"]
    end

    subgraph S2["Stage 2: adapt to phone photos"]
        P["PAD-UFES-20<br/>2,298 smartphone images<br/>6 classes"] --> T2["Freeze early layers<br/>train last 3 blocks and a new 6-class head"]
        C1 --> T2
        T2 --> C2["stage2_best.pt"]
    end

    IN --> T1
    C2 --> CAL["Calibration<br/>fit temperature on PAD validation set"]
    CAL --> THR["Choose abstention threshold"]
    THR --> DEP["Loaded by the backend<br/>MODEL_PATH, CONFIDENCE_THRESHOLD"]
```

- **Stage 1 (HAM10000):** dermoscope photos are clean and plentiful, so the model learns the general look of skin lesions. It trains on all 7 HAM classes for more signal.
- **Stage 2 (PAD-UFES-20):** these are real smartphone photos, the kind users will upload. The model keeps what it learned and adapts. Two HAM classes (`df`, `vasc`) don't exist in the final six and are dropped here. SCC exists only in PAD-UFES-20.
- **Class mapping from HAM to final classes:** nv → NEV, mel → MEL, bcc → BCC, akiec → ACK, bkl → SEK.

**Where training runs:** on a free Kaggle GPU, driven from the local machine through the Kaggle CLI. Nothing heavy trains locally.

### 4.3 Leakage-safe splits

A model can look great by accident if near-copies of the same case appear in both training and testing data. Both datasets are split by **who or what the case is**, not by image:

| Dataset | Split by | Why |
|---|---|---|
| HAM10000 | `lesion_id` | The same lesion was photographed several times. 45% of images belong to a multi-photo lesion. |
| PAD-UFES-20 | `patient_id` | One patient can have several lesions and photos. |

Tests assert that no `lesion_id` or `patient_id` appears in more than one split.

### 4.4 Making confidence trustworthy (calibration)

A raw model often says "95% sure" when it is right only 70% of the time. Two steps fix that:

1. **Temperature scaling:** learn one number on the PAD validation set that rescales the model's scores so that "80% confident" really means right about 80% of the time. The number is saved with the checkpoint.
2. **Abstention threshold:** sweep thresholds from 0.5 to 0.99 and plot *coverage vs accuracy*. Choose the threshold that meets the target accuracy on the answers the model does give. The threshold is chosen, not tuned to flatter the numbers, and the resulting abstention rate is reported.

### 4.5 What gets evaluated

Macro F1, per-class precision and recall (especially MEL, BCC, SCC), confusion matrix, ROC-AUC per class, reliability diagram and ECE before and after calibration, coverage vs accuracy, bootstrap confidence intervals, an out-of-scope test (rashes, fungal infections, non-skin photos: does it abstain?), and a skin-tone breakdown. Rare-class numbers (MEL, SCC) come with wide intervals and are labelled unstable.

---

## 5. The rule engine

The rule engine turns "what the model saw" and "what the person said" into an urgency level. It is **ordinary readable Python, not a model**, and each rule traces back to a published warning sign.

### 5.1 Urgency levels

| Level | Meaning |
|---|---|
| 0 | Monitor. Recheck if it changes. |
| 1 | See a doctor routinely (within about a month) |
| 2 | See a dermatologist soon (within about 2 weeks) |
| 3 | See a dermatologist as soon as possible |

### 5.2 How it decides

```mermaid
flowchart TD
    A["Model output"] --> B{"Which outcome?"}
    B -->|"MEL"| B3["Baseline 3"]
    B -->|"SCC, BCC, ACK"| B2["Baseline 2"]
    B -->|"ABSTAIN"| B2
    B -->|"NEV or SEK, confident"| B0["Baseline 0"]

    B3 --> C
    B2 --> C
    B0 --> C

    Q["Questionnaire answers"] --> F["Count red flags<br/>recent change<br/>bleeding or not healing<br/>rapid growth<br/>prior or family skin cancer"]
    F --> C["Add to baseline<br/>0 flags: +0<br/>1 flag: +1<br/>2 or more: +2"]
    C --> D["Cap at 3"]
    D --> E["Final urgency level"]
```

**Two rules that can never be broken:**
- The adjustment is only ever added, **never subtracted**.
- **MEL, SCC, BCC and ACK never come out as level 0**, at any confidence.

Other answers (itch or pain, how long it has been there, age group, sun exposure) are collected and shown for context, but the level is driven by the four red flags above.

### 5.3 The questionnaire

Available in English and Urdu (Urdu is right-to-left in the UI):

1. Has it changed in size, shape or color recently?
2. Does it bleed, ooze, or not heal?
3. Is it growing quickly?
4. Does it itch or hurt?
5. How long has it been there? (under 1 month, 1 to 6 months, over 6 months)
6. Any previous skin cancer, in you or your family?
7. Age group, and long sun exposure (for example outdoor work)?

---

## 6. The explanation system (RAG)

**RAG** means "retrieval-augmented generation". In plain words: instead of letting a language model explain a condition from memory, which can invent facts, we first **look up** trusted text, then ask the model to explain **only that text**.

**Role in the system:** it writes the plain-language explanation. It has no say in urgency, and it never writes referral advice or disclaimers.

### 6.1 Building the knowledge base (offline, run once)

```mermaid
flowchart LR
    S["Trusted sources<br/>3 collections, for example<br/>NCI, NHS, DermNet or AAD"] --> F["Fetch pages"]
    F --> K["Keep clinically useful paragraphs<br/>appearance, warning signs,<br/>when to see a doctor"]
    K --> X["Drop statistics and<br/>policy text"]
    X --> CH["Chunk and tag<br/>relevant_classes, source"]
    CH --> EM["Embed<br/>text-embedding-3-small"]
    EM --> DB[("ChromaDB")]
```

This is `backend/scripts/ingest_rag.py`. Each chunk keeps its source and link so every explanation can cite where it came from.

### 6.2 Answering (online, per request)

```mermaid
flowchart TD
    A["Predicted class, for example BCC"] --> B["Query the highest-priority<br/>source for that class"]
    B --> C["Grader (GPT-4o-mini) labels each chunk<br/>RELEVANT, PARTIAL or IRRELEVANT"]
    C --> D{"Enough relevant chunks?"}
    D -->|"no, tries left (max 3)"| E["Try the next source"]
    E --> C
    D -->|"yes"| G["Writer (GPT-4o) explains<br/>from the accepted chunks ONLY"]
    D -->|"no, out of tries"| F{"Any PARTIAL chunk?"}
    F -->|"yes"| G
    F -->|"no"| H["Static pre-written description<br/>for the class"]
    G --> I["Explanation + sources"]
```

**Constraints on the writer:** it may use only the accepted chunks, it may not use diagnosis language, and it must list its sources. If anything fails, the response falls back to a static description, so the user always gets a safe answer.

**Quality check:** 30 to 50 generated explanations are reviewed by hand against their retrieved chunks, and the share containing no claim outside the chunks is reported.

---

## 7. The API

**One endpoint:** `POST /analyze`, sent as multipart form data: the image plus the questionnaire as JSON.

**Response fields**

| Field | Meaning |
|---|---|
| `status` | `predicted`, `abstained`, or `rejected_image` |
| `class` | One of the six codes, or empty when abstained or rejected |
| `confidence` | Calibrated confidence, when predicted |
| `urgency_level` | 0 to 3 from the rule engine |
| `urgency_text_en` / `urgency_text_ur` | Fixed wording for that level |
| `explanation` | RAG text, or a static fallback |
| `warning_signs` | Signs to watch for, for the class |
| `sources` | Where the explanation came from |
| `disclaimer` | Fixed disclaimer text |

**Configuration** (environment variables): `OPENAI_API_KEY`, `CONFIDENCE_THRESHOLD`, `MODEL_PATH`, `CORS_ORIGINS`. Keys and `.env` files are never committed.

**Frontend:** Next.js 14, TypeScript, Tailwind, shadcn/ui. It supports upload or camera capture with client-side compression, the questionnaire, an English/Urdu toggle with RTL, and a result page with an urgency badge, a confidence bar (or an abstention message), the explanation, warning signs, sources, and a permanent disclaimer. It is built mobile-first for low-end phones.

---

## 8. Safety guarantees

These are the promises the design makes, and where each one is enforced.

| Guarantee | Enforced by |
|---|---|
| Never says "you have <disease>". Only "this pattern is associated with…, see a dermatologist" | Fixed safety text, and the explanation prompt forbids diagnosis language |
| MEL, SCC, BCC and ACK are never "monitor at home", at any confidence | Baseline of at least 2 in the rule engine, plus a unit test |
| Answers can only raise urgency, never lower it | Add-only logic, plus a unit test over all answer combinations |
| Unsure or unusual images lead to "see a doctor", never a guess | Confidence threshold, image quality check, out-of-scope testing |
| The language model never decides urgency | Urgency is computed before the explanation step, in rule-engine code |
| Referral advice and disclaimers are never generated | They are pre-written English and Urdu strings in `backend/content/` |
| Explanations only say what trusted sources say | RAG with a grader, a "chunks only" prompt, a static fallback, and a manual faithfulness review |
| No train/test leakage inflating results | Splits by `lesion_id` and `patient_id`, with tests |

---

## 9. Privacy

- The uploaded image is processed **in memory**. It is never written to disk and never logged.
- The image is **never sent to OpenAI**. Only the predicted class name and the retrieved source text go to the language model.
- The UI states this to the user.

---

## 10. Repository map and deployment

```
skinsaathi/
├── model/                  Everything about the image model
│   ├── src/                dataset, training, evaluation, calibration, threshold, splits
│   ├── kaggle/             training script and kernel config for Kaggle GPU
│   ├── splits/             saved train/val/test assignments (IDs and labels only)
│   ├── tests/              leakage tests
│   ├── notebooks/          EDA and evaluation
│   ├── checkpoints/        trained weights (git-ignored)
│   ├── results/            metrics, plots, reliability diagrams
│   └── data/               datasets (git-ignored)
├── backend/                FastAPI service
│   ├── main.py
│   ├── routes/analyze.py   the /analyze endpoint
│   ├── services/           quality_check, classifier, rules, rag, grader, agent, llm
│   ├── content/            fixed English and Urdu safety text
│   ├── scripts/ingest_rag.py   builds the knowledge base
│   └── tests/              rule-engine tests (never-lower, never-monitor)
├── frontend/               Next.js app
├── docs/                   ARCHITECTURE, MODEL_CARD, LIMITATIONS, DEPLOYMENT_PATH
├── PLAN.md
└── README.md
```

**Where each part runs**

```mermaid
flowchart LR
    DEV["Developer machine<br/>writes code, builds splits,<br/>runs tests"] -->|"Kaggle CLI"| KG["Kaggle GPU<br/>trains the model"]
    KG -->|"checkpoint"| DEV
    DEV -->|"deploy"| RW["Railway<br/>FastAPI on CPU, loads the checkpoint"]
    DEV -->|"deploy"| VC["Vercel<br/>Next.js frontend"]
    VC <-->|"HTTPS"| RW
    RW -->|"class name + source text only"| OAI["OpenAI API"]
    RW --- CH[("ChromaDB<br/>knowledge base")]
```

---

## 11. Known limits

Stated in the README, the model card, and the UI:

1. HAM10000 is dermoscopic, and phone photos look different. Fine-tuning narrows the gap but doesn't remove it.
2. Neither dataset represents Pakistani skin tones well. Skin-tone results are reported separately.
3. PAD-UFES-20 is small, and MEL and SCC have very few examples, so per-class numbers for them carry wide confidence intervals.
4. The model covers skin cancer and pre-cancer only. It does **not** cover the conditions most common locally (fungal infections, scabies, eczema, cutaneous leishmaniasis). Abstention on these is tested but not guaranteed.
5. The abstention threshold is chosen empirically, not clinically validated.
6. Self-reported history is noisy, and the rules follow published warning signs rather than clinical trials.
7. It has not been reviewed by dermatologists and is not a medical device.
