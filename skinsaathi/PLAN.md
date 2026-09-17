# SkinSaathi — Project Plan & Decision Log

This document records every major technical decision, why it was made, and
what the known trade-offs are. This is the living reference for the project.
Update it when decisions change.

---

## 1. The Core Problem We Are Solving

People in rural Pakistan have skin conditions they cannot easily get assessed
because dermatologists are scarce outside major cities. They need a way to
know: "Is this worth a doctor visit, and how urgently?"

SkinSaathi answers that question — it does not diagnose.

---

## 2. What We Are Building (The Three Pillars)

### Pillar 1 — Confidence-Aware Classification
The model classifies a lesion image into one of the known classes. But if it
is not confident enough, it abstains and tells the user to see a doctor
instead of guessing. This is the core safety feature.

### Pillar 2 — RAG-Grounded Explanation
The explanation the user receives is generated only from retrieved text
sourced from WHO, NCI, and NHS. The LLM (GPT-4o) is an explainer of those
facts — it cannot add anything outside the retrieved chunks. No hallucination.

### Pillar 3 — Safe Referral Language
Output is always framed as referral guidance, never as a diagnosis:
"This pattern is associated with X. See a dermatologist within 2 weeks."
Never: "You have melanoma."

---

## 3. Model Decisions

### 3.1 Why EfficientNet-B0

- Small (~5.3M parameters) — runs on Railway free tier CPU at inference time
- Strong ImageNet pre-training — good feature extraction foundation
- Compound scaling gives better accuracy-per-parameter than ResNet or VGG
- Widely used in skin lesion literature — results are comparable/citable
- torchvision includes it natively: `efficientnet_b0(weights="IMAGENET1K_V1")`

Rejected alternatives:
- ResNet50: larger, slower, less efficient
- MobileNetV2: slightly smaller but lower accuracy on medical images
- Vision Transformer: overkill for this dataset size, harder to deploy

### 3.2 Why NOT Load a Pre-existing HAM10000 Checkpoint

We searched HuggingFace for a clean EfficientNet-B0 checkpoint trained on
HAM10000 with all 7 classes and proper lesion-ID-based splitting.
No such checkpoint exists with verified training methodology.

Available HuggingFace models on HAM10000:
- `miloszkrawczyk/skin-lesion-classifier` — ResNet18, not EfficientNet
- `syaha/skin_cancer_detection_model` — custom CNN, TensorFlow .h5, 73% accuracy, random split (data leakage risk)

Decision: Train Stage 1 ourselves on Kaggle (free T4 GPU, ~2-3 hours).
This gives us control over the split, class weighting, and training quality.
It also means we can report honest metrics.

### 3.3 Two-Stage Training Strategy

**Stage 1: ImageNet → HAM10000**
- Start from EfficientNet-B0 ImageNet weights (standard torchvision)
- Fine-tune all layers on HAM10000
- Split by lesion_id to prevent data leakage
- Use weighted cross-entropy to handle 67% nv imbalance
- Save checkpoint: `efficientnet_ham10000.pt`

**Stage 2: HAM10000 → PAD-UFES-20**
- Load `efficientnet_ham10000.pt`
- Freeze all layers EXCEPT the last 3 MBConv blocks + classifier head
- Fine-tune on PAD-UFES-20 (smartphone images) with LR = 1e-4
- Use aggressive augmentation (small dataset = overfitting risk)
- Save checkpoint: `efficientnet_final.pt`

### 3.4 Why Freeze Most Layers in Stage 2

PAD-UFES-20 has only 2,298 images. Training all layers on this would cause
severe overfitting. The early EfficientNet layers have already learned general
visual features (edges, textures, shapes) that transfer well. Only the later
layers that learn task-specific decision boundaries need updating for the new
image domain.

Unfreezing the last 3 blocks + head means roughly 2-3M parameters are
trainable in Stage 2 — a reasonable ratio for 2,298 images.

### 3.5 The Domain Gap — Honest Assessment

HAM10000 = dermoscopic (Austria/Australia, white skin, polarized light,
10x magnification, subsurface structures visible)

PAD-UFES-20 = smartphone (Brazil, mixed skin tones, ambient light, surface only)

The fine-tuning will partially close the gap. It will not fully close it.
Remaining limitations to document in the report:

1. Early EfficientNet layers still encode dermoscopic texture patterns
2. PAD-UFES-20 is Brazilian — Pakistani skin tone distribution is different
3. No dataset perfectly represents "someone takes a photo on their couch"

This is not hidden — it is stated clearly in the UI and the report.
The two-stage approach is still significantly better than HAM10000 alone.

### 3.6 Class Mapping Between Datasets

| HAM10000 | PAD-UFES-20 | Decision |
|---|---|---|
| nv (nevus) | NEV | Direct map — same class |
| mel (melanoma) | MEL | Direct map — same class |
| bcc | BCC | Direct map — same class |
| akiec | ACK (actinic keratosis) | Map — clinically equivalent |
| bkl (benign keratosis) | SEK (seborrheic keratosis) | Map — close enough |
| df (dermatofibroma) | — | Drop — only 1% of HAM, no PAD equivalent |
| vasc (vascular) | — | Drop — only 1% of HAM, no PAD equivalent |
| — | SCC (squamous cell carcinoma) | New class — add as 6th output or map to akiec |

SCC decision: Keep SCC as a distinct output. It is a genuine malignant class
that matters clinically. The classifier head will be adjusted to support it.

---

## 4. RAG Decisions

### 4.1 Why RAG at All

If we just prompt GPT-4o "explain melanoma to a patient", it will answer
from its training data. That data may be:
- Outdated
- Hallucinated
- Not citable

In a medical context, every claim must have a source. RAG ensures the LLM
only uses text we have pre-approved and can cite. The output is auditable.

### 4.2 Knowledge Base Sources

| Source | Why Chosen | License |
|---|---|---|
| WHO | Global authority, citable, public domain | Public domain |
| NCI (US National Cancer Institute) | Patient-facing language, public domain | Public domain (US Gov) |
| NHS (UK) | Clear "when to see a doctor" guidance | Open Government Licence |
| DermNet NZ | Per-lesion clinical descriptions | ⚠️ Copyrighted — paraphrase only |

DermNet NZ is copyrighted. We use short paraphrased summaries only.
We do not copy text verbatim. This is documented in `scripts/ingest_rag.py`.

### 4.3 Why ChromaDB, Not Qdrant

Qdrant Cloud has a free tier that expires or has limits that would require
payment for sustained use. ChromaDB:

- 100% free, forever, no account needed
- `pip install chromadb` — no Docker, no separate service
- Runs embedded inside the FastAPI process
- Persists to local disk — survives Railway restarts
- Perfectly adequate for ~100 text chunks (our knowledge base is small)

Qdrant is a better choice for millions of vectors. Our use case has ~100 chunks.
ChromaDB is the right tool for this scale.

### 4.4 Embedding Model

Using OpenAI `text-embedding-3-small`:
- We already have an OpenAI API key
- Consistent embeddings for both ingestion and query time
- Small, cheap ($0.02 per 1M tokens — our KB costs pennies to embed once)
- No local model to manage or deploy

### 4.5 LLM

Using OpenAI GPT-4o:
- Best instruction-following for structured output
- We already have an API key
- Strict system prompt prevents it from adding outside information
- Cost per query is acceptable for a demo (~$0.01-0.02 per analysis)

---

## 5. Infrastructure Decisions

### 5.1 Backend — FastAPI

- Python — same language as the ML code, no context switching
- Async support — handles multiple image uploads efficiently
- Automatic OpenAPI docs at `/docs` — useful during development
- Pydantic validation — catches bad inputs before they hit the model
- Widely used in ML serving, good ecosystem

### 5.2 Frontend — Next.js

- App Router (Next.js 14) — modern, file-based routing
- TypeScript — catch type errors at build time, not runtime
- Tailwind CSS — fast styling, no CSS files to manage
- shadcn/ui — pre-built accessible components, no design work from scratch
- Vercel — zero-config deployment, auto-deploys on push to main

### 5.3 Deployment

| Service | What Runs There | Why |
|---|---|---|
| Vercel | Next.js frontend | Free, zero-config, global CDN |
| Railway | FastAPI backend + model + ChromaDB | Free tier (500hrs/month), GitHub autodeploy, persistent volumes |

Both have GitHub integration — push to main = automatic redeploy.
No manual deployment steps after initial setup.

---

## 6. What We Are NOT Building

These are explicitly out of scope. Mention them in the report as future work.

| Skipped | Reason |
|---|---|
| Baseline CNN from scratch | Time waste — EfficientNet beats it immediately. Learning exercise, not a contribution. |
| Multi-architecture comparison | EfficientNet-B0 is the right choice. Comparing 3 architectures wastes 2 weeks for no real insight. |
| Urdu translation | Stretch goal. Only attempt after core English pipeline works and is deployed. |
| Android app | Web demo is sufficient for FYP defense. Mobile is future work. |
| Hospital system integration | Out of scope — web demo is the goal. |
| Questionnaire/metadata fusion | Future work — adds complexity without clear benefit in this timeline. |
| Training from ImageNet only (no HAM) | Always use the two-stage approach. ImageNet → HAM → PAD. |

---

## 7. Implementation Order

Phase 1 — Model (Week 1)
  [ ] Set up Kaggle notebook
  [ ] Download HAM10000 via Kaggle API
  [ ] EDA: class distribution, image sizes, duplicate check (notebook 01)
  [ ] Stage 1 training: EfficientNet-B0 on HAM10000 (notebook 03)
  [ ] Download PAD-UFES-20 from Mendeley
  [ ] EDA: PAD class distribution, image quality (notebook 02)
  [ ] Stage 2 training: fine-tune on PAD-UFES-20 (notebook 04)
  [ ] Calibrate abstention threshold (notebook 05)
  [ ] Export efficientnet_final.pt + threshold value

Phase 2 — RAG Pipeline (Week 2)
  [ ] Write scripts/ingest_rag.py: scrape WHO, NCI, NHS, DermNet
  [ ] Chunk text, tag with source metadata
  [ ] Embed with OpenAI text-embedding-3-small
  [ ] Store in ChromaDB
  [ ] Test retrieval: query per class, verify relevant chunks returned
  [ ] Write services/llm.py: prompt template + GPT-4o call
  [ ] End-to-end test: image → model → RAG → LLM → output

Phase 3 — Backend (Week 3, first half)
  [ ] Write main.py with CORS and startup
  [ ] Write routes/analyze.py
  [ ] Write services/quality_check.py
  [ ] Write services/classifier.py
  [ ] Wire everything together
  [ ] Test all endpoints locally

Phase 4 — Frontend (Week 3, second half)
  [ ] Set up Next.js project (npx create-next-app)
  [ ] Build ImageUploader component
  [ ] Build ResultCard component
  [ ] Build ConfidenceBar, UrgencyBadge, SourcesList
  [ ] Build DisclaimerBanner (always visible)
  [ ] Connect to backend via api.ts

Phase 5 — Deploy (End of Week 3)
  [ ] Push to GitHub
  [ ] Deploy backend to Railway
  [ ] Deploy frontend to Vercel
  [ ] Set all environment variables
  [ ] Test full flow on live URLs

Phase 6 — Polish + Evaluation + Report (Week 4)
  [ ] Final evaluation metrics
  [ ] UI polish and mobile responsiveness
  [ ] Write report
  [ ] Record demo video as backup
  [ ] Buffer for things that break

---

## 8. Evaluation Checklist (What the Report Must Include)

- [ ] Macro F1-score on HAM10000 test set (Stage 1)
- [ ] Per-class recall on HAM10000 (especially mel and bcc)
- [ ] Macro F1-score after PAD fine-tune (Stage 2)
- [ ] Per-class recall after fine-tune
- [ ] Confusion matrices for both stages
- [ ] Coverage vs accuracy plot (threshold selection justification)
- [ ] Chosen abstention threshold and what it means
- [ ] Abstention rate on test set
- [ ] Qualitative examples of correct and incorrect predictions
- [ ] Honest discussion of domain gap limitation
- [ ] Honest discussion of PAD-UFES-20 skin tone limitation

---

## 9. Honest Limitations to State in Report and UI

1. HAM10000 is dermoscopic. Real phone images look different. Fine-tuning
   partially addresses this but does not eliminate the gap.

2. PAD-UFES-20 is Brazilian. Pakistani skin tone distribution is not
   represented in the training data. Accuracy on South Asian skin may differ.

3. 2,298 fine-tuning images is a small dataset. There is overfitting risk
   despite augmentation and frozen early layers.

4. The confidence threshold is empirically chosen on our validation set.
   It is not a clinically validated threshold.

5. This is a student project. It has not been reviewed by dermatologists.
   It is not a medical device.

None of these are reasons to not build the project. They are reasons to be
honest about what it is and what it is not.

---

## 10. Agentic RAG Architecture (Updated Plan)

### 10.1 Overview

The RAG system is not a single flat vector store. It is an agent with tools,
a grader, and a correction loop. This is based on the Corrective RAG (CRAG)
pattern and is a genuine architectural contribution for this FYP.

```
Model prediction: class + confidence
        ↓
RAG Agent receives: (class_name, confidence, top_k=3)
        ↓
Agent selects first source tool based on class
        ↓
Tool queries that source's ChromaDB collection
        ↓
Grader evaluates retrieved chunks:
  - Are they about the predicted class specifically?
  - Do they contain clinically useful info (symptoms, referral, warning signs)?
  - Score: RELEVANT / PARTIALLY_RELEVANT / NOT_RELEVANT
        ↓
    RELEVANT              PARTIALLY_RELEVANT       NOT_RELEVANT
        ↓                        ↓                      ↓
  Accept chunks          Accept + call            Discard, call
  pass to LLM            another tool             next tool
                               ↓
                         Re-grade new chunks
                               ↓
                    Combine best chunks across tools
                               ↓
                    Pass final chunks to GPT-4o
```

### 10.2 ChromaDB Collections (One Per Source)

Each medical source is a separate ChromaDB collection. This is the "tool"
concept — the agent calls a specific collection, not a flat global store.

```python
collections = {
    "who":     chroma.get_or_create_collection("who_skin_cancer"),
    "nci":     chroma.get_or_create_collection("nci_skin_cancer"),
    "nhs":     chroma.get_or_create_collection("nhs_melanoma"),
    "dermnet": chroma.get_or_create_collection("dermnet_lesions"),
}
```

Querying a collection = calling that tool:
```python
def tool_query_who(class_name: str, k: int = 3) -> list[Chunk]:
    return collections["who"].query(
        query_texts=[f"{class_name} skin lesion symptoms warning signs"],
        n_results=k
    )
```

The agent decides which tools to call and in what order based on the
predicted class and what the grader returns.

### 10.3 Knowledge Base — Class-Specific Chunking

This is the critical part. We do NOT dump entire WHO/NCI pages into the
vector store. We extract and keep ONLY content relevant to the 5 active classes.

**The 5 classes the knowledge base covers:**

| Class | Full Name | Reason Included |
|---|---|---|
| mel | Melanoma | Malignant — highest priority, most info in all sources |
| bcc | Basal Cell Carcinoma | Malignant — well covered in WHO, NCI, NHS |
| akiec | Actinic Keratosis | Pre-malignant — covered in NCI, DermNet |
| nv | Melanocytic Nevus (mole) | Benign — important for "monitor at home" guidance |
| bkl/SEK | Benign/Seborrheic Keratosis | Benign — distinguish from malignant look-alikes |

**Classes NOT in the knowledge base:**
- `df` (Dermatofibroma) — 1% of HAM, no good WHO/NCI coverage, model unreliable on it
- `vasc` (Vascular Lesions) — 1% of HAM, poor source coverage
- Both → abstention fallback: "Consult a dermatologist"

### 10.4 Content Filtering Strategy (How We Cut Down the Sources)

Each source page has relevant and irrelevant content mixed together.
We filter aggressively during ingestion.

**Step 1: URL selection (only pull pages about our classes)**

```python
SOURCE_URLS = {
    "who": [
        "https://www.who.int/news-room/questions-and-answers/item/radiation-skin-cancer",
        # Only this page — not the entire WHO cancer section
    ],
    "nci": [
        "https://www.cancer.gov/types/skin/patient/melanoma-treatment-pdq",
        "https://www.cancer.gov/types/skin/patient/skin-treatment-pdq",  # BCC, SCC
        "https://www.cancer.gov/types/skin",
        # Specific patient pages only — not research/statistics pages
    ],
    "nhs": [
        "https://www.nhs.uk/conditions/melanoma-skin-cancer/",
        "https://www.nhs.uk/conditions/basal-cell-carcinoma/",
        "https://www.nhs.uk/conditions/actinic-keratoses/",
        # One page per condition — not NHS general cancer pages
    ],
    "dermnet": [
        "https://dermnetnz.org/topics/melanoma",
        "https://dermnetnz.org/topics/basal-cell-carcinoma",
        "https://dermnetnz.org/topics/actinic-keratosis",
        "https://dermnetnz.org/topics/seborrhoeic-keratosis",
        "https://dermnetnz.org/topics/melanocytic-naevus",
        # ⚠️ DermNet is copyrighted — paraphrase summaries only, no verbatim copy
    ],
}
```

**Step 2: Section filtering (keep only clinically useful sections)**

After scraping a page, we keep paragraphs that contain at least one of these
signal phrases — everything else is discarded before chunking:

```python
KEEP_SECTIONS = [
    # Symptom / presentation
    "symptoms", "signs", "appears", "looks like", "presents as",
    "ABCDE", "asymmetry", "border", "colour", "diameter",
    # Risk / urgency
    "warning", "urgent", "see a doctor", "consult", "seek medical",
    "risk", "risk factor", "sun exposure",
    # Class names themselves
    "melanoma", "basal cell", "actinic keratosis", "nevus", "mole",
    "seborrheic keratosis", "benign keratosis",
    # Referral language
    "GP", "dermatologist", "specialist", "biopsy", "treatment",
    "monitor", "watch", "check",
]
```

Any paragraph with none of these phrases is dropped. This eliminates:
- Global statistics paragraphs ("1.5 million cases per year worldwide...")
- Policy paragraphs ("WHO recommends nations implement...")
- Research methodology paragraphs
- Navigation text and footers that slip past the HTML cleaner

**Step 3: Tag each chunk with class label**

Each chunk gets metadata so the grader can do class-specific filtering:

```python
{
    "text": "Melanoma is a type of skin cancer...",
    "source": "nci",
    "source_url": "https://www.cancer.gov/...",
    "relevant_classes": ["mel"],        # Which of our 5 classes this chunk covers
    "content_type": "symptoms",         # symptoms / warning_signs / referral / general
}
```

### 10.5 The Grader

The grader is a small GPT-4o-mini call (cheap, fast) that scores each
retrieved chunk against the query context.

```python
GRADER_PROMPT = """
You are evaluating whether a retrieved medical text chunk is relevant
for explaining a skin lesion classification result to a patient.

Predicted class: {class_name}
Retrieved chunk: {chunk_text}
Source: {source}

Score this chunk on two criteria:
1. CLASS_MATCH: Does this chunk specifically discuss {class_name}? (yes/no)
2. USEFULNESS: Does it contain symptoms, warning signs, or referral guidance? (yes/no)

Return JSON only:
{{"class_match": true/false, "useful": true/false, "score": "RELEVANT" | "PARTIAL" | "IRRELEVANT"}}
"""
```

Scoring logic:
- `class_match=true AND useful=true` → RELEVANT — accept
- `class_match=true AND useful=false` → PARTIAL — accept but call another tool
- `class_match=false` → IRRELEVANT — discard, call next tool
- Max 3 tool calls per query — if still not RELEVANT after 3, use best PARTIAL

### 10.6 Agent Tool Calling Order

The agent has a priority order for each class based on which source covers
that class best:

```python
TOOL_PRIORITY = {
    "mel":   ["nci", "nhs", "who", "dermnet"],   # NCI has best melanoma patient info
    "bcc":   ["nhs", "nci", "dermnet", "who"],   # NHS has clear BCC guidance
    "akiec": ["nci", "dermnet", "nhs", "who"],   # NCI/DermNet best for pre-malignant
    "nv":    ["nhs", "dermnet", "nci", "who"],   # NHS good for "monitor at home"
    "bkl":   ["dermnet", "nhs", "nci", "who"],   # DermNet best for keratosis types
}
```

Agent flow in pseudocode:

```python
def agentic_rag(class_name: str, confidence: float) -> list[Chunk]:
    tools = TOOL_PRIORITY[class_name]
    accepted_chunks = []
    calls_made = 0
    max_calls = 3

    for tool_name in tools:
        if calls_made >= max_calls:
            break
        if len(accepted_chunks) >= 2:  # Have enough good chunks
            break

        chunks = query_collection(tool_name, class_name)
        calls_made += 1

        for chunk in chunks:
            score = grader(class_name, chunk)
            if score == "RELEVANT":
                accepted_chunks.append(chunk)
            elif score == "PARTIAL" and len(accepted_chunks) < 2:
                accepted_chunks.append(chunk)
            # IRRELEVANT: discard, continue to next tool

    return accepted_chunks  # 2-3 high-quality, class-specific chunks
```

### 10.7 Final LLM Call

Only after the grader has accepted chunks does GPT-4o get called:

```python
# LLM receives ONLY graded, accepted chunks
# It cannot see rejected chunks
# It is explicitly told the class and confidence

FINAL_PROMPT = f"""
You are a medical screening assistant explaining a skin lesion result.

Predicted class: {class_name} (Confidence: {confidence:.0%})
Graded medical context (use ONLY this — do not add outside information):

{format_chunks(accepted_chunks)}

Provide:
1. What {class_name} generally looks like / means (2 sentences max)
2. Warning signs specific to {class_name} (bullet list, max 4 points)
3. Recommended next step (one of: monitor at home / see GP within a month /
   see dermatologist within 2 weeks / see dermatologist urgently)
4. Sources used (name + URL for each chunk)

Never diagnose. Never say "you have {class_name}".
Never add information not present in the context above.
"""
```

### 10.8 Why This is Better Than Simple RAG

| Simple RAG | Agentic RAG (this design) |
|---|---|
| One flat collection queried | Separate collection per source (tool) |
| Returns top-k by vector similarity | Returns chunks graded as RELEVANT to the specific class |
| No feedback loop | Loops back to call another tool if chunks are poor |
| LLM may hallucinate from weak retrieval | LLM only sees grader-accepted chunks |
| No source prioritization | Source priority tuned per class |
| Whole pages dumped in | Only class-relevant sections stored |

### 10.9 Cost Estimate

Per user query:
- Embedding query: ~$0.00001 (negligible)
- Grader calls (GPT-4o-mini, ~100 tokens each, max 3): ~$0.001
- Final GPT-4o call (~800 tokens): ~$0.008
- **Total per query: ~$0.01**

Ingestion (one-time):
- Embedding ~100 filtered chunks: ~$0.002 total
- **One-time cost: pennies**

---

## 11. RAG Implementation Order

After the model is working (Phase 1 complete):

```
Step 1: Write ingest_rag.py
  - Fetch each URL from SOURCE_URLS
  - Clean HTML (remove nav, footer, tables of statistics)
  - Filter paragraphs by KEEP_SECTIONS keywords
  - Tag each paragraph with relevant_classes + content_type
  - Chunk into ~300 word pieces with 50-word overlap
  - Embed with OpenAI text-embedding-3-small
  - Store in separate ChromaDB collection per source

Step 2: Write services/rag.py
  - Implement query_collection(source, class_name) for each tool
  - Implement TOOL_PRIORITY routing

Step 3: Write services/grader.py
  - Implement GPT-4o-mini grader call
  - Parse JSON score response
  - Return RELEVANT / PARTIAL / IRRELEVANT

Step 4: Write services/agent.py
  - Implement the agentic_rag() loop
  - Tool calling order + early exit conditions
  - Fallback if all tools return IRRELEVANT

Step 5: Write services/llm.py
  - Build final prompt with accepted chunks
  - Call GPT-4o
  - Parse structured response

Step 6: Test the full pipeline
  - Test each class with the agent
  - Verify grader is correctly scoring chunks
  - Check that irrelevant chunks are actually being discarded
  - Verify sources are cited in the final output
```
