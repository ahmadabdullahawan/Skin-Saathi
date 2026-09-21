[README.md](https://github.com/user-attachments/files/32439780/README.md)

# SkinSaathi 🩺

**Confidence-Aware Skin Lesion Screening & Referral Assistant**

> Not a medical device. Screening support only.

---

## What It Does

A person uploads a photo of a skin lesion. SkinSaathi tells them:

- What the lesion pattern usually looks like
- How confident the model is (or says "I don't know" instead of guessing)
- Whether they should see a doctor and how urgently
- Where that information came from (WHO, NCI, NHS — not AI hallucination)

---

## What Makes It Different From a Kaggle Notebook

| Feature | Typical Kaggle Notebook | SkinSaathi |
|---|---|---|
| Confidence handling | Forces a prediction every time | Abstains when not confident |
| Explanation source | LLM makes things up | Retrieved from WHO / NCI / NHS only |
| Output framing | "You have X" | "This pattern is associated with X, see a doctor" |
| Training data | HAM10000 only (dermoscopic) | HAM10000 + PAD-UFES-20 (smartphone fine-tune) |

---

## Project Structure

```
skinsaathi/
│
├── model/                        # All ML training code — runs on Kaggle/Colab
│   ├── src/
│   │   ├── dataset.py            # HAM10000 + PAD-UFES-20 data loaders
│   │   ├── train_ham.py          # Stage 1: fine-tune EfficientNet-B0 on HAM10000
│   │   ├── train_pad.py          # Stage 2: fine-tune on PAD-UFES-20
│   │   ├── evaluate.py           # Confusion matrix, macro F1, per-class recall
│   │   └── threshold.py          # Calibrate abstention threshold on val set
│   ├── notebooks/
│   │   ├── 01_eda_ham10000.ipynb        # Explore HAM10000 class distribution
│   │   ├── 02_eda_pad_ufes20.ipynb     # Explore PAD-UFES-20
│   │   ├── 03_train_stage1.ipynb       # Train on HAM10000
│   │   ├── 04_train_stage2.ipynb       # Fine-tune on PAD-UFES-20
│   │   └── 05_evaluate.ipynb           # Full evaluation + threshold selection
│   ├── checkpoints/              # Saved .pt model files (git-ignored)
│   ├── results/                  # Confusion matrices, metric CSVs, plots
│   ├── data/
│   │   ├── ham10000/             # HAM10000 images + metadata (git-ignored)
│   │   └── pad_ufes_20/          # PAD-UFES-20 images + metadata (git-ignored)
│   ├── requirements.txt          # PyTorch, torchvision, pandas, etc.
│   └── README.md                 # Dataset download + training instructions
│
├── backend/                      # FastAPI — deployed on Railway
│   ├── main.py                   # App entry point, CORS, startup
│   ├── routes/
│   │   └── analyze.py            # POST /api/analyze
│   ├── services/
│   │   ├── quality_check.py      # OpenCV blur/brightness/size checks
│   │   ├── classifier.py         # EfficientNet-B0 inference wrapper
│   │   ├── rag.py                # ChromaDB retrieval
│   │   └── llm.py                # OpenAI GPT-4o prompt + call
│   ├── data/
│   │   ├── chroma_db/            # Persisted vector store (git-ignored)
│   │   └── model_weights/        # Final .pt checkpoint (git-ignored)
│   ├── scripts/
│   │   └── ingest_rag.py         # One-time: scrape → chunk → embed → store
│   ├── requirements.txt
│   └── .env.example              # Template for environment variables
│
├── frontend/                     # Next.js — deployed on Vercel
│   ├── app/
│   │   ├── page.tsx              # Upload screen
│   │   ├── result/page.tsx       # Result screen
│   │   └── layout.tsx            # Root layout with disclaimer
│   ├── components/
│   │   ├── ImageUploader.tsx
│   │   ├── ResultCard.tsx
│   │   ├── ConfidenceBar.tsx
│   │   ├── UrgencyBadge.tsx
│   │   ├── SourcesList.tsx
│   │   └── DisclaimerBanner.tsx
│   ├── lib/
│   │   └── api.ts                # Axios client → FastAPI backend
│   ├── types/
│   │   └── analysis.ts           # TypeScript types for API response
│   └── .env.example
│
├── docs/                         # Architecture diagrams and design assets
│
├── .gitignore
├── PLAN.md                       # Full strategy, decisions, and rationale
└── README.md                     # This file
```

---

## Tech Stack

| Layer | Technology |
|---|---|
| ML Model | EfficientNet-B0 (PyTorch) |
| Stage 1 training | HAM10000 (10,015 dermoscopic images, 7 classes) |
| Stage 2 fine-tune | PAD-UFES-20 (2,298 smartphone clinical images) |
| Image quality check | OpenCV |
| Embeddings | OpenAI text-embedding-3-small |
| LLM | OpenAI GPT-4o |
| Vector DB | ChromaDB (free, local, no Docker) |
| Backend | FastAPI + Uvicorn (Python 3.11) |
| Frontend | Next.js 14 + TypeScript + Tailwind CSS |
| Frontend deploy | Vercel |
| Backend deploy | Railway |

---

## Quick Start

### Prerequisites
- Python 3.11+
- Node.js 18+
- OpenAI API key
- Kaggle account (for dataset download)

### 1. Clone the repo

```bash
git clone https://github.com/YOUR_USERNAME/skinsaathi.git
cd skinsaathi
```

### 2. Train the model (on Kaggle — see model/README.md)

Follow `model/README.md` for full dataset download and training instructions.
After training, copy the final checkpoint to `backend/data/model_weights/efficientnet_final.pt`.

### 3. Run the backend locally

```bash
cd backend
python -m venv venv
venv\Scripts\activate        # Windows
pip install -r requirements.txt
cp .env.example .env         # Fill in your OPENAI_API_KEY
python scripts/ingest_rag.py # One-time: build the ChromaDB knowledge base
uvicorn main:app --reload
```

Backend runs at `http://localhost:8000`

### 4. Run the frontend locally

```bash
cd frontend
npm install
cp .env.example .env.local   # Set NEXT_PUBLIC_API_URL=http://localhost:8000
npm run dev
```

Frontend runs at `http://localhost:3000`

---

## Safety Disclaimer

1. This tool provides **screening support only** — not a medical diagnosis.
2. The AI can be wrong. A low-risk result does not mean the lesion is harmless.
3. If the lesion is **changing, bleeding, or painful**, see a doctor regardless of this tool.
4. Results are based on dermoscopic-style training data. Accuracy on regular phone photos may be lower.

---

## Known Limitations

- HAM10000 is dermoscopic (professional dermatoscope), not smartphone photos
- PAD-UFES-20 is Brazilian — skin tone distribution differs from Pakistani population
- Fine-tuning on 2,298 images is limited — model may overfit on PAD classes
- Not a clinical tool and not reviewed by dermatologists

---

## License

Academic / non-commercial use only (inherited from HAM10000 — CC BY-NC 4.0).
