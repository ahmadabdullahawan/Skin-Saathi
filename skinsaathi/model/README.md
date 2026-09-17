# SkinSaathi — Model Training

This folder contains everything related to training the EfficientNet-B0 classifier.
All training should be done on **Kaggle** (free T4 GPU, 30hrs/week) or Google Colab.
Do not try to train locally unless you have a dedicated GPU.

---

## Training Strategy Overview

```
Stage 1: EfficientNet-B0 (ImageNet weights)
              ↓
         Fine-tune on HAM10000
         (7 classes, dermoscopic images)
              ↓
         Save checkpoint → efficientnet_ham10000.pt

Stage 2: Load efficientnet_ham10000.pt
              ↓
         Freeze all layers EXCEPT last 3 blocks + classifier head
              ↓
         Fine-tune on PAD-UFES-20
         (6 classes, smartphone images)
              ↓
         Save checkpoint → efficientnet_final.pt

Stage 3: Calibrate abstention threshold
              ↓
         Plot confidence vs accuracy on validation set
              ↓
         Pick threshold where accuracy > 85%
              ↓
         Save threshold value to config
```

---

## Why This Two-Stage Approach

HAM10000 is dermoscopic — taken with a professional dermatoscope under polarized
light at 10x magnification. PAD-UFES-20 is real smartphone photos from a Brazilian
clinic. They look fundamentally different.

A model trained only on HAM10000 will partially fail on phone photos because the
texture patterns it learned (subsurface structures, polarized reflections) don't
exist in phone images.

By fine-tuning the last 3-4 layers on PAD-UFES-20 we are telling the model:
"keep your general feature extraction, but relearn the final decision boundaries
for what these lesions look like in real photos."

This is called domain adaptation. It won't perfectly bridge the gap but it's
significantly better than HAM10000 alone — and it's the honest approach.

---

## Dataset 1 — HAM10000

### What It Is
- 10,015 dermoscopic images
- 7 classes: nv, mel, bkl, bcc, akiec, vasc, df
- Collected in Austria and Australia using professional dermatoscopes
- ~50%+ histopathology confirmed (biopsy)
- Severely imbalanced: 67% are nv (melanocytic nevus / common mole)

### Download Instructions

**Option A — Kaggle (recommended, easier)**

1. Go to https://www.kaggle.com/datasets/kmader/skin-cancer-mnist-ham10000
2. Click Download (requires free Kaggle account)
3. Extract to `model/data/ham10000/`

Expected structure after extraction:
```
model/data/ham10000/
├── HAM10000_metadata.csv
├── HAM10000_images_part1/
│   ├── ISIC_0024306.jpg
│   ├── ISIC_0024307.jpg
│   └── ... (~5000 images)
└── HAM10000_images_part2/
    ├── ISIC_0029306.jpg
    └── ... (~5000 images)
```

**Option B — Harvard Dataverse (official source)**

1. Go to https://dataverse.harvard.edu/dataset.xhtml?persistentId=doi:10.7910/DVN/DBW86T
2. Download all files
3. Extract to `model/data/ham10000/`

**Option C — Kaggle CLI (fastest)**

```bash
pip install kaggle
# Put your kaggle.json API key in ~/.kaggle/kaggle.json
kaggle datasets download -d kmader/skin-cancer-mnist-ham10000
unzip skin-cancer-mnist-ham10000.zip -d model/data/ham10000/
```

### Class Distribution (Know This Before Training)

| Code | Name | Count | % | Type |
|---|---|---|---|---|
| nv | Melanocytic Nevus | 6,705 | 67% | Benign |
| mel | Melanoma | 1,113 | 11% | ⚠️ Malignant |
| bkl | Benign Keratosis | 1,099 | 11% | Benign |
| bcc | Basal Cell Carcinoma | 514 | 5% | ⚠️ Malignant |
| akiec | Actinic Keratosis | 327 | 3% | Pre-malignant |
| vasc | Vascular Lesions | 142 | 1% | Benign |
| df | Dermatofibroma | 115 | 1% | Benign |

**Critical:** Split by `lesion_id`, NOT randomly. HAM10000 has duplicate
images of the same lesion. A random split leaks the same lesion into train
and test and inflates accuracy by ~10%. Always use the `lesion_id` column.

---

## Dataset 2 — PAD-UFES-20

### What It Is
- 2,298 smartphone clinical photos
- 6 classes: BCC, MEL, SCC, ACK, SEK, NEV
- Collected at Federal University of Espírito Santo, Brazil
- 58.4% biopsy confirmed; 100% of cancer cases confirmed
- 21 clinical metadata fields per patient

### Download Instructions

1. Go to https://data.mendeley.com/datasets/zr7vgbcyr2/1
2. Click Download All (free, no account needed)
3. Extract to `model/data/pad_ufes_20/`

Expected structure after extraction:
```
model/data/pad_ufes_20/
├── metadata.csv
└── images/
    ├── PAT_1_1_2.png
    ├── PAT_1_2_1.png
    └── ... (2298 images total)
```

### Class Mapping to HAM10000

When fine-tuning we need to map PAD classes to HAM classes:

| PAD Class | HAM Class | Action |
|---|---|---|
| NEV (Nevus) | nv | Direct map |
| MEL (Melanoma) | mel | Direct map |
| BCC (Basal Cell Carcinoma) | bcc | Direct map |
| ACK (Actinic Keratosis) | akiec | Very close — map |
| SEK (Seborrheic Keratosis) | bkl | Close enough — map |
| SCC (Squamous Cell Carcinoma) | — | New class — keep as separate output or map to akiec |

`df` and `vasc` from HAM have no PAD equivalent — they represent only 2%
of HAM data combined and will not be fine-tuned. This is acceptable.

---

## Training Environment — Use Kaggle

### Setup on Kaggle
1. Go to https://www.kaggle.com
2. Create a new Notebook
3. Set accelerator to GPU T4 x2 (free)
4. Upload both datasets or add as Kaggle dataset inputs
5. Run the training notebooks from `model/notebooks/`

### Why Kaggle over local
- Free T4 GPU (16GB VRAM) — enough for EfficientNet-B0
- Both HAM10000 and PAD-UFES-20 are available as Kaggle datasets
- No local GPU setup, no CUDA installation headaches
- 30 hours free GPU per week — enough for both training stages

---

## Training Configuration

### Stage 1 — HAM10000

```python
# Key hyperparameters
MODEL        = "efficientnet_b0"
PRETRAINED   = "imagenet"          # Starting point
IMAGE_SIZE   = 224
BATCH_SIZE   = 32
EPOCHS       = 30
LR           = 1e-3                # Stage 1 can use higher LR
OPTIMIZER    = "Adam"
LOSS         = "WeightedCrossEntropy"   # Handle class imbalance
SPLIT        = "by lesion_id"      # NOT random — prevent data leakage
TRAIN/VAL/TEST = 70/15/15
```

### Stage 2 — PAD-UFES-20 Fine-tune

```python
# Key hyperparameters
LOAD_FROM    = "efficientnet_ham10000.pt"
FROZEN       = "all except last 3 blocks + classifier head"
IMAGE_SIZE   = 224
BATCH_SIZE   = 16                  # Smaller because dataset is smaller
EPOCHS       = 20
LR           = 1e-4                # Lower LR — we're fine-tuning not training
OPTIMIZER    = "Adam"
LOSS         = "WeightedCrossEntropy"
AUGMENTATION = "aggressive"        # Flip, rotate, brightness, contrast, crop
                                   # More augmentation because only 2298 images
```

---

## Evaluation — What We Report

Do NOT report only overall accuracy. It is meaningless here because 67% of
HAM10000 is the same class (nv). A model that always predicts nv gets 67%
accuracy and is medically useless.

### Metrics to Report

1. **Macro F1-score** — treats all 7 classes equally, not fooled by imbalance
2. **Per-class Recall (Sensitivity)** — especially for mel and bcc (missing cancer is the worst outcome)
3. **Confusion Matrix** — shows which classes the model confuses with each other
4. **Abstention Rate** — what % of validation images fall below the confidence threshold
5. **Coverage vs Accuracy curve** — justifies the threshold choice
6. **ROC-AUC per class** — threshold-independent performance

### Abstention Threshold Selection

After training, run `src/threshold.py` or notebook `05_evaluate.ipynb`:

1. Run inference on the entire validation set
2. Collect confidence scores (max softmax probability) for every image
3. For each possible threshold from 0.5 to 0.99:
   - Calculate: what % of images would be accepted (coverage)
   - Calculate: what is the accuracy on only those accepted images
4. Plot coverage vs accuracy
5. Pick the threshold where accuracy on accepted images >= 85%
6. Record this threshold — it becomes the `CONFIDENCE_THRESHOLD` env variable

---

## Output Files

After training, you should have these files:

```
model/checkpoints/
├── efficientnet_ham10000.pt      # After Stage 1
├── efficientnet_final.pt         # After Stage 2 (this goes to backend)
└── training_log.csv              # Loss/accuracy per epoch

model/results/
├── confusion_matrix_ham.png
├── confusion_matrix_pad.png
├── metrics_report.txt            # Macro F1, per-class recall, etc.
├── coverage_vs_accuracy.png      # Threshold selection plot
└── threshold.txt                 # The chosen threshold value
```

Copy `efficientnet_final.pt` to `backend/data/model_weights/` before running the backend.
