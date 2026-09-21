"""Temperature scaling for the Stage 2 model, on the PAD-UFES-20 validation split.

Runs the model on the validation photos (read straight from the Mendeley zip, CPU is enough),
caches the raw scores (logits), fits one temperature T, and reports ECE before and after.
The test split is sealed: `get_logits` refuses it.

Usage (from the `model/` folder):
    python src/calibrate.py                              # the tuned 224 px model
    SKIN_RUN=stage2_320 python src/calibrate.py          # another run's checkpoint folder
    SKIN_TTA=1 python src/calibrate.py                   # average 4 flipped views of each photo
"""
import io
import json
import os
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from scipy.optimize import minimize_scalar
from torchvision import models, transforms as T

from make_pad_manifest import PAD_ZIP
from splits import MODEL_DIR, PAD_SPLITS

RUN = os.environ.get("SKIN_RUN", "stage2_v2")
TTA = os.environ.get("SKIN_TTA") == "1"
TAG = "_tta" if TTA else ""  # keeps test-time-augmentation outputs apart from the plain ones
CKPT = MODEL_DIR / "checkpoints" / RUN / "stage2_best.pt"
TEMPERATURE_JSON = CKPT.parent / f"temperature{TAG}.json"
RESULTS = MODEL_DIR / "results" / RUN
N_BINS = 10
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]


def val_transform(img_size: int):
    """Same preprocessing as validation in train_stage2.py."""
    return T.Compose([T.Resize((img_size, img_size)), T.ToTensor(), T.Normalize(MEAN, STD)])


def load_model(ckpt_path: Path = CKPT):
    ckpt = torch.load(ckpt_path, map_location="cpu")
    model = models.efficientnet_b0(weights=None)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, len(ckpt["classes"]))
    model.load_state_dict(ckpt["state_dict"])
    return model.eval(), ckpt["classes"], ckpt.get("img_size", 224)  # runs before the 320 px one did not record it


def tta_views(x: torch.Tensor):
    """Original, horizontal flip, vertical flip, both. A lesion has no 'right way up'."""
    return [x, x.flip(3), x.flip(2), x.flip(2).flip(3)]


def read_images_from_zip(needed: set) -> dict:
    """img_id -> PIL image, for the needed images only."""
    images = {}
    with zipfile.ZipFile(PAD_ZIP) as outer:
        for part in sorted(n for n in outer.namelist() if n.endswith(".zip")):
            with zipfile.ZipFile(io.BytesIO(outer.read(part))) as inner:
                for info in inner.infolist():
                    name = Path(info.filename).name
                    if name in needed:
                        images[name] = Image.open(io.BytesIO(inner.read(info))).convert("RGB")
    missing = needed - set(images)
    assert not missing, f"{len(missing)} images not found in the zip, e.g. {sorted(missing)[:3]}"
    return images


def get_logits(split: str = "val", refresh: bool = False, tta: bool = None, final_test: bool = False):
    """Return (img_ids, logits [N, C], labels [N], classes). Cached in results/<run>/.

    The test split is sealed: only evaluate.py may ask for it, with final_test=True.
    """
    if split == "test" and not final_test:
        raise ValueError("The test split is sealed. Use it once, at the very end, in evaluate.py.")
    if split not in ("val", "test"):
        raise ValueError(f"unknown split {split!r}")
    tta = TTA if tta is None else tta
    cache = RESULTS / f"pad_{split}_logits{'_tta' if tta else ''}.npz"
    model, classes, img_size = load_model()
    val_tf = val_transform(img_size)
    if cache.exists() and not refresh:
        d = np.load(cache, allow_pickle=True)
        return d["img_ids"], d["logits"], d["labels"], classes

    df = pd.read_csv(PAD_SPLITS)
    df = df[df["split"] == split].reset_index(drop=True)
    images = read_images_from_zip(set(df["img_id"]))
    class_to_idx = {c: i for i, c in enumerate(classes)}
    labels = df["diagnostic"].map(class_to_idx).to_numpy()
    logits = []
    with torch.no_grad():
        for i in range(0, len(df), 32):
            batch = torch.stack([val_tf(images[j]) for j in df["img_id"][i:i + 32]])
            views = tta_views(batch) if tta else [batch]
            logits.append(torch.stack([model(v) for v in views]).mean(0).numpy())  # average the raw scores
    logits = np.concatenate(logits)
    RESULTS.mkdir(parents=True, exist_ok=True)
    np.savez(cache, img_ids=df["img_id"].to_numpy(), logits=logits, labels=labels)
    return df["img_id"].to_numpy(), logits, labels, classes


def softmax(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    z = logits / temperature
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def nll(logits: np.ndarray, labels: np.ndarray, temperature: float) -> float:
    p = softmax(logits, temperature)
    return float(-np.log(p[np.arange(len(labels)), labels] + 1e-12).mean())


def fit_temperature(logits: np.ndarray, labels: np.ndarray) -> float:
    return float(minimize_scalar(lambda t: nll(logits, labels, t), bounds=(0.05, 10.0), method="bounded").x)


def reliability_bins(probs: np.ndarray, labels: np.ndarray, n_bins: int = N_BINS):
    """Per confidence bin: (mean confidence, accuracy, count)."""
    conf, pred = probs.max(axis=1), probs.argmax(axis=1)
    correct = (pred == labels).astype(float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    out = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        out.append((conf[m].mean(), correct[m].mean(), int(m.sum())) if m.any() else (np.nan, np.nan, 0))
    return out


def ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = N_BINS) -> float:
    """Expected calibration error: average gap between claimed confidence and real accuracy."""
    bins = reliability_bins(probs, labels, n_bins)
    n = sum(b[2] for b in bins)
    return float(sum(abs(c - a) * k / n for c, a, k in bins if k))


def cross_validated_ece(logits: np.ndarray, labels: np.ndarray, folds: int = 5, seed: int = 42) -> float:
    """Fit T on part of the val photos and measure ECE on the rest, so the score is not in-sample."""
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(labels))
    probs = np.zeros_like(logits)
    for k in range(folds):
        test = idx[k::folds]
        train = np.setdiff1d(idx, test)
        probs[test] = softmax(logits[test], fit_temperature(logits[train], labels[train]))
    return ece(probs, labels)


def plot_reliability(before: np.ndarray, after: np.ndarray, labels: np.ndarray, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(9, 4.2), sharey=True)
    for ax, probs, title in ((axes[0], before, "Before (T = 1)"), (axes[1], after, "After temperature scaling")):
        bins = reliability_bins(probs, labels)
        conf = [b[0] for b in bins if b[2]]
        acc = [b[1] for b in bins if b[2]]
        size = [b[2] for b in bins if b[2]]
        ax.plot([0, 1], [0, 1], "--", color="gray", label="perfectly calibrated")
        ax.scatter(conf, acc, s=[20 + 3 * k for k in size], color="#1f77b4", label="model (bigger dot = more photos)")
        ax.set_title(f"{title}\nECE = {ece(probs, labels):.3f}")
        ax.set_xlabel("confidence the model claimed")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
    axes[0].set_ylabel("how often it was actually right")
    axes[0].legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    img_ids, logits, labels, classes = get_logits("val")
    print(f"validation photos: {len(labels)}   classes: {classes}")

    t = fit_temperature(logits, labels)
    before, after = softmax(logits), softmax(logits, t)
    assert (before.argmax(1) == after.argmax(1)).all(), "temperature scaling must not change predictions"
    accuracy = float((before.argmax(1) == labels).mean())

    summary = {
        "temperature": round(t, 4),
        "val_photos": int(len(labels)),
        "accuracy_unchanged": round(accuracy, 4),
        "nll_before": round(nll(logits, labels, 1.0), 4),
        "nll_after": round(nll(logits, labels, t), 4),
        "ece_before": round(ece(before, labels), 4),
        "ece_after_in_sample": round(ece(after, labels), 4),
        "ece_after_cross_validated": round(cross_validated_ece(logits, labels), 4),
        "mean_confidence_before": round(float(before.max(1).mean()), 4),
        "mean_confidence_after": round(float(after.max(1).mean()), 4),
    }
    for k, v in summary.items():
        print(f"  {k:28s} {v}")

    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / f"calibration{TAG}.json").write_text(json.dumps(summary, indent=2))
    TEMPERATURE_JSON.write_text(json.dumps({"temperature": summary["temperature"], "fit_on": "PAD-UFES-20 val", "n": summary["val_photos"]}, indent=2))
    plot_reliability(before, after, labels, RESULTS / f"reliability_diagram{TAG}.png")
    print(f"\nsaved {RESULTS / f"calibration{TAG}.json"}, {TEMPERATURE_JSON}, {RESULTS / f'reliability_diagram{TAG}.png'}")
