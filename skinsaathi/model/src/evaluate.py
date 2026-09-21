"""Final evaluation of the locked model on PAD-UFES-20.

The test split is sealed and can be scored ONCE. This script refuses to score it a second time.
Use `val` to check the code first; only `test` is the real, final number.

Usage (from the `model/` folder):
    python src/evaluate.py val       # dry run on the validation split
    python src/evaluate.py test      # the one-shot final test
"""
import json
import re
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support, roc_auc_score, f1_score

from calibrate import RESULTS, RUN, TEMPERATURE_JSON, ece, get_logits, softmax
from splits import MODEL_DIR, PAD_SPLITS
from threshold import BENIGN, DANGEROUS, sweep

ENV_EXAMPLE = MODEL_DIR.parent / "backend" / ".env.example"
N_BOOT = 2000
SEED = 42


def read_threshold() -> float:
    """Single source of truth: the value the backend will use."""
    return float(re.search(r"^CONFIDENCE_THRESHOLD=([\d.]+)", ENV_EXAMPLE.read_text(), re.M).group(1))


def point_metrics(probs: np.ndarray, labels: np.ndarray, classes: list, thr: float) -> dict:
    pred, conf = probs.argmax(1), probs.max(1)
    present = np.unique(labels)
    answered = conf >= thr
    names = np.array(classes)
    dangerous_true = np.isin(names[labels], list(DANGEROUS))
    benign_pred = np.isin(names[pred], list(BENIGN))
    out = {
        "macro_F1": float(f1_score(labels, pred, labels=present, average="macro", zero_division=0)),
        "accuracy": float((pred == labels).mean()),
        "coverage": float(answered.mean()),
        "accuracy_on_answered": float((pred[answered] == labels[answered]).mean()) if answered.any() else float("nan"),
        "cancer_called_benign_when_answered": int((answered & dangerous_true & benign_pred).sum()),
    }
    for i, c in enumerate(classes):
        if (labels == i).any():
            out[f"recall_{c}"] = float((pred[labels == i] == i).mean())
    return out


def cluster_bootstrap(probs, labels, groups, classes, thr, n_boot=N_BOOT, seed=SEED) -> dict:
    """95% intervals from resampling PATIENTS (not photos): a patient's photos are not independent."""
    rng = np.random.default_rng(seed)
    by_patient = {g: np.flatnonzero(groups == g) for g in np.unique(groups)}
    keys = list(by_patient)
    draws = []
    for _ in range(n_boot):
        picked = rng.integers(0, len(keys), size=len(keys))  # patients drawn with replacement
        idx = np.concatenate([by_patient[keys[j]] for j in picked])
        draws.append(point_metrics(probs[idx], labels[idx], classes, thr))
    table = pd.DataFrame(draws)
    return {c: {"low": float(np.nanpercentile(table[c], 2.5)), "high": float(np.nanpercentile(table[c], 97.5)),
                "valid_resamples": int(table[c].notna().sum())} for c in table.columns}


def full_report(split: str) -> dict:
    df = pd.read_csv(PAD_SPLITS)
    df = df[df["split"] == split].reset_index(drop=True)
    img_ids, logits, labels, classes = get_logits(split, tta=False, final_test=True)
    assert list(img_ids) == list(df["img_id"]), "logit order does not match the split file"
    t = json.loads(TEMPERATURE_JSON.read_text())["temperature"]
    thr = read_threshold()
    probs = softmax(logits, t)

    pred = probs.argmax(1)
    p, r, f, support = precision_recall_fscore_support(labels, pred, labels=range(len(classes)), zero_division=0)
    per_class = {c: {"precision": float(p[i]), "recall": float(r[i]), "f1": float(f[i]), "photos": int(support[i])} for i, c in enumerate(classes)}
    auc = {c: float(roc_auc_score(labels == i, probs[:, i])) for i, c in enumerate(classes) if 0 < (labels == i).sum() < len(labels)}
    cm = pd.DataFrame(confusion_matrix(labels, pred, labels=range(len(classes))), index=classes, columns=classes)

    report = {
        "run": RUN, "split": split, "photos": int(len(labels)), "patients": int(df["patient_id"].nunique()),
        "temperature": t, "threshold": thr,
        "point": point_metrics(probs, labels, classes, thr),
        "ci95_patient_bootstrap": cluster_bootstrap(probs, labels, df["patient_id"].to_numpy(), classes, thr),
        "per_class_no_abstention": per_class, "roc_auc_ovr": auc,
        "ece_before_temperature": ece(softmax(logits), labels), "ece_after_temperature": ece(probs, labels),
        "confusion_matrix_rows_true_cols_pred": cm.to_dict("index"),
    }
    sweep(probs, labels, classes).to_csv(RESULTS / f"{split}_threshold_sweep.csv", index=False)
    return report, cm


def show(report: dict, cm: pd.DataFrame) -> None:
    ci, pt = report["ci95_patient_bootstrap"], report["point"]
    print(f"\n{report['run']} on the {report['split'].upper()} split: {report['photos']} photos, {report['patients']} patients")
    print(f"temperature {report['temperature']}, abstention threshold {report['threshold']}\n")
    print(f"{'metric':38s}{'value':>8s}   95% interval (resampling patients)")
    for k, v in pt.items():
        c = ci[k]
        note = "" if c["valid_resamples"] == N_BOOT else f"   [{c['valid_resamples']}/{N_BOOT} resamples usable]"
        val = f"{v:8d}" if isinstance(v, int) else f"{v:8.3f}"
        print(f"{k:38s}{val}   {c['low']:.3f} to {c['high']:.3f}{note}")
    print("\nper class, never abstaining:")
    print(pd.DataFrame(report["per_class_no_abstention"]).T.round(3).to_string())
    print("\nROC-AUC (one class vs the rest):", {k: round(v, 3) for k, v in report["roc_auc_ovr"].items()})
    print(f"calibration error (ECE): {report['ece_before_temperature']:.3f} before, {report['ece_after_temperature']:.3f} after temperature scaling")
    print("\nconfusion matrix (rows = true, cols = predicted):\n", cm)


if __name__ == "__main__":
    split = sys.argv[1] if len(sys.argv) > 1 else "val"
    if split not in ("val", "test"):
        raise SystemExit("usage: python src/evaluate.py [val|test]")
    out = RESULTS / f"final_{split}_report.json"
    if split == "test" and out.exists():
        raise SystemExit(f"REFUSING: the test split was already scored ({out}). Re-scoring it would make the number untrustworthy.")
    report, cm = full_report(split)
    RESULTS.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))
    show(report, cm)
    print(f"\nsaved {out}")
