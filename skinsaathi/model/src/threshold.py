"""Abstention threshold sweep on the calibrated PAD-UFES-20 validation predictions.

For each confidence threshold: how many photos the app would still answer (coverage), how often
those answers are right, and how many real cancers would be wrongly called benign.
This script only measures. Choosing the threshold is a decision made by looking at this table.

Usage (from the `model/` folder):
    python src/threshold.py
"""
import json

import numpy as np
import pandas as pd

from calibrate import CKPT, RESULTS, TAG, TEMPERATURE_JSON, get_logits, softmax

DANGEROUS = {"MEL", "BCC", "SCC", "ACK"}  # PLAN.md: never "monitor at home" (ACK = akiec)
BENIGN = {"NEV", "SEK"}
THRESHOLDS = np.round(np.arange(0.50, 0.995, 0.01), 2)


def sweep(probs: np.ndarray, labels: np.ndarray, classes: list) -> pd.DataFrame:
    conf, pred = probs.max(1), probs.argmax(1)
    correct = pred == labels
    names = np.array(classes)
    dangerous_true = np.isin(names[labels], list(DANGEROUS))
    benign_pred = np.isin(names[pred], list(BENIGN))
    rows = []
    for t in THRESHOLDS:
        attempted = conf >= t
        n = int(attempted.sum())
        rows.append({
            "threshold": t,
            "answered": n,
            "coverage": n / len(labels),
            "abstain_rate": 1 - n / len(labels),
            "accuracy_on_answered": float(correct[attempted].mean()) if n else np.nan,
            "cancer_called_benign": int((attempted & dangerous_true & benign_pred).sum()),
            "dangerous_photos_answered": int((attempted & dangerous_true).sum()),
        })
    return pd.DataFrame(rows)


def plot(table: pd.DataFrame, path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6, 4.2))
    ax.plot(table["coverage"], table["accuracy_on_answered"], marker="o", ms=3)
    for t in (0.5, 0.6, 0.7, 0.8, 0.9):
        r = table[table["threshold"] == t].iloc[0]
        ax.annotate(f"{t:.1f}", (r["coverage"], r["accuracy_on_answered"]), textcoords="offset points", xytext=(5, 4), fontsize=8)
    ax.set_xlabel("coverage (share of photos the app answers)")
    ax.set_ylabel("accuracy on the answered photos")
    ax.set_title("More abstention -> more accurate answers")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    _, logits, labels, classes = get_logits("val")
    t = json.loads(TEMPERATURE_JSON.read_text())["temperature"]
    table = sweep(softmax(logits, t), labels, classes)
    table.to_csv(RESULTS / f"threshold_sweep{TAG}.csv", index=False)
    plot(table, RESULTS / f"coverage_vs_accuracy{TAG}.png")

    print(f"calibrated with T = {t}; {len(labels)} validation photos\n")
    show = table[table["threshold"].isin([0.5, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95])].copy()
    for c in ("coverage", "abstain_rate", "accuracy_on_answered"):
        show[c] = show[c].map("{:.0%}".format)
    print(show.to_string(index=False))
    never_abstain = (softmax(logits, t).argmax(1) == labels).mean()
    print(f"\nnever abstaining: accuracy {never_abstain:.1%} on all {len(labels)} photos")
    print(f"saved {RESULTS / f"threshold_sweep{TAG}.csv"} and {RESULTS / f"coverage_vs_accuracy{TAG}.png"}")
