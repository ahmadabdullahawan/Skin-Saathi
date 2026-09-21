"""Does test-time augmentation (averaging 4 flipped views) help? Validation split only.

Usage (from the `model/` folder):
    python src/compare_tta.py                       # current run (SKIN_RUN, default stage2_v2)
"""
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from calibrate import RUN, cross_validated_ece, ece, fit_temperature, get_logits, nll, softmax


def summarize(logits: np.ndarray, labels: np.ndarray, classes: list) -> dict:
    t = fit_temperature(logits, labels)
    probs = softmax(logits, t)
    pred, conf = probs.argmax(1), probs.max(1)
    recall = {c: float((pred[labels == i] == i).mean()) for i, c in enumerate(classes)}
    row = {
        "temperature": t,
        "macro_F1": f1_score(labels, pred, average="macro"),
        "accuracy": float((pred == labels).mean()),
        "recall_BCC": recall["BCC"], "recall_SCC": recall["SCC"], "recall_MEL": recall["MEL"],
        "NLL": nll(logits, labels, t),
        "ECE_cross_validated": cross_validated_ece(logits, labels),
    }
    for thr in (0.70, 0.75):
        answered = conf >= thr
        row[f"answers@{thr}"] = float(answered.mean())
        row[f"accuracy_when_answered@{thr}"] = float((pred[answered] == labels[answered]).mean())
    return row, pred


if __name__ == "__main__":
    _, lg_plain, y, classes = get_logits("val", tta=False)
    _, lg_tta, _, _ = get_logits("val", tta=True)
    plain, pred_plain = summarize(lg_plain, y, classes)
    tta, pred_tta = summarize(lg_tta, y, classes)
    table = pd.DataFrame({"plain": plain, "TTA (4 views)": tta}).round(3)
    print(f"run: {RUN}, {len(y)} validation photos\n")
    print(table.to_string())
    print(f"\nphotos where TTA changed the predicted class: {int((pred_plain != pred_tta).sum())} of {len(y)}")
