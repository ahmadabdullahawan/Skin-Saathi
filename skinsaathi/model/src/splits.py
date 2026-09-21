"""Leakage-safe dataset splits.

HAM10000 is split by `lesion_id`: the same lesion is photographed several times,
so a random per-image split would put near-duplicates in train and validation.
PAD-UFES-20 is split by `patient_id`: one patient has several lesions and several
photos, so grouping by patient also keeps every lesion of that patient together.
Splits are stratified by diagnosis where the grouping allows it.

Usage (from the `model/` folder):
    python src/splits.py
"""
from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

MODEL_DIR = Path(__file__).resolve().parents[1]
HAM_META = MODEL_DIR / "data" / "ham10000" / "HAM10000_metadata.csv"
HAM_SPLITS = MODEL_DIR / "splits" / "ham10000_splits.csv"
PAD_META = MODEL_DIR / "data" / "pad_ufes_20" / "metadata.csv"
PAD_SPLITS = MODEL_DIR / "splits" / "pad_ufes_20_splits.csv"

SEED = 42
N_FOLDS = 10  # fold 0 -> test, fold 1 -> val, folds 2-9 -> train (80/10/10)


def group_split(df: pd.DataFrame, group_col: str, label_col: str, seed: int = SEED) -> pd.Series:
    """Return a Series of 'train' / 'val' / 'test', aligned to df.index.

    Every row sharing a `group_col` value lands in the same split.
    """
    splitter = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=seed)
    names = {0: "test", 1: "val"}
    split = pd.Series("train", index=df.index, name="split")
    for fold, (_, idx) in enumerate(splitter.split(df, df[label_col], groups=df[group_col])):
        if fold in names:
            split.iloc[idx] = names[fold]
    return split


def assert_no_overlap(df: pd.DataFrame, group_col: str, split_col: str = "split") -> None:
    """Raise if any `group_col` value appears in more than one split."""
    n_splits_per_group = df.groupby(group_col)[split_col].nunique()
    leaked = n_splits_per_group[n_splits_per_group > 1]
    if len(leaked):
        raise AssertionError(f"{len(leaked)} {group_col} values appear in more than one split, e.g. {list(leaked.index[:5])}")


def make_ham_splits(meta_path: Path = HAM_META, seed: int = SEED) -> pd.DataFrame:
    meta = pd.read_csv(meta_path)
    out = meta[["image_id", "lesion_id", "dx"]].copy()
    out["split"] = group_split(out, group_col="lesion_id", label_col="dx", seed=seed)
    assert_no_overlap(out, "lesion_id")
    return out


def make_pad_splits(meta_path: Path = PAD_META, seed: int = SEED) -> pd.DataFrame:
    meta = pd.read_csv(meta_path)
    out = meta[["img_id", "patient_id", "lesion_id", "diagnostic"]].copy()
    out["split"] = group_split(out, group_col="patient_id", label_col="diagnostic", seed=seed)
    assert_no_overlap(out, "patient_id")
    return out


def summarize(df: pd.DataFrame, label_col: str) -> None:
    print(pd.crosstab(df[label_col], df["split"], margins=True)[["train", "val", "test", "All"]])
    print("\nimage share:", (df["split"].value_counts(normalize=True).round(3)).to_dict())


if __name__ == "__main__":
    splits = make_ham_splits()
    HAM_SPLITS.parent.mkdir(parents=True, exist_ok=True)
    splits.to_csv(HAM_SPLITS, index=False)
    print(f"wrote {HAM_SPLITS} ({len(splits)} images)\n")
    summarize(splits, "dx")

    pad = make_pad_splits()
    pad.to_csv(PAD_SPLITS, index=False)
    print(f"\nwrote {PAD_SPLITS} ({len(pad)} images)\n")
    summarize(pad, "diagnostic")
