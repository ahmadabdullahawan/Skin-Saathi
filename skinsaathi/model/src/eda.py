"""Quick exploratory look at both datasets' metadata.

Usage (from the `model/` folder):
    python src/eda.py
"""
import pandas as pd

from splits import HAM_META, HAM_SPLITS, PAD_META, PAD_SPLITS


def section(title: str) -> None:
    print(f"\n{'=' * 8} {title} {'=' * 8}")


def class_table(df: pd.DataFrame, label: str, split_path) -> None:
    counts = df[label].value_counts()
    share = (counts / len(df) * 100).round(1)
    print(pd.DataFrame({"images": counts, "share_%": share}))
    print(f"imbalance ratio (largest / smallest class): {counts.max() / counts.min():.0f}x")
    print(f"'always predict {counts.index[0]}' would score {share.iloc[0]}% accuracy")
    splits = pd.read_csv(split_path)
    print("\nper-split share of each class (%):")
    print((pd.crosstab(splits[label], splits["split"], normalize="index") * 100).round(1))


def ham() -> None:
    section("HAM10000 (dermoscopic)")
    df = pd.read_csv(HAM_META)
    print(f"images: {len(df)}   lesions: {df.lesion_id.nunique()}")
    per_lesion = df.groupby("lesion_id").size()
    print(f"lesions with >1 photo: {(per_lesion > 1).sum()} ({(per_lesion > 1).mean() * 100:.0f}%), max photos of one lesion: {per_lesion.max()}")
    print("\nmissing values:\n", df.isna().sum()[lambda s: s > 0].to_string() or "none")
    print("\nage:", df.age.describe().round(1)[["min", "50%", "max"]].to_dict())
    print("sex:", df.sex.value_counts().to_dict())
    print("how diagnosis was confirmed (dx_type):", df.dx_type.value_counts().to_dict())
    print()
    class_table(df, "dx", HAM_SPLITS)


def pad() -> None:
    section("PAD-UFES-20 (smartphone)")
    df = pd.read_csv(PAD_META)
    print(f"images: {len(df)}   patients: {df.patient_id.nunique()}   lesions: {df.groupby(['patient_id', 'lesion_id']).ngroups}")
    per_patient = df.groupby("patient_id").size()
    print(f"photos per patient: median {per_patient.median():.0f}, max {per_patient.max()}")
    miss = (df.isna().mean() * 100).round(0)
    print("\nmissing values (%), only columns with >0:\n", miss[miss > 0].sort_values(ascending=False).to_string())
    print("\nage:", df.age.describe().round(1)[["min", "50%", "max"]].to_dict())
    print("biopsy-confirmed:", df.biopsed.value_counts().to_dict())
    print("\nbiopsy-confirmed by diagnosis:")
    print(pd.crosstab(df.diagnostic, df.biopsed))
    print("\nthe four warning-sign answers, by diagnosis (% answering True):")
    flags = ["itch", "grew", "bleed", "changed", "hurt"]
    print((df.groupby("diagnostic")[flags].apply(lambda g: g.astype(str).apply(lambda c: c.str.lower().eq("true").mean() * 100)).round(0)))
    print()
    class_table(df, "diagnostic", PAD_SPLITS)


if __name__ == "__main__":
    ham()
    pad()
