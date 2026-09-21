import pandas as pd
import pytest

from splits import HAM_META, PAD_META, assert_no_overlap, group_split, make_ham_splits, make_pad_splits

needs_ham = pytest.mark.skipif(not HAM_META.exists(), reason="HAM10000 metadata not downloaded")
needs_pad = pytest.mark.skipif(not PAD_META.exists(), reason="PAD-UFES-20 metadata not downloaded")


def test_assert_no_overlap_catches_leak():
    df = pd.DataFrame({"lesion_id": ["a", "a", "b"], "split": ["train", "val", "test"]})
    with pytest.raises(AssertionError):
        assert_no_overlap(df, "lesion_id")


def test_group_split_keeps_groups_together():
    df = pd.DataFrame({"g": [i // 3 for i in range(300)], "y": [(i // 3) % 2 for i in range(300)]})
    df["split"] = group_split(df, "g", "y")
    assert_no_overlap(df, "g")
    assert set(df["split"]) == {"train", "val", "test"}


@needs_ham
def test_ham_no_lesion_in_two_splits():
    splits = make_ham_splits()
    assert splits.groupby("lesion_id")["split"].nunique().max() == 1


@needs_ham
def test_ham_covers_every_image_exactly_once():
    meta = pd.read_csv(HAM_META)
    splits = make_ham_splits()
    assert len(splits) == len(meta)
    assert splits["image_id"].is_unique
    assert set(splits["image_id"]) == set(meta["image_id"])
    assert splits["split"].isin(["train", "val", "test"]).all()


@needs_ham
def test_ham_every_class_in_every_split():
    splits = make_ham_splits()
    counts = pd.crosstab(splits["dx"], splits["split"])
    assert (counts > 0).all().all(), counts


@needs_ham
def test_ham_split_is_deterministic():
    a = make_ham_splits()
    b = make_ham_splits()
    assert a["split"].equals(b["split"])


@needs_pad
def test_pad_no_patient_in_two_splits():
    splits = make_pad_splits()
    assert splits.groupby("patient_id")["split"].nunique().max() == 1


@needs_pad
def test_pad_no_lesion_in_two_splits():
    splits = make_pad_splits()
    assert splits.groupby(["patient_id", "lesion_id"])["split"].nunique().max() == 1


@needs_pad
def test_pad_covers_every_image_exactly_once():
    meta = pd.read_csv(PAD_META)
    splits = make_pad_splits()
    assert len(splits) == len(meta)
    assert splits["img_id"].is_unique
    assert set(splits["img_id"]) == set(meta["img_id"])
    assert splits["split"].isin(["train", "val", "test"]).all()


@needs_pad
def test_pad_every_class_in_every_split():
    splits = make_pad_splits()
    counts = pd.crosstab(splits["diagnostic"], splits["split"])
    assert (counts > 0).all().all(), counts


@needs_pad
def test_pad_split_is_deterministic():
    a = make_pad_splits()
    b = make_pad_splits()
    assert a["split"].equals(b["split"])
