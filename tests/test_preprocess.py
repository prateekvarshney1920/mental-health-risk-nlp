"""Unit and integration tests for the preprocessing and splitting pipeline. Phase 1B."""

from pathlib import Path
import pytest
import pandas as pd
import numpy as np

from src.preprocess import (
    normalize_text,
    audit_and_clean_data,
    stratified_split_dataset,
    compute_file_sha256,
    MAIN_FILE,
    TEST_REF_FILE,
    FEATURE_FILE,
    RAW_DIR,
    PROCESSED_DIR,
    VALID_CLASSES,
)


@pytest.fixture
def sample_toy_df():
    """Toy DataFrame containing consistent rows, duplicates, and planted conflicting labels."""
    return pd.DataFrame(
        {
            "Unique_ID": ["1", "2", "3", "4", "5", "6", "7"],
            "text": [
                "I feel completely fine today.",
                "I feel completely fine today.",  # Duplicate consistent
                "I am feeling very anxious.",
                "I am feeling very anxious.",  # Duplicate consistent
                "I don't know if I can go on.",  # Conflicting text with 6
                "I don't know if I can go on.",  # Conflicting text with 5
                "Just had a good lunch with friends.",
            ],
            "status": [
                "Normal",
                "Normal",
                "Anxiety",
                "Anxiety",
                "Depression",
                "Suicidal",  # Planted conflict
                "Normal",
            ],
        }
    )


def test_normalize_text_behavior():
    # Null / Non-string safety
    assert normalize_text(None) == ""
    assert normalize_text(123) == ""

    # Whitespace collapsing
    raw = "  Hello \n\n world! \t How   are you?  "
    assert normalize_text(raw) == "Hello world! How are you?"

    # Preserves negations and emotional cues
    sample = "I can't take this anymore... Not feeling good :("
    assert normalize_text(sample) == "I can't take this anymore... Not feeling good :("


def test_audit_and_clean_handles_conflicts_and_duplicates(sample_toy_df):
    clean_df, report = audit_and_clean_data(sample_toy_df)

    # Raw rows = 7
    assert report["raw_total_rows"] == 7
    # 1 conflicting group with 2 rows removed
    assert report["conflicting_groups_count"] == 1
    assert report["conflicting_rows_removed"] == 2

    # Among remaining 5 rows: 2 duplicates dropped, leaving 3 clean rows
    assert report["redundant_rows_removed"] == 2
    assert report["usable_rows"] == 3
    assert len(clean_df) == 3

    # Check that conflicting text was completely excluded
    conflicting_snippet = "I don't know if I can go on."
    assert conflicting_snippet not in clean_df["clean_text"].values

    # Check deterministic deduplication kept exactly one Normal and one Anxiety
    assert dict(clean_df["status"].value_counts()) == {"Normal": 2, "Anxiety": 1}


def test_stratified_split_zero_overlap():
    # Construct a synthetic balanced dataset divisible by 10
    texts = [f"Text item number {i}" for i in range(80)]
    statuses = ["Normal"] * 20 + ["Depression"] * 20 + ["Anxiety"] * 20 + ["Suicidal"] * 20
    df = pd.DataFrame({"Unique_ID": [str(i) for i in range(80)], "clean_text": texts, "status": statuses})

    train_df, val_df, test_df, report = stratified_split_dataset(df, seed=42)

    # Check sizes (80 / 10 / 10 proportions for 20 per class -> 16 train, 2 val, 2 test per class -> 64, 8, 8)
    assert len(train_df) == 64
    assert len(val_df) == 8
    assert len(test_df) == 8

    # Check zero overlap
    train_texts = set(train_df["clean_text"])
    val_texts = set(val_df["clean_text"])
    test_texts = set(test_df["clean_text"])

    assert len(train_texts.intersection(val_texts)) == 0
    assert len(train_texts.intersection(test_texts)) == 0
    assert len(val_texts.intersection(test_texts)) == 0


def test_stratified_split_is_deterministic():
    texts = [f"Item {i}" for i in range(60)]
    statuses = ["Normal"] * 30 + ["Depression"] * 30
    df = pd.DataFrame({"Unique_ID": [str(i) for i in range(60)], "clean_text": texts, "status": statuses})

    train1, val1, test1, _ = stratified_split_dataset(df, seed=99)
    train2, val2, test2, _ = stratified_split_dataset(df, seed=99)

    pd.testing.assert_frame_equal(train1, train2)
    pd.testing.assert_frame_equal(val1, val2)
    pd.testing.assert_frame_equal(test1, test2)


def test_processed_split_files_on_disk():
    train_p = PROCESSED_DIR / "train.csv"
    val_p = PROCESSED_DIR / "val.csv"
    test_p = PROCESSED_DIR / "test.csv"

    assert train_p.exists()
    assert val_p.exists()
    assert test_p.exists()

    df_train = pd.read_csv(train_p, dtype=str)
    df_val = pd.read_csv(val_p, dtype=str)
    df_test = pd.read_csv(test_p, dtype=str)

    # Check expected columns
    for d in [df_train, df_val, df_test]:
        assert "Unique_ID" in d.columns
        assert "text" in d.columns
        assert "status" in d.columns
        assert "clean_text" in d.columns

    # Verify labels are strictly valid classes
    for d in [df_train, df_val, df_test]:
        for label in d["status"].unique():
            assert label in VALID_CLASSES

    # Verify 0% cross-split leakage on disk files
    train_set = set(df_train["clean_text"])
    val_set = set(df_val["clean_text"])
    test_set = set(df_test["clean_text"])

    assert len(train_set.intersection(val_set)) == 0
    assert len(train_set.intersection(test_set)) == 0
    assert len(val_set.intersection(test_set)) == 0


def test_raw_files_unaltered():
    """Verify raw files exist and have not been mutated."""
    raw_main = RAW_DIR / MAIN_FILE
    assert raw_main.exists()
    # Verified hash from Phase 1A audit
    expected_main_hash = "d41cdc3ec3b8dde8f5553accaccd1a01a59c1440d83d7af6856fab77605c9471"
    assert compute_file_sha256(raw_main) == expected_main_hash
