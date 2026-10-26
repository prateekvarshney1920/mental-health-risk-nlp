"""Data preparation, cleaning, and leakage-safe dataset splitting pipeline. Phase 1B.

This module is responsible for:
1. Loading the raw dataset without modifying the underlying raw files.
2. Auditing duplicates and conflicting-label text groups.
3. Excluding ambiguous/conflicting label groups and recording removed records.
4. Deterministically deduplicating consistent-label text groups.
5. Applying conservative, auditable text normalization (Unicode NFKC, whitespace collapsing).
6. Producing a reproducible, stratified 80/10/10 Train/Validation/Test split
   with 0% cross-split text overlap.
7. Generating JSON reports for preprocessing and splitting.

Usage:
    python src/preprocess.py
    python src/preprocess.py --seed 42 --output-dir data/processed
"""

from __future__ import annotations

import argparse
import hashlib
import json
import unicodedata
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

RAW_DIR = Path(__file__).resolve().parents[1] / "data" / "raw"
PROCESSED_DIR = Path(__file__).resolve().parents[1] / "data" / "processed"
EVIDENCE_DATA_DIR = Path(__file__).resolve().parents[1] / "evidence" / "data"

MAIN_FILE = "mental_heath_unbanlanced.csv"  # Published filename with upstream typo
TEST_REF_FILE = "mental_health_combined_test.csv"
FEATURE_FILE = "mental_health_feature_engineered.csv"

TEXT_COLUMN = "text"
LABEL_COLUMN = "status"
ID_COLUMN = "Unique_ID"

VALID_CLASSES = ["Anxiety", "Depression", "Normal", "Suicidal"]


def compute_file_sha256(filepath: Path) -> str:
    """Compute sha256 checksum of a file."""
    hasher = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(65536):
            hasher.update(chunk)
    return hasher.hexdigest()


def normalize_text(text: str) -> str:
    """Conservatively normalize text for model input while preserving meaning.

    - Handles null/empty defensively.
    - Applies Unicode NFKC normalization.
    - Strips leading/trailing whitespace and collapses internal whitespace.
    - Preserves case, pronouns, negation words ('no', 'not', "can't"),
      emotional punctuation, and emojis.
    """
    if text is None or not isinstance(text, str):
        return ""
    normalized = unicodedata.normalize("NFKC", text)
    # Collapse multiple whitespace characters into single space
    return " ".join(normalized.split())


def load_raw_dataset(raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    """Load the main raw dataset into a DataFrame without altering raw disk files."""
    filepath = raw_dir / MAIN_FILE
    if not filepath.exists():
        raise FileNotFoundError(f"Raw main dataset not found at {filepath}")
    return pd.read_csv(filepath, keep_default_na=False, na_values=[], dtype=str)


def audit_and_clean_data(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Audit duplicates and label conflicts, exclude conflicts, and deduplicate consistent texts.

    Returns:
        clean_df: DataFrame with original columns + 'clean_text', deduplicated.
        report: Dictionary detailing raw metrics, conflicts, and deduplication results.
    """
    initial_rows = len(df)
    class_counts_raw = df[LABEL_COLUMN].value_counts().to_dict()

    # Step A: Compute normalized text
    df = df.copy()
    df["clean_text"] = df[TEXT_COLUMN].apply(normalize_text)

    # Step B: Identify text groups with conflicting labels
    grouped_labels = df.groupby("clean_text")[LABEL_COLUMN].nunique()
    conflicting_texts_series = grouped_labels[grouped_labels > 1]
    conflicting_text_set = set(conflicting_texts_series.index)

    conflicting_mask = df["clean_text"].isin(conflicting_text_set)
    conflicting_rows = df[conflicting_mask]
    num_conflicting_groups = len(conflicting_text_set)
    num_conflicting_rows = len(conflicting_rows)

    # Detailed record of conflicting groups
    conflicting_records = []
    for text_val in sorted(conflicting_text_set):
        sub = df[df["clean_text"] == text_val]
        conflicting_records.append(
            {
                "text_snippet": text_val[:100],
                "rows_count": len(sub),
                "unique_ids": sub[ID_COLUMN].tolist(),
                "labels": sorted(sub[LABEL_COLUMN].unique().tolist()),
            }
        )

    # Exclude conflicting rows
    df_no_conflicts = df[~conflicting_mask].copy()

    # Step C: Audit duplicate groups among consistent texts
    grouped_counts = df_no_conflicts.groupby("clean_text").size()
    consistent_dup_texts = set(grouped_counts[grouped_counts > 1].index)
    consistent_dup_rows = df_no_conflicts[
        df_no_conflicts["clean_text"].isin(consistent_dup_texts)
    ]
    num_consistent_dup_groups = len(consistent_dup_texts)
    num_consistent_dup_rows = len(consistent_dup_rows)

    # Deterministic deduplication: sort by clean_text and Unique_ID, then keep first
    df_clean = (
        df_no_conflicts.sort_values(by=["clean_text", ID_COLUMN])
        .drop_duplicates(subset=["clean_text"], keep="first")
        .reset_index(drop=True)
    )

    usable_rows = len(df_clean)
    num_redundant_rows_removed = (
        len(df_no_conflicts) - usable_rows
    )  # duplicates dropped
    class_counts_clean = df_clean[LABEL_COLUMN].value_counts().to_dict()

    audit_report = {
        "raw_total_rows": initial_rows,
        "raw_class_distribution": class_counts_raw,
        "conflicting_groups_count": num_conflicting_groups,
        "conflicting_rows_removed": num_conflicting_rows,
        "conflicting_groups_detail": conflicting_records,
        "consistent_duplicate_groups_count": num_consistent_dup_groups,
        "consistent_duplicate_rows_total": num_consistent_dup_rows,
        "redundant_rows_removed": num_redundant_rows_removed,
        "usable_rows": usable_rows,
        "clean_class_distribution": class_counts_clean,
        "normalization_rules": [
            "Unicode NFKC normalization",
            "Whitespace collapse and trim",
            "Preservation of case, negations, pronouns, and emotionally meaningful punctuation/emojis",
        ],
    }

    return df_clean, audit_report


def stratified_split_dataset(
    df: pd.DataFrame,
    train_ratio: float = 0.80,
    val_ratio: float = 0.10,
    test_ratio: float = 0.10,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Perform a reproducible, stratified train/validation/test split.

    Ensures 0% text overlap across splits.
    """
    assert (
        abs((train_ratio + val_ratio + test_ratio) - 1.0) < 1e-6
    ), "Ratios must sum to 1.0"

    rng = np.random.RandomState(seed)
    classes = sorted(df[LABEL_COLUMN].unique())

    train_indices: list[int] = []
    val_indices: list[int] = []
    test_indices: list[int] = []

    split_class_stats: dict[str, dict[str, int]] = {
        "train": {},
        "val": {},
        "test": {},
    }

    for c in classes:
        cls_indices = df[df[LABEL_COLUMN] == c].index.to_numpy().copy()
        rng.shuffle(cls_indices)
        n = len(cls_indices)

        n_test = int(round(n * test_ratio))
        n_val = int(round(n * val_ratio))
        # Ensure at least 1 sample if ratio > 0 and n is large enough
        if test_ratio > 0 and n_test == 0 and n >= 3:
            n_test = 1
        if val_ratio > 0 and n_val == 0 and n >= 3:
            n_val = 1

        test_idx = cls_indices[:n_test]
        val_idx = cls_indices[n_test : n_test + n_val]
        train_idx = cls_indices[n_test + n_val :]

        train_indices.extend(train_idx)
        val_indices.extend(val_idx)
        test_indices.extend(test_idx)

        split_class_stats["train"][c] = len(train_idx)
        split_class_stats["val"][c] = len(val_idx)
        split_class_stats["test"][c] = len(test_idx)

    # Deterministic shuffle within each split
    rng.shuffle(train_indices)
    rng.shuffle(val_indices)
    rng.shuffle(test_indices)

    train_df = df.loc[train_indices].reset_index(drop=True)
    val_df = df.loc[val_indices].reset_index(drop=True)
    test_df = df.loc[test_indices].reset_index(drop=True)

    # Verification of zero text overlap
    train_texts = set(train_df["clean_text"])
    val_texts = set(val_df["clean_text"])
    test_texts = set(test_df["clean_text"])

    overlap_train_val = len(train_texts.intersection(val_texts))
    overlap_train_test = len(train_texts.intersection(test_texts))
    overlap_val_test = len(val_texts.intersection(test_texts))

    split_report = {
        "random_seed": seed,
        "methodology": "Class-stratified deterministic split using NumPy RandomState",
        "split_ratios": {
            "train": train_ratio,
            "validation": val_ratio,
            "test": test_ratio,
        },
        "split_sizes": {
            "train": len(train_df),
            "validation": len(val_df),
            "test": len(test_df),
            "total": len(train_df) + len(val_df) + len(test_df),
        },
        "class_distributions": split_class_stats,
        "overlap_counts": {
            "train_val_overlap": overlap_train_val,
            "train_test_overlap": overlap_train_test,
            "val_test_overlap": overlap_val_test,
        },
    }

    return train_df, val_df, test_df, split_report


def run_pipeline(
    raw_dir: Path = RAW_DIR,
    processed_dir: Path = PROCESSED_DIR,
    evidence_dir: Path = EVIDENCE_DATA_DIR,
    seed: int = 42,
) -> dict[str, Any]:
    """Execute end-to-end data preparation, splitting, and reporting."""
    raw_main_path = raw_dir / MAIN_FILE
    if not raw_main_path.exists():
        raise FileNotFoundError(f"Missing raw main file: {raw_main_path}")

    # Record raw checksums before operation
    raw_checksums_before = {
        MAIN_FILE: compute_file_sha256(raw_main_path),
    }
    for ref_f in [TEST_REF_FILE, FEATURE_FILE]:
        p = raw_dir / ref_f
        if p.exists():
            raw_checksums_before[ref_f] = compute_file_sha256(p)

    df_raw = load_raw_dataset(raw_dir)
    df_clean, audit_report = audit_and_clean_data(df_raw)

    train_df, val_df, test_df, split_report = stratified_split_dataset(
        df_clean, seed=seed
    )

    # Save processed splits
    processed_dir.mkdir(parents=True, exist_ok=True)
    train_df.to_csv(processed_dir / "train.csv", index=False)
    val_df.to_csv(processed_dir / "val.csv", index=False)
    test_df.to_csv(processed_dir / "test.csv", index=False)

    # Verify raw checksums after operation
    raw_checksums_after = {
        MAIN_FILE: compute_file_sha256(raw_main_path),
    }
    for ref_f in [TEST_REF_FILE, FEATURE_FILE]:
        p = raw_dir / ref_f
        if p.exists():
            raw_checksums_after[ref_f] = compute_file_sha256(p)

    for k in raw_checksums_before:
        if raw_checksums_before[k] != raw_checksums_after.get(k):
            raise RuntimeError(f"FATAL: Raw file {k} was altered during processing!")

    # Attach raw verification to audit report
    audit_report["raw_checksums"] = raw_checksums_after
    audit_report["raw_integrity_verified"] = True

    # Save evidence reports
    evidence_dir.mkdir(parents=True, exist_ok=True)
    prep_report_path = evidence_dir / "preprocessing_report.json"
    with open(prep_report_path, "w", encoding="utf-8") as f:
        json.dump(audit_report, f, indent=2)

    split_report_path = evidence_dir / "split_report.json"
    with open(split_report_path, "w", encoding="utf-8") as f:
        json.dump(split_report, f, indent=2)

    return {
        "audit_report": audit_report,
        "split_report": split_report,
        "paths": {
            "train": str(processed_dir / "train.csv"),
            "val": str(processed_dir / "val.csv"),
            "test": str(processed_dir / "test.csv"),
            "preprocessing_report": str(prep_report_path),
            "split_report": str(split_report_path),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Phase 1B: Reproducible data preparation and stratified splitting."
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=RAW_DIR,
        help="Path to raw dataset directory",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROCESSED_DIR,
        help="Path to save processed CSV splits",
    )
    parser.add_argument(
        "--evidence-dir",
        type=Path,
        default=EVIDENCE_DATA_DIR,
        help="Path to save evidence JSON reports",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for deterministic stratified split",
    )

    args = parser.parse_args()
    results = run_pipeline(
        raw_dir=args.raw_dir,
        processed_dir=args.output_dir,
        evidence_dir=args.evidence_dir,
        seed=args.seed,
    )

    print("====================================================================")
    print("PHASE 1B PREPROCESSING & DATA SPLIT COMPLETE")
    print("====================================================================")
    audit = results["audit_report"]
    split = results["split_report"]
    print(f"Raw rows:                  {audit['raw_total_rows']}")
    print(
        f"Conflicting groups excluded: {audit['conflicting_groups_count']} groups ({audit['conflicting_rows_removed']} rows)"
    )
    print(
        f"Consistent duplicates dropped: {audit['redundant_rows_removed']} rows"
    )
    print(f"Usable clean rows:         {audit['usable_rows']}")
    print(
        f"Train / Val / Test rows:   {split['split_sizes']['train']} / {split['split_sizes']['validation']} / {split['split_sizes']['test']}"
    )
    print(
        f"Cross-split text overlap:  Train-Val: {split['overlap_counts']['train_val_overlap']}, Train-Test: {split['overlap_counts']['train_test_overlap']}, Val-Test: {split['overlap_counts']['val_test_overlap']}"
    )
    print(f"Raw checksums verified:    {audit['raw_integrity_verified']}")
    print(f"Processed files saved to:  {results['paths']['train']}, etc.")
    print(f"Reports saved to:          {results['paths']['preprocessing_report']}")


if __name__ == "__main__":
    main()
