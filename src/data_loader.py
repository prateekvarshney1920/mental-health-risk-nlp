"""Load and validate the raw dataset. Phase 1A.

READ-ONLY. This module never writes to data/raw/ and never modifies a dataframe
it returns from disk. Preprocessing belongs to Phase 1B.

What it reports per file: shape, columns, dtypes, missing values, duplicate rows,
duplicate texts, empty and whitespace-only strings, label values and frequencies,
text length statistics, and counts of suspiciously short and long texts.

It also runs an exact-match leakage pre-check across the supplied train and test
files. Exact match only - no near-duplicate or semantic detection is performed,
and none should be claimed.

Usage:
    python src/data_loader.py
    python src/data_loader.py --json evidence/data/validation_report.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd

RAW_DIR = Path(__file__).resolve().parents[1] / "data" / "raw"

MAIN_FILE = "mental_heath_unbanlanced.csv"   # provider's spelling; do not correct
TEST_FILE = "mental_health_combined_test.csv"
FEATURE_FILE = "mental_health_feature_engineered.csv"

TEXT_COLUMN = "text"
LABEL_COLUMN = "status"

# Thresholds for flagging, not for filtering. Nothing is removed here.
SHORT_TEXT_CHARS = 10
LONG_TEXT_CHARS = 5000


def load_raw(filename: str, raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    """Load one raw CSV exactly as published.

    keep_default_na=False prevents pandas from turning strings such as "null",
    "NA" or "None" into NaN, which would silently alter the text column.
    Missing values are detected explicitly instead.
    """
    path = raw_dir / filename
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Run: python src/download_dataset.py --accept-license"
        )
    return pd.read_csv(path, keep_default_na=False, na_values=[], dtype=str)


def _text_stats(series: pd.Series) -> dict[str, Any]:
    lengths = series.str.len()
    if lengths.empty:
        return {"count": 0}
    return {
        "min_chars": int(lengths.min()),
        "max_chars": int(lengths.max()),
        "mean_chars": round(float(lengths.mean()), 2),
        "median_chars": float(lengths.median()),
        "p95_chars": float(lengths.quantile(0.95)),
        "suspiciously_short": int((lengths < SHORT_TEXT_CHARS).sum()),
        "suspiciously_long": int((lengths > LONG_TEXT_CHARS).sum()),
        "short_threshold_chars": SHORT_TEXT_CHARS,
        "long_threshold_chars": LONG_TEXT_CHARS,
    }


def validate_frame(df: pd.DataFrame, filename: str) -> dict[str, Any]:
    """Produce a validation report for one dataframe. Does not modify it."""
    report: dict[str, Any] = {
        "filename": filename,
        "rows": int(len(df)),
        "columns": int(df.shape[1]),
        "column_names": list(df.columns),
        "dtypes": {c: str(t) for c, t in df.dtypes.items()},
    }

    report["missing_values"] = {c: int(df[c].isna().sum()) for c in df.columns}
    report["duplicate_rows"] = int(df.duplicated().sum())

    if TEXT_COLUMN in df.columns:
        text = df[TEXT_COLUMN].fillna("")
        report["duplicate_texts"] = int(text.duplicated().sum())
        report["unique_texts"] = int(text.nunique())
        report["empty_strings"] = int((text == "").sum())
        report["whitespace_only"] = int(
            ((text.str.strip() == "") & (text != "")).sum()
        )
        report["text_stats"] = _text_stats(text)
    else:
        report["text_column_present"] = False

    if LABEL_COLUMN in df.columns:
        counts = df[LABEL_COLUMN].value_counts(dropna=False)
        total = int(counts.sum())
        report["label_values"] = sorted(str(v) for v in counts.index)
        report["label_counts"] = {str(k): int(v) for k, v in counts.items()}
        report["label_percentages"] = {
            str(k): round(100.0 * int(v) / total, 2) for k, v in counts.items()
        }
        report["n_classes"] = int(counts.shape[0])
        if counts.min() > 0:
            report["imbalance_ratio_max_over_min"] = round(
                float(counts.max()) / float(counts.min()), 2
            )
    else:
        report["label_column_present"] = False

    # Same text carrying more than one label: a labelling conflict, and a real
    # problem for any split, since it makes a portion of the task unlearnable.
    if TEXT_COLUMN in df.columns and LABEL_COLUMN in df.columns:
        grouped = df.groupby(TEXT_COLUMN)[LABEL_COLUMN].nunique()
        conflicting = grouped[grouped > 1]
        report["texts_with_conflicting_labels"] = int(len(conflicting))
        report["conflicting_label_examples"] = [
            str(t)[:120] for t in conflicting.index[:5]
        ]

    return report


def leakage_precheck(train: pd.DataFrame, test: pd.DataFrame) -> dict[str, Any]:
    """Exact-match overlap between the supplied train and test files.

    EXACT MATCH ONLY. This does not detect paraphrase, near-duplicates or
    semantic overlap, and no such claim may be made from its output.
    """
    train_text = set(train[TEXT_COLUMN].fillna("").str.strip())
    test_text = set(test[TEXT_COLUMN].fillna("").str.strip())
    overlap = train_text & test_text

    return {
        "method": "exact string match after stripping surrounding whitespace",
        "limitations": (
            "Exact match only. Near-duplicates, paraphrases and semantically "
            "overlapping posts are NOT detected. Absence of exact overlap does "
            "not establish absence of leakage."
        ),
        "train_unique_texts": len(train_text),
        "test_unique_texts": len(test_text),
        "overlapping_texts": len(overlap),
        "overlap_pct_of_test": (
            round(100.0 * len(overlap) / len(test_text), 2) if test_text else None
        ),
        "examples": [t[:120] for t in list(overlap)[:5]],
    }


def build_report(raw_dir: Path = RAW_DIR) -> dict[str, Any]:
    """Validate every available raw file and run the leakage pre-check."""
    report: dict[str, Any] = {"raw_dir": str(raw_dir), "files": {}, "notes": []}

    frames: dict[str, pd.DataFrame] = {}
    for filename in (MAIN_FILE, TEST_FILE, FEATURE_FILE):
        try:
            df = load_raw(filename, raw_dir)
        except FileNotFoundError as exc:
            report["files"][filename] = {"status": "missing", "error": str(exc)}
            continue
        frames[filename] = df
        report["files"][filename] = {"status": "ok",
                                     **validate_frame(df, filename)}

    if MAIN_FILE in frames and TEST_FILE in frames:
        report["leakage_precheck"] = leakage_precheck(
            frames[MAIN_FILE], frames[TEST_FILE]
        )
    else:
        report["leakage_precheck"] = {
            "status": "not run",
            "reason": "both the main and test files are required",
        }

    # Cross-check the feature file's real columns against the published list.
    documented = {
        "Unique_ID", "text", "status", "text_length", "word_count", "num_urls",
        "num_emojis", "num_special_chars", "num_excess_punct", "avg_word_length",
    }
    if FEATURE_FILE in frames:
        actual = set(frames[FEATURE_FILE].columns)
        undocumented = sorted(actual - documented)
        if undocumented:
            report["notes"].append(
                "Feature file contains columns not in the published column list: "
                + ", ".join(undocumented)
            )

    return report


def _print_report(report: dict[str, Any]) -> None:
    for filename, data in report["files"].items():
        print(f"\n{'=' * 68}\n{filename}\n{'=' * 68}")
        if data.get("status") != "ok":
            print(f"  MISSING - {data.get('error', 'not available')}")
            continue
        print(f"  rows x cols        {data['rows']:,} x {data['columns']}")
        print(f"  columns            {', '.join(data['column_names'])}")
        missing = {k: v for k, v in data["missing_values"].items() if v}
        print(f"  missing values     {missing or 'none'}")
        print(f"  duplicate rows     {data['duplicate_rows']:,}")
        if "duplicate_texts" in data:
            print(f"  duplicate texts    {data['duplicate_texts']:,}")
            print(f"  empty strings      {data['empty_strings']:,}")
            print(f"  whitespace only    {data['whitespace_only']:,}")
            s = data["text_stats"]
            print(f"  text length        min {s['min_chars']}  median "
                  f"{s['median_chars']}  mean {s['mean_chars']}  max {s['max_chars']}")
            print(f"  short / long       {s['suspiciously_short']:,} < "
                  f"{s['short_threshold_chars']} chars, "
                  f"{s['suspiciously_long']:,} > {s['long_threshold_chars']} chars")
        if "label_counts" in data:
            print("  label distribution")
            for label, count in sorted(data["label_counts"].items(),
                                       key=lambda kv: -kv[1]):
                pct = data["label_percentages"][label]
                print(f"      {label:<14} {count:>8,}  {pct:>6.2f}%")
            if "imbalance_ratio_max_over_min" in data:
                print(f"  imbalance ratio    "
                      f"{data['imbalance_ratio_max_over_min']}:1")
        if data.get("texts_with_conflicting_labels"):
            print(f"  CONFLICTING LABELS {data['texts_with_conflicting_labels']:,} "
                  "texts carry more than one label")

    leak = report.get("leakage_precheck", {})
    print(f"\n{'=' * 68}\nLEAKAGE PRE-CHECK (exact match only)\n{'=' * 68}")
    if leak.get("status") == "not run":
        print(f"  not run - {leak.get('reason')}")
    else:
        print(f"  overlapping texts  {leak['overlapping_texts']:,} "
              f"({leak['overlap_pct_of_test']}% of the test file)")
        print(f"  limitation         {leak['limitations']}")

    for note in report.get("notes", []):
        print(f"\nNOTE: {note}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", type=Path, default=None,
                        help="Also write the report as JSON to this path.")
    parser.add_argument("--raw-dir", type=Path, default=RAW_DIR)
    args = parser.parse_args(argv)

    report = build_report(args.raw_dir)
    _print_report(report)

    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"\nJSON report written to {args.json}")

    available = [f for f, d in report["files"].items() if d.get("status") == "ok"]
    if not available:
        print("\nNo raw files found. Run: "
              "python src/download_dataset.py --accept-license", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
