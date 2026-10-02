"""Tests for the Phase 1A validation layer.

Two groups:

1. Fixture tests - run anywhere. They use small synthetic CSVs written to a
   temporary directory, so the validation logic is exercised without the real
   dataset present. The fixture text is invented and resembles nothing in the
   real corpus.

2. Real-data tests - skipped automatically when data/raw/ is empty. They check
   the properties the real dataset must satisfy before Phase 1B may begin.

Run:  pytest tests/ -v
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data_loader import (  # noqa: E402
    LABEL_COLUMN,
    MAIN_FILE,
    TEST_FILE,
    TEXT_COLUMN,
    build_report,
    leakage_precheck,
    load_raw,
    validate_frame,
)

RAW_DIR = Path(__file__).resolve().parents[1] / "data" / "raw"
REAL_DATA_PRESENT = (RAW_DIR / MAIN_FILE).exists()
needs_real_data = pytest.mark.skipif(
    not REAL_DATA_PRESENT,
    reason="data/raw/ is empty; run src/download_dataset.py first",
)

LABELS = ["Normal", "Anxiety", "Depression", "Suicidal"]


# --------------------------------------------------------------------------
# fixtures
# --------------------------------------------------------------------------

@pytest.fixture
def fixture_dir(tmp_path: Path) -> Path:
    """A synthetic stand-in for data/raw/ with known, deliberate defects."""
    train = pd.DataFrame({
        TEXT_COLUMN: [
            "had a quiet week, nothing much to report",
            "could not sleep again, mind racing all night",
            "everything feels heavy and pointless lately",
            "had a quiet week, nothing much to report",   # exact duplicate
            "",                                            # empty string
            "   ",                                         # whitespace only
            "ok",                                          # very short
            "shared between files",                        # leaks into test
        ],
        LABEL_COLUMN: [
            "Normal", "Anxiety", "Depression", "Normal",
            "Normal", "Normal", "Normal", "Anxiety",
        ],
    })
    test = pd.DataFrame({
        TEXT_COLUMN: [
            "a different statement entirely",
            "shared between files",                        # the leak
            "another unrelated line of text",
            "one more unrelated line",
        ],
        LABEL_COLUMN: ["Normal", "Anxiety", "Depression", "Suicidal"],
    })
    train.to_csv(tmp_path / MAIN_FILE, index=False)
    test.to_csv(tmp_path / TEST_FILE, index=False)
    return tmp_path


# --------------------------------------------------------------------------
# loading
# --------------------------------------------------------------------------

def test_loads_a_csv(fixture_dir: Path) -> None:
    df = load_raw(MAIN_FILE, fixture_dir)
    assert len(df) == 8


def test_missing_file_raises_with_guidance(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="download_dataset"):
        load_raw(MAIN_FILE, tmp_path)


def test_na_like_strings_are_not_coerced(tmp_path: Path) -> None:
    """Text reading "null" or "NA" must survive as text, not become NaN."""
    pd.DataFrame({
        TEXT_COLUMN: ["null", "NA", "None", "nan"],
        LABEL_COLUMN: LABELS,
    }).to_csv(tmp_path / MAIN_FILE, index=False)

    df = load_raw(MAIN_FILE, tmp_path)
    assert df[TEXT_COLUMN].isna().sum() == 0
    assert df[TEXT_COLUMN].tolist() == ["null", "NA", "None", "nan"]


# --------------------------------------------------------------------------
# validation
# --------------------------------------------------------------------------

def test_detects_the_planted_defects(fixture_dir: Path) -> None:
    report = validate_frame(load_raw(MAIN_FILE, fixture_dir), MAIN_FILE)
    assert report["rows"] == 8
    assert report["duplicate_rows"] == 1
    assert report["duplicate_texts"] == 1
    assert report["empty_strings"] == 1
    assert report["whitespace_only"] == 1
    assert report["text_stats"]["suspiciously_short"] >= 3


def test_counts_labels(fixture_dir: Path) -> None:
    report = validate_frame(load_raw(MAIN_FILE, fixture_dir), MAIN_FILE)
    assert report["n_classes"] == 3
    assert report["label_counts"]["Normal"] == 5
    assert sum(report["label_counts"].values()) == report["rows"]
    assert abs(sum(report["label_percentages"].values()) - 100.0) < 0.01


def test_detects_conflicting_labels(tmp_path: Path) -> None:
    pd.DataFrame({
        TEXT_COLUMN: ["same text", "same text", "distinct text"],
        LABEL_COLUMN: ["Normal", "Depression", "Anxiety"],
    }).to_csv(tmp_path / MAIN_FILE, index=False)

    report = validate_frame(load_raw(MAIN_FILE, tmp_path), MAIN_FILE)
    assert report["texts_with_conflicting_labels"] == 1


def test_validation_does_not_modify_the_frame(fixture_dir: Path) -> None:
    df = load_raw(MAIN_FILE, fixture_dir)
    before = df.copy(deep=True)
    validate_frame(df, MAIN_FILE)
    pd.testing.assert_frame_equal(df, before)


def test_raw_file_is_not_written_to(fixture_dir: Path) -> None:
    """Phase 1A is read-only: the raw file's bytes must be unchanged."""
    path = fixture_dir / MAIN_FILE
    before = path.read_bytes()
    build_report(fixture_dir)
    assert path.read_bytes() == before


# --------------------------------------------------------------------------
# leakage pre-check
# --------------------------------------------------------------------------

def test_finds_the_planted_overlap(fixture_dir: Path) -> None:
    result = leakage_precheck(
        load_raw(MAIN_FILE, fixture_dir), load_raw(TEST_FILE, fixture_dir)
    )
    assert result["overlapping_texts"] == 1
    assert result["overlap_pct_of_test"] == 25.0


def test_reports_no_overlap_when_there_is_none(tmp_path: Path) -> None:
    pd.DataFrame({TEXT_COLUMN: ["alpha", "beta"],
                  LABEL_COLUMN: ["Normal", "Anxiety"]}
                 ).to_csv(tmp_path / MAIN_FILE, index=False)
    pd.DataFrame({TEXT_COLUMN: ["gamma", "delta"],
                  LABEL_COLUMN: ["Normal", "Anxiety"]}
                 ).to_csv(tmp_path / TEST_FILE, index=False)

    result = leakage_precheck(load_raw(MAIN_FILE, tmp_path),
                              load_raw(TEST_FILE, tmp_path))
    assert result["overlapping_texts"] == 0


def test_leakage_result_states_its_limitation(fixture_dir: Path) -> None:
    """Guards against the report ever implying semantic leakage detection."""
    result = leakage_precheck(
        load_raw(MAIN_FILE, fixture_dir), load_raw(TEST_FILE, fixture_dir)
    )
    assert "Exact match only" in result["limitations"]


# --------------------------------------------------------------------------
# full report
# --------------------------------------------------------------------------

def test_report_marks_absent_files_rather_than_failing(tmp_path: Path) -> None:
    report = build_report(tmp_path)
    assert all(f["status"] == "missing" for f in report["files"].values())
    assert report["leakage_precheck"]["status"] == "not run"


def test_report_is_json_serialisable(fixture_dir: Path) -> None:
    import json
    json.dumps(build_report(fixture_dir))


# --------------------------------------------------------------------------
# real data - skipped until the dataset is downloaded
# --------------------------------------------------------------------------

@needs_real_data
def test_real_main_file_loads() -> None:
    assert len(load_raw(MAIN_FILE)) > 0


@needs_real_data
def test_real_file_has_text_and_label_columns() -> None:
    df = load_raw(MAIN_FILE)
    assert TEXT_COLUMN in df.columns
    assert LABEL_COLUMN in df.columns


@needs_real_data
def test_real_labels_are_the_four_documented_classes() -> None:
    found = set(load_raw(MAIN_FILE)[LABEL_COLUMN].unique())
    assert found <= set(LABELS), f"unexpected labels: {found - set(LABELS)}"


@needs_real_data
def test_real_test_file_is_balanced_as_documented() -> None:
    """The provider states 248 samples per class. Verify rather than assume."""
    counts = load_raw(TEST_FILE)[LABEL_COLUMN].value_counts()
    assert counts.nunique() == 1, f"test file is not balanced: {counts.to_dict()}"
