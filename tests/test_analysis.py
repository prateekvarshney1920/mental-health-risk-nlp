"""Tests for the post-hoc analyses (src/error_analysis.py, src/anxiety_artifact_check.py)."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.anxiety_artifact_check import (  # noqa: E402
    OUTPUT_PATH as ARTIFACT_JSON,
    _REPEAT_RE,
    class_signals,
)
from src.error_analysis import OUTPUT_PATH as ERRORS_JSON  # noqa: E402
from src.evidence import PREPROCESSING_REPORT, load_test_results  # noqa: E402


def _no_nan(obj) -> bool:
    if isinstance(obj, float):
        return not math.isnan(obj)
    if isinstance(obj, dict):
        return all(_no_nan(v) for v in obj.values())
    if isinstance(obj, list):
        return all(_no_nan(v) for v in obj)
    return True


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "text, expected",
    [("restless and restless", True), ("I was sad and sad", True),
     ("black and white", False), ("on and on", False)],
)
def test_repetition_pattern(text, expected):
    assert bool(_REPEAT_RE.search(text)) is expected


def test_class_signals_on_toy_data():
    df = pd.DataFrame({
        "status": ["Anxiety", "Anxiety", "Depression", "Normal", "Suicidal"],
        "clean_text": ["so restless and restless", "aku gelisah banget", "sad", "fine", "Restless"],
    })
    s = class_signals(df)
    assert s["Anxiety"]["n_texts"] == 2
    assert s["Anxiety"]["share_with_restless"] == 0.5
    assert s["Anxiety"]["share_with_indonesian_marker"] == 0.5
    assert s["Anxiety"]["share_with_2plus_distinct_markers"] == 0.5
    assert s["Anxiety"]["share_with_x_and_x_repetition"] == 0.5
    assert s["Suicidal"]["share_with_restless"] == 1.0  # case-insensitive


# ---------------------------------------------------------------------------
# Evidence files
# ---------------------------------------------------------------------------
def test_error_analysis_evidence_matches_confusion_matrix():
    d = json.loads(ERRORS_JSON.read_text(encoding="utf-8"))
    cm = load_test_results().confusion_matrix  # order: Anxiety, Depression, Normal, Suicidal
    ds, sd = d["directions"]["Depression->Suicidal"], d["directions"]["Suicidal->Depression"]
    assert ds["n_errors"] == cm[1][3] and ds["n_true"] == sum(cm[1])
    assert sd["n_errors"] == cm[3][1] and sd["n_true"] == sum(cm[3])
    assert _no_nan(d)


def test_error_analysis_sample_contains_no_text():
    d = json.loads(ERRORS_JSON.read_text(encoding="utf-8"))
    for direction in d["directions"].values():
        assert direction["sample_rows"]
        for row in direction["sample_rows"]:
            assert set(row) == {"test_row", "text_sha256_12", "word_count", "score_gap",
                                "top_terms_towards_predicted"}
            assert isinstance(row["test_row"], int) and row["score_gap"] > 0


def test_artifact_check_evidence_matches_clean_counts():
    d = json.loads(ARTIFACT_JSON.read_text(encoding="utf-8"))
    clean = json.loads(PREPROCESSING_REPORT.read_text(encoding="utf-8"))["clean_class_distribution"]
    assert d["rows_analysed"] == sum(clean.values())
    for cls, v in d["per_class"].items():
        assert v["n_texts"] == clean[cls]
        for key in ("share_with_indonesian_marker", "share_with_x_and_x_repetition", "share_with_restless"):
            assert 0.0 <= v[key] <= 1.0
    r = d["test_recall_by_restless"]
    assert r["with_restless"]["n"] + r["without_restless"]["n"] == r["anxiety_test_texts"]
    assert _no_nan(d)
