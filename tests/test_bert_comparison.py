"""Consistency checks for the BERT results (EXP-040) and its comparison with the SVM."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.baseline import compute_metrics  # noqa: E402
from src.compare_bert_svm import BERT_RESULTS, CLASSES, OUTPUT, PROCESSED  # noqa: E402
from src.evidence import load_test_results  # noqa: E402


@pytest.fixture(scope="module")
def comparison():
    if not (OUTPUT.exists() and BERT_RESULTS.exists()):
        pytest.skip("BERT comparison evidence not present")
    return json.loads(OUTPUT.read_text(encoding="utf-8")), json.loads(BERT_RESULTS.read_text(encoding="utf-8"))


def test_bert_results_file_is_honest_about_the_run(comparison):
    _, r = comparison
    assert r["experiment_id"] == "EXP-040" and r["mode"] == "evaluate_checkpoint"
    assert "interrupted" in r["run_note"].lower() and r["history"] is None
    assert r["split_fingerprints_checked"] is True
    assert r["split_sizes"] == {"train": 39148, "val": 4893, "test": 4893}


def test_stored_predictions_reproduce_both_result_files(comparison):
    c, r = comparison
    test_csv = PROCESSED / "test.csv"
    if not test_csv.exists():
        pytest.skip("Processed test split not present")
    y = pd.read_csv(test_csv, dtype=str, keep_default_na=False)["status"].tolist()
    pred = [CLASSES[i] for i in c["bert_test_predictions"]]
    assert len(pred) == len(y) == 4893
    m = compute_metrics(y, pred, CLASSES)
    assert m["confusion_matrix"] == r["test_metrics"]["confusion_matrix"]
    assert m["macro_f1"] == pytest.approx(c["bert"]["test_metrics"]["macro_f1"])
    assert c["svm"]["test_metrics"]["macro_f1"] == pytest.approx(load_test_results().metrics["macro_f1"])


def test_paired_results_are_consistent(comparison):
    c, _ = comparison
    p = c["paired"]
    d = p["bootstrap_macro_f1_difference"]
    assert d["difference"] == pytest.approx(c["bert"]["test_metrics"]["macro_f1"] - c["svm"]["test_metrics"]["macro_f1"])
    assert d["ci_low"] <= d["difference"] <= d["ci_high"]
    mc = p["mcnemar_exact"]
    assert 0 <= mc["p_value"] <= 1 and mc["only_bert_correct"] + mc["only_svm_correct"] > 0
    ci = c["bert"]["bootstrap_95ci"]["macro_f1"]
    assert ci["ci_low"] <= ci["estimate"] <= ci["ci_high"]


def test_temperature_scaling_does_not_change_predictions(comparison):
    c, _ = comparison
    cal = c["bert_calibration"]
    assert cal["temperature"] > 0
    assert cal["test_softmax"]["accuracy"] == pytest.approx(cal["test_temperature_scaled"]["accuracy"])
