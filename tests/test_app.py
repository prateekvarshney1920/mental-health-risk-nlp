"""Smoke tests for the demo: evidence loading and the Streamlit dashboard.

The dashboard is exercised headlessly with streamlit.testing (no browser). Tests
check structure and consistency with the evidence files, not which category the
model assigns to a particular sentence.
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import src.evidence as evidence  # noqa: E402
from src.evidence import (  # noqa: E402
    CLASS_ORDER,
    EvidenceError,
    load_data_summary,
    load_model_selection,
    load_test_results,
    missing_files,
)
from src.explain import DEFAULT_MODEL_PATH  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
APP_PATH = REPO_ROOT / "app" / "streamlit_app.py"
DEMO_EXAMPLES = REPO_ROOT / "docs" / "demo" / "demo_examples.json"


# ---------------------------------------------------------------------------
# Evidence files
# ---------------------------------------------------------------------------
def test_required_evidence_files_present():
    assert missing_files() == []
    assert DEFAULT_MODEL_PATH.exists()


def test_test_results_are_internally_consistent():
    r = load_test_results()
    assert r.labels == CLASS_ORDER
    assert r.n_samples == 4893
    assert len(r.confusion_matrix) == 4 and all(len(row) == 4 for row in r.confusion_matrix)
    correct = sum(r.confusion_matrix[i][i] for i in range(4))
    assert correct / r.n_samples == pytest.approx(r.metrics["accuracy"])
    for i, label in enumerate(r.labels):
        assert sum(r.confusion_matrix[i]) == r.per_class[label]["support"]


def test_model_selection_margin_is_small():
    s = load_model_selection()
    assert s.criterion == "macro_f1"
    assert 0 < s.margin < 0.001


def test_data_summary_has_split_sizes():
    d = load_data_summary()
    assert d["split_sizes"]["test"] == 4893
    assert sum(d["overlap_counts"].values()) == 0


def test_mismatched_confusion_matrix_csv_is_rejected(tmp_path, monkeypatch):
    for p in (evidence.BASELINE_RESULTS, evidence.TEST_REPORT_CSV, evidence.TEST_CM_CSV):
        shutil.copy(p, tmp_path / p.name)
    tampered = tmp_path / evidence.TEST_CM_CSV.name
    tampered.write_text(tampered.read_text().replace("411", "412", 1))
    monkeypatch.setattr(evidence, "BASELINE_RESULTS", tmp_path / evidence.BASELINE_RESULTS.name)
    monkeypatch.setattr(evidence, "TEST_REPORT_CSV", tmp_path / evidence.TEST_REPORT_CSV.name)
    monkeypatch.setattr(evidence, "TEST_CM_CSV", tampered)
    with pytest.raises(EvidenceError):
        load_test_results()


# ---------------------------------------------------------------------------
# Demo examples
# ---------------------------------------------------------------------------
def test_demo_examples_file():
    examples = json.loads(DEMO_EXAMPLES.read_text(encoding="utf-8"))
    assert len(examples["examples"]) == 5
    assert "illustrative" in examples["note"].lower()
    for ex in examples["examples"]:
        assert ex["text"].strip()


# ---------------------------------------------------------------------------
# Dashboard (headless)
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def app():
    st_testing = pytest.importorskip("streamlit.testing.v1")
    at = st_testing.AppTest.from_file(str(APP_PATH), default_timeout=180)
    return at.run()


def test_app_starts_with_tabs_disclaimer_and_metrics(app):
    assert not app.exception
    assert not app.error
    assert [t.label for t in app.tabs] == ["Classify text", "Model results", "About & limitations"]
    assert any("not** a clinical diagnosis" in w.value for w in app.warning)
    metrics = {m.label: m.value for m in app.metric}
    r = load_test_results()
    assert metrics["Test samples"] == f"{r.n_samples:,}"
    assert metrics["Accuracy"] == f"{r.metrics['accuracy'] * 100:.2f}%"
    assert metrics["Macro-F1"] == f"{r.metrics['macro_f1'] * 100:.2f}%"
    assert metrics["Weighted-F1"] == f"{r.metrics['weighted_f1'] * 100:.2f}%"


def test_app_confusion_matrix_order(app):
    cm_tables = [d.value for d in app.dataframe if list(d.value.columns) == CLASS_ORDER]
    assert cm_tables, "confusion matrix table not found"
    cm = cm_tables[0]
    assert list(cm.index) == CLASS_ORDER
    assert cm.values.tolist() == load_test_results().confusion_matrix


def test_app_limitations_visible(app):
    text = " ".join(m.value for m in app.markdown)
    assert "translation artefact" in text
    assert "not verified" in text
    assert "0.0006" in text


def test_app_rejects_empty_input(app):
    app.text_area[0].input("   ")
    app.button[0].click().run()
    assert not app.exception
    assert any("enter some text" in i.value for i in app.info)
    assert not any(m.label == "Predicted dataset category" for m in app.metric)


def test_app_classifies_and_explains(app):
    app.text_area[0].input("I can't stop worrying and my chest feels tight all the time.")
    app.button[0].click().run()
    assert not app.exception
    predicted = [m.value for m in app.metric if m.label == "Predicted dataset category"]
    assert predicted and predicted[0] in CLASS_ORDER
    assert any("intercept" in m.value and predicted[0] in m.value for m in app.markdown)

    # Switching the explained category keeps the result on screen.
    other = next(c for c in CLASS_ORDER if c != predicted[0])
    app.selectbox[0].select(other).run()
    assert not app.exception
    assert [m.value for m in app.metric if m.label == "Predicted dataset category"] == predicted
    assert any("intercept" in m.value and other in m.value for m in app.markdown)
