"""BERT as an optional model in the risk layer, explanations and API.

A small deterministic stand-in replaces the 440 MB checkpoint, so these tests run in
the base environment without torch. The real checkpoint is exercised by
``test_real_checkpoint_reproduces_saved_logits`` when it is installed.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.bert_service import (  # noqa: E402
    BERT_CHECKPOINT,
    LazyBert,
    TemperatureCalibrator,
    bert_prediction,
    load_temperature,
    method_kwargs,
    missing_requirements,
)
from src.risk import CLASSES, assess_from_probabilities, assess_risk_logits  # noqa: E402
from src.xai import lime_explain, model_classes, shap_explain  # noqa: E402

KEYWORDS = {"worry": 0, "anxious": 0, "sad": 1, "empty": 1, "lunch": 2, "friends": 2, "die": 3, "suicide": 3}


class FakeBert:
    """Logits from keyword counts: same interface as src.bert_model.BertTextClassifier."""

    classes_ = np.array(CLASSES)

    def __init__(self):
        self.calls = 0

    def decision_function(self, texts):
        self.calls += 1
        out = np.zeros((len(texts), 4))
        for i, t in enumerate(texts):
            for w in re.findall(r"\w+", t.lower()):
                for k, c in KEYWORDS.items():
                    if w.startswith(k):
                        out[i, c] += 2.0
        return out


class FakeService:
    def __init__(self, available=True):
        self.available = available
        self.model = FakeBert()
        self.loaded = False

    def unavailable_reason(self):
        return None if self.available else "missing Python package 'torch'"

    def get(self):
        if not self.available:
            raise RuntimeError("BERT not available: missing Python package 'torch'")
        self.loaded = True
        return self.model, TemperatureCalibrator(1.306)


# ---------------------------------------------------------------------------
# Calibration and risk
# ---------------------------------------------------------------------------
def test_temperature_calibrator_softens_and_sums_to_one():
    z = np.array([[4.0, 0.0, 0.0, 0.0]])
    p1 = TemperatureCalibrator(1.0).predict_proba(z)
    p2 = TemperatureCalibrator(2.0).predict_proba(z)
    assert np.allclose(p1.sum(), 1) and np.allclose(p2.sum(), 1)
    assert p2[0, 0] < p1[0, 0]  # higher temperature = less confident
    assert p1.argmax() == p2.argmax()  # never changes the predicted class


def test_saved_temperature_matches_evidence():
    assert load_temperature() == pytest.approx(1.306, abs=1e-3)


def test_bert_risk_uses_the_same_rules_as_the_svm():
    m, cal = FakeService().get()
    r = assess_risk_logits(m, cal, "I want to die, suicide feels like the only way")
    probs = cal.predict_proba(m.decision_function(["i want to die, suicide feels like the only way"]))[0]
    ref = assess_from_probabilities(dict(zip(CLASSES, probs)), "i want to die, suicide feels like the only way")
    assert r.band == ref.band == "High" and r.crisis_flag and r.show_support
    assert r.risk_score == pytest.approx(ref.risk_score)


def test_bert_risk_never_reports_out_of_vocabulary():
    m, cal = FakeService().get()
    r = assess_risk_logits(m, cal, "lunch die")  # Normal and Suicidal tie: Moderate with low confidence
    assert r.abstained and "vocabulary" not in r.abstain_reason and "floor" in r.abstain_reason
    r = assess_risk_logits(m, cal, "qwzx plorb")  # no known words is not an abstention reason for BERT
    assert "vocabulary" not in (r.abstain_reason or "")


def test_bert_risk_rejects_wrong_class_order():
    m, cal = FakeService().get()
    m.classes_ = np.array(list(reversed(CLASSES)))
    with pytest.raises(ValueError):
        assess_risk_logits(m, cal, "hello")


# ---------------------------------------------------------------------------
# Explanations
# ---------------------------------------------------------------------------
def test_lime_and_shap_accept_a_non_pipeline_model():
    m = FakeBert()
    assert model_classes(m) == CLASSES
    text = "I worry all the time and feel anxious before lunch"
    lime = lime_explain(m, text, label="Anxiety", num_samples=200)
    assert set(lime.top_words(2)) == {"worry", "anxious"}
    shap = shap_explain(m, text, label="Anxiety", max_evals=500)
    assert set(shap.top_words(2)) == {"worry", "anxious"}
    assert shap.base_value + sum(v for _, v in shap.tokens) == pytest.approx(shap.model_score, abs=1e-6)


def test_model_classes_rejects_objects_without_scores():
    with pytest.raises(TypeError):
        model_classes(object())


def test_bert_prediction_has_no_decomposition():
    p = bert_prediction(FakeBert(), "So sad and empty")
    assert p.predicted_label == "Depression" and p.per_class == {} and p.n_known_terms == -1


def test_bert_explanation_budgets_are_capped():
    assert method_kwargs("svm", "lime", "x") == {}
    assert method_kwargs("bert", "lime", "x")["num_samples"] <= 500
    assert method_kwargs("bert", "shap", "word " * 5000)["max_evals"] <= 1000


# ---------------------------------------------------------------------------
# Availability
# ---------------------------------------------------------------------------
def test_missing_checkpoint_is_reported(tmp_path):
    missing = missing_requirements(checkpoint=tmp_path / "nope", comparison=tmp_path / "none.json")
    assert any("checkpoint" in m for m in missing) and any("temperature" in m for m in missing)
    svc = LazyBert(checkpoint=tmp_path / "nope")
    assert svc.unavailable_reason() and not svc.loaded
    with pytest.raises(RuntimeError, match="BERT not available"):
        svc.get()


# ---------------------------------------------------------------------------
# API
# ---------------------------------------------------------------------------
fastapi = pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from src.api import create_app  # noqa: E402
from src.api_client import ApiClient  # noqa: E402
from src.session_store import SessionStore  # noqa: E402


@pytest.fixture()
def svc():
    return FakeService()


@pytest.fixture()
def api(svc, tmp_path):
    from src.explain import DEFAULT_MODEL_PATH, load_model
    from src.risk import CALIBRATOR_PATH, load_calibrator

    if not (DEFAULT_MODEL_PATH.exists() and CALIBRATOR_PATH.exists()):
        pytest.skip("Saved model or calibrator not present")
    return TestClient(create_app(model=load_model(), calibrator=load_calibrator(),
                                 store=SessionStore(tmp_path / "s.sqlite3"), bert=svc))


def test_health_reports_both_models(api, svc):
    h = api.get("/v1/health").json()
    assert h["models"]["svm"]["available"] and h["models"]["bert"]["available"]
    assert h["models"]["bert"]["loaded"] is False  # loads on first use only


def test_analyze_with_bert_names_the_model_and_skips_coefficients(api, svc):
    d = api.post("/v1/analyze", json={"text": "I want to die", "model": "bert"}).json()
    assert d["model"] == "bert" and d["category"] == "Suicidal" and d["known_terms"] is None
    assert d["explanation"] is None and d["support"]["reason"] == "crisis_language"
    assert set(d["decision_scores"]) == set(CLASSES) and svc.loaded


def test_svm_is_still_the_default(api):
    d = api.post("/v1/analyze", json={"text": "I keep worrying about exams"}).json()
    assert d["model"] == "svm" and d["explanation"]["method"] == "coefficient"


def test_bert_rejects_coefficient_explanations(api):
    r = api.post("/v1/analyze", json={"text": "hello", "model": "bert", "explain": "coefficient"})
    assert r.status_code == 422 and "lime" in r.json()["detail"]
    r = api.post("/v1/explain", json={"text": "hello", "model": "bert", "method": "coefficient"})
    assert r.status_code == 422


def test_bert_lime_through_the_api(api):
    d = api.post("/v1/explain", json={"text": "I worry and feel anxious", "model": "bert", "method": "lime",
                                      "label": "Anxiety"}).json()
    assert d["model"] == "bert" and d["method"] == "lime" and d["label"] == "Anxiety"


def test_bert_unavailable_is_503_never_a_fallback(tmp_path):
    from src.explain import DEFAULT_MODEL_PATH, load_model
    from src.risk import CALIBRATOR_PATH, load_calibrator

    if not (DEFAULT_MODEL_PATH.exists() and CALIBRATOR_PATH.exists()):
        pytest.skip("Saved model or calibrator not present")
    c = TestClient(create_app(model=load_model(), calibrator=load_calibrator(),
                              store=SessionStore(tmp_path / "s.sqlite3"), bert=FakeService(available=False)))
    for path, body in (("/v1/analyze", {}), ("/v1/risk", {}), ("/v1/explain", {"method": "lime"})):
        r = c.post(path, json={"text": "I feel low", "model": "bert", **body})
        assert r.status_code == 503 and "torch" in r.json()["detail"]
    assert c.get("/v1/health").json()["models"]["bert"]["available"] is False
    assert c.post("/v1/analyze", json={"text": "I feel low"}).status_code == 200  # svm unaffected


def test_client_in_bert_mode_round_trip(api):
    client = ApiClient("http://testserver", http=api, model="bert")
    p = client.explain_prediction("so sad and empty")
    assert p.predicted_label == "Depression" and p.per_class == {}
    r = client.assess_risk("so sad and empty")
    assert r.band == "Moderate"
    token = client.new_session()
    for t in ("lunch with friends", "so sad", "I want to die"):
        client.add_entry(token, t)
    points, _, _ = client.trend(token)
    assert len(points) == 3 and points[-1].score > points[0].score


# ---------------------------------------------------------------------------
# Real checkpoint (only when installed)
# ---------------------------------------------------------------------------
@pytest.mark.skipif(bool(missing_requirements()), reason="BERT extra or checkpoint not installed")
def test_real_checkpoint_reproduces_saved_logits():
    from src.bert_train import PROCESSED_DIR, load_split

    model, cal = LazyBert().get()
    texts = load_split("test", PROCESSED_DIR)["clean_text"].tolist()[:32]
    ref = np.load(BERT_CHECKPOINT.parent / "test_logits.npy")[:32]
    z = model.decision_function(texts)
    assert (z.argmax(1) == ref.argmax(1)).all()
    assert np.abs(z - ref).max() < 0.1  # GPU kernels differ slightly between CUDA and MPS/CPU
