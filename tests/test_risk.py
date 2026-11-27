"""Tests for the experimental risk layer (src/risk.py) and its evidence.

Threshold tests check both sides of every boundary. The crisis-rule tests check that
it fires independently of the model score (tests/README.md priority 3). No test depends
on which band the model gives a particular sentence.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import src.risk as risk  # noqa: E402
from src.evidence import RISK_EVALUATION, load_risk_summary  # noqa: E402
from src.explain import DEFAULT_MODEL_PATH, load_model  # noqa: E402
from src.risk import (  # noqa: E402
    BANDS,
    CALIBRATOR_PATH,
    CLASSES,
    CONFIDENCE_FLOOR,
    FIT_REPORT,
    THRESHOLDS,
    RiskAssessment,
    assess_probabilities,
    assess_risk,
    band_confidence,
    band_for_score,
    band_summary,
    calibration_metrics,
    crisis_matches,
    is_borderline,
    load_calibrator,
    risk_score,
)


def probs(**kw: float) -> dict[str, float]:
    p = {c: 0.0 for c in CLASSES}
    p.update(kw)
    assert sum(p.values()) == pytest.approx(1.0)
    return p


# ---------------------------------------------------------------------------
# Score, bands, borderline, confidence
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "p, expected",
    [
        (probs(Normal=1.0), 0.0),
        (probs(Anxiety=1.0), 0.5),
        (probs(Depression=1.0), 0.5),
        (probs(Suicidal=1.0), 1.0),
        (probs(Normal=0.5, Suicidal=0.5), 0.5),
        (probs(Depression=0.4, Suicidal=0.6), 0.8),
    ],
)
def test_risk_score(p, expected):
    assert risk_score(p) == pytest.approx(expected)


@pytest.mark.parametrize(
    "score, band",
    [(0.0, "Low"), (0.2499, "Low"), (0.25, "Moderate"), (0.5, "Moderate"),
     (0.7499, "Moderate"), (0.75, "High"), (1.0, "High")],
)
def test_band_boundaries(score, band):
    assert band_for_score(score) == band


@pytest.mark.parametrize("score", [-0.01, 1.01])
def test_out_of_range_score_rejected(score):
    with pytest.raises(ValueError):
        band_for_score(score)


@pytest.mark.parametrize(
    "score, borderline",
    [(0.19, False), (0.21, True), (0.25, True), (0.29, True), (0.31, False),
     (0.5, False), (0.69, False), (0.71, True), (0.79, True), (0.81, False)],
)
def test_borderline_flag_around_each_threshold(score, borderline):
    assert is_borderline(score) is borderline


def test_two_category_mixtures_band_with_the_more_probable_anchor():
    # Thresholds are midpoints between anchors, so adjacent-anchor mixtures follow argmax.
    for p_sui in np.linspace(0.01, 0.99, 50):
        p = probs(Depression=1 - p_sui, Suicidal=p_sui)
        if abs(p_sui - 0.5) > 1e-9:
            assert band_for_score(risk_score(p)) == ("High" if p_sui > 0.5 else "Moderate")
    for p_norm in np.linspace(0.01, 0.99, 50):
        p = probs(Normal=p_norm, Anxiety=1 - p_norm)
        if abs(p_norm - 0.5) > 1e-9:
            assert band_for_score(risk_score(p)) == ("Low" if p_norm > 0.5 else "Moderate")


def test_band_confidence_uses_band_categories():
    p = probs(Normal=0.4, Anxiety=0.2, Depression=0.15, Suicidal=0.25)
    assert band_confidence(p, "Low") == pytest.approx(0.4)
    assert band_confidence(p, "Moderate") == pytest.approx(0.35)
    assert band_confidence(p, "High") == pytest.approx(0.25)


def test_vectorised_assessment_matches_scalar_functions():
    rng = np.random.default_rng(0)
    P = rng.dirichlet(np.ones(4), size=200)
    a = assess_probabilities(P)
    for i, row in enumerate(P):
        p = dict(zip(CLASSES, row))
        s = risk_score(p)
        assert a["score"][i] == pytest.approx(s)
        assert a["band"][i] == band_for_score(s)
        assert a["borderline"][i] == is_borderline(s)
        assert a["confidence"][i] == pytest.approx(band_confidence(p, band_for_score(s)))


def test_band_summary_counts_and_abstention():
    # Columns follow CLASSES: Anxiety, Depression, Normal, Suicidal.
    P = np.array([
        [0, 0, 1, 0],
        [0, 1, 0, 0],
        [0, 0, 0, 1],
        [0.1, 0.2, 0.35, 0.35],  # score 0.5 -> Moderate, but Moderate mass only 0.3
        [0.3, 0.2, 0.3, 0.2],  # score 0.45 -> Moderate, Moderate mass exactly 0.5 (kept)
    ])
    labels = ["Normal", "Depression", "Suicidal", "Anxiety", "Anxiety"]
    s = band_summary(P, labels)
    assert s["band_distribution"] == {"Low": 1, "Moderate": 3, "High": 1}
    assert s["band_agreement"] == pytest.approx(1.0)
    assert s["abstention_rate"] == pytest.approx(1 / 5)
    assert s["true_label_by_band"]["Anxiety"] == {"Low": 0, "Moderate": 2, "High": 0}


def test_calibration_metrics_perfect_and_uniform():
    labels = ["Anxiety", "Normal"]
    perfect = np.array([[1.0, 0, 0, 0], [0, 0, 1.0, 0]])
    m = calibration_metrics(perfect, labels)
    assert m["nll"] == pytest.approx(0, abs=1e-9) and m["brier"] == pytest.approx(0)
    assert m["ece_top_label"] == pytest.approx(0) and m["accuracy"] == 1.0
    uniform = np.full((2, 4), 0.25)
    assert calibration_metrics(uniform, labels)["nll"] == pytest.approx(math.log(4))


# ---------------------------------------------------------------------------
# Crisis rule
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "text",
    [
        "I want to die", "sometimes I think about suicide", "I might kill myself",
        "planning to end my life", "everyone would be better off without me",
        "I don’t want to live anymore", "I have been self-harming again",
        "I keep cutting myself", "no reason to live",
    ],
)
def test_crisis_rule_fires(text):
    assert crisis_matches(text)


@pytest.mark.parametrize(
    "text",
    ["I killed it at the exam", "this movie is to die for", "my life is busy", "", "dying my hair"],
)
def test_crisis_rule_quiet_on_ordinary_text(text):
    assert crisis_matches(text) == []


def test_support_is_or_gated_and_independent_of_band():
    base = dict(probabilities=probs(Normal=1.0), predicted_label="Normal", risk_score=0.0,
                score_band="Low", band="Low", confidence=1.0, borderline=False,
                nearest_threshold=0.25, abstained=False, abstain_reason=None)
    assert not RiskAssessment(**base, crisis_matches=[]).show_support
    assert RiskAssessment(**base, crisis_matches=["want to die"]).show_support  # rule alone
    high = {**base, "score_band": "High", "band": None, "abstained": True}
    assert RiskAssessment(**high, crisis_matches=[]).show_support  # band alone, even abstained


# ---------------------------------------------------------------------------
# Saved calibrator and model
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def model_and_calibrator():
    if not (DEFAULT_MODEL_PATH.exists() and CALIBRATOR_PATH.exists()):
        pytest.skip("Saved model or calibrator not present")
    return load_model(), load_calibrator()


def test_calibrator_matches_model(model_and_calibrator):
    model, cal = model_and_calibrator
    assert list(cal.classes_) == list(model.named_steps["clf"].classes_) == CLASSES
    assert cal.coef_.shape == (4, 4)


@pytest.mark.parametrize(
    "text",
    [
        "I keep worrying about everything and my heart races before exams.",
        "Had a great lunch with friends, the weather was lovely today.",
        "Nothing feels worth doing anymore and I sleep all day.",
    ],
)
def test_assess_risk_is_consistent(model_and_calibrator, text):
    model, cal = model_and_calibrator
    r = assess_risk(model, cal, text)
    assert sum(r.probabilities.values()) == pytest.approx(1.0)
    assert 0.0 <= r.risk_score <= 1.0
    assert r.risk_score == pytest.approx(risk_score(r.probabilities))
    assert r.score_band == band_for_score(r.risk_score) and r.score_band in BANDS
    assert r.abstained == (r.confidence < CONFIDENCE_FLOOR)
    assert (r.band is None) == r.abstained
    assert "not clinically validated" in r.note


def test_assess_risk_abstains_without_vocabulary(model_and_calibrator):
    r = assess_risk(*model_and_calibrator, "zzqxkv wqpfz")
    assert r.abstained and r.band is None and "vocabulary" in r.abstain_reason


def test_assess_risk_rejects_empty(model_and_calibrator):
    with pytest.raises(ValueError, match="empty"):
        assess_risk(*model_and_calibrator, "   ")


def test_crisis_rule_fires_even_when_model_band_is_low(model_and_calibrator, monkeypatch):
    model, cal = model_and_calibrator
    monkeypatch.setattr(cal, "predict_proba", lambda s: np.array([[0.0, 0.0, 1.0, 0.0]]))
    r = assess_risk(model, cal, "I want to die")
    assert r.score_band == "Low" and r.crisis_flag and r.show_support


def test_calibrator_rejects_mismatched_bundle(tmp_path, monkeypatch):
    import joblib

    if not CALIBRATOR_PATH.exists():
        pytest.skip("Calibrator not present")
    bundle = joblib.load(CALIBRATOR_PATH)
    bundle["base_model"] = "other.joblib"
    joblib.dump(bundle, tmp_path / "cal.joblib")
    with pytest.raises(ValueError, match="does not match"):
        load_calibrator(tmp_path / "cal.joblib")


# ---------------------------------------------------------------------------
# Evidence
# ---------------------------------------------------------------------------
def test_fit_report_never_touched_test():
    if not FIT_REPORT.exists():
        pytest.skip("Calibration fit report not present")
    r = json.loads(FIT_REPORT.read_text(encoding="utf-8"))
    assert "test split was not loaded" in r["procedure"]
    assert r["n_rows"] == 39148 + 4893
    assert r["design"]["thresholds"] == list(THRESHOLDS)
    assert r["oof_calibration"]["calibrated"]["ece_top_label"] < r["oof_calibration"]["uncalibrated_softmax"]["ece_top_label"]


def test_risk_evaluation_evidence():
    if not RISK_EVALUATION.exists():
        pytest.skip("Risk evaluation not present")
    s = load_risk_summary()
    assert s["n"] == 4893
    assert s["design"]["thresholds"] == list(THRESHOLDS)
    assert s["design"]["confidence_floor"] == risk.CONFIDENCE_FLOOR
    b = s["bands"]
    assert sum(b["band_distribution"].values()) == s["n"]
    assert 0 <= b["abstention_rate"] < 0.2
    assert s["calibration"]["calibrated"]["ece_top_label"] < s["calibration"]["uncalibrated_softmax"]["ece_top_label"]
    cr = s["crisis_rule"]
    assert cr["suicidal_not_banded_high_caught_by_rule"] <= cr["suicidal_not_banded_high"]
