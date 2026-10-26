"""Tests for per-prediction explanations (src/explain.py).

Two layers: a tiny synthetic pipeline checks the arithmetic in isolation, and the
saved baseline model checks the same properties on the real artefact. No test
depends on which label the model assigns to a particular sentence.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.explain import (  # noqa: E402
    DEFAULT_MODEL_PATH,
    explain_prediction,
    load_model,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
TEST_SPLIT = REPO_ROOT / "data" / "processed" / "test.csv"
VALID_CLASSES = ["Anxiety", "Depression", "Normal", "Suicidal"]

SAMPLE_TEXTS = [
    "I keep worrying about everything and my heart races before exams.",
    "Nothing feels worth doing anymore and I sleep all day.",
    "Had a great lunch with friends, the weather was lovely today.",
    "I do not want to be here anymore, I have thought about ending it.",
    "not sure how I feel today, kind of tired but okay",
]


# ---------------------------------------------------------------------------
# Synthetic pipeline: fast, independent of the saved artefact
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def toy_model() -> Pipeline:
    texts = [
        "apple banana", "apple apple fruit", "banana fruit salad",
        "car engine", "engine wheel road", "car road trip",
        "dog cat", "cat pet food", "dog pet walk",
    ]
    labels = ["food"] * 3 + ["vehicle"] * 3 + ["animal"] * 3
    model = Pipeline([
        ("tfidf", TfidfVectorizer()),
        ("clf", LinearSVC(random_state=0, dual="auto")),
    ])
    return model.fit(texts, labels)


@pytest.mark.parametrize("text", ["", "   ", "\n\t    "])
def test_empty_or_whitespace_input_is_rejected(toy_model, text):
    with pytest.raises(ValueError, match="empty"):
        explain_prediction(toy_model, text)


def test_none_input_is_rejected(toy_model):
    with pytest.raises(ValueError):
        explain_prediction(toy_model, None)  # type: ignore[arg-type]


def test_contributions_plus_intercept_equal_decision_score(toy_model):
    exp = explain_prediction(toy_model, "apple engine dog unknownword", top_n=100)
    raw = toy_model.decision_function([exp.model_input])[0]
    for k, label in enumerate(exp.classes):
        c = exp.per_class[label]
        assert c.contribution_total + c.intercept == pytest.approx(c.decision_score, abs=1e-12)
        assert c.decision_score == pytest.approx(raw[k], abs=1e-12)
        listed = sum(t.contribution for t in c.positive + c.negative)
        assert listed == pytest.approx(c.contribution_total, abs=1e-12)


def test_term_contribution_is_tfidf_times_coefficient(toy_model):
    exp = explain_prediction(toy_model, "apple apple car", top_n=100)
    tfidf = toy_model.named_steps["tfidf"]
    clf = toy_model.named_steps["clf"]
    x = tfidf.transform([exp.model_input]).toarray()[0]
    for k, label in enumerate(exp.classes):
        for t in exp.per_class[label].positive + exp.per_class[label].negative:
            j = tfidf.vocabulary_[t.term]
            assert t.tfidf == pytest.approx(x[j])
            assert t.coefficient == pytest.approx(clf.coef_[k, j])
            assert t.contribution == pytest.approx(x[j] * clf.coef_[k, j])


def test_class_order_follows_model_and_prediction_matches(toy_model):
    exp = explain_prediction(toy_model, "dog walk")
    assert exp.classes == list(toy_model.named_steps["clf"].classes_)
    assert list(exp.decision_scores) == exp.classes
    assert exp.predicted_label == toy_model.predict([exp.model_input])[0]
    assert exp.predicted_label == max(exp.decision_scores, key=exp.decision_scores.get)


def test_unknown_vocabulary_scores_from_intercepts_only(toy_model):
    exp = explain_prediction(toy_model, "zzqx qwvb")
    assert exp.n_known_terms == 0 and not exp.has_known_terms
    for c in exp.per_class.values():
        assert c.positive == [] and c.negative == []
        assert c.contribution_total == 0.0
        assert c.decision_score == pytest.approx(c.intercept)


def test_sorting_signs_and_top_n(toy_model):
    exp = explain_prediction(toy_model, "apple banana fruit car engine dog cat pet", top_n=2)
    for c in exp.per_class.values():
        assert len(c.positive) <= 2 and len(c.negative) <= 2
        assert all(t.contribution > 0 for t in c.positive)
        assert all(t.contribution < 0 for t in c.negative)
        pos = [t.contribution for t in c.positive]
        neg = [t.contribution for t in c.negative]
        assert pos == sorted(pos, reverse=True)
        assert neg == sorted(neg)


def test_invalid_top_n_rejected(toy_model):
    with pytest.raises(ValueError):
        explain_prediction(toy_model, "apple", top_n=0)


def test_input_is_normalized_like_training_data(toy_model):
    exp = explain_prediction(toy_model, "  apple  banana \n")
    assert exp.model_input == "apple banana"


def test_binary_model_is_rejected():
    model = Pipeline([("tfidf", TfidfVectorizer()), ("clf", LinearSVC(dual="auto"))])
    model.fit(["good day", "bad day", "good fun", "bad luck"], ["a", "b", "a", "b"])
    with pytest.raises(ValueError, match="coefficient row per class"):
        explain_prediction(model, "good")


def test_to_dict_and_note(toy_model):
    exp = explain_prediction(toy_model, "apple car")
    d = exp.to_dict()
    assert d["predicted_label"] == exp.predicted_label
    assert set(d["per_class"]) == set(exp.classes)
    assert "not probabilities" in exp.note
    assert "mental state" in exp.note


# ---------------------------------------------------------------------------
# Saved baseline model
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def saved_model() -> Pipeline:
    if not DEFAULT_MODEL_PATH.exists():
        pytest.skip("Saved model not present")
    return load_model()


def test_saved_model_class_order(saved_model):
    assert list(saved_model.named_steps["clf"].classes_) == VALID_CLASSES


@pytest.mark.parametrize("text", SAMPLE_TEXTS)
def test_saved_model_explanation_is_consistent(saved_model, text):
    exp = explain_prediction(saved_model, text, top_n=10_000)
    assert exp.predicted_label in VALID_CLASSES
    assert exp.predicted_label == saved_model.predict([exp.model_input])[0]
    assert exp.has_known_terms
    raw = saved_model.decision_function([exp.model_input])[0]
    for k, label in enumerate(VALID_CLASSES):
        c = exp.per_class[label]
        assert c.decision_score == pytest.approx(raw[k], abs=1e-9)
        assert c.contribution_total + c.intercept == pytest.approx(c.decision_score, abs=1e-9)


def test_saved_model_unknown_vocabulary(saved_model):
    exp = explain_prediction(saved_model, "zzqxkv wqpfz")
    assert exp.n_known_terms == 0
    assert exp.predicted_label in VALID_CLASSES


def test_saved_model_matches_predict_on_held_out_sample(saved_model):
    """Explanation's predicted label equals pipeline.predict on held-out rows."""
    if not TEST_SPLIT.exists():
        pytest.skip("Processed test split not present")
    texts = pd.read_csv(TEST_SPLIT, dtype=str)["clean_text"].fillna("").tolist()
    rng = np.random.RandomState(0)
    sample = [texts[i] for i in rng.choice(len(texts), size=50, replace=False) if texts[i].strip()]
    for text in sample:
        exp = explain_prediction(saved_model, text, top_n=1)
        assert exp.predicted_label == saved_model.predict([exp.model_input])[0]
        c = exp.predicted
        assert c.contribution_total + c.intercept == pytest.approx(c.decision_score, abs=1e-9)
