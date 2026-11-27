"""Tests for LIME / SHAP explanations (src/xai.py), the Random Forest baseline
(src/random_forest.py) and their saved evidence.

A toy pipeline checks the methods' properties quickly; the saved model checks them
on the real artefact. No test depends on which label a particular sentence receives.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import pytest
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

pytest.importorskip("lime")
pytest.importorskip("shap")

from src.baseline import CONFIG  # noqa: E402
from src.evidence import (  # noqa: E402
    CLASS_ORDER,
    RF_VALIDATION,
    XAI_EVALUATION,
    load_baseline_comparison,
    load_model_selection,
    load_xai_summary,
)
from src.explain import DEFAULT_MODEL_PATH, load_model  # noqa: E402
from src.random_forest import RF_CONFIG, build_rf_pipeline  # noqa: E402
from src.xai import (  # noqa: E402
    METHODS,
    coefficient_explain,
    deletion_drop,
    lime_explain,
    rank_correlation,
    remove_words,
    shap_explain,
    top_k_overlap,
    word_key,
)


@pytest.fixture(scope="module")
def toy_model() -> Pipeline:
    texts = [
        "apple banana", "apple apple fruit", "banana fruit salad",
        "car engine", "engine wheel road", "car road trip",
        "dog cat", "cat pet food", "dog pet walk",
    ]
    labels = ["food"] * 3 + ["vehicle"] * 3 + ["animal"] * 3
    model = Pipeline([("tfidf", TfidfVectorizer()), ("clf", LinearSVC(random_state=0, dual="auto"))])
    return model.fit(texts, labels)


TOY_TEXT = "apple banana with a car and a dog"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("token, key", [("Apple ", "apple"), ("can'", "can"), ("time. ", "time"), ("...", "")])
def test_word_key(token, key):
    assert word_key(token) == key


def test_remove_words_is_whole_word_and_case_insensitive():
    assert remove_words("Sad, sadness and SAD days", ["sad"]) == ", sadness and days"
    assert remove_words("a b c", []) == "a b c"


def test_top_k_overlap():
    assert top_k_overlap(["a", "b"], ["a", "b"]) == 1.0
    assert top_k_overlap(["a", "b"], ["c"]) == 0.0
    assert top_k_overlap(["a", "b"], ["b", "c"]) == pytest.approx(1 / 3)
    assert top_k_overlap([], []) == 1.0


# ---------------------------------------------------------------------------
# Methods on the toy model
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("method", list(METHODS))
def test_methods_reject_empty_and_unknown_label(toy_model, method):
    with pytest.raises(ValueError, match="empty"):
        METHODS[method](toy_model, "   ")
    with pytest.raises(ValueError, match="Unknown label"):
        METHODS[method](toy_model, TOY_TEXT, label="nope")


@pytest.mark.parametrize("method", list(METHODS))
def test_methods_default_to_predicted_label_and_only_score_input_words(toy_model, method):
    e = METHODS[method](toy_model, TOY_TEXT)
    assert e.label == toy_model.predict([TOY_TEXT])[0]
    input_words = {word_key(w) for w in TOY_TEXT.split()}
    assert {w.word for w in e.words} <= input_words
    weights = [w.weight for w in e.words]
    assert weights == sorted(weights, reverse=True)
    assert all(w.weight > 0 for w in e.positive) and all(w.weight < 0 for w in e.negative)


@pytest.mark.parametrize("label", ["food", "vehicle", "animal"])
def test_coefficient_words_sum_to_score_minus_intercept(toy_model, label):
    e = coefficient_explain(toy_model, TOY_TEXT, label=label)
    k = list(toy_model.classes_).index(label)
    raw = toy_model.decision_function([TOY_TEXT])[0][k]
    assert e.model_score == pytest.approx(raw)
    assert e.base_value + sum(w.weight for w in e.words) == pytest.approx(raw, abs=1e-12)


@pytest.mark.parametrize("label", ["food", "vehicle", "animal"])
def test_shap_values_are_additive_and_base_is_intercept(toy_model, label):
    e = shap_explain(toy_model, TOY_TEXT, label=label)
    k = list(toy_model.classes_).index(label)
    clf = toy_model.named_steps["clf"]
    assert e.base_value == pytest.approx(clf.intercept_[k])
    assert e.base_value + sum(v for _, v in e.tokens) == pytest.approx(e.model_score, abs=1e-9)
    assert "".join(t for t, _ in e.tokens).strip() == TOY_TEXT


def test_lime_is_reproducible_and_reports_fit(toy_model):
    a = lime_explain(toy_model, TOY_TEXT, num_samples=300, seed=7)
    b = lime_explain(toy_model, TOY_TEXT, num_samples=300, seed=7)
    assert [(w.word, w.weight) for w in a.words] == [(w.word, w.weight) for w in b.words]
    assert a.fit_quality is not None and a.fit_quality <= 1.0
    assert "".join(t for t, _ in a.tokens) == TOY_TEXT


def test_methods_agree_on_obvious_toy_signal(toy_model):
    exps = {m: fn(toy_model, "apple banana fruit car", label="food") for m, fn in METHODS.items()}
    for e in exps.values():
        assert "car" not in e.top_words(2)
        assert set(e.top_words(2)) & {"apple", "banana", "fruit"}
    rho = rank_correlation(exps["coefficient"], exps["shap"])
    assert rho is not None and rho > 0


def test_deletion_of_top_words_beats_deleting_a_neutral_word(toy_model):
    text = "apple banana fruit car"
    e = coefficient_explain(toy_model, text, label="food")
    drop_top, _ = deletion_drop(toy_model, text, "food", e.top_words(1))
    drop_neg, _ = deletion_drop(toy_model, text, "food", ["car"])
    assert drop_top > 0 > drop_neg


# ---------------------------------------------------------------------------
# Saved model
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def saved_model() -> Pipeline:
    if not DEFAULT_MODEL_PATH.exists():
        pytest.skip("Saved model not present")
    return load_model()


def test_saved_model_shap_additivity_and_shared_baseline(saved_model):
    text = "I keep worrying about everything and my heart races before exams."
    for label in CLASS_ORDER:
        s = shap_explain(saved_model, text, label=label)
        c = coefficient_explain(saved_model, text, label=label)
        assert s.base_value == pytest.approx(c.base_value)  # both = class intercept
        assert s.model_score == pytest.approx(c.model_score)
        assert s.base_value + sum(v for _, v in s.tokens) == pytest.approx(s.model_score, abs=1e-9)


def test_saved_model_lime_runs(saved_model):
    e = lime_explain(saved_model, "Nothing feels worth doing anymore and I sleep all day.", num_samples=300)
    assert e.label in CLASS_ORDER
    assert e.words and e.fit_quality is not None


# ---------------------------------------------------------------------------
# Random Forest baseline
# ---------------------------------------------------------------------------
def test_rf_pipeline_uses_baseline_tfidf_and_seed():
    pipe = build_rf_pipeline(CONFIG, {**RF_CONFIG, "n_estimators": 5})
    tfidf, clf = pipe.named_steps["tfidf"], pipe.named_steps["clf"]
    assert tfidf.ngram_range == tuple(CONFIG["tfidf"]["ngram_range"])
    assert tfidf.max_features == CONFIG["tfidf"]["max_features"]
    assert clf.random_state == CONFIG["random_seed"] and clf.n_estimators == 5
    texts = ["sad day", "happy day", "sad night", "happy night"] * 3
    pipe.set_params(tfidf__min_df=1, tfidf__max_df=1.0).fit(texts, ["a", "b", "a", "b"] * 3)
    assert set(pipe.predict(["sad"])) <= {"a", "b"}


# ---------------------------------------------------------------------------
# Saved evidence
# ---------------------------------------------------------------------------
def _no_nan(obj) -> bool:
    if isinstance(obj, float):
        return not math.isnan(obj)
    if isinstance(obj, dict):
        return all(_no_nan(v) for v in obj.values())
    if isinstance(obj, list):
        return all(_no_nan(v) for v in obj)
    return True


def test_rf_evidence_validation_only_and_selection_unchanged():
    if not RF_VALIDATION.exists():
        pytest.skip("Random Forest evidence not present")
    rf = json.loads(RF_VALIDATION.read_text(encoding="utf-8"))
    assert "test split was not loaded" in rf["procedure"]
    assert "test_metrics" not in rf
    m = rf["validation_metrics"]
    assert sum(map(sum, m["confusion_matrix"])) == 4893
    rows = load_baseline_comparison()
    assert [r["model"] for r in rows][0] == load_model_selection().selected_model
    assert rf["selection_changed"] is False


def test_xai_evidence_is_consistent():
    if not XAI_EVALUATION.exists():
        pytest.skip("XAI evidence not present")
    raw = json.loads(XAI_EVALUATION.read_text(encoding="utf-8"))
    assert _no_nan(raw["summary"])
    assert all("text" not in r for r in raw["records"])  # no raw personal text stored
    s = load_xai_summary()
    assert s["sample"]["n_texts"] == len(raw["records"])
    assert s["max_shap_additivity_error"] < 1e-8
    assert s["max_coefficient_additivity_error"] < 1e-8
    top = str(max(s["deletion_k"]))
    for method in ("coefficient", "lime", "shap"):
        assert s["deletion"][top][method]["mean_score_drop"] > s["deletion"][top]["random"]["mean_score_drop"]
