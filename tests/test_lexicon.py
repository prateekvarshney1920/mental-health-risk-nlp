"""Tests for the lexicon baselines (src/lexicon_baseline.py, EXP-024)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

pytest.importorskip("vaderSentiment")
from src.lexicon_baseline import KEYWORD_FEATURES, LEXICON, OUTPUT, featurise, keyword_features  # noqa: E402


def test_keyword_rates_per_100_tokens_and_phrases():
    rates = dict(zip(KEYWORD_FEATURES, keyword_features("I feel so anxious, I want to die. Panic again")))
    # 10 tokens: "anxious" + "panic" = 2 anxiety hits; "want to die" = 1 suicide hit
    assert rates["rate_anxiety"] == pytest.approx(20.0)
    assert rates["rate_suicide"] == pytest.approx(10.0)
    assert rates["rate_wellbeing"] == 0.0


def test_whole_words_only_and_empty_text():
    assert keyword_features("sadly unhappy") == [0.0, 0.0, 0.0, 0.0]
    assert keyword_features("") == [0.0, 0.0, 0.0, 0.0]


def test_dataset_artefact_word_excluded():
    assert all("restless" not in words for words in LEXICON.values())


def test_featurise_shapes():
    f = featurise(["I am fine", "everything is hopeless"])
    assert f["vader"].shape == (2, 4) and f["keywords"].shape == (2, 4) and f["vader+keywords"].shape == (2, 8)


def test_evidence_validation_only_and_below_tfidf():
    if not OUTPUT.exists():
        pytest.skip("Lexicon evidence not present")
    r = json.loads(OUTPUT.read_text(encoding="utf-8"))
    assert "test split was not loaded" in r["procedure"]
    comp = r["comparison_val_macro_f1"]
    for k in ("lexicon_vader", "lexicon_keywords", "lexicon_vader+keywords"):
        assert comp[k] < comp["tfidf_linear_svc"]
    for v in r["results"].values():
        assert sum(map(sum, v["validation_metrics"]["confusion_matrix"])) == 4893
