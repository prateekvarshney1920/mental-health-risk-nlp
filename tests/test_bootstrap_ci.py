"""Tests for bootstrap confidence intervals (src/bootstrap_ci.py, EXP-023)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.bootstrap_ci import OUTPUT, bootstrap, paired_difference  # noqa: E402
from src.evidence import load_test_results  # noqa: E402

Y = ["Anxiety", "Depression", "Normal", "Suicidal"] * 25
P_GOOD = list(Y)
P_MIXED = list(Y)
for i in range(0, 100, 5):
    P_MIXED[i] = "Normal"


def test_perfect_predictions_give_degenerate_interval():
    r = bootstrap(Y, P_GOOD, n=200)
    assert r["accuracy"] == {"estimate": 1.0, "ci_low": 1.0, "ci_high": 1.0, "std": 0.0}


def test_interval_contains_estimate_and_is_reproducible():
    a = bootstrap(Y, P_MIXED, n=300, seed=7)
    b = bootstrap(Y, P_MIXED, n=300, seed=7)
    assert a == b
    for m in a.values():
        assert m["ci_low"] <= m["estimate"] <= m["ci_high"]


def test_paired_difference_sign():
    d = paired_difference(Y, P_MIXED, P_GOOD, n=300)
    assert d["difference"] > 0 and d["ci_low"] > 0 and d["share_b_better"] == 1.0
    same = paired_difference(Y, P_MIXED, P_MIXED, n=100)
    assert same["difference"] == 0.0 and same["ci_low"] == same["ci_high"] == 0.0


def test_rejects_bad_input():
    with pytest.raises(ValueError):
        bootstrap([], [])
    with pytest.raises(ValueError):
        bootstrap(["Normal"], ["Normal", "Anxiety"])


def test_evidence_matches_reported_test_metrics():
    if not OUTPUT.exists():
        pytest.skip("Bootstrap evidence not present")
    r = json.loads(OUTPUT.read_text(encoding="utf-8"))
    t = load_test_results()
    assert r["n_test"] == t.n_samples
    for key in ("accuracy", "macro_f1", "weighted_f1"):
        m = r["metrics"][key]
        assert m["estimate"] == pytest.approx(t.metrics[key], abs=1e-12)
        assert m["ci_low"] < m["estimate"] < m["ci_high"]
        assert m["ci_high"] - m["ci_low"] < 0.05
