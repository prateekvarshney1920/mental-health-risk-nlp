"""Tests for the experimental session trend (src/temporal.py) and its evidence."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.evidence import TEMPORAL_SIMULATION, load_temporal_summary  # noqa: E402
from src.temporal import (  # noqa: E402
    MIN_ENTRIES_FOR_TREND,
    TREND_ALPHA,
    TREND_DELTA,
    analyse_trend,
    detect_changes,
    ewma,
    first_event,
    summarise_trend,
)


# ---------------------------------------------------------------------------
# EWMA
# ---------------------------------------------------------------------------
def test_ewma_formula():
    assert ewma([0.0, 1.0, 1.0], alpha=0.5) == pytest.approx([0.0, 0.5, 0.75])


def test_ewma_alpha_one_is_identity_and_constant_is_fixed_point():
    xs = [0.1, 0.9, 0.3]
    assert ewma(xs, alpha=1.0) == pytest.approx(xs)
    assert ewma([0.4] * 6, alpha=0.2) == pytest.approx([0.4] * 6)


def test_ewma_dampens_a_single_spike():
    s = ewma([0.05, 0.05, 0.95, 0.05], alpha=TREND_ALPHA)
    assert s[2] < 0.25  # one High-looking entry does not move the trend out of Low


@pytest.mark.parametrize("alpha", [0.0, -0.1, 1.1])
def test_ewma_rejects_bad_alpha(alpha):
    with pytest.raises(ValueError):
        ewma([0.5], alpha=alpha)


def test_ewma_rejects_out_of_range_scores():
    with pytest.raises(ValueError):
        ewma([0.5, 1.2])


def test_empty_session():
    assert ewma([]) == [] and analyse_trend([]) == []
    assert summarise_trend([]) == "No entries yet."


# ---------------------------------------------------------------------------
# Change detection
# ---------------------------------------------------------------------------
def test_no_flag_before_min_entries():
    events = detect_changes([0.0, 0.9], delta=0.25)
    assert events == [None, None]
    assert MIN_ENTRIES_FOR_TREND == 3


def test_rise_flag_at_threshold_and_not_just_below():
    assert detect_changes([0.1, 0.1, 0.35], delta=0.25)[2] == "rise"
    assert detect_changes([0.1, 0.1, 0.34], delta=0.25)[2] is None


def test_rise_measured_from_lowest_point_and_reference_resets():
    # Lowest point 0.0 at entry 2; 0.26 at entry 4 is a rise; the next rise needs
    # another 0.25 above 0.26.
    events = detect_changes([0.2, 0.0, 0.1, 0.26, 0.4, 0.52], delta=0.25)
    assert events == [None, None, None, "rise", None, "rise"]


def test_fall_flag():
    assert detect_changes([0.8, 0.8, 0.5], delta=0.25)[2] == "fall"


def test_stable_session_never_flags():
    assert all(e is None for e in detect_changes([0.3, 0.32, 0.28, 0.31, 0.3], delta=0.25))


def test_bad_delta_rejected():
    with pytest.raises(ValueError):
        detect_changes([0.1], delta=0)


def test_analyse_trend_points_and_first_event():
    scores = [0.05, 0.05, 0.05, 0.8, 0.8, 0.8, 0.8]
    pts = analyse_trend(scores)
    assert [p.index for p in pts] == list(range(1, 8))
    assert [p.score for p in pts] == pytest.approx(scores)
    assert pts[3].band == "High" and pts[3].smoothed_band == "Low"  # spike is damped
    rise = first_event(pts, "rise")
    assert rise is not None and rise >= 3
    assert first_event(pts, "fall") is None
    later = first_event(pts, "rise", start=rise + 1)
    assert later is None or later > rise


def test_summary_sentences():
    assert "needs at least" in summarise_trend(analyse_trend([0.1, 0.2]))
    flat = summarise_trend(analyse_trend([0.1, 0.1, 0.1]))
    assert "No change" in flat and "Low range" in flat
    up = summarise_trend(analyse_trend([0.05, 0.05, 0.05, 0.9, 0.9, 0.9]))
    assert "rise was last flagged" in up


# ---------------------------------------------------------------------------
# Evidence
# ---------------------------------------------------------------------------
def test_simulation_evidence_matches_settings_and_rule():
    if not TEMPORAL_SIMULATION.exists():
        pytest.skip("Temporal simulation evidence not present")
    raw = json.loads(TEMPORAL_SIMULATION.read_text(encoding="utf-8"))
    s = load_temporal_summary()
    assert (s["chosen"]["alpha"], s["chosen"]["delta"]) == (TREND_ALPHA, TREND_DELTA)
    grid = raw["oof_grid"]
    chosen = grid[f"{TREND_ALPHA}|{TREND_DELTA}"]
    assert chosen["max_false_alarm_constrained"] <= 0.10
    feasible = [g for g in grid.values() if g["max_false_alarm_constrained"] <= 0.10]
    assert chosen["mean_delay_shift_scenarios"] == pytest.approx(min(g["mean_delay_shift_scenarios"] for g in feasible))
    # Smoothing is what keeps false alarms down.
    assert s["oof_no_smoothing_same_delta"]["stable_normal"]["false_alarm_rate"] > 0.5
    assert s["test_chosen"]["stable_normal"]["false_alarm_rate"] < 0.10
    assert "synthetic" in raw["status"].lower()
