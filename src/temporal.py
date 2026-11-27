"""Phase 6 temporal layer (EXPERIMENTAL): smoothing and change detection over a
session's sequence of risk scores.

A session is the entries one person classifies in one dashboard session, in order.
Each entry has a risk score from src/risk.py. Single entries are noisy (about 10% of
Normal-labelled texts score above Low on their own), so the trend view smooths the
scores and looks for sustained change relative to the session's own earlier level.

Smoothing
---------
Exponentially weighted moving average (EWMA):
    s_1 = x_1,    s_t = alpha * x_t + (1 - alpha) * s_{t-1}
alpha = 1 means no smoothing.

Change detection
----------------
From entry MIN_ENTRIES_FOR_TREND onward, a "rise" is flagged when the smoothed score is
at least DELTA above the lowest smoothed value since the session start or the last
flagged change; a "fall" when it is at least DELTA below the highest. After a flag the
reference resets to the current value, so a later further change can be flagged again.

Detecting change relative to the session's own baseline was chosen over waiting for the
smoothed score to cross a band threshold: Suicidal-labelled texts average a score only
just above the High threshold, so a smoothed series rarely reaches High quickly, while
sessions of stable Normal text cross into Moderate by chance too often (EXP-100).

ALPHA and DELTA were chosen by simulation on out-of-fold scores (EXP-100,
src/temporal_simulation.py). The dataset has no per-person sequences, so the sessions
were synthetic, assembled from independent posts. Not clinically validated. Entries are
held in browser-session memory only; nothing is stored.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from src.risk import band_for_score

TREND_ALPHA = 0.2  # chosen in EXP-100; see docs/TEMPORAL_ANALYSIS.md
TREND_DELTA = 0.25  # chosen in EXP-100
MIN_ENTRIES_FOR_TREND = 3

TREND_NOTE = (
    "Experimental. The trend line is an exponentially weighted moving average of the "
    "entries' risk scores, so a single unusual entry moves it only partly. A flagged rise "
    "or fall is a prompt to look more closely, not evidence that anything has changed for "
    "the writer. Settings were tuned on synthetic sessions, not real histories."
)


def ewma(scores: Sequence[float], alpha: float = TREND_ALPHA) -> list[float]:
    if not 0.0 < alpha <= 1.0:
        raise ValueError(f"alpha must be in (0, 1], got {alpha}.")
    out: list[float] = []
    for x in scores:
        if not 0.0 <= x <= 1.0:
            raise ValueError(f"Scores must be in [0, 1], got {x}.")
        out.append(x if not out else alpha * x + (1 - alpha) * out[-1])
    return out


def detect_changes(
    smoothed: Sequence[float],
    delta: float = TREND_DELTA,
    min_entries: int = MIN_ENTRIES_FOR_TREND,
) -> list[str | None]:
    """Per entry: "rise", "fall" or None (see module docstring)."""
    if delta <= 0:
        raise ValueError("delta must be positive.")
    events: list[str | None] = []
    lo = hi = None
    for t, s in enumerate(smoothed):
        event = None
        if lo is None:
            lo = hi = s
        elif t + 1 >= min_entries and s - lo >= delta - 1e-12:
            event = "rise"
        elif t + 1 >= min_entries and hi - s >= delta - 1e-12:
            event = "fall"
        if event:
            lo = hi = s
        else:
            lo, hi = min(lo, s), max(hi, s)
        events.append(event)
    return events


@dataclass(frozen=True)
class TrendPoint:
    index: int  # 1-based entry number
    score: float
    smoothed: float
    band: str  # band of the single entry's score
    smoothed_band: str
    event: str | None  # "rise", "fall" or None


def analyse_trend(
    scores: Sequence[float], alpha: float = TREND_ALPHA, delta: float = TREND_DELTA
) -> list[TrendPoint]:
    smoothed = ewma(scores, alpha)
    events = detect_changes(smoothed, delta)
    return [
        TrendPoint(i + 1, float(x), float(s), band_for_score(x),
                   band_for_score(min(max(s, 0.0), 1.0)), e)
        for i, (x, s, e) in enumerate(zip(scores, smoothed, events))
    ]


def first_event(points: Sequence[TrendPoint], kind: str = "rise", start: int = 0) -> int | None:
    """0-based index of the first ``kind`` event at or after ``start``, else None."""
    return next((p.index - 1 for p in points[start:] if p.event == kind), None)


def summarise_trend(points: Sequence[TrendPoint]) -> str:
    """One plain-language sentence about the session so far."""
    if not points:
        return "No entries yet."
    if len(points) < MIN_ENTRIES_FOR_TREND:
        n = len(points)
        return f"{n} entr{'y' if n == 1 else 'ies'} so far; a trend needs at least {MIN_ENTRIES_FOR_TREND}."
    last = points[-1]
    text = f"After {len(points)} entries the smoothed score is {last.smoothed:.2f} ({last.smoothed_band} range)."
    flagged = [p for p in points if p.event]
    if flagged:
        latest = flagged[-1]
        word = "A rise" if latest.event == "rise" else "A fall"
        text += f" {word} was last flagged at entry {latest.index}."
    else:
        text += f" No change of {TREND_DELTA} or more has been flagged."
    return text
