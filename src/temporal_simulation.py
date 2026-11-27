"""Phase 6: choose the trend smoothing parameter by simulation (EXP-100).

The dataset holds independent posts, not per-person sequences, so real trends cannot
be measured. Instead, synthetic 20-entry sessions are assembled by drawing posts of a
given dataset label, optionally switching label halfway, and running the trend layer
(src/temporal.py) over their risk scores (src/risk.py). This measures how the smoother
trades responsiveness against false alarms. It says nothing about how real people's
writing changes over time.

Selection data: out-of-fold risk scores over train+val (5-fold, as EXP-060), so no
score comes from a model that trained on that text. The selected alpha is then reported
on sessions built from test texts. The test split does not influence the choice.

Scenarios (20 entries; shifts happen at entry 11)
------------------------------------------------
    stable_<label>          20 posts of one label      false alarm: any "rise" flagged
    normal_to_depression    10 Normal, 10 Depression   delay: entries until the first rise
    normal_to_suicidal      10 Normal, 10 Suicidal       flagged at or after entry 11
    depression_to_suicidal  10 Depression, 10 Suicidal   (a miss counts as 11)

Selection rule: among (alpha, delta) pairs whose false-alarm rate is at most 10% in each
of the stable Normal, Anxiety and Depression scenarios, pick the lowest mean delay over
the three shift scenarios (ties: larger alpha, then smaller delta).

Design history (recorded, not hidden): the first rule, fixed before any run, flagged a
change when the smoothed score crossed into a higher band. On out-of-fold data no alpha
kept stable-Normal false alarms at or below 10% while still detecting Normal -> Suicidal
shifts; its grid is kept in the output under "rejected_band_crossing". The rise-from-
baseline rule replaced it. Both were evaluated on out-of-fold data only.

Output: evidence/temporal/temporal_simulation.json, evidence/temporal/alpha_tradeoff.png

Usage:  python src/temporal_simulation.py
"""

from __future__ import annotations

import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.baseline import CONFIG, load_split  # noqa: E402
from src.explain import load_model  # noqa: E402
from src.preprocess import normalize_text  # noqa: E402
from src.risk import CLASSES, RISK_WEIGHTS, load_calibrator, out_of_fold_scores  # noqa: E402
from src.risk import BANDS, band_for_score  # noqa: E402
from src.temporal import analyse_trend, ewma, first_event  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = REPO_ROOT / "evidence" / "temporal"
OUT_JSON = OUT_DIR / "temporal_simulation.json"
OUT_PNG = OUT_DIR / "alpha_tradeoff.png"

SEED = 42
N_SESSIONS = 2000
LENGTH = 20
SHIFT_AT = 10  # 0-based index of the first post after the shift
MISS_PENALTY = LENGTH - SHIFT_AT + 1
MAX_FALSE_ALARM = 0.10
ALPHAS = [round(a, 1) for a in np.arange(0.1, 1.01, 0.1)]
DELTAS = [0.15, 0.2, 0.25, 0.3, 0.35, 0.4]

SCENARIOS: dict[str, tuple[str, str]] = {
    "stable_normal": ("Normal", "Normal"),
    "stable_anxiety": ("Anxiety", "Anxiety"),
    "stable_depression": ("Depression", "Depression"),
    "stable_suicidal": ("Suicidal", "Suicidal"),
    "normal_to_depression": ("Normal", "Depression"),
    "normal_to_suicidal": ("Normal", "Suicidal"),
    "depression_to_suicidal": ("Depression", "Suicidal"),
}
CONSTRAINED = ["stable_normal", "stable_anxiety", "stable_depression"]
SHIFT_SCENARIOS = [k for k, (a, b) in SCENARIOS.items() if a != b]


def scores_from_decision(cal, decision: np.ndarray) -> np.ndarray:
    probs = cal.predict_proba(decision)
    w = np.array([RISK_WEIGHTS[c] for c in CLASSES])
    return np.clip(probs @ w, 0.0, 1.0)


def pools_oof(cal) -> dict[str, np.ndarray]:
    tr_t, tr_l = load_split(CONFIG["train_path"], CONFIG)
    va_t, va_l = load_split(CONFIG["val_path"], CONFIG)
    texts, labels = tr_t + va_t, tr_l + va_l
    print(f"Out-of-fold scores for {len(texts)} train+val texts")
    s = scores_from_decision(cal, out_of_fold_scores(texts, labels, CONFIG))
    lab = np.asarray(labels)
    return {c: s[lab == c] for c in CLASSES}


def pools_test(cal) -> dict[str, np.ndarray]:
    model = load_model()
    df = pd.read_csv(REPO_ROOT / "data" / "processed" / "test.csv", dtype=str)
    texts = [normalize_text(t) for t in df["clean_text"].fillna("")]
    s = scores_from_decision(cal, model.decision_function(texts))
    lab = df["status"].to_numpy()
    return {c: s[lab == c] for c in CLASSES}


def _sessions(pools: dict[str, np.ndarray], seed: int) -> dict[str, np.ndarray]:
    """The same random sessions for every (alpha, delta), so settings are compared fairly."""
    rng = np.random.default_rng(seed)
    return {
        name: np.stack([
            np.concatenate([rng.choice(pools[a], SHIFT_AT), rng.choice(pools[b], LENGTH - SHIFT_AT)])
            for _ in range(N_SESSIONS)
        ])
        for name, (a, b) in SCENARIOS.items()
    }


def simulate(sessions: dict[str, np.ndarray], alpha: float, delta: float) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for name, (a, b) in SCENARIOS.items():
        firsts = [first_event(analyse_trend(seq.tolist(), alpha, delta), "rise",
                              start=0 if a == b else SHIFT_AT) for seq in sessions[name]]
        if a == b:
            out[name] = {"false_alarm_rate": float(np.mean([f is not None for f in firsts]))}
        else:
            d = np.array([MISS_PENALTY if f is None else f - SHIFT_AT + 1 for f in firsts])
            hit = d < MISS_PENALTY
            out[name] = {
                "detected_rate": float(hit.mean()),
                "mean_delay": float(d.mean()),
                "median_delay_detected": float(np.median(d[hit])) if hit.any() else None,
            }
    out["max_false_alarm_constrained"] = max(out[k]["false_alarm_rate"] for k in CONSTRAINED)
    out["mean_delay_shift_scenarios"] = float(np.mean([out[k]["mean_delay"] for k in SHIFT_SCENARIOS]))
    return out


def rejected_band_crossing(sessions: dict[str, np.ndarray]) -> dict[str, Any]:
    """The first design: flag when the smoothed band rises (kept for the record)."""
    res = {}
    for alpha in ALPHAS:
        def bands(seq):
            return [BANDS.index(band_for_score(min(max(v, 0.0), 1.0))) for v in ewma(seq.tolist(), alpha)]
        fa = np.mean([max(bands(seq)) > 0 for seq in sessions["stable_normal"]])
        delays = []
        for seq in sessions["normal_to_suicidal"]:
            b = bands(seq)
            hit = next((t for t in range(SHIFT_AT, LENGTH) if b[t] == 2), None)
            delays.append(MISS_PENALTY if hit is None else hit - SHIFT_AT + 1)
        res[str(alpha)] = {"stable_normal_ever_above_low": float(fa),
                           "normal_to_suicidal_mean_delay_to_high": float(np.mean(delays))}
    return res


def select(grid: dict[str, dict[str, Any]]) -> tuple[float, float]:
    ok = [(a, d) for a in ALPHAS for d in DELTAS
          if grid[f"{a}|{d}"]["max_false_alarm_constrained"] <= MAX_FALSE_ALARM]
    if not ok:
        raise RuntimeError("No setting meets the false-alarm constraint.")
    return min(ok, key=lambda ad: (grid[f"{ad[0]}|{ad[1]}"]["mean_delay_shift_scenarios"], -ad[0], ad[1]))


def plot(grid: dict[str, dict[str, Any]], alpha: float, delta: float, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    colors = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#6250d6"]
    markers = ["o", "s", "^", "D", "v", "P"]
    for d, c, m in zip(DELTAS, colors, markers):
        axes[0].plot(ALPHAS, [grid[f"{a}|{d}"]["max_false_alarm_constrained"] * 100 for a in ALPHAS],
                     marker=m, color=c, label=f"delta {d}")
        axes[1].plot(ALPHAS, [grid[f"{a}|{d}"]["mean_delay_shift_scenarios"] for a in ALPHAS],
                     marker=m, color=c, label=f"delta {d}")
    axes[0].axhline(MAX_FALSE_ALARM * 100, color="grey", linestyle=":", linewidth=1)
    axes[0].set_ylabel("% of stable sessions (worst label)")
    axes[0].set_title("False rise alerts")
    axes[1].set_ylabel(f"Mean entries to flag a rise (miss = {MISS_PENALTY})")
    axes[1].set_title("Detection delay, mean of three shift scenarios")
    for ax in axes:
        ax.axvline(alpha, color="black", linewidth=1)
        ax.set_xlabel("EWMA alpha (1 = no smoothing)")
        ax.grid(alpha=0.3)
    axes[1].legend(fontsize=8, ncol=2)
    fig.suptitle(f"Synthetic sessions, out-of-fold scores (chosen: alpha {alpha}, delta {delta})")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    cal = load_calibrator()
    oof_sessions = _sessions(pools_oof(cal), SEED)
    grid_oof = {f"{a}|{d}": simulate(oof_sessions, a, d) for a in ALPHAS for d in DELTAS}
    alpha, delta = select(grid_oof)
    print(f"Chosen alpha {alpha}, delta {delta}")
    test_pools = pools_test(cal)
    chosen_test = simulate(_sessions(test_pools, SEED), alpha, delta)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    results = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "experiment_id": "EXP-100",
        "status": "EXPERIMENTAL. Synthetic sessions from independent posts; not real user histories.",
        "design": {
            "sessions_per_scenario": N_SESSIONS, "length": LENGTH, "shift_at_entry": SHIFT_AT + 1,
            "miss_penalty": MISS_PENALTY, "alphas": ALPHAS, "deltas": DELTAS, "seed": SEED,
            "scenarios": {k: list(v) for k, v in SCENARIOS.items()},
            "selection_rule": (
                f"Among (alpha, delta) with false-alarm rate <= {MAX_FALSE_ALARM:.0%} in each of "
                f"{', '.join(CONSTRAINED)}, lowest mean delay over {', '.join(SHIFT_SCENARIOS)} "
                f"(miss = {MISS_PENALTY}); ties to larger alpha, then smaller delta. Out-of-fold only."
            ),
        },
        "pool_sizes": {"test": {c: int(len(v)) for c, v in test_pools.items()}},
        "chosen": {"alpha": alpha, "delta": delta},
        "oof_chosen": grid_oof[f"{alpha}|{delta}"],
        "test_chosen": chosen_test,
        "oof_no_smoothing_same_delta": grid_oof[f"1.0|{delta}"],
        "oof_grid": grid_oof,
        "rejected_band_crossing": rejected_band_crossing(oof_sessions),
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
    }
    with open(OUT_JSON, "w", encoding="utf-8", newline="\n") as f:
        json.dump(results, f, indent=2)
    plot(grid_oof, alpha, delta, OUT_PNG)
    for name, g in (("OOF chosen", results["oof_chosen"]), ("TEST chosen", chosen_test),
                    ("OOF alpha=1", results["oof_no_smoothing_same_delta"])):
        print(name, json.dumps(g))
    print("rejected:", json.dumps(results["rejected_band_crossing"]))
    print(f"Wrote {OUT_JSON.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
