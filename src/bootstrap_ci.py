"""Bootstrap 95% confidence intervals for the saved baseline's test metrics (EXP-023).

Post-hoc and cheap: the saved model's test predictions are computed once, then the
4,893 test rows are resampled with replacement (2,000 times, seed 42) and every metric
is recomputed on each resample. The 2.5th and 97.5th percentiles give a 95% percentile
interval. Nothing is retrained, tuned or selected, so the single-use rule for the test
split is unaffected: this only quantifies the uncertainty of numbers already reported.

The same function will produce intervals for BERT, and a paired bootstrap of the
difference between two models, once EXP-040 has test predictions (see
`paired_difference`).

Output: evidence/experiments/bootstrap_ci.json

Usage:  python src/bootstrap_ci.py
"""

from __future__ import annotations

import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.explain import load_model  # noqa: E402
from src.preprocess import normalize_text  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
TEST_PATH = REPO_ROOT / "data" / "processed" / "test.csv"
OUTPUT = REPO_ROOT / "evidence" / "experiments" / "bootstrap_ci.json"
CLASSES = ["Anxiety", "Depression", "Normal", "Suicidal"]
N_RESAMPLES = 2000
SEED = 42
LEVEL = 0.95


def metric_functions() -> dict[str, Callable[[np.ndarray, np.ndarray], float]]:
    fns: dict[str, Callable[[np.ndarray, np.ndarray], float]] = {
        "accuracy": lambda y, p: accuracy_score(y, p),
        "macro_f1": lambda y, p: f1_score(y, p, labels=CLASSES, average="macro", zero_division=0),
        "weighted_f1": lambda y, p: f1_score(y, p, labels=CLASSES, average="weighted", zero_division=0),
    }
    for c in CLASSES:
        fns[f"f1_{c.lower()}"] = (lambda cls: lambda y, p: f1_score(y, p, labels=[cls], average="macro", zero_division=0))(c)
    return fns


def bootstrap(y_true: Sequence[str], y_pred: Sequence[str], n: int = N_RESAMPLES, seed: int = SEED,
              level: float = LEVEL) -> dict[str, dict[str, float]]:
    """Point estimate and percentile interval for every metric."""
    y, p = np.asarray(y_true), np.asarray(y_pred)
    if len(y) != len(p) or len(y) == 0:
        raise ValueError("y_true and y_pred must be non-empty and the same length.")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(y), size=(n, len(y)))
    lo_q, hi_q = (1 - level) / 2 * 100, (1 + level) / 2 * 100
    out = {}
    for name, fn in metric_functions().items():
        samples = np.array([fn(y[i], p[i]) for i in idx])
        out[name] = {"estimate": float(fn(y, p)), "ci_low": float(np.percentile(samples, lo_q)),
                     "ci_high": float(np.percentile(samples, hi_q)), "std": float(samples.std(ddof=1))}
    return out


def paired_difference(y_true: Sequence[str], pred_a: Sequence[str], pred_b: Sequence[str],
                      metric: str = "macro_f1", n: int = N_RESAMPLES, seed: int = SEED,
                      level: float = LEVEL) -> dict[str, float]:
    """Paired bootstrap of metric(B) - metric(A) on the same resampled rows."""
    fn = metric_functions()[metric]
    y, a, b = np.asarray(y_true), np.asarray(pred_a), np.asarray(pred_b)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(y), size=(n, len(y)))
    diffs = np.array([fn(y[i], b[i]) - fn(y[i], a[i]) for i in idx])
    return {"metric": metric, "difference": float(fn(y, b) - fn(y, a)),
            "ci_low": float(np.percentile(diffs, (1 - level) / 2 * 100)),
            "ci_high": float(np.percentile(diffs, (1 + level) / 2 * 100)),
            "share_b_better": float((diffs > 0).mean())}


def main() -> dict[str, Any]:
    model = load_model()
    df = pd.read_csv(TEST_PATH, dtype=str, keep_default_na=False)
    y_true = df["status"].tolist()
    y_pred = model.predict([normalize_text(t) for t in df["clean_text"]]).tolist()
    results = bootstrap(y_true, y_pred)
    report = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "experiment_id": "EXP-023",
        "model": "models/baseline_linear_svc.joblib (EXP-021)",
        "data": "data/processed/test.csv (post hoc; no retraining or selection)",
        "method": f"Nonparametric percentile bootstrap, {N_RESAMPLES} resamples of {len(y_true)} rows, seed {SEED}, {int(LEVEL * 100)}% interval",
        "n_test": len(y_true),
        "metrics": results,
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
    }
    OUTPUT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    for name, r in results.items():
        print(f"{name:16s} {r['estimate']:.4f}  95% CI [{r['ci_low']:.4f}, {r['ci_high']:.4f}]")
    print(f"Wrote {OUTPUT.relative_to(REPO_ROOT)}")
    return report


if __name__ == "__main__":
    main()
