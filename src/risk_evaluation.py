"""Phase 4: single held-out evaluation of the EXPERIMENTAL risk layer (EXP-061).

Evaluates the saved LinearSVC + calibrator (EXP-060) on data/processed/test.csv with
the design values in src/risk.py fixed beforehand. Nothing is tuned on these results.

The "expected band" for a test text is derived from its dataset label (Normal -> Low,
Anxiety/Depression -> Moderate, Suicidal -> High). That is the same design assumption
the risk layer makes, so band agreement measures internal consistency with the dataset
labels, not clinical validity.

Output
------
    evidence/risk/risk_evaluation.json
    evidence/risk/reliability_diagram.png
    evidence/risk/risk_score_by_label.png

Usage
-----
    python src/risk_evaluation.py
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
import sklearn  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.explain import load_model  # noqa: E402
from src.preprocess import normalize_text  # noqa: E402
from src.risk import (  # noqa: E402
    BANDS,
    BORDERLINE_MARGIN,
    CLASSES,
    CONFIDENCE_FLOOR,
    RISK_EVIDENCE,
    RISK_WEIGHTS,
    THRESHOLDS,
    assess_probabilities,
    band_summary,
    calibration_metrics,
    crisis_matches,
    load_calibrator,
    reliability_bins,
    softmax,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
TEST_PATH = REPO_ROOT / "data" / "processed" / "test.csv"
OUT_JSON = RISK_EVIDENCE / "risk_evaluation.json"
OUT_RELIABILITY = RISK_EVIDENCE / "reliability_diagram.png"
OUT_SCORES = RISK_EVIDENCE / "risk_score_by_label.png"
MIN_BIN_N = 20  # reliability bins with fewer texts are kept in the JSON but not plotted


def run() -> dict[str, Any]:
    model = load_model()
    cal = load_calibrator()
    df = pd.read_csv(TEST_PATH, dtype={"clean_text": str, "status": str})
    texts = [normalize_text(t) for t in df["clean_text"].fillna("")]
    labels = df["status"].tolist()
    x = model.named_steps["tfidf"].transform(texts)
    scores = model.named_steps["clf"].decision_function(x)
    probs = cal.predict_proba(scores)
    a = assess_probabilities(probs)
    labels_arr = np.asarray(labels)

    no_vocab = np.asarray(x.getnnz(axis=1) == 0)
    crisis = np.array([bool(crisis_matches(t)) for t in texts])
    support = crisis | (a["band"] == "High")
    crisis_by_label = {lbl: float(crisis[labels_arr == lbl].mean()) for lbl in CLASSES}
    sui = labels_arr == "Suicidal"

    results = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "experiment_id": "EXP-061",
        "status": "EXPERIMENTAL risk layer; design values fixed before this run; not clinically validated.",
        "data": "data/processed/test.csv (single evaluation of the risk layer)",
        "n": len(labels),
        "design": {
            "risk_weights": RISK_WEIGHTS, "thresholds": list(THRESHOLDS),
            "borderline_margin": BORDERLINE_MARGIN, "confidence_floor": CONFIDENCE_FLOOR,
        },
        "calibration": {
            "uncalibrated_softmax": calibration_metrics(softmax(scores), labels),
            "calibrated": calibration_metrics(probs, labels),
            "reliability_uncalibrated": reliability_bins(softmax(scores), labels),
            "reliability_calibrated": reliability_bins(probs, labels),
        },
        "bands": band_summary(probs, labels),
        "no_vocabulary_texts": int(no_vocab.sum()),
        "crisis_rule": {
            "patterns": "src/risk.py CRISIS_PATTERNS",
            "fire_rate_by_true_label": crisis_by_label,
            "suicidal_not_banded_high": int((sui & (a["band"] != "High")).sum()),
            "suicidal_not_banded_high_caught_by_rule": int((sui & (a["band"] != "High") & crisis).sum()),
            "support_shown_rate_by_true_label": {
                lbl: float(support[labels_arr == lbl].mean()) for lbl in CLASSES
            },
        },
        "sklearn_version": sklearn.__version__,
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
    }
    with open(OUT_JSON, "w", encoding="utf-8", newline="\n") as f:
        json.dump(results, f, indent=2)
    plot_reliability(results["calibration"], OUT_RELIABILITY)
    plot_scores(a["score"], labels_arr, OUT_SCORES)
    report(results)
    return results


def plot_reliability(c: dict[str, Any], path: Path) -> None:
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot([0, 1], [0, 1], ":", color="grey", label="Perfect calibration")
    for key, label, style in [("reliability_uncalibrated", "Softmax of SVM scores", "--s"),
                              ("reliability_calibrated", "Calibrated (EXP-060)", "-o")]:
        bins = [b for b in c[key] if b["n"] >= MIN_BIN_N]  # tiny bins plot as noise
        ax.plot([b["mean_confidence"] for b in bins], [b["accuracy"] for b in bins], style, label=label)
    ece_u = c["uncalibrated_softmax"]["ece_top_label"]
    ece_c = c["calibrated"]["ece_top_label"]
    ax.set_title(f"Test reliability (ECE {ece_u:.3f} → {ece_c:.3f})")
    ax.set_xlabel(f"Predicted probability of top category (bins with n ≥ {MIN_BIN_N})")
    ax.set_ylabel("Observed accuracy")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.grid(alpha=0.3)
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_scores(scores: np.ndarray, labels: np.ndarray, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 4))
    bins = np.linspace(0, 1, 41)
    for lbl in ["Normal", "Anxiety", "Depression", "Suicidal"]:
        ax.hist(scores[labels == lbl], bins=bins, histtype="step", linewidth=1.6, label=lbl, density=True)
    for t in THRESHOLDS:
        ax.axvline(t, color="black", linewidth=1)
        ax.axvspan(t - BORDERLINE_MARGIN, t + BORDERLINE_MARGIN, color="grey", alpha=0.15)
    ax.text(0.12, 0.97, "Low", transform=ax.transAxes, ha="center", va="top")
    ax.text(0.5, 0.97, "Moderate", transform=ax.transAxes, ha="center", va="top")
    ax.text(0.88, 0.97, "High", transform=ax.transAxes, ha="center", va="top")
    ax.set_xlabel("Experimental risk score")
    ax.set_ylabel("Density")
    ax.set_title("Test risk scores by dataset label (grey = borderline zone)")
    ax.legend(title="Dataset label", loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=4, frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def report(r: dict[str, Any]) -> None:
    c, b, cr = r["calibration"], r["bands"], r["crisis_rule"]
    for k in ("uncalibrated_softmax", "calibrated"):
        m = c[k]
        print(f"{k:22s} NLL {m['nll']:.4f} Brier {m['brier']:.4f} ECE {m['ece_top_label']:.4f} "
              f"acc {m['accuracy']:.4f} conf {m['mean_confidence']:.4f}")
    print(f"Bands {b['band_distribution']} agreement {b['band_agreement']:.4f} macro-F1 {b['band_macro_f1']:.4f}")
    print(f"Suicidal->High {b['suicidal_banded_high']:.4f} Suicidal->Low {b['suicidal_banded_low']:.4f} "
          f"Normal->High {b['normal_banded_high']:.4f}")
    print(f"Borderline {b['borderline_rate']:.4f} (agreement {b['band_agreement_borderline']:.4f} vs "
          f"{b['band_agreement_not_borderline']:.4f}); abstain {b['abstention_rate']:.4f} "
          f"(agreement kept {b['band_agreement_non_abstained']:.4f}, abstained {b['band_agreement_abstained']:.4f})")
    print(f"Crisis rule fire rate {cr['fire_rate_by_true_label']}")
    print(f"Suicidal not High: {cr['suicidal_not_banded_high']}, caught by rule: {cr['suicidal_not_banded_high_caught_by_rule']}")
    print(f"Support shown {cr['support_shown_rate_by_true_label']}")
    print(f"Wrote {OUT_JSON.relative_to(REPO_ROOT)}")
    for lbl in CLASSES:
        print(lbl, b["true_label_by_band"][lbl], f"mean score {b['mean_score_by_true_label'][lbl]:.3f}")


if __name__ == "__main__":
    run()
