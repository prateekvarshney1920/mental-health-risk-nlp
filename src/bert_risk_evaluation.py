"""EXP-062: the experimental risk layer on BERT, evaluated once on the test split.

Uses the saved EXP-040 test logits (no GPU needed) and the temperature fitted on the
validation logits (src/compare_bert_svm.py). Every risk-layer design value is the one
fixed in EXP-060 before any test data was seen; nothing is tuned here. The SVM's
numbers (EXP-061) are copied alongside for comparison.

    python src/bert_risk_evaluation.py
"""

from __future__ import annotations

import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.bert_service import BERT_COMPARISON, BERT_DIR, TemperatureCalibrator, load_temperature  # noqa: E402
from src.preprocess import normalize_text  # noqa: E402
from src.risk import (  # noqa: E402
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
)

REPO_ROOT = Path(__file__).resolve().parents[1]
TEST_PATH = REPO_ROOT / "data" / "processed" / "test.csv"
LOGITS = BERT_DIR / "test_logits.npy"
SVM_EVAL = RISK_EVIDENCE / "risk_evaluation.json"
OUT_JSON = RISK_EVIDENCE / "bert_risk_evaluation.json"


def run() -> dict[str, Any]:
    df = pd.read_csv(TEST_PATH, dtype={"clean_text": str, "status": str})
    texts = [normalize_text(t) for t in df["clean_text"].fillna("")]
    labels = df["status"].tolist()
    logits = np.load(LOGITS)
    if logits.shape != (len(labels), len(CLASSES)):
        raise ValueError(f"Logits shape {logits.shape} does not match {len(labels)} test rows.")
    saved = json.loads(BERT_COMPARISON.read_text())["bert_test_predictions"]
    if logits.argmax(axis=1).tolist() != list(saved):  # stored as class indices
        raise ValueError("Saved logits disagree with the predictions recorded in bert_vs_svm.json.")

    t = load_temperature()
    probs = TemperatureCalibrator(t).predict_proba(logits)
    a = assess_probabilities(probs)
    labels_arr = np.asarray(labels)
    crisis = np.array([bool(crisis_matches(x)) for x in texts])
    support = crisis | (a["band"] == "High")
    sui = labels_arr == "Suicidal"
    svm = json.loads(SVM_EVAL.read_text())

    results = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "experiment_id": "EXP-062",
        "status": "EXPERIMENTAL risk layer on BERT; all design values fixed in EXP-060; not clinically validated.",
        "data": "data/processed/test.csv via the saved EXP-040 test logits (single evaluation)",
        "n": len(labels),
        "calibration_method": f"softmax(logits / T), T = {t:.4f} fitted on validation logits",
        "design": {"risk_weights": RISK_WEIGHTS, "thresholds": list(THRESHOLDS),
                   "borderline_margin": BORDERLINE_MARGIN, "confidence_floor": CONFIDENCE_FLOOR},
        "calibration": calibration_metrics(probs, labels),
        "bands": band_summary(probs, labels),
        "crisis_rule": {
            "suicidal_not_banded_high": int((sui & (a["band"] != "High")).sum()),
            "suicidal_not_banded_high_caught_by_rule": int((sui & (a["band"] != "High") & crisis).sum()),
            "support_shown_rate_by_true_label": {lbl: float(support[labels_arr == lbl].mean()) for lbl in CLASSES},
        },
        "svm_exp061_for_comparison": {
            "calibration": svm["calibration"]["calibrated"],
            "bands": {k: svm["bands"][k] for k in ("band_agreement", "band_macro_f1", "suicidal_banded_high",
                                                  "suicidal_banded_low", "normal_banded_high", "borderline_rate",
                                                  "abstention_rate", "band_agreement_non_abstained")},
            "crisis_rule": {k: svm["crisis_rule"][k] for k in ("suicidal_not_banded_high",
                                                              "suicidal_not_banded_high_caught_by_rule",
                                                              "support_shown_rate_by_true_label")},
        },
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
    }
    with open(OUT_JSON, "w", encoding="utf-8", newline="\n") as f:
        json.dump(results, f, indent=2)
    return results


def main() -> None:
    r = run()
    b, s = r["bands"], r["svm_exp061_for_comparison"]["bands"]
    rows = [("band agreement", "band_agreement"), ("band macro-F1", "band_macro_f1"),
            ("Suicidal banded High", "suicidal_banded_high"), ("Suicidal banded Low", "suicidal_banded_low"),
            ("Normal banded High", "normal_banded_high"), ("borderline rate", "borderline_rate"),
            ("abstention rate", "abstention_rate"), ("agreement when not abstained", "band_agreement_non_abstained")]
    print(f"{'':32s}{'BERT':>8s}{'SVM':>8s}")
    for name, k in rows:
        print(f"{name:32s}{b[k]:8.3f}{s[k]:8.3f}")
    c = r["crisis_rule"]
    print(f"Suicidal not banded High: {c['suicidal_not_banded_high']} "
          f"(crisis rule catches {c['suicidal_not_banded_high_caught_by_rule']})")
    print(f"Wrote {OUT_JSON.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
