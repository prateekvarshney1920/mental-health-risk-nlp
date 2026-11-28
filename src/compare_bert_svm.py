"""Compare BERT (EXP-040) with the TF-IDF + LinearSVC baseline (EXP-021) on the test split.

Both models were evaluated once on the same 4,893 test rows; this script only compares
predictions already made (post hoc, nothing is retrained or tuned):

1. Consistency: BERT's saved test logits must reproduce the confusion matrix in its
   results file, and the SVM's predictions must reproduce EXP-021's.
2. Paired significance: exact McNemar test on the rows where exactly one model is right,
   and a paired bootstrap (2,000 resamples, seed 42) of the macro-F1 and accuracy
   differences.
3. Bootstrap 95% intervals for BERT's metrics, as EXP-023 gave for the SVM.
4. The Depression <-> Suicidal confusion counts for both models.
5. Probability calibration of BERT's logits: softmax as-is versus temperature scaling
   fitted on the validation logits (one parameter), scored on test (ECE, Brier, NLL).

Inputs (BERT logits stay local; models/ is gitignored):
    models/bert/bert-base-uncased/{val,test}_logits.npy
    evidence/experiments/bert_bert-base-uncased_results.json
Output:
    evidence/experiments/bert_vs_svm.json  (includes BERT's test predictions, so the
    comparison can be re-run without the logits)

Usage:  python src/compare_bert_svm.py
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
from scipy.optimize import minimize_scalar
from scipy.stats import binomtest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.baseline import compute_metrics  # noqa: E402
from src.bootstrap_ci import bootstrap, paired_difference  # noqa: E402
from src.evidence import load_test_results  # noqa: E402
from src.explain import load_model  # noqa: E402
from src.preprocess import normalize_text  # noqa: E402
from src.risk import calibration_metrics, softmax  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
CLASSES = ["Anxiety", "Depression", "Normal", "Suicidal"]
LOGITS_DIR = REPO_ROOT / "models" / "bert" / "bert-base-uncased"
BERT_RESULTS = REPO_ROOT / "evidence" / "experiments" / "bert_bert-base-uncased_results.json"
OUTPUT = REPO_ROOT / "evidence" / "experiments" / "bert_vs_svm.json"
PROCESSED = REPO_ROOT / "data" / "processed"


def fit_temperature(logits: np.ndarray, labels: list[str]) -> float:
    y = np.array([CLASSES.index(lbl) for lbl in labels])

    def nll(t: float) -> float:
        p = softmax(logits / t)
        return float(-np.log(np.clip(p[np.arange(len(y)), y], 1e-12, 1)).mean())

    return float(minimize_scalar(nll, bounds=(0.05, 20.0), method="bounded").x)


def main() -> dict[str, Any]:
    test = pd.read_csv(PROCESSED / "test.csv", dtype=str, keep_default_na=False)
    val = pd.read_csv(PROCESSED / "val.csv", dtype=str, keep_default_na=False)
    y_test, y_val = test["status"].tolist(), val["status"].tolist()

    bert_results = json.loads(BERT_RESULTS.read_text(encoding="utf-8"))
    test_logits = np.load(LOGITS_DIR / "test_logits.npy")
    val_logits = np.load(LOGITS_DIR / "val_logits.npy")
    bert_pred = [CLASSES[i] for i in test_logits.argmax(axis=1)]
    bert_metrics = compute_metrics(y_test, bert_pred, CLASSES)
    if bert_metrics["confusion_matrix"] != bert_results["test_metrics"]["confusion_matrix"]:
        raise ValueError("BERT test logits do not reproduce the confusion matrix in its results file.")

    svm_pred = load_model().predict([normalize_text(t) for t in test["clean_text"]]).tolist()
    svm_metrics = compute_metrics(y_test, svm_pred, CLASSES)
    if svm_metrics["confusion_matrix"] != load_test_results().confusion_matrix:
        raise ValueError("SVM predictions do not reproduce EXP-021's confusion matrix.")

    yt, b, s = np.asarray(y_test), np.asarray(bert_pred), np.asarray(svm_pred)
    only_bert = int(((b == yt) & (s != yt)).sum())
    only_svm = int(((s == yt) & (b != yt)).sum())
    mcnemar_p = float(binomtest(only_bert, only_bert + only_svm, 0.5).pvalue)

    t_hat = fit_temperature(val_logits, y_val)
    cal = {
        "temperature_fitted_on": "validation logits (the split also used to pick the checkpoint)",
        "temperature": t_hat,
        "test_softmax": calibration_metrics(softmax(test_logits), y_test),
        "test_temperature_scaled": calibration_metrics(softmax(test_logits / t_hat), y_test),
    }

    def dep_sui(m: dict[str, Any]) -> dict[str, int]:
        cm = m["confusion_matrix"]
        return {"depression_as_suicidal": cm[1][3], "suicidal_as_depression": cm[3][1],
                "total_errors": int(sum(sum(r) for r in cm) - sum(cm[i][i] for i in range(4)))}

    report = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "experiment_id": "EXP-040 (comparison)",
        "data": "data/processed/test.csv (4,893 rows); both models evaluated once before this comparison",
        "bert": {"run": "EXP-040 (evaluate-only on interrupted run's best checkpoint)",
                 "test_metrics": {k: bert_metrics[k] for k in ("accuracy", "macro_f1", "weighted_f1", "macro_precision", "macro_recall")},
                 "per_class_f1": {c: bert_metrics["per_class"][c]["f1"] for c in CLASSES},
                 "bootstrap_95ci": bootstrap(y_test, bert_pred)},
        "svm": {"run": "EXP-021",
                "test_metrics": {k: svm_metrics[k] for k in ("accuracy", "macro_f1", "weighted_f1", "macro_precision", "macro_recall")},
                "per_class_f1": {c: svm_metrics["per_class"][c]["f1"] for c in CLASSES}},
        "paired": {
            "mcnemar_exact": {"only_bert_correct": only_bert, "only_svm_correct": only_svm, "p_value": mcnemar_p},
            "bootstrap_macro_f1_difference": paired_difference(y_test, svm_pred, bert_pred, "macro_f1"),
            "bootstrap_accuracy_difference": paired_difference(y_test, svm_pred, bert_pred, "accuracy"),
            "note": "difference = BERT minus SVM",
        },
        "depression_suicidal_confusion": {"bert": dep_sui(bert_metrics), "svm": dep_sui(svm_metrics)},
        "bert_calibration": cal,
        "bert_test_predictions": [CLASSES.index(p) for p in bert_pred],
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
    }
    OUTPUT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    d = report["paired"]["bootstrap_macro_f1_difference"]
    print(f"BERT macro-F1 {bert_metrics['macro_f1']:.4f} vs SVM {svm_metrics['macro_f1']:.4f}; "
          f"difference {d['difference']:+.4f} [{d['ci_low']:+.4f}, {d['ci_high']:+.4f}]")
    print(f"McNemar: only BERT right {only_bert}, only SVM right {only_svm}, p = {mcnemar_p:.2e}")
    print(f"Temperature {t_hat:.3f}: test ECE {cal['test_softmax']['ece_top_label']:.4f} -> "
          f"{cal['test_temperature_scaled']['ece_top_label']:.4f}")
    print("Dep<->Sui:", report["depression_suicidal_confusion"])
    print(f"Wrote {OUTPUT.relative_to(REPO_ROOT)}")
    return report


if __name__ == "__main__":
    main()
