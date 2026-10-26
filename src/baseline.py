"""Phase 2 Baseline Experiments: TF-IDF + Logistic Regression and TF-IDF + Linear SVM.

Scientific framing
------------------
The four class labels (Anxiety, Depression, Normal, Suicidal) are text classification
labels derived from forum categories. They are NOT clinically validated diagnoses,
calibrated risk levels, or severity orderings. Results describe text classification
performance only.

Pipeline design
---------------
A scikit-learn Pipeline is used throughout to guarantee that the TF-IDF vectorizer
is fitted exclusively on training data, with no information from validation or test
sets leaking into the feature vocabulary or IDF weights.

Usage
-----
    python src/baseline.py                        # train, validate, evaluate test
    python src/baseline.py --no-final-eval        # skip test evaluation
    python src/baseline.py --help
"""

from __future__ import annotations

import argparse
import csv
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import matplotlib
matplotlib.use("Agg")          # Non-interactive backend; safe in headless environments
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
REPO_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = REPO_ROOT / "data" / "processed"
EXPERIMENTS_DIR = REPO_ROOT / "experiments" / "baselines"
MODELS_DIR = REPO_ROOT / "models"
EVIDENCE_DIR = REPO_ROOT / "evidence" / "experiments"

for _d in [EXPERIMENTS_DIR, MODELS_DIR, EVIDENCE_DIR]:
    _d.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Experiment configuration
# ---------------------------------------------------------------------------
CONFIG: dict[str, Any] = {
    "random_seed": 42,
    "input_text_column": "clean_text",
    "target_column": "status",
    "train_path": str(PROCESSED_DIR / "train.csv"),
    "val_path": str(PROCESSED_DIR / "val.csv"),
    "test_path": str(PROCESSED_DIR / "test.csv"),
    "valid_classes": ["Anxiety", "Depression", "Normal", "Suicidal"],
    "model_selection_criterion": "macro_f1",
    "model_selection_criterion_note": (
        "Macro-F1 was chosen because the four classes are imbalanced (Normal 37%, "
        "Anxiety 11%). Macro averaging weights each class equally, penalising "
        "models that simply ignore the minority class."
    ),
    "tfidf": {
        "analyzer": "word",
        "ngram_range": [1, 2],
        "min_df": 3,
        "max_df": 0.95,
        "sublinear_tf": True,
        "max_features": 100000,
        "notes": (
            "sublinear_tf=True applies log(1+tf) scaling, reducing the influence "
            "of high-frequency terms. min_df=3 removes extremely rare tokens. "
            "max_df=0.95 removes near-universal tokens. No explicit stopword list "
            "is used because negation words (no, not, never) carry emotional signal."
        ),
    },
    "logistic_regression": {
        "C": 1.0,
        "max_iter": 1000,
        "solver": "lbfgs",
        "class_weight": None,
        "notes": (
            "class_weight=None (uniform). Class imbalance is modest (3.34:1 max "
            "ratio) and macro-F1 already penalises class neglect. If Anxiety recall "
            "is unacceptably low, balanced weighting will be evaluated as a "
            "documented second run."
        ),
    },
    "linear_svc": {
        "C": 1.0,
        "max_iter": 2000,
        "class_weight": None,
        "notes": (
            "LinearSVC with hinge loss. Dual=True default suitable for n_samples > "
            "n_features which does not hold for sparse TF-IDF; dual='auto' used. "
            "class_weight=None for same reason as LR."
        ),
    },
    "retrain_on_train_plus_val": True,
    "retrain_note": (
        "After model selection on validation, the selected model is retrained "
        "on train+val combined before final test evaluation, to use all available "
        "supervised signal. The vectorizer is fitted on train+val only."
    ),
    "sklearn_version": sklearn.__version__,
    "python_version": sys.version,
    "platform": platform.platform(),
}


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------
def load_split(path: str | Path, config: dict) -> tuple[list[str], list[str]]:
    """Load a processed split. Returns (texts, labels)."""
    df = pd.read_csv(path, dtype=str)
    text_col = config["input_text_column"]
    label_col = config["target_column"]
    assert text_col in df.columns, f"Column '{text_col}' missing from {path}"
    assert label_col in df.columns, f"Column '{label_col}' missing from {path}"
    valid = set(config["valid_classes"])
    bad = set(df[label_col].unique()) - valid
    assert not bad, f"Unexpected labels in {path}: {bad}"
    texts = df[text_col].fillna("").tolist()
    labels = df[label_col].tolist()
    return texts, labels


# ---------------------------------------------------------------------------
# Pipeline builders
# ---------------------------------------------------------------------------
def build_lr_pipeline(config: dict) -> Pipeline:
    tfidf_cfg = config["tfidf"]
    lr_cfg = config["logistic_regression"]
    return Pipeline([
        ("tfidf", TfidfVectorizer(
            analyzer=tfidf_cfg["analyzer"],
            ngram_range=tuple(tfidf_cfg["ngram_range"]),
            min_df=tfidf_cfg["min_df"],
            max_df=tfidf_cfg["max_df"],
            sublinear_tf=tfidf_cfg["sublinear_tf"],
            max_features=tfidf_cfg["max_features"],
        )),
        ("clf", LogisticRegression(
            C=lr_cfg["C"],
            max_iter=lr_cfg["max_iter"],
            solver=lr_cfg["solver"],
            class_weight=lr_cfg["class_weight"],
            random_state=config["random_seed"],
        )),
    ])


def build_svm_pipeline(config: dict) -> Pipeline:
    tfidf_cfg = config["tfidf"]
    svm_cfg = config["linear_svc"]
    return Pipeline([
        ("tfidf", TfidfVectorizer(
            analyzer=tfidf_cfg["analyzer"],
            ngram_range=tuple(tfidf_cfg["ngram_range"]),
            min_df=tfidf_cfg["min_df"],
            max_df=tfidf_cfg["max_df"],
            sublinear_tf=tfidf_cfg["sublinear_tf"],
            max_features=tfidf_cfg["max_features"],
        )),
        ("clf", LinearSVC(
            C=svm_cfg["C"],
            max_iter=svm_cfg["max_iter"],
            class_weight=svm_cfg["class_weight"],
            dual="auto",
            random_state=config["random_seed"],
        )),
    ])


# ---------------------------------------------------------------------------
# Metrics helper
# ---------------------------------------------------------------------------
def compute_metrics(y_true: list, y_pred: list, labels: list[str]) -> dict[str, Any]:
    """Return a comprehensive metrics dictionary."""
    report = classification_report(y_true, y_pred, labels=labels, output_dict=True)
    cm = confusion_matrix(y_true, y_pred, labels=labels).tolist()
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_precision": precision_score(y_true, y_pred, average="macro", labels=labels, zero_division=0),
        "macro_recall": recall_score(y_true, y_pred, average="macro", labels=labels, zero_division=0),
        "macro_f1": f1_score(y_true, y_pred, average="macro", labels=labels, zero_division=0),
        "weighted_precision": precision_score(y_true, y_pred, average="weighted", labels=labels, zero_division=0),
        "weighted_recall": recall_score(y_true, y_pred, average="weighted", labels=labels, zero_division=0),
        "weighted_f1": f1_score(y_true, y_pred, average="weighted", labels=labels, zero_division=0),
        "per_class": {
            cls: {
                "precision": report[cls]["precision"],
                "recall": report[cls]["recall"],
                "f1": report[cls]["f1-score"],
                "support": report[cls]["support"],
            }
            for cls in labels
        },
        "confusion_matrix": cm,
        "confusion_matrix_labels": labels,
    }


# ---------------------------------------------------------------------------
# Confusion matrix plot
# ---------------------------------------------------------------------------
def save_confusion_matrix_plot(
    cm: list[list[int]],
    labels: list[str],
    title: str,
    output_path: Path,
) -> None:
    cm_arr = np.array(cm)
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm_arr, interpolation="nearest", cmap=plt.cm.Blues)
    plt.colorbar(im, ax=ax)
    tick_marks = range(len(labels))
    ax.set_xticks(list(tick_marks))
    ax.set_yticks(list(tick_marks))
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_yticklabels(labels)
    thresh = cm_arr.max() / 2.0
    for i in range(cm_arr.shape[0]):
        for j in range(cm_arr.shape[1]):
            ax.text(j, i, format(cm_arr[i, j], "d"),
                    ha="center", va="center",
                    color="white" if cm_arr[i, j] > thresh else "black")
    ax.set_ylabel("True label")
    ax.set_xlabel("Predicted label")
    ax.set_title(title)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Feature weights extraction
# ---------------------------------------------------------------------------
def extract_top_features(pipeline: Pipeline, labels: list[str], top_n: int = 20) -> dict[str, Any]:
    """Extract top positive and negative feature weights for linear models."""
    tfidf = pipeline.named_steps["tfidf"]
    clf = pipeline.named_steps["clf"]
    feature_names = tfidf.get_feature_names_out()

    if not hasattr(clf, "coef_"):
        return {"note": "Model does not expose coef_; feature weights unavailable."}

    coef = clf.coef_  # shape: (n_classes, n_features)
    classes = list(clf.classes_)
    result: dict[str, Any] = {}

    for i, cls in enumerate(classes):
        weights = coef[i]
        top_pos_idx = np.argsort(weights)[-top_n:][::-1]
        top_neg_idx = np.argsort(weights)[:top_n]
        result[cls] = {
            "top_positive": [
                {"feature": feature_names[j], "weight": float(weights[j])}
                for j in top_pos_idx
            ],
            "top_negative": [
                {"feature": feature_names[j], "weight": float(weights[j])}
                for j in top_neg_idx
            ],
        }
    return result


# ---------------------------------------------------------------------------
# Main experiment runner
# ---------------------------------------------------------------------------
def run_experiment(config: dict, run_final_eval: bool = True) -> dict[str, Any]:
    print("=" * 68)
    print("PHASE 2 BASELINE EXPERIMENTS")
    print("=" * 68)
    timestamp = datetime.now(timezone.utc).isoformat()
    labels = config["valid_classes"]

    # --- Load splits ---
    print("\n[1/7] Loading data splits...")
    train_texts, train_labels = load_split(config["train_path"], config)
    val_texts, val_labels = load_split(config["val_path"], config)
    print(f"  Train: {len(train_texts)}, Val: {len(val_texts)}")

    # --- Build pipelines ---
    print("\n[2/7] Building pipelines...")
    lr_pipe = build_lr_pipeline(config)
    svm_pipe = build_svm_pipeline(config)

    # --- Train both on training data only ---
    print("\n[3/7] Training pipelines on training split only...")
    print("  Fitting Logistic Regression pipeline...")
    lr_pipe.fit(train_texts, train_labels)
    print("  Fitting LinearSVC pipeline...")
    svm_pipe.fit(train_texts, train_labels)

    # --- Validation evaluation ---
    print("\n[4/7] Evaluating on validation split...")
    lr_val_pred = lr_pipe.predict(val_texts)
    svm_val_pred = svm_pipe.predict(val_texts)

    lr_val_metrics = compute_metrics(val_labels, lr_val_pred, labels)
    svm_val_metrics = compute_metrics(val_labels, svm_val_pred, labels)

    print(f"  LR  val macro-F1 : {lr_val_metrics['macro_f1']:.4f}  accuracy: {lr_val_metrics['accuracy']:.4f}")
    print(f"  SVM val macro-F1 : {svm_val_metrics['macro_f1']:.4f}  accuracy: {svm_val_metrics['accuracy']:.4f}")

    # --- Model selection (criterion: macro-F1) ---
    print(f"\n[5/7] Model selection on criterion: {config['model_selection_criterion']}...")
    lr_criterion = lr_val_metrics["macro_f1"]
    svm_criterion = svm_val_metrics["macro_f1"]

    if lr_criterion >= svm_criterion:
        selected_name = "logistic_regression"
        selected_pipe = lr_pipe
        selected_val_metrics = lr_val_metrics
        runner_up_name = "linear_svc"
        runner_up_val_metrics = svm_val_metrics
    else:
        selected_name = "linear_svc"
        selected_pipe = svm_pipe
        selected_val_metrics = svm_val_metrics
        runner_up_name = "logistic_regression"
        runner_up_val_metrics = lr_val_metrics

    print(f"  Selected: {selected_name} (macro-F1 = {selected_val_metrics['macro_f1']:.4f})")

    # Save confusion matrices for both validation runs
    for name, metrics, pred in [
        ("lr", lr_val_metrics, lr_val_pred),
        ("svm", svm_val_metrics, svm_val_pred),
    ]:
        cm_path = EVIDENCE_DIR / f"val_confusion_matrix_{name}.png"
        save_confusion_matrix_plot(
            metrics["confusion_matrix"], labels,
            f"Validation — TF-IDF + {name.upper()}",
            cm_path,
        )

    # --- Retrain selected model on train+val ---
    final_test_metrics = None
    test_classification_report_rows = []
    selected_final_pipe = None
    test_feature_weights = {}

    if run_final_eval:
        print("\n[6/7] Retraining selected model on train+val, then evaluating test...")
        test_texts, test_labels = load_split(config["test_path"], config)
        print(f"  Test: {len(test_texts)} (labels used ONLY for evaluation, not selection)")

        combined_texts = train_texts + val_texts
        combined_labels = train_labels + val_labels
        print(f"  Combined train+val size: {len(combined_texts)}")

        # Rebuild a fresh pipeline of same type and refit on combined
        if selected_name == "logistic_regression":
            selected_final_pipe = build_lr_pipeline(config)
        else:
            selected_final_pipe = build_svm_pipeline(config)

        selected_final_pipe.fit(combined_texts, combined_labels)

        test_pred = selected_final_pipe.predict(test_texts)
        final_test_metrics = compute_metrics(test_labels, test_pred, labels)

        print(f"  Final test macro-F1  : {final_test_metrics['macro_f1']:.4f}")
        print(f"  Final test accuracy  : {final_test_metrics['accuracy']:.4f}")

        # Test confusion matrix
        test_cm_path = EVIDENCE_DIR / "test_confusion_matrix.png"
        save_confusion_matrix_plot(
            final_test_metrics["confusion_matrix"], labels,
            f"Test — TF-IDF + {selected_name.upper().replace('_', ' ')}",
            test_cm_path,
        )

        # Classification report CSV
        report_path = EVIDENCE_DIR / "test_classification_report.csv"
        with open(report_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["class", "precision", "recall", "f1", "support"])
            for cls in labels:
                m = final_test_metrics["per_class"][cls]
                writer.writerow([cls, f"{m['precision']:.4f}", f"{m['recall']:.4f}",
                                  f"{m['f1']:.4f}", int(m["support"])])
            writer.writerow(["macro avg",
                              f"{final_test_metrics['macro_precision']:.4f}",
                              f"{final_test_metrics['macro_recall']:.4f}",
                              f"{final_test_metrics['macro_f1']:.4f}", ""])
            writer.writerow(["weighted avg",
                              f"{final_test_metrics['weighted_precision']:.4f}",
                              f"{final_test_metrics['weighted_recall']:.4f}",
                              f"{final_test_metrics['weighted_f1']:.4f}", ""])

        # Confusion matrix CSV
        cm_csv_path = EVIDENCE_DIR / "test_confusion_matrix.csv"
        with open(cm_csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["true\\pred"] + labels)
            for i, row in enumerate(final_test_metrics["confusion_matrix"]):
                writer.writerow([labels[i]] + row)

        # Feature weights (for linear models with coef_)
        try:
            test_feature_weights = extract_top_features(selected_final_pipe, labels, top_n=20)
        except Exception as e:
            test_feature_weights = {"error": str(e)}

        # Save model artifact
        model_path = MODELS_DIR / f"baseline_{selected_name}.joblib"
        joblib.dump(selected_final_pipe, model_path)
        print(f"  Model saved: {model_path}")
    else:
        print("\n[6/7] Skipping final test evaluation (--no-final-eval flag set).")

    # --- Save all experiment outputs ---
    print("\n[7/7] Writing evidence files...")

    # Config snapshot
    config_path = EXPERIMENTS_DIR / "experiment_config.json"
    with open(config_path, "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)

    # Validation results
    val_results = {
        "logistic_regression": {
            "validation_metrics": lr_val_metrics,
        },
        "linear_svc": {
            "validation_metrics": svm_val_metrics,
        },
    }
    val_path = EXPERIMENTS_DIR / "validation_results.json"
    with open(val_path, "w", encoding="utf-8") as f:
        json.dump(val_results, f, indent=2)

    # Full results bundle
    results: dict[str, Any] = {
        "timestamp_utc": timestamp,
        "config": config,
        "validation": {
            "logistic_regression": lr_val_metrics,
            "linear_svc": svm_val_metrics,
        },
        "model_selection": {
            "criterion": config["model_selection_criterion"],
            "criterion_note": config["model_selection_criterion_note"],
            "selected_model": selected_name,
            "selected_val_macro_f1": selected_val_metrics["macro_f1"],
            "runner_up_model": runner_up_name,
            "runner_up_val_macro_f1": runner_up_val_metrics["macro_f1"],
        },
        "test_evaluation": {
            "procedure": config["retrain_note"],
            "metrics": final_test_metrics,
            "feature_weights_label": (
                "Model TF-IDF coefficient weights. "
                "These are NOT SHAP or LIME explanations. "
                "High weight indicates association with the class in this dataset, "
                "not clinical significance or causality."
            ),
            "feature_weights": test_feature_weights,
        },
        "language_artefact_limitation": (
            "UNRESOLVED: The Anxiety class may contain machine-translated texts. "
            "Feature weights for Anxiety should be interpreted with caution. "
            "See docs/PREPROCESSING_DECISIONS.md for details."
        ),
    }

    baseline_path = EVIDENCE_DIR / "baseline_results.json"
    with open(baseline_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print(f"  Config:      {config_path}")
    print(f"  Val results: {val_path}")
    print(f"  Evidence:    {baseline_path}")
    print("\n" + "=" * 68)
    print("EXPERIMENT COMPLETE")
    print("=" * 68)

    return results


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(
        description="Phase 2 baseline TF-IDF experiments."
    )
    parser.add_argument(
        "--no-final-eval",
        action="store_true",
        help="Skip final test-set evaluation (for development runs).",
    )
    args = parser.parse_args()
    run_experiment(CONFIG, run_final_eval=not args.no_final_eval)


if __name__ == "__main__":
    main()
