"""Phase 2 completion: TF-IDF + Random Forest baseline, compared on validation only.

Why validation only
-------------------
Model selection for Phase 2 was completed in EXP-020 and the held-out test split was
used exactly once, for the selected LinearSVC, in EXP-021. Random Forest is added
afterwards as the third baseline named in the synopsis. To keep the test split clean,
it is fitted on the training split and scored on the validation split only, under the
same TF-IDF configuration and selection criterion (macro-F1) as the other baselines.

If Random Forest had beaten the selected model on validation macro-F1, that would be
reported and a new selection run would be needed. It is never evaluated on test here.

The four labels are dataset categories, not clinical diagnoses or risk levels.

Output
------
    evidence/experiments/random_forest_validation.json
    evidence/experiments/val_confusion_matrix_rf.png

Usage
-----
    python src/random_forest.py
    python src/random_forest.py --n-estimators 100     # quicker development run
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.baseline import (  # noqa: E402
    CONFIG as BASELINE_CONFIG,
    EVIDENCE_DIR,
    compute_metrics,
    load_split,
    save_confusion_matrix_plot,
)

BASELINE_RESULTS = EVIDENCE_DIR / "baseline_results.json"
OUTPUT_JSON = EVIDENCE_DIR / "random_forest_validation.json"
OUTPUT_CM = EVIDENCE_DIR / "val_confusion_matrix_rf.png"

RF_CONFIG: dict[str, Any] = {
    "n_estimators": 300,
    "max_features": "sqrt",
    "max_depth": None,
    "min_samples_leaf": 1,
    "class_weight": None,
    "n_jobs": -1,
    "notes": (
        "Standard Random Forest defaults with 300 trees. max_features='sqrt' samples "
        "about 316 of the 100,000 TF-IDF features at each split. class_weight=None, "
        "matching the linear baselines. No hyperparameter search: like the linear "
        "baselines, this is a single default-configuration comparison."
    ),
}


def build_rf_pipeline(config: dict, rf_config: dict) -> Pipeline:
    t = config["tfidf"]
    return Pipeline([
        ("tfidf", TfidfVectorizer(
            analyzer=t["analyzer"],
            ngram_range=tuple(t["ngram_range"]),
            min_df=t["min_df"],
            max_df=t["max_df"],
            sublinear_tf=t["sublinear_tf"],
            max_features=t["max_features"],
        )),
        ("clf", RandomForestClassifier(
            n_estimators=rf_config["n_estimators"],
            max_features=rf_config["max_features"],
            max_depth=rf_config["max_depth"],
            min_samples_leaf=rf_config["min_samples_leaf"],
            class_weight=rf_config["class_weight"],
            n_jobs=rf_config["n_jobs"],
            random_state=config["random_seed"],
        )),
    ])


def recorded_linear_validation() -> dict[str, dict[str, Any]]:
    """Validation metrics of LR and LinearSVC as recorded in EXP-020 (not recomputed)."""
    with open(BASELINE_RESULTS, encoding="utf-8") as f:
        v = json.load(f)["validation"]
    return {"logistic_regression": v["logistic_regression"], "linear_svc": v["linear_svc"]}


def run(rf_config: dict) -> dict[str, Any]:
    config = BASELINE_CONFIG
    labels = config["valid_classes"]
    train_texts, train_labels = load_split(config["train_path"], config)
    val_texts, val_labels = load_split(config["val_path"], config)
    print(f"Train {len(train_texts)} · Val {len(val_texts)} · trees {rf_config['n_estimators']}")

    pipe = build_rf_pipeline(config, rf_config)
    t0 = time.perf_counter()
    pipe.fit(train_texts, train_labels)
    fit_seconds = time.perf_counter() - t0
    val_pred = pipe.predict(val_texts)
    rf_metrics = compute_metrics(val_labels, val_pred, labels)
    print(f"RF val macro-F1 {rf_metrics['macro_f1']:.4f} · accuracy {rf_metrics['accuracy']:.4f} "
          f"· fit {fit_seconds:.0f}s")

    linear = recorded_linear_validation()
    ranking = sorted(
        [("random_forest", rf_metrics["macro_f1"])]
        + [(name, m["macro_f1"]) for name, m in linear.items()],
        key=lambda kv: -kv[1],
    )
    best_name = ranking[0][0]

    save_confusion_matrix_plot(
        rf_metrics["confusion_matrix"], labels, "Validation — TF-IDF + RANDOM FOREST", OUTPUT_CM
    )
    trees = pipe.named_steps["clf"].estimators_
    results = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "experiment_id": "EXP-022",
        "procedure": (
            "TF-IDF (same configuration as EXP-020) + RandomForestClassifier fitted on "
            "the training split only and scored on the validation split only. The test "
            "split was not loaded."
        ),
        "random_seed": config["random_seed"],
        "tfidf": {k: v for k, v in config["tfidf"].items() if k != "notes"},
        "random_forest": rf_config,
        "fit_seconds": round(fit_seconds, 1),
        "mean_tree_depth": float(sum(t.get_depth() for t in trees) / len(trees)),
        "mean_tree_nodes": float(sum(t.tree_.node_count for t in trees) / len(trees)),
        "validation_metrics": rf_metrics,
        "comparison_val_macro_f1": {name: score for name, score in ranking},
        "comparison_source": "LR and LinearSVC values read from evidence/experiments/baseline_results.json (EXP-020).",
        "best_on_validation": best_name,
        "selection_changed": best_name != "linear_svc",
        "sklearn_version": sklearn.__version__,
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
    }
    with open(OUTPUT_JSON, "w", encoding="utf-8", newline="\n") as f:
        json.dump(results, f, indent=2)
    print(f"Best on validation: {best_name}. Wrote {OUTPUT_JSON.relative_to(EVIDENCE_DIR.parents[1])}")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--n-estimators", type=int, default=RF_CONFIG["n_estimators"])
    args = parser.parse_args()
    run({**RF_CONFIG, "n_estimators": args.n_estimators})


if __name__ == "__main__":
    main()
