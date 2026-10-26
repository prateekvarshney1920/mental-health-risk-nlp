"""Read the saved Phase 2 evaluation evidence for display (e.g. in the dashboard).

Nothing here recomputes or hard-codes a result. Values come from the files written
by src/baseline.py and src/preprocess.py, and the JSON and CSV copies of the test
results are cross-checked so a stale or edited file is caught rather than shown.
"""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS_EVIDENCE = REPO_ROOT / "evidence" / "experiments"
DATA_EVIDENCE = REPO_ROOT / "evidence" / "data"

BASELINE_RESULTS = EXPERIMENTS_EVIDENCE / "baseline_results.json"
TEST_REPORT_CSV = EXPERIMENTS_EVIDENCE / "test_classification_report.csv"
TEST_CM_CSV = EXPERIMENTS_EVIDENCE / "test_confusion_matrix.csv"
TEST_CM_PNG = EXPERIMENTS_EVIDENCE / "test_confusion_matrix.png"
SPLIT_REPORT = DATA_EVIDENCE / "split_report.json"
PREPROCESSING_REPORT = DATA_EVIDENCE / "preprocessing_report.json"

REQUIRED_FILES = [
    BASELINE_RESULTS, TEST_REPORT_CSV, TEST_CM_CSV, TEST_CM_PNG,
    SPLIT_REPORT, PREPROCESSING_REPORT,
]
CLASS_ORDER = ["Anxiety", "Depression", "Normal", "Suicidal"]


class EvidenceError(RuntimeError):
    """Raised when evidence files are missing or disagree with each other."""


@dataclass(frozen=True)
class HeldOutResults:
    model_name: str
    n_samples: int
    metrics: dict[str, float]  # accuracy, macro_*/weighted_* precision/recall/f1
    per_class: dict[str, dict[str, float]]
    labels: list[str]
    confusion_matrix: list[list[int]]  # rows = true label, columns = predicted


@dataclass(frozen=True)
class ModelSelection:
    criterion: str
    selected_model: str
    selected_val_macro_f1: float
    runner_up_model: str
    runner_up_val_macro_f1: float

    @property
    def margin(self) -> float:
        return self.selected_val_macro_f1 - self.runner_up_val_macro_f1


def _read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise EvidenceError(f"Missing evidence file: {path.relative_to(REPO_ROOT)}")
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _read_csv(path: Path) -> list[list[str]]:
    if not path.exists():
        raise EvidenceError(f"Missing evidence file: {path.relative_to(REPO_ROOT)}")
    with open(path, newline="", encoding="utf-8") as f:
        return [row for row in csv.reader(f) if row]


def missing_files() -> list[Path]:
    return [p for p in REQUIRED_FILES if not p.exists()]


def load_test_results() -> HeldOutResults:
    """Held-out test results, with the JSON cross-checked against both CSVs."""
    results = _read_json(BASELINE_RESULTS)
    m = results["test_evaluation"]["metrics"]
    if m is None:
        raise EvidenceError("baseline_results.json has no test evaluation.")
    labels = list(m["confusion_matrix_labels"])
    if labels != CLASS_ORDER:
        raise EvidenceError(f"Unexpected confusion-matrix label order: {labels}")
    cm = [[int(v) for v in row] for row in m["confusion_matrix"]]

    cm_rows = _read_csv(TEST_CM_CSV)
    if cm_rows[0][1:] != labels or [r[0] for r in cm_rows[1:]] != labels:
        raise EvidenceError("test_confusion_matrix.csv labels do not match the JSON.")
    if [[int(v) for v in r[1:]] for r in cm_rows[1:]] != cm:
        raise EvidenceError("test_confusion_matrix.csv values do not match the JSON.")

    report = {r[0]: r for r in _read_csv(TEST_REPORT_CSV)[1:]}
    for label in labels:
        _, p, r, f1, support = report[label]
        pc = m["per_class"][label]
        if (f"{pc['precision']:.4f}", f"{pc['recall']:.4f}", f"{pc['f1']:.4f}", int(pc["support"])) != (
            p, r, f1, int(support)
        ):
            raise EvidenceError(f"test_classification_report.csv disagrees with JSON for {label}.")

    metric_keys = [
        "accuracy", "macro_precision", "macro_recall", "macro_f1",
        "weighted_precision", "weighted_recall", "weighted_f1",
    ]
    n_samples = sum(sum(row) for row in cm)
    if n_samples != sum(int(m["per_class"][c]["support"]) for c in labels):
        raise EvidenceError("Confusion-matrix total does not match class supports.")
    return HeldOutResults(
        model_name=results["model_selection"]["selected_model"],
        n_samples=n_samples,
        metrics={k: float(m[k]) for k in metric_keys},
        per_class={
            c: {k: float(m["per_class"][c][k]) for k in ("precision", "recall", "f1", "support")}
            for c in labels
        },
        labels=labels,
        confusion_matrix=cm,
    )


def load_model_selection() -> ModelSelection:
    s = _read_json(BASELINE_RESULTS)["model_selection"]
    return ModelSelection(
        criterion=s["criterion"],
        selected_model=s["selected_model"],
        selected_val_macro_f1=float(s["selected_val_macro_f1"]),
        runner_up_model=s["runner_up_model"],
        runner_up_val_macro_f1=float(s["runner_up_val_macro_f1"]),
    )


def load_model_config() -> dict[str, Any]:
    cfg = _read_json(BASELINE_RESULTS)["config"]
    return {
        "tfidf": {k: v for k, v in cfg["tfidf"].items() if k != "notes"},
        "linear_svc": {k: v for k, v in cfg["linear_svc"].items() if k != "notes"},
        "random_seed": cfg["random_seed"],
        "sklearn_version": cfg["sklearn_version"],
    }


def load_data_summary() -> dict[str, Any]:
    split = _read_json(SPLIT_REPORT)
    prep = _read_json(PREPROCESSING_REPORT)
    return {
        "raw_rows": prep["raw_total_rows"],
        "conflicting_rows_removed": prep["conflicting_rows_removed"],
        "conflicting_groups": prep["conflicting_groups_count"],
        "duplicate_rows_removed": prep["redundant_rows_removed"],
        "usable_rows": prep["usable_rows"],
        "clean_class_distribution": prep["clean_class_distribution"],
        "normalization_rules": prep["normalization_rules"],
        "split_sizes": split["split_sizes"],
        "split_ratios": split["split_ratios"],
        "overlap_counts": split["overlap_counts"],
        "random_seed": split["random_seed"],
    }
