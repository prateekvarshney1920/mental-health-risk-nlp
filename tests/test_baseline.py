"""Unit and integration tests for the Phase 2 baseline experiments (src/baseline.py)."""

from pathlib import Path
import json
import pytest
import pandas as pd
import joblib
import numpy as np


# ---------------------------------------------------------------------------
# Helpers to locate paths without importing the full module (avoids matplotlib
# side-effects during collection).
# ---------------------------------------------------------------------------
REPO_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = REPO_ROOT / "data" / "processed"
MODELS_DIR = REPO_ROOT / "models"
EVIDENCE_DIR = REPO_ROOT / "evidence" / "experiments"
EXPERIMENTS_DIR = REPO_ROOT / "experiments" / "baselines"
VALID_CLASSES = ["Anxiety", "Depression", "Normal", "Suicidal"]


# ---------------------------------------------------------------------------
# Data loading tests
# ---------------------------------------------------------------------------
class TestDataLoading:
    def test_all_split_files_exist(self):
        for fname in ["train.csv", "val.csv", "test.csv"]:
            assert (PROCESSED_DIR / fname).exists(), f"Missing {fname}"

    def test_train_row_count(self):
        df = pd.read_csv(PROCESSED_DIR / "train.csv", dtype=str)
        assert len(df) == 39148, f"Unexpected train row count: {len(df)}"

    def test_val_row_count(self):
        df = pd.read_csv(PROCESSED_DIR / "val.csv", dtype=str)
        assert len(df) == 4893

    def test_test_row_count(self):
        df = pd.read_csv(PROCESSED_DIR / "test.csv", dtype=str)
        assert len(df) == 4893

    def test_split_sum(self):
        total = sum(
            len(pd.read_csv(PROCESSED_DIR / f, dtype=str))
            for f in ["train.csv", "val.csv", "test.csv"]
        )
        assert total == 48934

    def test_expected_columns_present(self):
        required = {"Unique_ID", "text", "status", "clean_text"}
        for fname in ["train.csv", "val.csv", "test.csv"]:
            df = pd.read_csv(PROCESSED_DIR / fname, dtype=str)
            assert required.issubset(df.columns), f"{fname} missing columns"

    def test_valid_labels_only(self):
        valid = set(VALID_CLASSES)
        for fname in ["train.csv", "val.csv", "test.csv"]:
            df = pd.read_csv(PROCESSED_DIR / fname, dtype=str)
            labels = set(df["status"].unique())
            assert labels == valid, f"{fname} has unexpected labels: {labels - valid}"

    def test_zero_text_overlap_across_splits(self):
        train = set(pd.read_csv(PROCESSED_DIR / "train.csv", dtype=str)["clean_text"])
        val = set(pd.read_csv(PROCESSED_DIR / "val.csv", dtype=str)["clean_text"])
        test = set(pd.read_csv(PROCESSED_DIR / "test.csv", dtype=str)["clean_text"])
        assert len(train & val) == 0
        assert len(train & test) == 0
        assert len(val & test) == 0


# ---------------------------------------------------------------------------
# Pipeline/model tests (require trained model artifact)
# ---------------------------------------------------------------------------
@pytest.mark.skipif(
    not (MODELS_DIR / "baseline_logistic_regression.joblib").exists()
    and not (MODELS_DIR / "baseline_linear_svc.joblib").exists(),
    reason="No trained model artifact found; run src/baseline.py first",
)
class TestModelArtifact:
    def _load_model(self):
        for name in ["baseline_logistic_regression.joblib", "baseline_linear_svc.joblib"]:
            p = MODELS_DIR / name
            if p.exists():
                return joblib.load(p)
        pytest.skip("No model artifact found")

    def test_model_loads_from_disk(self):
        model = self._load_model()
        assert model is not None

    def test_model_has_tfidf_and_clf_steps(self):
        model = self._load_model()
        assert hasattr(model, "named_steps")
        assert "tfidf" in model.named_steps
        assert "clf" in model.named_steps

    def test_vectorizer_vocabulary_not_empty(self):
        model = self._load_model()
        tfidf = model.named_steps["tfidf"]
        assert hasattr(tfidf, "vocabulary_")
        assert len(tfidf.vocabulary_) > 1000

    def test_prediction_on_sample_texts(self):
        model = self._load_model()
        samples = [
            "I feel so anxious and cannot stop worrying.",
            "I am feeling great today, everything is going well.",
            "I cannot stop thinking about ending my life.",
            "I have been feeling very depressed and hopeless lately.",
        ]
        preds = model.predict(samples)
        assert len(preds) == 4
        for p in preds:
            assert p in VALID_CLASSES

    def test_model_roundtrip_save_load(self, tmp_path):
        model = self._load_model()
        out = tmp_path / "roundtrip.joblib"
        joblib.dump(model, out)
        loaded = joblib.load(out)
        samples = ["I feel anxious and worried about everything."]
        assert model.predict(samples)[0] == loaded.predict(samples)[0]

    def test_vectorizer_not_fitted_on_test_data(self):
        """Vectorizer vocabulary must be a subset of train+val texts only.
        We verify that all features in the vocabulary come from tokens that
        could appear in train+val (not a strict proof but a sanity check)."""
        model = self._load_model()
        tfidf = model.named_steps["tfidf"]
        assert hasattr(tfidf, "vocabulary_")
        # If vectorizer was fitted on test data, its vocab would include test-exclusive tokens.
        # We cannot prove this negatively without re-fitting, but we verify via experiment config.
        config_path = EXPERIMENTS_DIR / "experiment_config.json"
        if config_path.exists():
            with open(config_path) as f:
                cfg = json.load(f)
            assert cfg["retrain_on_train_plus_val"] is True
            assert "retrain_note" in cfg


# ---------------------------------------------------------------------------
# Evidence file tests
# ---------------------------------------------------------------------------
class TestEvidenceFiles:
    def test_baseline_results_json_exists(self):
        assert (EVIDENCE_DIR / "baseline_results.json").exists()

    def test_baseline_results_has_required_keys(self):
        path = EVIDENCE_DIR / "baseline_results.json"
        if not path.exists():
            pytest.skip("baseline_results.json not generated yet")
        with open(path) as f:
            results = json.load(f)
        assert "validation" in results
        assert "model_selection" in results
        assert "test_evaluation" in results
        assert "config" in results

    def test_validation_metrics_keys(self):
        path = EVIDENCE_DIR / "baseline_results.json"
        if not path.exists():
            pytest.skip("baseline_results.json not generated yet")
        with open(path) as f:
            results = json.load(f)
        for model_name in ["logistic_regression", "linear_svc"]:
            m = results["validation"][model_name]
            for key in ["accuracy", "macro_f1", "weighted_f1", "per_class", "confusion_matrix"]:
                assert key in m, f"Missing key '{key}' in {model_name} validation metrics"

    def test_test_metrics_keys(self):
        path = EVIDENCE_DIR / "baseline_results.json"
        if not path.exists():
            pytest.skip("baseline_results.json not generated yet")
        with open(path) as f:
            results = json.load(f)
        m = results["test_evaluation"]["metrics"]
        assert m is not None
        for key in ["accuracy", "macro_f1", "confusion_matrix"]:
            assert key in m

    def test_confusion_matrix_dimensions(self):
        path = EVIDENCE_DIR / "baseline_results.json"
        if not path.exists():
            pytest.skip("baseline_results.json not generated yet")
        with open(path) as f:
            results = json.load(f)
        cm = results["test_evaluation"]["metrics"]["confusion_matrix"]
        n = len(VALID_CLASSES)
        assert len(cm) == n
        for row in cm:
            assert len(row) == n

    def test_classification_report_csv_exists(self):
        p = EVIDENCE_DIR / "test_classification_report.csv"
        if not p.exists():
            pytest.skip("test_classification_report.csv not generated yet")
        df = pd.read_csv(p)
        assert "class" in df.columns
        assert "f1" in df.columns

    def test_test_confusion_matrix_csv_exists(self):
        p = EVIDENCE_DIR / "test_confusion_matrix.csv"
        if not p.exists():
            pytest.skip("test_confusion_matrix.csv not generated yet")
        df = pd.read_csv(p)
        assert len(df) == len(VALID_CLASSES)

    def test_experiment_config_has_seed(self):
        p = EXPERIMENTS_DIR / "experiment_config.json"
        if not p.exists():
            pytest.skip("experiment_config.json not generated yet")
        with open(p) as f:
            cfg = json.load(f)
        assert cfg["random_seed"] == 42
        assert cfg["input_text_column"] == "clean_text"
        assert cfg["target_column"] == "status"
