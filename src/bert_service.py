"""Optional BERT model for the API and dashboard (EXP-040 checkpoint).

BERT is an *optional extra*. The project runs fully on the TF-IDF + LinearSVC model
without it. BERT is offered only when all three are present:

1. ``torch`` and ``transformers`` are installed (``pip install -r requirements-bert.txt``);
2. the fine-tuned checkpoint is in ``models/bert/bert-base-uncased/checkpoint/``
   (``config.json``, the weights and the tokenizer files; gitignored, about 440 MB);
3. the temperature fitted in EXP-040 is in ``evidence/experiments/bert_vs_svm.json``.

Risk probabilities for BERT are ``softmax(logits / T)`` with the single temperature
``T`` fitted on the validation logits (src/compare_bert_svm.py). No other part of the
risk layer changes: weights, thresholds, borderline margin, confidence floor and the
crisis rule are the same as for the SVM.

What BERT does *not* get: the exact coefficient decomposition. It exists only for a
linear model. BERT predictions are explained with LIME and SHAP only.
"""

from __future__ import annotations

import importlib.util
import json
import threading
from dataclasses import dataclass
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
BERT_DIR = REPO_ROOT / "models" / "bert" / "bert-base-uncased"
BERT_CHECKPOINT = BERT_DIR / "checkpoint"
BERT_COMPARISON = REPO_ROOT / "evidence" / "experiments" / "bert_vs_svm.json"
BERT_RESULTS = REPO_ROOT / "evidence" / "experiments" / "bert_bert-base-uncased_results.json"
WEIGHT_FILES = ("model.safetensors", "pytorch_model.bin")
# Smaller explanation budgets than for the SVM: every LIME sample / SHAP evaluation is a
# BERT forward pass (~10 s for SHAP on a two-sentence text on an Apple-silicon GPU).
LIME_SAMPLES = 500
SHAP_MAX_EVALS = 1000

BERT_NOTE = (
    "Fine-tuned bert-base-uncased (EXP-040). Scores are logits, not probabilities. The "
    "risk layer uses softmax(logits / T) with one temperature fitted on validation data. "
    "No exact word-level decomposition exists for this model; use LIME or SHAP."
)


def missing_requirements(checkpoint: Path = BERT_CHECKPOINT, comparison: Path = BERT_COMPARISON) -> list[str]:
    """Why BERT cannot be offered here; empty when it can. Imports nothing heavy."""
    missing = [f"Python package '{m}'" for m in ("torch", "transformers") if importlib.util.find_spec(m) is None]
    if not (checkpoint / "config.json").exists():
        missing.append(f"checkpoint config ({checkpoint.relative_to(REPO_ROOT) if checkpoint.is_relative_to(REPO_ROOT) else checkpoint}/config.json)")
    elif not any((checkpoint / w).exists() for w in WEIGHT_FILES):
        missing.append("checkpoint weights (model.safetensors)")
    if not comparison.exists():
        missing.append("temperature (evidence/experiments/bert_vs_svm.json)")
    return missing


def load_temperature(path: Path = BERT_COMPARISON) -> float:
    t = float(json.loads(path.read_text())["bert_calibration"]["temperature"])
    if not 0.05 <= t <= 20:
        raise ValueError(f"Implausible temperature {t}.")
    return t


@dataclass(frozen=True)
class TemperatureCalibrator:
    """Maps logits to probabilities: softmax(logits / T). Same role as the SVM's
    logistic-regression calibrator in src/risk.py."""

    temperature: float
    classes_: tuple[str, ...] = ("Anxiety", "Depression", "Normal", "Suicidal")

    def predict_proba(self, logits: np.ndarray) -> np.ndarray:
        z = np.asarray(logits, dtype=float) / self.temperature
        z = z - z.max(axis=1, keepdims=True)
        e = np.exp(z)
        return e / e.sum(axis=1, keepdims=True)


def method_kwargs(model_name: str, method: str, text: str) -> dict:
    """Explanation budget for one request: library defaults for the SVM, capped for BERT."""
    if model_name != "bert":
        return {}
    if method == "lime":
        return {"num_samples": LIME_SAMPLES}
    from src.xai import SHAP_EVALS_PER_TOKEN, SHAP_MIN_EVALS

    n_tokens = len(text.split())
    return {"max_evals": min(max(SHAP_MIN_EVALS, SHAP_EVALS_PER_TOKEN * n_tokens), SHAP_MAX_EVALS)}


class LazyBert:
    """Loads the checkpoint on first use (a few seconds, ~440 MB) and keeps it.

    Thread-safe; a failed load is remembered and reported, never retried in a loop.
    """

    def __init__(self, checkpoint: Path = BERT_CHECKPOINT, comparison: Path = BERT_COMPARISON):
        self.checkpoint, self.comparison = checkpoint, comparison
        self._lock = threading.Lock()
        self._model = None
        self._calibrator: TemperatureCalibrator | None = None
        self.error: str | None = None

    @property
    def loaded(self) -> bool:
        return self._model is not None

    def unavailable_reason(self) -> str | None:
        missing = missing_requirements(self.checkpoint, self.comparison)
        if missing:
            return "missing " + ", ".join(missing)
        return self.error

    def get(self):
        """(model, calibrator). Raises RuntimeError with the reason if unavailable."""
        if self._model is not None:
            return self._model, self._calibrator
        with self._lock:
            if self._model is None:
                reason = self.unavailable_reason()
                if reason:
                    raise RuntimeError(f"BERT not available: {reason}")
                try:
                    from src.bert_model import BertTextClassifier

                    model = BertTextClassifier(self.checkpoint)
                    self._calibrator = TemperatureCalibrator(load_temperature(self.comparison))
                    self._model = model
                except Exception as e:  # noqa: BLE001 - surfaced to the caller
                    self.error = f"{type(e).__name__}: {e}"
                    raise RuntimeError(f"BERT not available: {self.error}") from e
        return self._model, self._calibrator


def bert_prediction(model, text: str):
    """BERT's prediction in the dashboard's PredictionExplanation shape: logits as the
    decision scores, no per-class decomposition (``per_class`` empty) and
    ``n_known_terms = -1`` (a sub-word model has no vocabulary-coverage check)."""
    from src.explain import PredictionExplanation
    from src.preprocess import normalize_text

    model_input = normalize_text(text)
    if not model_input:
        raise ValueError("Input text is empty.")
    logits = model.decision_function([model_input])[0]
    classes = [str(c) for c in model.classes_]
    scores = {c: float(v) for c, v in zip(classes, logits)}
    return PredictionExplanation(text, model_input, max(scores, key=scores.get), classes, scores, -1, {},
                                 "Fine-tuned BERT logits; explained with LIME and SHAP only.")
