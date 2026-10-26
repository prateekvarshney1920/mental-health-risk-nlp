"""Per-prediction explanations for the TF-IDF + LinearSVC baseline pipeline.

What this explains
------------------
LinearSVC (one-vs-rest) gives each class k a linear decision score

    score_k(x) = sum_j  x_j * w_kj  +  b_k

where x_j is the input's TF-IDF value for vocabulary term j, w_kj is the learned
coefficient for that term and class, and b_k is the class intercept. The predicted
class is the one with the highest score. Each term's contribution to class k is
therefore exactly x_j * w_kj, and the contributions plus the intercept add up to the
model's decision score. No sampling or approximation is involved.

What this does NOT explain
--------------------------
The contributions describe how this model scores the words in the text. They are not
probabilities, not calibrated confidence, not clinical risk scores, and say nothing
about a person's actual mental state or the cause of their feelings. The labels are
dataset categories derived from forum sources, not diagnoses. This is not SHAP or LIME.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.pipeline import Pipeline

from src.preprocess import normalize_text

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL_PATH = REPO_ROOT / "models" / "baseline_linear_svc.joblib"

EXPLANATION_NOTE = (
    "Contributions are TF-IDF value x learned LinearSVC coefficient. They explain how "
    "the model scored the words in this text, not the writer's mental state or the "
    "cause of their feelings. Decision scores are uncalibrated and are not "
    "probabilities or clinical risk scores."
)


@dataclass(frozen=True)
class TermContribution:
    term: str
    tfidf: float
    coefficient: float
    contribution: float


@dataclass(frozen=True)
class ClassExplanation:
    label: str
    decision_score: float
    intercept: float
    contribution_total: float
    positive: list[TermContribution]  # pushes the score towards this class
    negative: list[TermContribution]  # pushes the score away from this class


@dataclass(frozen=True)
class PredictionExplanation:
    input_text: str
    model_input: str  # text after the same normalization used for training
    predicted_label: str
    classes: list[str]  # in the model's own order (clf.classes_)
    decision_scores: dict[str, float]
    n_known_terms: int  # input terms found in the model vocabulary
    per_class: dict[str, ClassExplanation]
    note: str = field(default=EXPLANATION_NOTE)

    @property
    def has_known_terms(self) -> bool:
        return self.n_known_terms > 0

    @property
    def predicted(self) -> ClassExplanation:
        return self.per_class[self.predicted_label]

    def to_dict(self) -> dict[str, Any]:
        def terms(items: list[TermContribution]) -> list[dict[str, float | str]]:
            return [vars(t) for t in items]

        return {
            "input_text": self.input_text,
            "model_input": self.model_input,
            "predicted_label": self.predicted_label,
            "classes": self.classes,
            "decision_scores": self.decision_scores,
            "n_known_terms": self.n_known_terms,
            "per_class": {
                label: {
                    "decision_score": c.decision_score,
                    "intercept": c.intercept,
                    "contribution_total": c.contribution_total,
                    "positive": terms(c.positive),
                    "negative": terms(c.negative),
                }
                for label, c in self.per_class.items()
            },
            "note": self.note,
        }


def load_model(path: str | Path = DEFAULT_MODEL_PATH) -> Pipeline:
    """Load the saved baseline pipeline and check it has the expected shape."""
    try:
        model = joblib.load(path)
    except EOFError as e:
        # Seen when the file is a cloud-storage placeholder (e.g. iCloud "online
        # only"): stat reports the full size but reading returns no bytes.
        raise RuntimeError(
            f"Could not read {path}: the file returned no data. If the project is in "
            "a cloud-synced folder, make the file available offline (for iCloud: "
            "`brctl download <path>`), then compare its SHA-256 with models/README.md."
        ) from e
    _check_pipeline(model)
    return model


def _check_pipeline(model: Pipeline) -> None:
    if not isinstance(model, Pipeline) or set(model.named_steps) != {"tfidf", "clf"}:
        raise TypeError("Expected a Pipeline with steps 'tfidf' and 'clf'.")
    clf = model.named_steps["clf"]
    if not hasattr(clf, "coef_") or not hasattr(clf, "intercept_"):
        raise TypeError("Classifier must be linear (expose coef_ and intercept_).")
    if clf.coef_.shape[0] != len(clf.classes_):
        # Binary LinearSVC stores a single coefficient row; the baseline is 4-class.
        raise ValueError(
            f"Expected one coefficient row per class, got {clf.coef_.shape[0]} rows "
            f"for {len(clf.classes_)} classes."
        )


def explain_prediction(model: Pipeline, text: str, top_n: int = 10) -> PredictionExplanation:
    """Explain the model's prediction for one input text.

    Raises ValueError for empty or whitespace-only input. Input with no words in the
    model vocabulary is still scored (the prediction then comes from the intercepts
    alone); callers should check ``has_known_terms`` and say so.
    """
    _check_pipeline(model)
    if top_n < 1:
        raise ValueError("top_n must be at least 1.")
    model_input = normalize_text(text)
    if not model_input:
        raise ValueError("Input text is empty.")

    tfidf = model.named_steps["tfidf"]
    clf = model.named_steps["clf"]
    classes = [str(c) for c in clf.classes_]

    x = tfidf.transform([model_input]).tocsr()
    idx, values = x.indices, x.data
    coef = clf.coef_
    coef = coef.toarray() if hasattr(coef, "toarray") else np.asarray(coef)
    intercepts = np.asarray(clf.intercept_, dtype=float)
    feature_names = tfidf.get_feature_names_out()

    scores = np.asarray(clf.decision_function(x), dtype=float)[0]
    predicted_label = classes[int(np.argmax(scores))]

    per_class: dict[str, ClassExplanation] = {}
    for k, label in enumerate(classes):
        weights = coef[k, idx]
        contrib = values * weights
        items = [
            TermContribution(str(feature_names[j]), float(v), float(w), float(c))
            for j, v, w, c in zip(idx, values, weights, contrib)
        ]
        positive = sorted((t for t in items if t.contribution > 0), key=lambda t: -t.contribution)
        negative = sorted((t for t in items if t.contribution < 0), key=lambda t: t.contribution)
        per_class[label] = ClassExplanation(
            label=label,
            decision_score=float(scores[k]),
            intercept=float(intercepts[k]),
            contribution_total=float(contrib.sum()),
            positive=positive[:top_n],
            negative=negative[:top_n],
        )

    return PredictionExplanation(
        input_text=text,
        model_input=model_input,
        predicted_label=predicted_label,
        classes=classes,
        decision_scores={label: float(s) for label, s in zip(classes, scores)},
        n_known_terms=int(len(idx)),
        per_class=per_class,
    )
