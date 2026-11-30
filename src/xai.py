"""Model-agnostic explanations (LIME and SHAP) for the saved TF-IDF + LinearSVC model
and, through the same functions, for the optional fine-tuned BERT (src/bert_service.py).
For BERT, the explained quantity is the raw logit of the chosen class; masked words
become "..." for SHAP, so its reference point is a text of placeholders, not an
intercept. The coefficient decomposition exists only for the linear model.

Three explanation methods are available for one prediction:

1. **Coefficient decomposition** (src/explain.py). Exact for a linear model:
   score = intercept + sum(TF-IDF value x coefficient). Feature level (words and
   two-word phrases).
2. **LIME** (lime.LimeTextExplainer). Removes random subsets of words, scores each
   perturbed text with the model, and fits a weighted linear surrogate. Word level.
   An approximation; its quality is reported as the surrogate's weighted R^2.
3. **SHAP** (shap.Explainer with a Text masker, i.e. the Partition explainer). Masks
   groups of tokens following a hierarchical clustering of the text and computes Owen
   values, a Shapley-value approximation. Token level. Values add up exactly:
   base value + sum(values) = model score.

What is explained
-----------------
All three explain the **raw LinearSVC decision score** of a chosen class, not a
probability: the model has no calibrated probabilities, and squashing the scores
through a softmax would explain a quantity the model never produces. With every word
removed or masked, the text contains no vocabulary terms and the model returns its
intercepts, so the three methods share the same reference point ("empty text").

What is NOT explained
---------------------
Attributions describe how this model reacts to the words in a text. They are not
clinical evidence, not the writer's mental state and not the cause of their feelings.
The labels are dataset categories from forum sources, not diagnoses.
"""

from __future__ import annotations

import re
import time
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Callable, Sequence

import numpy as np
from sklearn.pipeline import Pipeline

from src.explain import _check_pipeline, explain_prediction
from src.preprocess import normalize_text

LIME_DEFAULT_SAMPLES = 1000
SHAP_MIN_EVALS = 500
SHAP_MAX_EVALS = 4000
SHAP_EVALS_PER_TOKEN = 3
SEED = 42

XAI_NOTE = (
    "LIME and SHAP explain the model's raw decision score for the chosen category by "
    "removing or masking words and watching how the score changes. They are "
    "approximations of how this model behaves, not evidence about the writer's mental "
    "state. Positive weight = the word pushed the score towards the category."
)

_WORD_RE = re.compile(r"\w+", re.UNICODE)


def word_key(token: str) -> str:
    """Normalise a token from any method to a comparable lowercase word key."""
    return "".join(_WORD_RE.findall(token)).lower()


@dataclass(frozen=True)
class WordWeight:
    word: str  # lowercase word key
    weight: float


@dataclass(frozen=True)
class MethodExplanation:
    method: str  # "coefficient" | "lime" | "shap"
    label: str
    words: list[WordWeight]  # one entry per distinct word, sorted by weight (descending)
    tokens: list[tuple[str, float]] = field(default_factory=list)  # in text order, for highlighting
    base_value: float | None = None  # model score of the empty text (intercept)
    model_score: float | None = None  # model score of the full text
    fit_quality: float | None = None  # LIME surrogate weighted R^2; None otherwise
    seconds: float = 0.0

    @property
    def positive(self) -> list[WordWeight]:
        return [w for w in self.words if w.weight > 0]

    @property
    def negative(self) -> list[WordWeight]:
        return sorted((w for w in self.words if w.weight < 0), key=lambda w: w.weight)

    def top_words(self, k: int) -> list[str]:
        """The k words that pushed hardest towards the label."""
        return [w.word for w in self.positive[:k]]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _score_fn(model: Pipeline) -> Callable[[Sequence[str]], np.ndarray]:
    def score(texts: Sequence[str]) -> np.ndarray:
        return np.asarray(model.decision_function(list(texts)), dtype=float)

    return score


def model_classes(model) -> list[str]:
    """Class order of the saved Pipeline, or of any model exposing ``classes_`` and
    ``decision_function`` (the BERT wrapper, src/bert_model.py)."""
    if isinstance(model, Pipeline):
        _check_pipeline(model)
        return [str(c) for c in model.named_steps["clf"].classes_]
    if not hasattr(model, "classes_") or not callable(getattr(model, "decision_function", None)):
        raise TypeError("Model must be the saved Pipeline or expose classes_ and decision_function.")
    return [str(c) for c in model.classes_]


def _prepare(model, text: str, label: str | None) -> tuple[str, list[str], str, int]:
    classes = model_classes(model)
    model_input = normalize_text(text)
    if not model_input:
        raise ValueError("Input text is empty.")
    if label is None:
        scores = _score_fn(model)([model_input])[0]
        label = classes[int(np.argmax(scores))]
    if label not in classes:
        raise ValueError(f"Unknown label {label!r}; expected one of {classes}.")
    return model_input, classes, label, classes.index(label)


def _aggregate(pairs: Sequence[tuple[str, float]]) -> list[WordWeight]:
    total: dict[str, float] = defaultdict(float)
    for token, weight in pairs:
        key = word_key(token)
        if key:
            total[key] += float(weight)
    return sorted((WordWeight(k, v) for k, v in total.items()), key=lambda w: -w.weight)


# ---------------------------------------------------------------------------
# The three methods
# ---------------------------------------------------------------------------
def coefficient_explain(model: Pipeline, text: str, label: str | None = None) -> MethodExplanation:
    """Exact coefficient decomposition, aggregated from features to words. Linear
    Pipeline only: there is no exact decomposition of a transformer's logits.

    A two-word phrase's contribution is split equally between its two words, so the
    word weights still sum to the decision score minus the intercept.
    """
    t0 = time.perf_counter()
    _check_pipeline(model)
    model_input, _, label, _ = _prepare(model, text, label)
    exp = explain_prediction(model, model_input, top_n=10**9)
    c = exp.per_class[label]
    pairs: list[tuple[str, float]] = []
    for t in c.positive + c.negative:
        parts = t.term.split()
        pairs.extend((p, t.contribution / len(parts)) for p in parts)
    return MethodExplanation(
        method="coefficient",
        label=label,
        words=_aggregate(pairs),
        base_value=c.intercept,
        model_score=c.decision_score,
        seconds=time.perf_counter() - t0,
    )


def lime_explain(
    model: Pipeline,
    text: str,
    label: str | None = None,
    num_samples: int = LIME_DEFAULT_SAMPLES,
    seed: int = SEED,
) -> MethodExplanation:
    """LIME word weights for one class's decision score."""
    from lime.lime_text import LimeTextExplainer

    t0 = time.perf_counter()
    model_input, classes, label, k = _prepare(model, text, label)
    explainer = LimeTextExplainer(class_names=classes, bow=True, random_state=seed)
    # LIME's default split (r"\W+"), so every word LIME can remove gets a weight.
    n_words = len(set(re.split(r"\W+", model_input)) - {""})
    exp = explainer.explain_instance(
        model_input,
        _score_fn(model),
        labels=[k],
        num_features=max(n_words, 1),
        num_samples=num_samples,
    )
    pairs = exp.as_list(label=k)
    weights = {word_key(w): float(v) for w, v in pairs}
    tokens = [(tok, weights.get(word_key(tok), 0.0)) for tok in re.split(r"(\W+)", model_input) if tok]
    score = float(_score_fn(model)([model_input])[0][k])
    return MethodExplanation(
        method="lime",
        label=label,
        words=_aggregate(pairs),
        tokens=tokens,
        base_value=float(exp.intercept[k]),
        model_score=score,
        fit_quality=float(exp.score),
        seconds=time.perf_counter() - t0,
    )


def shap_explain(
    model: Pipeline,
    text: str,
    label: str | None = None,
    max_evals: int | None = None,
) -> MethodExplanation:
    """SHAP (Partition explainer, Text masker) token values for one class's score.

    ``max_evals=None`` scales the model-evaluation budget with text length
    (3 per token, between 500 and 4000). A fixed small budget leaves long texts
    coarsely attributed, because whole clusters of tokens are never split.
    """
    import shap

    t0 = time.perf_counter()
    model_input, classes, label, k = _prepare(model, text, label)
    score = _score_fn(model)
    if max_evals is None:
        n_tokens = len(re.split(r"\W+", model_input))
        max_evals = min(max(SHAP_MIN_EVALS, SHAP_EVALS_PER_TOKEN * n_tokens), SHAP_MAX_EVALS)
    masker = shap.maskers.Text(r"\W+")  # masked tokens become "...", which has no vocabulary
    explainer = shap.Explainer(lambda xs: score(list(xs)), masker, output_names=classes)
    sv = explainer([model_input], max_evals=max_evals, silent=True)
    tokens = [str(t) for t in sv.data[0]]
    values = np.asarray(sv.values[0], dtype=float)[:, k]
    return MethodExplanation(
        method="shap",
        label=label,
        words=_aggregate(list(zip(tokens, values))),
        tokens=list(zip(tokens, values.tolist())),
        base_value=float(np.asarray(sv.base_values[0])[k]),
        model_score=float(score([model_input])[0][k]),
        seconds=time.perf_counter() - t0,
    )


METHODS: dict[str, Callable[..., MethodExplanation]] = {
    "coefficient": coefficient_explain,
    "lime": lime_explain,
    "shap": shap_explain,
}


# ---------------------------------------------------------------------------
# Faithfulness and agreement
# ---------------------------------------------------------------------------
def remove_words(text: str, words: Sequence[str]) -> str:
    """Remove every occurrence of each word (case-insensitive, whole words)."""
    out = text
    for w in words:
        out = re.sub(rf"(?<!\w){re.escape(w)}(?!\w)", " ", out, flags=re.IGNORECASE)
    return re.sub(r"\s+", " ", out).strip()


def deletion_drop(model: Pipeline, text: str, label: str, words: Sequence[str]) -> tuple[float, bool]:
    """Drop in the label's decision score after deleting ``words``, and whether the
    predicted class changed. A faithful explanation's top words give a large drop."""
    model_input = normalize_text(text)
    classes = model_classes(model)
    k = classes.index(label)
    before, after = _score_fn(model)([model_input, remove_words(model_input, words) or "..."])
    flipped = classes[int(np.argmax(after))] != classes[int(np.argmax(before))]
    return float(before[k] - after[k]), bool(flipped)


def top_k_overlap(a: Sequence[str], b: Sequence[str]) -> float:
    """Jaccard overlap of two top-k word lists (1 = identical sets)."""
    sa, sb = set(a), set(b)
    if not sa and not sb:
        return 1.0
    return len(sa & sb) / len(sa | sb)


def rank_correlation(a: MethodExplanation, b: MethodExplanation) -> float | None:
    """Spearman correlation of the two methods' weights over the words both scored."""
    from scipy.stats import spearmanr

    wa = {w.word: w.weight for w in a.words}
    wb = {w.word: w.weight for w in b.words}
    common = sorted(set(wa) & set(wb))
    if len(common) < 3:
        return None
    x, y = [wa[w] for w in common], [wb[w] for w in common]
    if np.ptp(x) == 0 or np.ptp(y) == 0:
        return None
    rho = spearmanr(x, y).statistic
    return None if np.isnan(rho) else float(rho)
