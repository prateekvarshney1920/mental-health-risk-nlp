"""Error analysis of Depression <-> Suicidal confusion for the saved baseline.

Post-hoc analysis of the saved model's predictions on the held-out test split. It is
not used to change the model, its hyperparameters or the reported results.

Measured
--------
1. Confusion counts and rates for both directions.
2. Decision-score gap between the predicted and the true class for those errors
   (small gap = near-tie).
3. Terms that most pushed misclassified texts towards the wrong class: for each error,
   contribution to the predicted class minus contribution to the true class, summed
   over errors (uses src/explain.py, exact for the linear model).
4. Cross-label keyword overlap: how often texts of each true class mention
   depression-related and suicide-related words.
5. Text length of correct vs misclassified texts.
6. A reproducible sample of misclassified rows (seed 42) recorded by row position in
   data/processed/test.csv, a short SHA-256 of the text, scores and top terms only.
   Raw text is not written to the evidence, because these are personal posts. About a
   fifth of upstream rows have no Unique_ID, so the row position is the identifier.

Output: evidence/errors/depression_suicidal_error_analysis.json

Usage:
    python src/error_analysis.py
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.explain import explain_prediction, load_model  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
TEST_PATH = REPO_ROOT / "data" / "processed" / "test.csv"
OUTPUT_PATH = REPO_ROOT / "evidence" / "errors" / "depression_suicidal_error_analysis.json"
SEED = 42
SAMPLE_PER_DIRECTION = 10
TOP_TERMS = 15

KEYWORDS = {
    "depression_words": re.compile(r"\bdepress(ed|ion|ing|ive)?\b"),
    "suicide_words": re.compile(r"\bsuicid(e|al)\b|\bkill myself\b|\bend(ing)? (my|it) (life|all)\b|\bwant to die\b"),
}


def _term_shift(exp, true_label: str, pred_label: str) -> dict[str, float]:
    """Per-term (contribution to predicted class) - (contribution to true class)."""
    shift: dict[str, float] = defaultdict(float)
    for t in exp.per_class[pred_label].positive + exp.per_class[pred_label].negative:
        shift[t.term] += t.contribution
    for t in exp.per_class[true_label].positive + exp.per_class[true_label].negative:
        shift[t.term] -= t.contribution
    return shift


def analyse(df: pd.DataFrame, model) -> dict[str, Any]:
    texts = df["clean_text"].fillna("").tolist()
    y = df["status"].to_numpy()
    scores = model.decision_function(texts)
    classes = list(model.named_steps["clf"].classes_)
    pred = np.array(classes)[scores.argmax(axis=1)]
    lengths = np.array([len(t.split()) for t in texts])

    result: dict[str, Any] = {"directions": {}}
    rng = np.random.RandomState(SEED)
    for true_label, pred_label in [("Depression", "Suicidal"), ("Suicidal", "Depression")]:
        true_mask = y == true_label
        err_idx = np.where(true_mask & (pred == pred_label))[0]
        ok_idx = np.where(true_mask & (pred == true_label))[0]
        gaps = scores[err_idx, classes.index(pred_label)] - scores[err_idx, classes.index(true_label)]

        total_shift: dict[str, float] = defaultdict(float)
        explanations = {}
        for i in err_idx:
            exp = explain_prediction(model, texts[i], top_n=10_000)
            explanations[i] = exp
            for term, v in _term_shift(exp, true_label, pred_label).items():
                total_shift[term] += v
        top_terms = sorted(total_shift.items(), key=lambda kv: -kv[1])[:TOP_TERMS]

        sample = []
        for i in sorted(rng.choice(err_idx, size=min(SAMPLE_PER_DIRECTION, len(err_idx)), replace=False)):
            shift = _term_shift(explanations[i], true_label, pred_label)
            sample.append({
                "test_row": int(i),
                "text_sha256_12": hashlib.sha256(texts[i].encode("utf-8")).hexdigest()[:12],
                "word_count": int(lengths[i]),
                "score_gap": round(float(scores[i, classes.index(pred_label)] - scores[i, classes.index(true_label)]), 4),
                "top_terms_towards_predicted": [t for t, _ in sorted(shift.items(), key=lambda kv: -kv[1])[:5]],
            })

        result["directions"][f"{true_label}->{pred_label}"] = {
            "n_true": int(true_mask.sum()),
            "n_errors": int(len(err_idx)),
            "error_rate": float(len(err_idx) / true_mask.sum()),
            "score_gap": {
                "median": float(np.median(gaps)),
                "share_below_0.25": float(np.mean(gaps < 0.25)),
                "share_below_0.5": float(np.mean(gaps < 0.5)),
            },
            "word_count_median": {
                "misclassified": float(np.median(lengths[err_idx])),
                "correct": float(np.median(lengths[ok_idx])),
            },
            "top_terms_towards_wrong_class": [
                {"term": t, "summed_score_shift": round(v, 3)} for t, v in top_terms
            ],
            "sample_rows": sample,
        }

    overlap = {}
    lower = [t.lower() for t in texts]
    for cls in ["Depression", "Suicidal"]:
        idx = np.where(y == cls)[0]
        overlap[cls] = {
            name: float(np.mean([bool(rx.search(lower[i])) for i in idx]))
            for name, rx in KEYWORDS.items()
        }
    result["keyword_overlap_by_true_class"] = overlap
    result["keyword_patterns"] = {k: v.pattern for k, v in KEYWORDS.items()}
    return result


def main() -> None:
    df = pd.read_csv(TEST_PATH, dtype=str)
    model = load_model()
    result = {
        "description": (
            "Post-hoc analysis of Depression <-> Suicidal errors made by the saved "
            "TF-IDF + LinearSVC model on the held-out test split. Not used for model "
            "selection. Sample rows are identified by test.csv row position and a text "
            "hash; no text is stored."
        ),
        "test_rows": int(len(df)),
        "seed": SEED,
        **analyse(df, model),
    }
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    print(json.dumps({k: v for k, v in result.items() if k != "directions"}, indent=2))
    for name, d in result["directions"].items():
        print(name, {k: v for k, v in d.items() if k not in ("sample_rows",)})


if __name__ == "__main__":
    main()
