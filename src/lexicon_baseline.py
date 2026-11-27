"""Lexicon baselines (EXP-024): how far do word lists get without learned vocabulary?

The synopsis compares the main model with "lexicon and TF-IDF baselines". This script
supplies the lexicon side with two transparent feature sets and their combination:

1. **VADER sentiment** (vaderSentiment 3.3.2): the four polarity scores (negative,
   neutral, positive, compound) of a general-purpose sentiment lexicon. This is the
   "sentiment analysis" view the project argues is insufficient for mental-health text.
2. **Mental-health keyword lexicon**: matches per 100 tokens for four small word lists
   (anxiety, depression, suicide/self-harm, wellbeing) written down in this file BEFORE
   any result was seen, from everyday clinical vocabulary. Deliberately excludes
   "restless", the dataset artefact found in EXP-002.
3. Both feature sets together.

Each feature set feeds a multinomial logistic regression (standardised features,
C = 1, seed 42) fitted on the training split and scored on the validation split only,
like the Random Forest in EXP-022: model selection is closed and the test split stays
single-use. LR and LinearSVC validation numbers are read from EXP-020 for comparison.

Output: evidence/experiments/lexicon_baseline.json
Usage:  python src/lexicon_baseline.py
"""

from __future__ import annotations

import json
import platform
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.baseline import CONFIG, EVIDENCE_DIR, compute_metrics, load_split  # noqa: E402

OUTPUT = EVIDENCE_DIR / "lexicon_baseline.json"
BASELINE_RESULTS = EVIDENCE_DIR / "baseline_results.json"
CLASSES = CONFIG["valid_classes"]

# Fixed a priori (see module docstring). Multi-word entries match as phrases.
LEXICON: dict[str, list[str]] = {
    "anxiety": ["anxious", "anxiety", "panic", "panicking", "worry", "worried", "worrying", "nervous",
                "fear", "afraid", "scared", "tense", "overthinking", "dread", "uneasy", "heart racing"],
    "depression": ["depressed", "depression", "sad", "sadness", "empty", "hopeless", "worthless", "lonely",
                   "numb", "exhausted", "unmotivated", "miserable", "crying", "no energy", "pointless"],
    "suicide": ["suicide", "suicidal", "kill myself", "end my life", "end it all", "want to die",
                "better off dead", "self harm", "self-harm", "cut myself", "overdose", "no reason to live"],
    "wellbeing": ["happy", "glad", "excited", "fun", "great", "enjoy", "enjoyed", "proud", "grateful",
                  "relaxed", "calm", "awesome", "love", "laughed"],
}
_PATTERNS = {cat: re.compile(r"\b(?:" + "|".join(re.escape(w) for w in words) + r")\b", re.IGNORECASE)
             for cat, words in LEXICON.items()}
_TOKEN = re.compile(r"[A-Za-z']+")
VADER_FEATURES = ["vader_neg", "vader_neu", "vader_pos", "vader_compound"]
KEYWORD_FEATURES = [f"rate_{c}" for c in LEXICON]


def keyword_features(text: str) -> list[float]:
    n = max(len(_TOKEN.findall(text)), 1)
    return [100.0 * len(p.findall(text)) / n for p in _PATTERNS.values()]


def vader_features(texts: list[str]) -> np.ndarray:
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

    sia = SentimentIntensityAnalyzer()
    out = []
    for t in texts:
        s = sia.polarity_scores(t)
        out.append([s["neg"], s["neu"], s["pos"], s["compound"]])
    return np.asarray(out, dtype=float)


def featurise(texts: list[str]) -> dict[str, np.ndarray]:
    v = vader_features(texts)
    k = np.asarray([keyword_features(t) for t in texts], dtype=float)
    return {"vader": v, "keywords": k, "vader+keywords": np.hstack([v, k])}


def classifier() -> Pipeline:
    return Pipeline([("scale", StandardScaler()),
                     ("clf", LogisticRegression(C=1.0, max_iter=1000, random_state=CONFIG["random_seed"]))])


def main() -> dict[str, Any]:
    t0 = time.perf_counter()
    train_texts, train_labels = load_split(CONFIG["train_path"], CONFIG)
    val_texts, val_labels = load_split(CONFIG["val_path"], CONFIG)
    print(f"Featurising {len(train_texts)} train / {len(val_texts)} val texts")
    f_train, f_val = featurise(train_texts), featurise(val_texts)

    results: dict[str, Any] = {}
    for name in f_train:
        model = classifier().fit(f_train[name], train_labels)
        m = compute_metrics(val_labels, model.predict(f_val[name]).tolist(), CLASSES)
        results[name] = {"features": VADER_FEATURES * (name != "keywords") + KEYWORD_FEATURES * (name != "vader"),
                         "validation_metrics": m}
        print(f"{name:16s} val macro-F1 {m['macro_f1']:.4f} accuracy {m['accuracy']:.4f}")

    # How polarity is distributed by label: is "sentiment" enough to separate them?
    lab = np.asarray(train_labels)
    compound = f_train["vader"][:, 3]
    polarity_by_label = {c: {"mean_compound": float(compound[lab == c].mean()),
                             "share_negative": float((compound[lab == c] <= -0.05).mean())} for c in CLASSES}
    coverage = {c: float((f_train["keywords"][lab == c].sum(axis=1) > 0).mean()) for c in CLASSES}

    val = json.loads(BASELINE_RESULTS.read_text(encoding="utf-8"))["validation"]
    report = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "experiment_id": "EXP-024",
        "procedure": ("Lexicon features + multinomial logistic regression fitted on the training split, "
                      "scored on the validation split only; the test split was not loaded."),
        "lexicon": LEXICON,
        "vader_version": "3.3.2",
        "results": results,
        "comparison_val_macro_f1": {
            **{f"lexicon_{k}": v["validation_metrics"]["macro_f1"] for k, v in results.items()},
            "tfidf_logistic_regression": val["logistic_regression"]["macro_f1"],
            "tfidf_linear_svc": val["linear_svc"]["macro_f1"],
        },
        "train_polarity_by_label": polarity_by_label,
        "train_keyword_coverage_by_label": coverage,
        "seconds": round(time.perf_counter() - t0, 1),
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
    }
    OUTPUT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    for c in CLASSES:
        print(f"{c:11s} mean compound {polarity_by_label[c]['mean_compound']:+.3f} · negative "
              f"{polarity_by_label[c]['share_negative']:.1%} · any keyword {coverage[c]:.1%}")
    print(f"Wrote {OUTPUT.relative_to(EVIDENCE_DIR.parents[1])}")
    return report


if __name__ == "__main__":
    main()
