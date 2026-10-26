"""Measure signs of a machine-translation artefact in the Anxiety class.

Background
----------
Dataset preview rows for Anxiety read like machine-translated Indonesian
(docs/DATASET_SELECTION.md §5). This script measures that suspicion on the cleaned
corpus instead of relying on a reading of preview rows. It changes no data: nothing
is removed or relabelled.

Signals measured per class (all usable rows: train + validation + test)
-----------------------------------------------------------------------
1. Indonesian marker words: share of texts containing at least one word from a short
   list of distinctively Indonesian/colloquial tokens. Per-word counts are reported so
   ambiguous tokens can be judged individually.
2. Self-repetition "X and X" (e.g. "restless and restless"), a pattern typical of
   literal translation of Indonesian reduplication.
3. Share of texts containing "restless", the model's strongest Anxiety feature.
4. Text length in words.
5. Unique_ID ranges, a weak hint of how the upstream files were merged.

A post-hoc check on the test split reports Anxiety recall for texts with and without
"restless". It uses the saved model's predictions only and is not used for any model
choice.

Output: evidence/data/anxiety_artifact_check.json (aggregate numbers, no text).

Usage:
    python src/anxiety_artifact_check.py
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.explain import load_model  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = REPO_ROOT / "data" / "processed"
OUTPUT_PATH = REPO_ROOT / "evidence" / "data" / "anxiety_artifact_check.json"
CLASSES = ["Anxiety", "Depression", "Normal", "Suicidal"]

# Distinctively Indonesian or Indonesian-colloquial tokens, lowercase. Words that are
# also common English words or names ("dan", "sama", "lagi", "kok", "deh", "cak")
# are excluded so a match is unlikely to be English text.
INDONESIAN_MARKERS = [
    "yang", "tidak", "aku", "kamu", "nggak", "gak", "banget", "bgt", "sih", "aja",
    "udah", "gimana", "kenapa", "gamau", "gundah", "gulana", "gelisah", "bgsd",
    "ngde", "wehhh", "sekali", "karena", "dengan", "untuk",
]
_WORD_RE = re.compile(r"[a-z]+")
_REPEAT_RE = re.compile(r"\b([a-z]{3,}) and \1\b")


def _words(text: str) -> list[str]:
    return _WORD_RE.findall(text.lower())


def class_signals(df: pd.DataFrame) -> dict[str, Any]:
    markers = set(INDONESIAN_MARKERS)
    out: dict[str, Any] = {}
    for cls in CLASSES:
        texts = df.loc[df["status"] == cls, "clean_text"].fillna("").tolist()
        words = [_words(t) for t in texts]
        marker_hits = [markers.intersection(w) for w in words]
        per_marker = {m: sum(m in h for h in marker_hits) for m in INDONESIAN_MARKERS}
        lengths = np.array([len(w) for w in words])
        n = len(texts)
        out[cls] = {
            "n_texts": n,
            "share_with_indonesian_marker": sum(bool(h) for h in marker_hits) / n,
            "share_with_2plus_distinct_markers": sum(len(h) >= 2 for h in marker_hits) / n,
            "indonesian_marker_text_counts": {m: c for m, c in per_marker.items() if c},
            "share_with_x_and_x_repetition": sum(bool(_REPEAT_RE.search(t.lower())) for t in texts) / n,
            "share_with_restless": sum("restless" in w for w in words) / n,
            "word_count_median": float(np.median(lengths)),
            "word_count_p10": float(np.percentile(lengths, 10)),
            "word_count_p90": float(np.percentile(lengths, 90)),
        }
    return out


def id_ranges(df: pd.DataFrame) -> dict[str, Any]:
    ids = pd.to_numeric(df["Unique_ID"], errors="coerce")
    out = {}
    for cls in CLASSES:
        s = ids[df["status"] == cls].dropna()
        out[cls] = {"min": float(s.min()), "max": float(s.max()), "median": float(s.median())}
    return out


def restless_recall_on_test(test: pd.DataFrame) -> dict[str, Any]:
    model = load_model()
    anx = test[test["status"] == "Anxiety"].copy()
    texts = anx["clean_text"].fillna("").tolist()
    pred = model.predict(texts)
    has = np.array(["restless" in _words(t) for t in texts])
    correct = pred == "Anxiety"
    return {
        "note": "Post-hoc, test split, saved model predictions only; not used for any model choice.",
        "anxiety_test_texts": int(len(texts)),
        "with_restless": {"n": int(has.sum()), "recall": float(correct[has].mean()) if has.any() else None},
        "without_restless": {"n": int((~has).sum()), "recall": float(correct[~has].mean()) if (~has).any() else None},
    }


def main() -> None:
    splits = {s: pd.read_csv(PROCESSED_DIR / f"{s}.csv", dtype=str) for s in ("train", "val", "test")}
    corpus = pd.concat(splits.values(), ignore_index=True)
    result = {
        "description": (
            "Aggregate signals of a possible machine-translation artefact in the Anxiety "
            "class. Measured on all usable rows. No data was removed or relabelled."
        ),
        "rows_analysed": int(len(corpus)),
        "indonesian_markers": INDONESIAN_MARKERS,
        "per_class": class_signals(corpus),
        "unique_id_ranges": id_ranges(corpus),
        "test_recall_by_restless": restless_recall_on_test(splits["test"]),
    }
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
