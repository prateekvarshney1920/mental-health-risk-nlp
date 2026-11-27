"""Phase 5: compare coefficient, LIME and SHAP explanations of the saved baseline.

Post-hoc analysis on a stratified sample of the held-out test split. It does not
change the model or the reported test results, and it is not used for selection.

Measured, for each text and the model's predicted class
-------------------------------------------------------
1. Deletion faithfulness: delete each method's top-k words (k = 1, 3, 5) that pushed
   towards the predicted class, re-score, and record the drop in that class's
   decision score and whether the prediction changes. A random choice of k words
   from the text (seed 42) is the reference: an explanation that is no better than
   random is not telling us anything about the model.
2. Agreement: top-5 word overlap (Jaccard) and Spearman rank correlation of word
   weights for each pair of methods.
3. Additivity checks: SHAP base value + sum(values) = model score; coefficient
   intercept + sum(contributions) = model score.
4. LIME surrogate fit (weighted R^2) and run time per explanation.

Texts are recorded by row position in data/processed/test.csv and a short SHA-256
of the text. Raw text is not written to the evidence, because these are personal posts.

Output
------
    evidence/explainability/xai_evaluation.json
    evidence/explainability/deletion_curves.png

Usage
-----
    python src/xai_evaluation.py
    python src/xai_evaluation.py --per-class 10    # quick run
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import re
import sys
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.explain import load_model  # noqa: E402
from src.preprocess import normalize_text  # noqa: E402
from src.xai import (  # noqa: E402
    LIME_DEFAULT_SAMPLES,
    METHODS,
    SHAP_EVALS_PER_TOKEN,
    SHAP_MAX_EVALS,
    SHAP_MIN_EVALS,
    deletion_drop,
    rank_correlation,
    top_k_overlap,
    word_key,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
TEST_PATH = REPO_ROOT / "data" / "processed" / "test.csv"
OUT_DIR = REPO_ROOT / "evidence" / "explainability"
OUT_JSON = OUT_DIR / "xai_evaluation.json"
OUT_PNG = OUT_DIR / "deletion_curves.png"

SEED = 42
KS = (1, 3, 5)
AGREEMENT_K = 5
MIN_WORDS = 5  # texts need enough distinct words for top-5 deletion to mean anything
METHOD_ORDER = ["coefficient", "lime", "shap", "random"]


def sample_rows(df: pd.DataFrame, per_class: int, seed: int) -> pd.DataFrame:
    distinct = df["clean_text"].map(
        lambda t: len({word_key(w) for w in re.split(r"\W+", normalize_text(t))} - {""})
    )
    eligible = df[distinct >= MIN_WORDS]
    parts = [
        g.sample(n=min(per_class, len(g)), random_state=seed)
        for _, g in eligible.groupby("status", sort=True)
    ]
    return pd.concat(parts)


def _mean(xs: list[float]) -> float | None:
    xs = [x for x in xs if x is not None]
    return float(np.mean(xs)) if xs else None


def run(per_class: int) -> dict[str, Any]:
    model = load_model()
    df = pd.read_csv(TEST_PATH, dtype={"clean_text": str, "status": str})
    df["clean_text"] = df["clean_text"].fillna("")
    sample = sample_rows(df, per_class, SEED)
    rng = np.random.default_rng(SEED)
    print(f"Explaining {len(sample)} test texts ({per_class} per class)")

    records: list[dict[str, Any]] = []
    for n, (row_pos, row) in enumerate(sample.iterrows(), start=1):
        text = row["clean_text"]
        exps = {name: fn(model, text) for name, fn in METHODS.items()}
        label = exps["coefficient"].label
        words = sorted({word_key(w) for w in re.split(r"\W+", normalize_text(text))} - {""})
        random_order = list(rng.permutation(words))

        rec: dict[str, Any] = {
            "test_row": int(row_pos),
            "text_sha256_12": hashlib.sha256(text.encode("utf-8")).hexdigest()[:12],
            "true_label": row["status"],
            "predicted_label": label,
            "n_words": len(text.split()),
            "n_distinct_words": len(words),
            "deletion": {},
            "seconds": {m: round(e.seconds, 4) for m, e in exps.items()},
            "lime_r2": exps["lime"].fit_quality,
            "shap_additivity_error": abs(
                exps["shap"].base_value + sum(v for _, v in exps["shap"].tokens) - exps["shap"].model_score
            ),
            "coefficient_additivity_error": abs(
                exps["coefficient"].base_value
                + sum(w.weight for w in exps["coefficient"].words)
                - exps["coefficient"].model_score
            ),
        }
        for k in KS:
            chosen = {m: e.top_words(k) for m, e in exps.items()}
            chosen["random"] = random_order[:k]
            rec["deletion"][str(k)] = {
                m: dict(zip(("score_drop", "flipped"), deletion_drop(model, text, label, ws)))
                for m, ws in chosen.items()
            }
        rec["agreement"] = {
            f"{a}_vs_{b}": {
                "top5_jaccard": top_k_overlap(exps[a].top_words(AGREEMENT_K), exps[b].top_words(AGREEMENT_K)),
                "spearman": rank_correlation(exps[a], exps[b]),
            }
            for a, b in combinations(METHODS, 2)
        }
        records.append(rec)
        if n % 25 == 0:
            print(f"  {n}/{len(sample)}")

    summary = summarise(records)
    results = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "experiment_id": "EXP-080",
        "model": "models/baseline_linear_svc.joblib (EXP-021)",
        "data": "data/processed/test.csv, post-hoc; not used for model selection or tuning",
        "sample": {
            "per_class": per_class,
            "n_texts": len(records),
            "seed": SEED,
            "min_distinct_words": MIN_WORDS,
            "true_label_counts": pd.Series([r["true_label"] for r in records]).value_counts().sort_index().to_dict(),
        },
        "explained_quantity": "Raw LinearSVC decision score of the predicted class (not a probability).",
        "methods": {
            "coefficient": "Exact linear decomposition (src/explain.py); bigram contributions split equally between their words.",
            "lime": f"lime.LimeTextExplainer, bow=True, num_samples={LIME_DEFAULT_SAMPLES}, seed {SEED}, all words as features.",
            "shap": (
                "shap.Explainer with maskers.Text(r'\\W+') (Partition explainer, Owen values); "
                f"max_evals = {SHAP_EVALS_PER_TOKEN} x tokens, clipped to [{SHAP_MIN_EVALS}, {SHAP_MAX_EVALS}]."
            ),
            "random": f"k words drawn uniformly from the text's distinct words (seed {SEED}); reference only.",
        },
        "deletion_k": list(KS),
        "summary": summary,
        "records": records,
        "interpretation_note": (
            "Faithfulness here means agreement with this model's behaviour under word "
            "deletion. It says nothing about whether the words are clinically meaningful."
        ),
        "library_versions": _versions(),
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUT_JSON, "w", encoding="utf-8", newline="\n") as f:
        json.dump(results, f, indent=2)
    plot_deletion(summary, OUT_PNG)
    print_summary(summary)
    print(f"Wrote {OUT_JSON.relative_to(REPO_ROOT)} and {OUT_PNG.relative_to(REPO_ROOT)}")
    return results


def summarise(records: list[dict[str, Any]]) -> dict[str, Any]:
    deletion = {
        str(k): {
            m: {
                "mean_score_drop": _mean([r["deletion"][str(k)][m]["score_drop"] for r in records]),
                "flip_rate": _mean([float(r["deletion"][str(k)][m]["flipped"]) for r in records]),
            }
            for m in METHOD_ORDER
        }
        for k in KS
    }
    pairs = list(records[0]["agreement"]) if records else []
    agreement = {
        p: {
            "mean_top5_jaccard": _mean([r["agreement"][p]["top5_jaccard"] for r in records]),
            "mean_spearman": _mean([r["agreement"][p]["spearman"] for r in records]),
        }
        for p in pairs
    }
    by_length: dict[str, Any] = {}
    for name, lo, hi in [("<=50 words", 0, 50), ("51-150 words", 51, 150), (">150 words", 151, 10**9)]:
        sub = [r for r in records if lo <= r["n_words"] <= hi]
        by_length[name] = {
            "n": len(sub),
            "coefficient_vs_shap_top5_jaccard": _mean([r["agreement"]["coefficient_vs_shap"]["top5_jaccard"] for r in sub]),
            "coefficient_vs_lime_top5_jaccard": _mean([r["agreement"]["coefficient_vs_lime"]["top5_jaccard"] for r in sub]),
            "lime_vs_shap_top5_jaccard": _mean([r["agreement"]["lime_vs_shap"]["top5_jaccard"] for r in sub]),
        }
    return {
        "deletion": deletion,
        "agreement": agreement,
        "agreement_by_text_length": by_length,
        "lime_mean_r2": _mean([r["lime_r2"] for r in records]),
        "lime_min_r2": min((r["lime_r2"] for r in records), default=None),
        "max_shap_additivity_error": max((r["shap_additivity_error"] for r in records), default=None),
        "max_coefficient_additivity_error": max((r["coefficient_additivity_error"] for r in records), default=None),
        "mean_seconds": {m: _mean([r["seconds"][m] for r in records]) for m in METHODS},
        "max_seconds": {m: max(r["seconds"][m] for r in records) for m in METHODS} if records else {},
    }


def plot_deletion(summary: dict[str, Any], path: Path) -> None:
    labels = {"coefficient": "Coefficient (exact)", "lime": "LIME", "shap": "SHAP", "random": "Random words"}
    styles = {"coefficient": "-o", "lime": "-s", "shap": "-^", "random": "--x"}
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for m in METHOD_ORDER:
        drops = [summary["deletion"][str(k)][m]["mean_score_drop"] for k in KS]
        flips = [summary["deletion"][str(k)][m]["flip_rate"] * 100 for k in KS]
        axes[0].plot(KS, drops, styles[m], label=labels[m])
        axes[1].plot(KS, flips, styles[m], label=labels[m])
    axes[0].set_title("Drop in predicted-class decision score")
    axes[0].set_ylabel("Mean score drop")
    axes[1].set_title("Prediction changed after deletion")
    axes[1].set_ylabel("% of texts")
    for ax in axes:
        ax.set_xlabel("Top-k words deleted")
        ax.set_xticks(list(KS))
        ax.grid(alpha=0.3)
    axes[0].legend()
    fig.suptitle("Deletion faithfulness on the test sample (higher = more faithful)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def print_summary(s: dict[str, Any]) -> None:
    for k in KS:
        row = s["deletion"][str(k)]
        print(f"k={k}: " + " · ".join(
            f"{m} drop {row[m]['mean_score_drop']:.3f} flip {row[m]['flip_rate']:.1%}" for m in METHOD_ORDER
        ))
    for p, v in s["agreement"].items():
        print(f"{p}: top-5 Jaccard {v['mean_top5_jaccard']:.3f}, Spearman {v['mean_spearman']:.3f}")
    print(f"LIME mean R^2 {s['lime_mean_r2']:.3f}; max SHAP additivity error {s['max_shap_additivity_error']:.2e}")


def _versions() -> dict[str, str]:
    import lime
    import shap
    import sklearn

    return {"shap": shap.__version__, "lime": getattr(lime, "__version__", "0.2.0.1"), "scikit-learn": sklearn.__version__}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--per-class", type=int, default=100)
    args = parser.parse_args()
    run(args.per_class)


if __name__ == "__main__":
    main()
