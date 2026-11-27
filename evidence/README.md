# evidence/

Artefacts for the research paper, written by scripts.

Every figure, table and number that appears in the paper comes from this directory, and every item here is traceable to the script that produced it.

## Rule

**Nothing is placed here by hand.** An artefact is written by a script or exported from a run. If a figure cannot be regenerated, it does not go in the paper.

## Intended layout

```
evidence/
├── README.md
├── data/           dataset card, class distribution, split sizes, length distribution
├── metrics/        per-model metrics as JSON, comparison table as CSV
├── figures/        confusion matrices, training curves, risk distribution, trend plots
├── explanations/   raw SHAP and LIME values, worked example figures
├── errors/         error analysis table and explained misclassifications
└── screenshots/    dashboard states
```

## Planned contents

| Artefact | From phase | Paper section |
|---|---|---|
| Dataset card | 1 | Methodology |
| Class distribution table and chart | 1 | Methodology |
| Split sizes with seed | 1 | Experimental setup |
| Preprocessing before/after examples | 1 | Methodology |
| Baseline configuration table | 2 | Experimental setup |
| BERT hyperparameters, hardware, runtime | 3 | Experimental setup |
| Training and validation curves | 3 | Results |
| Performance comparison table | 10 | Results |
| Confusion matrix per model | 10 | Results |
| Per-class precision, recall, F1 | 10 | Results |
| Risk score distribution and band split | 4 | Results |
| SHAP worked examples | 5 | Results |
| LIME worked examples | 5 | Results |
| Global token importance table | 5 | Discussion |
| SHAP–LIME agreement analysis | 5 | Results |
| Explanations of misclassified instances | 5 | Error analysis |
| Error analysis table | 10 | Error analysis |
| Trend plot from a stored session | 6 | Results |
| Architecture diagram | 9 | Methodology |
| Dashboard screenshots, all states | 8 | System / Appendix |

## Caption rules

These prevent the most likely integrity failure in this project — a figure that claims more than it shows.

1. Every dashboard screenshot states which model produced it. Screenshots taken before the trained model exists are captioned **"demonstration interface, rule-based scoring"**.
2. Every explanation figure names the method that produced it: SHAP, LIME, or demonstration highlighting. Lexicon output is never captioned as SHAP or LIME.
3. Every metric states the split it came from and whether it is a single run or a mean across seeds.
4. Every artefact's filename or a sibling note records the script and commit that produced it.

## Status

- `data/`: data validation, preprocessing and split reports (Phase 1, `src/data_loader.py`, `src/preprocess.py`).
- `experiments/`: Phase 2 baseline results, test classification report and confusion matrices (`src/baseline.py`, runs EXP-020/021); Random Forest validation results (`src/random_forest.py`, EXP-022).
- `errors/`: Depression ↔ Suicidal error analysis (`src/error_analysis.py`, EXP-120).
- `explainability/`: coefficient vs LIME vs SHAP evaluation and deletion curves (`src/xai_evaluation.py`, EXP-080).
- `temporal/`: session-trend simulation and alpha/delta trade-off (`src/temporal_simulation.py`, EXP-100).
- `risk/`: experimental risk layer calibration and test evaluation, reliability diagram, score distribution (`src/risk.py`, `src/risk_evaluation.py`, EXP-060/061).
