# src/

Source modules. Modules are added when their phase begins. The current code is flat (one file per stage); the package layout below is the intended structure once the transformer and risk layers arrive.

## Intended structure

```
src/
├── preprocessing/     text cleaning, normalisation, tokenisation      Phase 1
├── models/            baseline training, BERT fine-tuning, inference  Phases 2-3
├── evaluation/        metrics, confusion matrices, comparison         Phase 2 onward
├── risk/              score function, banding, confidence, crisis     Phase 4
├── explainability/    SHAP and LIME wrappers                          Phase 5
└── utils/             config loading, seeding, paths, logging         Phase 1
```

## Module responsibilities

| Package | Responsibility | Phase |
|---|---|---|
| `preprocessing` | Produce exactly the text form used in training. Imported by both training scripts and, later, the API | 1 |
| `models` | Training entry points and an inference wrapper. Text in, logits out — no business logic | 2-3 |
| `evaluation` | One evaluation path used by every model, so comparisons are fair by construction | 2 |
| `risk` | Logits to score, band, confidence, borderline flag, abstention. Crisis rule layer, OR-gated | 4 |
| `explainability` | SHAP and LIME wrappers. Every return value carries the name of the method that produced it | 5 |
| `utils` | Seeding, config loading, path resolution. No domain logic | 1 |

## Principles

**One preprocessing implementation.** Training and serving import the same module. Two implementations drift, and when they drift the reported metrics stop describing the running system.

**Models do not know about risk bands.** A model returns logits. Mapping to a risk score and a band is the `risk` package's job. Keeping these apart means the banding policy can change without retraining.

**Explanations are labelled at the source.** An explainability function returns its method name alongside its values. The interface renders whatever it receives, so it cannot misattribute.

**Deterministic by default.** Every entry point accepts a seed and records it.

**No placeholder implementations.** An empty or stubbed module is worse than a missing one, because it looks finished. Modules appear when they work.

## Status

| Module | Stage | Run |
|---|---|---|
| `download_dataset.py`, `data_loader.py` | Acquisition, validation, leakage pre-check | Phase 1 |
| `preprocess.py` | Cleaning, deduplication, stratified split | Phase 1 (EXP-001) |
| `baseline.py` | TF-IDF + LR / LinearSVC, selection, single test evaluation | Phase 2 (EXP-020, EXP-021) |
| `bert_train.py` | BERT fine-tuning and `--evaluate-checkpoint`: same splits (fingerprint-checked), validation-selected checkpoint, single test evaluation | Phase 3 (EXP-040) |
| `compare_bert_svm.py` | BERT vs SVM on test: McNemar, paired bootstrap, intervals, temperature calibration | EXP-040 |
| `bert_model.py` | Inference wrapper (`decision_function`, `predict`) for a fine-tuned checkpoint | Phase 3 |
| `lexicon_baseline.py` | VADER and keyword-lexicon baselines, validation only | Phase 2 (EXP-024) |
| `bootstrap_ci.py` | Bootstrap confidence intervals; paired bootstrap for model comparison | EXP-023 |
| `api.py`, `session_store.py` | Backend API and score-only session storage | Phase 7 |
| `api_client.py` | Client the dashboard uses in API mode; returns the same objects as in-process scoring | Phase 8 |
| `random_forest.py` | TF-IDF + Random Forest, validation only | Phase 2 (EXP-022) |
| `risk.py` | Experimental risk layer: calibration, score, band, borderline, abstention, crisis rule | Phase 4 (EXP-060) |
| `risk_evaluation.py` | Single test evaluation of the risk layer | Phase 4 (EXP-061) |
| `temporal.py` | Session trend: EWMA smoothing, rise/fall detection | Phase 6 |
| `temporal_simulation.py` | Choose trend settings on synthetic sessions | Phase 6 (EXP-100) |
| `explain.py` | Exact per-prediction coefficient decomposition | Phase 5 |
| `xai.py` | LIME and SHAP explanations; every result carries its method name | Phase 5 |
| `xai_evaluation.py` | Faithfulness and agreement of the three explanation methods | Phase 5 (EXP-080) |
| `evidence.py` | Reads saved evidence for the dashboard, cross-checking JSON and CSV | Demo |
| `error_analysis.py`, `anxiety_artifact_check.py` | Post-hoc analyses | EXP-120, EXP-002 |
