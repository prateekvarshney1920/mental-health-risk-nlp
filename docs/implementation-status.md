# Implementation Status

Last updated: 27 November 2026 · Phase 2 complete (incl. Random Forest) + Phase 4 experimental risk layer + Phase 5 LIME/SHAP + Phase 6 experimental session trend

This file is the single source of truth for what exists. It is updated as part of the commit that changes a module's status — never in advance of it.

**Status values:** `Done` · `Partial` · `In progress` · `Not started` · `Future` · `Unverified`

A module is `Done` only when evidence exists in the repository. A plan, a slide or an intention is not evidence. Rows that depend on the synopsis or on the earlier HTML prototype are marked `Unverified`, because neither is in this repository.

---

## Foundation

| Module | Status | Evidence | Notes |
|---|---|---|---|
| Repository and structure | Done | This repository | |
| README and documentation | Done | `README.md`, `docs/` | |
| Dependency specification | Done | `requirements.txt`, `requirements.lock.txt` | Python 3.12, scikit-learn pinned to 1.9.1 (the version that saved the model), NumPy 2.x; exact environment in the lock file |
| Licence | Not started | — | Deliberately deferred; see `project-overview.md`, open decision 1 |

## Research design

| Module | Status | Evidence | Notes |
|---|---|---|---|
| Literature survey | Unverified | Synopsis §1.2 (not in repository) | Seven studies; each must be re-checked against the source paper before citation |
| Research gap analysis (G1–G4) | Unverified | Synopsis §1.2 (not in repository) | Explanation, graded risk, temporal view, deployment |
| System architecture design | Done | `docs/architecture.md` | Design only |
| Risk band specification | Done (experimental) | `src/risk.py`, `docs/RISK_LAYER.md` | Own design values (weights 0/0.5/0.5/1, thresholds 0.25/0.75), fixed before test evaluation; not clinically validated. Synopsis Table 1.4 is not in the repository and was not used |
| Ethics and scope boundary | Done | `README.md` §10 | |

## Data

| Module | Status | Evidence | Notes |
|---|---|---|---|
| Dataset selection and provenance | Done | `docs/DATASET_SELECTION.md`, `docs/DATASET_CARD.md` | Primary candidate accepted; audit completed |
| Dataset acquisition | Done | `data/raw/` (gitignored), checksums in `evidence/data/preprocessing_report.json` | 3 CSV files present and hashes recorded |
| Dataset documentation / licensing | Partial | `docs/DATASET_CARD.md`, `docs/DATA_DICTIONARY.md` | Measured counts added. Licences of the three upstream sources **not verified**. 9,600 raw rows (19.4%) have no `Unique_ID` |
| Data dictionary | Done | `docs/DATA_DICTIONARY.md` | Verified against actual raw columns |
| Data validation layer | Done | `src/data_loader.py`, `tests/test_data_loader.py` | 17 tests pass; integrity and leakage pre-check |
| Leakage pre-check | Done | `src/data_loader.py`, `evidence/data/validation_report.json` | 50.0% exact overlap in the provider test file found and documented |
| Preprocessing & conflict removal | Done | `src/preprocess.py`, `docs/PREPROCESSING_DECISIONS.md` | 10 conflicting groups (24 rows) excluded; 511 duplicate groups deduplicated (654 rows removed) |
| Exploratory data analysis | Partial | `evidence/data/validation_report.json` | Row counts, class distributions, length percentiles |
| Class distribution analysis | Done | `evidence/data/preprocessing_report.json` | Imbalance ratio (3.34:1) before and after cleaning |
| Train / validation / test split | Done | `src/preprocess.py`, `docs/DATA_SPLIT_METHODOLOGY.md` | Stratified 80/10/10 (39,148 / 4,893 / 4,893), zero exact-text overlap |
| Anxiety translation-artefact check | Done (finding unresolved) | `src/anxiety_artifact_check.py`, `docs/ANXIETY_ARTIFACT_INVESTIGATION.md`, EXP-002 | Untranslated text negligible; "restless" is a strong class-specific cue (5.28% of Anxiety vs ≤0.12% elsewhere) |

## Models

| Module | Status | Evidence | Notes |
|---|---|---|---|
| TF-IDF features | Done | `src/baseline.py`, `models/baseline_linear_svc.joblib` | Fitted on train for selection and on train+val for the final model; n-grams (1,2), max_features=100k |
| Logistic Regression | Done | `src/baseline.py`, `evidence/experiments/baseline_results.json` | L-BFGS, C=1.0, validation macro-F1 0.7712 |
| SVM (LinearSVC) | Done | `src/baseline.py`, `models/baseline_linear_svc.joblib` | Selected by validation macro-F1 0.7717 (margin 0.0006 over LR, effectively a tie); test macro-F1 0.7854 |
| Saved model artefact | Done | `models/baseline_linear_svc.joblib`, `models/README.md` | Tracked in Git (7 MB), SHA-256 recorded; loads without version warnings in the pinned environment and reproduces the saved test confusion matrix |
| Lexicon baselines | Done | `src/lexicon_baseline.py`, `evidence/experiments/lexicon_baseline.json`, EXP-024 | VADER only 0.285, keywords 0.520, both 0.528 validation macro-F1 (TF-IDF SVM 0.772); validation only |
| Random Forest | Done | `src/random_forest.py`, `evidence/experiments/random_forest_validation.json` | EXP-022. Validation only (test untouched): macro-F1 0.6133, well below LR/LinearSVC; selection unchanged |
| BERT serving (optional extra) | Done (local) | `src/bert_service.py`, `requirements-bert-extra.txt`, `tests/test_bert_serving.py` | Offered in the API (`"model": "bert"`) and dashboard (Model selector) only when torch, transformers and the checkpoint are present; otherwise 503 with the reason, never a fallback. Explained with LIME and SHAP (no exact decomposition). Checkpoint reproduces the Colab logits locally |
| BERT fine-tuning | Done (interrupted run, best checkpoint evaluated) | `src/bert_train.py`, `src/compare_bert_svm.py`, `evidence/experiments/bert_*`, EXP-040 | bert-base-uncased on Colab T4. Training stopped during epoch 3; best checkpoint (most likely epoch 2) evaluated once on test: macro-F1 0.863 [0.853, 0.872] vs SVM 0.785; McNemar p = 2e-35 |
| RoBERTa | Future | — | Lowest priority |
| MentalBERT | Future | — | Domain-specific benchmark |
| Model training runs | Done | `docs/experiment-log.md` EXP-020, EXP-021, EXP-022 | Seed 42 |
| Model validation | Done | `evidence/experiments/baseline_results.json` | 4,893 validation rows; selection completed |
| Model testing | Done | `evidence/experiments/baseline_results.json` | Single test evaluation on 4,893 held-out rows |

## Evaluation

| Module | Status | Evidence | Notes |
|---|---|---|---|
| Accuracy | Done | `evidence/experiments/baseline_results.json` | Test 79.81% (validation: 78.72% SVM, 79.07% LR) |
| Precision | Done | `evidence/experiments/baseline_results.json` | Test macro precision 79.39% |
| Recall | Done | `evidence/experiments/baseline_results.json` | Test macro recall 77.87% |
| F1 (macro and weighted) | Done | `evidence/experiments/baseline_results.json` | Test macro-F1 78.54%, weighted-F1 79.62% |
| Confusion matrices | Done | `evidence/experiments/*.png`, `*.csv` | Validation and test |
| Confidence intervals | Done (baseline) | `src/bootstrap_ci.py`, `evidence/experiments/bootstrap_ci.json`, EXP-023 | Test macro-F1 0.785 [0.774, 0.797]; paired bootstrap ready for BERT |
| Model comparison | Done | `evidence/experiments/baseline_results.json`, `random_forest_validation.json` | LR vs LinearSVC vs Random Forest under identical TF-IDF features (validation) |
| Error analysis | Done (baseline) | `src/error_analysis.py`, `docs/ERROR_ANALYSIS.md`, EXP-120 | Depression↔Suicidal: 563 of 988 test errors; vocabulary overlap between labels; ~half of these errors are near-ties |

## Risk layer

| Module | Status | Evidence | Notes |
|---|---|---|---|
| Risk score generation | Done (experimental) | `src/risk.py`, `tests/test_risk.py`, EXP-060/061 | Σ calibrated probability × category weight, in [0, 1] |
| Low / Moderate / High banding | Done (experimental) | `evidence/risk/risk_evaluation.json` | Test agreement with label-implied band 81.5%; Suicidal banded High 63.6%, Low 2.4%. Thresholds not clinically validated |
| Confidence | Done | `src/risk.py`, EXP-060 | Calibrator on out-of-fold scores; test ECE 0.176 → 0.010. Band confidence = probability of the band's categories |
| Borderline handling | Done (experimental) | `src/risk.py` | ±0.05 around each threshold; 11.2% of test texts, agreement 54.6% inside vs 84.9% outside |
| Abstention | Done (experimental) | `src/risk.py` | No band below 50% band confidence or with no known vocabulary; 5.8% of test texts; agreement 84.6% when banded |
| Crisis / resource rule | Done (experimental) | `src/risk.py` `CRISIS_PATTERNS`, `VERIFIED_RESOURCES`, EXP-061 | Independent pattern rule, OR-gated; catches 130 of 408 Suicidal texts not banded High. Support message plus Tele-MANAS (14416 / 1-800-891-4416), verified on telemanas.mohfw.gov.in on 2026-11-30. Project guide to confirm before demos |
| BERT in the risk layer | Done (experimental) | `src/bert_service.py`, `src/bert_risk_evaluation.py`, EXP-062 | softmax(logits / 1.306); same design values. Band agreement 88.0% (SVM 81.5%); Suicidal banded High 81.6% (SVM 63.6%) |

## Explainability

| Module | Status | Evidence | Notes |
|---|---|---|---|
| Per-prediction explanation | Done | `src/explain.py`, `tests/test_explain.py` | Exact linear decomposition: score = intercept + Σ TF-IDF × coefficient. Tested against `decision_function`. The reference explanation for the linear model |
| Global feature weights | Done | `evidence/experiments/baseline_results.json` | Top-20 coefficients per class |
| SHAP | Done | `src/xai.py`, `tests/test_xai.py`, EXP-080 | Partition explainer with Text masker, on the raw decision score. Additive to 1.8e-15. Least faithful of the three on long texts |
| LIME | Done | `src/xai.py`, `tests/test_xai.py`, EXP-080 | LimeTextExplainer, 1000 samples, seed 42. Mean surrogate R² 0.850; slightly most faithful under word deletion |
| Explanation evaluation | Done | `src/xai_evaluation.py`, `docs/EXPLAINABILITY.md`, `evidence/explainability/` | 400 test texts: deletion faithfulness vs random, pairwise agreement, additivity |
| Explanation interface | Done | `app/streamlit_app.py` | Coefficient term tables for any category, plus on-request LIME and SHAP with highlighted text; method comparison in the Results tab |

## Temporal analysis

| Module | Status | Evidence | Notes |
|---|---|---|---|
| Sequential storage | Done (API) | `src/session_store.py`, `src/api.py` | API sessions store scores under a hashed token; the Streamlit demo keeps entries in browser memory only |
| EWMA smoothing | Done (experimental) | `src/temporal.py`, `tests/test_temporal.py`, EXP-100 | alpha = 0.2, chosen by simulation on out-of-fold scores (synthetic sessions) |
| Change detection | Done (experimental) | `src/temporal.py`, EXP-100 | Rise/fall of >= 0.25 from the session's own baseline. Test: false alerts 2.6-8.3% in stable Normal/Anxiety/Depression sessions; Normal->Suicidal flagged in ~2 entries; Depression->Suicidal flagged in 48.5% |
| Trend visualisation | Done | `app/streamlit_app.py` (Session trend tab) | Entry scores, EWMA line, band zones, rise/fall flags, hover tooltips, table, illustrative sequence |

## System

| Module | Status | Evidence | Notes |
|---|---|---|---|
| Demo dashboard | Done | `app/streamlit_app.py`, `tests/test_app.py`, `docs/DEMO_GUIDE.md` | Local Streamlit app: classification, explanation, verified results, limitations, disclaimer. Verified headlessly and in a browser |
| Backend API | Done (local) | `src/api.py`, `tests/test_api.py`, `docs/API.md` | FastAPI: analyze (exact/LIME/SHAP explanation, risk, support), sessions, trend, model info. 503 instead of any fallback; text never stored or logged. The dashboard uses it when `MHRNLP_API_URL` is set (identical results, tested); otherwise it scores in-process |
| Database | Done (prototype) | `src/session_store.py` | SQLite: scores only, under a SHA-256-hashed session token, 24 h expiry, 200 entries per session. PostgreSQL decision still open |
| Frontend UI/UX (full system) | Not started | — | Synopsis specifies React; open decision 2 |
| Privacy measures (demo) | Partial | `.streamlit/config.toml`, `app/streamlit_app.py` | Binds to localhost, usage statistics off, entered text kept in session memory only. No server-side privacy design yet |
| Anonymous session handling | Unverified | HTML prototype (not in repository) | |
| Human review mechanism | Unverified | HTML prototype (not in repository) | |

## Process

| Module | Status | Evidence | Notes |
|---|---|---|---|
| Testing | Done (current scope) | `tests/` | 257 tests, all passing with the BERT extra installed (2026-11-30). A fresh environment from `scripts/setup.sh` without the extra: 252 pass, 5 skip (BERT tests that need torch or the checkpoint). New: BERT serving 18 (stand-in model; one real-checkpoint check). Run with `make test` |
| Experiment log | Done | `docs/experiment-log.md` | EXP-001, EXP-002, EXP-020, EXP-021, EXP-022, EXP-023, EXP-024, EXP-040, EXP-060, EXP-061, EXP-062, EXP-080, EXP-100, EXP-120 |
| Research evidence collection | Partial | `evidence/data/`, `evidence/experiments/`, `evidence/errors/`, `evidence/explainability/`, `evidence/risk/`, `evidence/temporal/` | Data audit, baseline results, error analysis, artefact check, explanation evaluation, risk layer, trend simulation |
| Setup | Done | `scripts/setup.sh`, `Makefile`, `requirements-bert-extra.txt` (+ `.lock.txt`) | One command builds the environment and runs the tests; dataset download only with explicit `--accept-license`; BERT only with `--with-bert` |
| Demo readiness | Done | `docs/DEMO_GUIDE.md`, `docs/demo/demo_examples.json` | Five illustrative examples, including a failure case |

---

## Known documentation conflicts

Recorded rather than silently resolved.

1. **Frontend framework.** The synopsis specifies React. The working demo is a local Streamlit app, chosen for the guide demo; the full-system frontend is still open decision 2.
2. **Database.** The synopsis specifies PostgreSQL. The prototype API uses SQLite (one file, no server) for score-only session storage; whether production needs PostgreSQL is still open decision 3.
3. **Explainability method.** The synopsis places SHAP and LIME in Semester 8. Both are now implemented and evaluated against the exact coefficient decomposition (EXP-080). For the linear baseline the coefficient view stays the reference; LIME and SHAP are ready for the Phase 3 transformer.
4. **Second review status claims.** The Review 2 presentation asserted work that was not substantiated at the time. Treated as `Unverified`.
5. **HTML prototype.** `docs/architecture.md` describes a rule-based single-file HTML prototype, but no such file is in this repository. Its rows above are `Unverified` until it is added or retired.
