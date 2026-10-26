# Implementation Status

Last updated: 26 October 2026 · Phase 2 baseline + local demo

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
| Risk band specification | Unverified | Synopsis Table 1.4 (not in repository) | Design parameters, never validated; deliberately not used in the demo |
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
| Random Forest | Future | — | Optional; deferred |
| BERT fine-tuning | Not started | — | Phase 3 |
| RoBERTa | Future | — | Lowest priority |
| MentalBERT | Future | — | Domain-specific benchmark |
| Model training runs | Done | `docs/experiment-log.md` EXP-020, EXP-021 | Seed 42 |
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
| Model comparison | Done | `evidence/experiments/baseline_results.json` | LR vs LinearSVC under identical TF-IDF features |
| Error analysis | Done (baseline) | `src/error_analysis.py`, `docs/ERROR_ANALYSIS.md`, EXP-120 | Depression↔Suicidal: 563 of 988 test errors; vocabulary overlap between labels; ~half of these errors are near-ties |

## Risk layer

| Module | Status | Evidence | Notes |
|---|---|---|---|
| Risk score generation | Unverified | HTML prototype (not in repository) | No model-derived risk score exists. The demo deliberately does not map categories to risk |
| Low / Moderate / High banding | Unverified | HTML prototype (not in repository) | Thresholds never validated |
| Confidence | Not started | — | LinearSVC decision scores are uncalibrated and are shown only as such |
| Borderline handling | Unverified | HTML prototype (not in repository) | |
| Abstention | Unverified | HTML prototype (not in repository) | The demo flags input with no known vocabulary but does not abstain |
| Crisis / resource rule | Unverified | HTML prototype (not in repository) | The demo shows a general disclaimer only; no helpline numbers (not verified) |

## Explainability

| Module | Status | Evidence | Notes |
|---|---|---|---|
| Per-prediction explanation | Done | `src/explain.py`, `tests/test_explain.py` | Exact linear decomposition: score = intercept + Σ TF-IDF × coefficient. Tested against `decision_function`. **Not SHAP or LIME** |
| Global feature weights | Done | `evidence/experiments/baseline_results.json` | Top-20 coefficients per class |
| SHAP | Not started | — | Optional future extension. The `shap` library has never been run in this project |
| LIME | Not started | — | Optional future extension. The `lime` library has never been run in this project |
| Explanation interface | Done | `app/streamlit_app.py` | Term tables for any category, labelled as coefficient contributions |

## Temporal analysis

| Module | Status | Evidence | Notes |
|---|---|---|---|
| Sequential storage | Unverified | HTML prototype (not in repository) | Out of demo scope |
| EWMA smoothing | Unverified | HTML prototype (not in repository) | |
| Change detection | Unverified | HTML prototype (not in repository) | |
| Trend visualisation | Unverified | HTML prototype (not in repository) | |

## System

| Module | Status | Evidence | Notes |
|---|---|---|---|
| Demo dashboard | Done | `app/streamlit_app.py`, `tests/test_app.py`, `docs/DEMO_GUIDE.md` | Local Streamlit app: classification, explanation, verified results, limitations, disclaimer. Verified headlessly and in a browser |
| Backend API | Not started | — | Phase 7. The demo calls the model in-process |
| Database | Not started | — | Not needed for the demo |
| Frontend UI/UX (full system) | Not started | — | Synopsis specifies React; open decision 2 |
| Privacy measures (demo) | Partial | `.streamlit/config.toml`, `app/streamlit_app.py` | Binds to localhost, usage statistics off, entered text kept in session memory only. No server-side privacy design yet |
| Anonymous session handling | Unverified | HTML prototype (not in repository) | |
| Human review mechanism | Unverified | HTML prototype (not in repository) | |

## Process

| Module | Status | Evidence | Notes |
|---|---|---|---|
| Testing | Done (current scope) | `tests/` | 85 tests: data loader 17, preprocess 6, baseline 22, explanation 21, analyses 8, app smoke 11. All pass in the pinned environment |
| Experiment log | Done | `docs/experiment-log.md` | EXP-001, EXP-002, EXP-020, EXP-021, EXP-120 |
| Research evidence collection | Partial | `evidence/data/`, `evidence/experiments/`, `evidence/errors/` | Data audit, baseline results, error analysis, artefact check |
| Demo readiness | Done | `docs/DEMO_GUIDE.md`, `docs/demo/demo_examples.json` | Five illustrative examples, including a failure case |

---

## Known documentation conflicts

Recorded rather than silently resolved.

1. **Frontend framework.** The synopsis specifies React. The working demo is a local Streamlit app, chosen for the guide demo; the full-system frontend is still open decision 2.
2. **Database.** The synopsis specifies PostgreSQL. No database exists, and the demo does not need one. Open decision 3.
3. **Explainability method.** The synopsis places SHAP and LIME in Semester 8. The demo uses an exact coefficient decomposition, which is appropriate for a linear model. Whether SHAP/LIME are still required needs the guide's agreement.
4. **Second review status claims.** The Review 2 presentation asserted work that was not substantiated at the time. Treated as `Unverified`.
5. **HTML prototype.** `docs/architecture.md` describes a rule-based single-file HTML prototype, but no such file is in this repository. Its rows above are `Unverified` until it is added or retired.
