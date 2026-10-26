# Implementation Status

Last updated: 26 October 2026 · Phase 2

This file is the single source of truth for what exists. It is updated as part of the commit that changes a module's status — never in advance of it.

**Status values:** `Done` · `Partial` · `In progress` · `Not started` · `Future` · `Unverified`

A module is `Done` only when evidence exists in the repository. A plan, a slide or an intention is not evidence.

---

## Foundation

| Module | Status | Evidence | Notes |
|---|---|---|---|
| Repository and structure | Done | This repository | Phase 0 |
| README and documentation | Done | `README.md`, `docs/` | Phase 0 |
| Dependency specification | Done | `requirements.txt`, `requirements.lock.txt` | scikit-learn pinned to 1.9.1 (version that saved the model), NumPy 2.x; exact environment in the lock file |
| Licence | Not started | — | Deliberately deferred; see `project-overview.md`, open decision 1 |

## Research design

| Module | Status | Evidence | Notes |
|---|---|---|---|
| Literature survey | Done | Synopsis §1.2, seven studies | Each entry to be re-verified against the source paper before citation |
| Research gap analysis (G1–G4) | Done | Synopsis §1.2 | Explanation, graded risk, temporal view, deployment |
| System architecture design | Done | `docs/architecture.md` | Design only |
| Risk band specification | Done | Synopsis Table 1.4 | Design parameters, not validated |
| Ethics and scope boundary | Done | `README.md` §10 | |

## Data

| Module | Status | Evidence | Notes |
|---|---|---|---|
| Dataset selection and provenance | Done | `docs/DATASET_SELECTION.md`, `docs/DATASET_CARD.md` | Primary candidate accepted; audit completed |
| Dataset acquisition | Done | `data/raw/` CSV files present | All 3 CSV files present and hashes verified |
| Dataset documentation / licensing | Partial | `docs/DATASET_CARD.md`, `docs/DATA_DICTIONARY.md` | Provider facts and limitations documented; licences of the three upstream sources are **not verified** |
| Data dictionary | Done | `docs/DATA_DICTIONARY.md` | Verified against actual raw columns |
| Data validation layer | Done | `src/data_loader.py`, `tests/test_data_loader.py` | 17/17 tests pass; integrity and leakage pre-check verified |
| Leakage pre-check | Done | `src/data_loader.py`, `evidence/data/validation_report.json` | 50.0% exact overlap in provider test set discovered and documented |
| Preprocessing & conflict removal | Done | `src/preprocess.py`, `docs/PREPROCESSING_DECISIONS.md` | 10 conflicting groups (24 rows) excluded; 654 duplicate rows removed |
| Exploratory data analysis | Partial | `evidence/data/validation_report.json` | Row counts, class distributions, length percentiles verified |
| Class distribution analysis | Done | `evidence/data/preprocessing_report.json` | Imbalance ratio (3.34:1) documented before and after cleaning |
| Train / validation / test split | Done | `src/preprocess.py`, `docs/DATA_SPLIT_METHODOLOGY.md` | Stratified 80/10/10 split (39,148 / 4,893 / 4,893) with 0% overlap |

## Models

| Module | Status | Evidence | Notes |
|---|---|---|---|
| TF-IDF features | Done | `src/baseline.py`, `models/baseline_linear_svc.joblib` | Fit strictly on train (or train+val for final test retrain); n-grams (1,2), max_features=100k |
| Logistic Regression | Done | `src/baseline.py`, `evidence/experiments/baseline_results.json` | L-BFGS, C=1.0, validation macro-F1: 0.7712 |
| SVM (LinearSVC) | Done | `src/baseline.py`, `models/baseline_linear_svc.joblib` | Selected baseline; validation macro-F1: 0.7717; test macro-F1: 0.7854 |
| Random Forest | Future | — | Optional tree-based baseline; deferred in favor of Transformer exploration |
| BERT fine-tuning | Not started | — | Phase 3. `bert-base-uncased` proposed |
| RoBERTa | Future | — | Semester 8 in the synopsis; lowest priority |
| MentalBERT | Future | — | Semester 8; domain-specific transformer benchmark |
| Model training runs | Done | `evidence/experiments/baseline_results.json` | Baseline LR & LinearSVC trained deterministically (seed=42) |
| Model validation | Done | `evidence/experiments/baseline_results.json` | Evaluated on 4,893 val records; model selection completed |
| Model testing | Done | `evidence/experiments/baseline_results.json` | Single un-peeked test on 4,893 held-out test records |

## Evaluation

| Module | Status | Evidence | Notes |
|---|---|---|---|
| Accuracy | Done | `evidence/experiments/baseline_results.json` | Baseline test accuracy: 79.81% (val: 78.72% SVM, 79.07% LR) |
| Precision | Done | `evidence/experiments/baseline_results.json` | Baseline test macro precision: 79.39% |
| Recall | Done | `evidence/experiments/baseline_results.json` | Baseline test macro recall: 77.87% |
| F1 (macro and weighted) | Done | `evidence/experiments/baseline_results.json` | Baseline test macro-F1: 78.54%; weighted-F1: 79.62% |
| Confusion matrices | Done | `evidence/experiments/*.png`, `*.csv` | Val & test confusion matrices exported to CSV and PNG |
| Model comparison | Done | `evidence/experiments/baseline_results.json` | LR vs LinearSVC compared under identical TF-IDF representations |
| Error analysis | Partial | `evidence/experiments/test_confusion_matrix.csv` | Dominant error is Depression <-> Suicidal overlap; formal qualitative audit in Phase 10 |

## Risk layer

| Module | Status | Evidence | Notes |
|---|---|---|---|
| Risk score generation | Partial | Prototype only | Lexicon-derived score in the HTML prototype; no model-derived score |
| Low / Moderate / High banding | Partial | Prototype only | Band logic implemented in the interface; thresholds never validated on data |
| Confidence | Partial | Prototype only | Heuristic in the prototype; no model confidence |
| Borderline handling | Partial | Prototype only | Implemented in the interface as specified |
| Abstention | Partial | Prototype only | Implemented in the interface; abstention rate must be reported if retained |
| Crisis / resource rule | Partial | Prototype only | Regex layer present; helpline numbers not yet verified against official sources |

## Explainability

| Module | Status | Evidence | Notes |
|---|---|---|---|
| SHAP | Not started | — | Phase 5. The `shap` library has never been run in this project |
| LIME | Not started | — | Phase 5. The `lime` library has never been run in this project |
| Explanation interface | Partial | Prototype only | **Token highlighting in the prototype is lexicon-derived. It is not SHAP and not LIME, and must never be labelled as either** |

## Temporal analysis

| Module | Status | Evidence | Notes |
|---|---|---|---|
| Sequential storage | Partial | Prototype only | Browser localStorage; no server, no database |
| EWMA smoothing | Partial | Prototype only | Implemented; smoothing parameter chosen by hand, not justified |
| Change detection | Partial | Prototype only | Implemented; never tested against known change points |
| Trend visualisation | Partial | Prototype only | Renders from locally stored demo entries |

## System

| Module | Status | Evidence | Notes |
|---|---|---|---|
| Backend API | Not started | — | Phase 7. The contract is documented in the prototype; no server code exists |
| Database | Not started | — | Phase 7 |
| Dashboard | Partial | HTML prototype | Four views, functional, **rule-based stub scoring** |
| Frontend UI/UX | Partial | HTML prototype | Single-file HTML/CSS/JS. Note: the synopsis specifies React; no React code exists |
| Anonymous session handling | Partial | Prototype only | Client-generated id, not hashed, no server |
| Privacy measures | Not started | — | Phase 7 |
| Human review mechanism | Partial | Prototype only | Agree/disagree control over hard-coded demo rows |

## Process

| Module | Status | Evidence | Notes |
|---|---|---|---|
| Testing | Partial | `tests/` (45 tests: 17 loader, 6 preprocess, 22 baseline) | All pass in the pinned environment; no app tests yet |
| Experiment log | Done | `docs/experiment-log.md` | EXP-001, EXP-020, EXP-021 recorded |
| Research evidence collection | Partial | `evidence/data/`, `evidence/experiments/` | Data audit and Phase 2 baseline evidence |

---

## Known documentation conflicts

Recorded rather than silently resolved.

1. **Frontend framework.** The synopsis specifies React; the only working prototype is plain HTML. Unresolved — open decision 2.
2. **Database.** The synopsis specifies PostgreSQL; the prototype uses browser storage. Unresolved — open decision 3.
3. **Explainability timing.** The synopsis places SHAP and LIME in Semester 8. Since explainability is in the project title and is objective 3, bringing it forward is proposed. Needs the guide's agreement.
4. **Second review status claims.** The Review 2 presentation asserts that preprocessing is coded, a normaliser is drafted and baseline training is in progress. None of these is substantiated by any artefact. Treated as `Unverified` and excluded from this table until confirmed.
