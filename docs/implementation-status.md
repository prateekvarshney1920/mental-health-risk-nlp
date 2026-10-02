# Implementation Status

Last updated: 2 October 2026 · Phase 1A

This file is the single source of truth for what exists. It is updated as part of the commit that changes a module's status — never in advance of it.

**Status values:** `Done` · `Partial` · `In progress` · `Not started` · `Future` · `Unverified`

A module is `Done` only when evidence exists in the repository. A plan, a slide or an intention is not evidence.

---

## Foundation

| Module | Status | Evidence | Notes |
|---|---|---|---|
| Repository and structure | Done | This repository | Phase 0 |
| README and documentation | Done | `README.md`, `docs/` | Phase 0 |
| Dependency specification | Done | `requirements.txt` | Phases 0–2 only; ML and web deps added later |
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
| Dataset selection and provenance | Done | `docs/DATASET_SELECTION.md`, `docs/DATASET_CARD.md` | Primary candidate accepted conditionally; three verification conditions open |
| Dataset acquisition | **Blocked** | `src/download_dataset.py` | Script written and reviewed, never executed. `huggingface.co` unreachable from the Phase 1A environment |
| Dataset documentation / licensing | Partial | `docs/DATASET_CARD.md` | Provider-stated facts recorded. Upstream licences not verified; actual file counts not verified |
| Data dictionary | Partial | `docs/DATA_DICTIONARY.md` | Provisional, compiled from the dataset page. Not checked against real files |
| Data validation layer | Done | `src/data_loader.py`, `tests/test_data_loader.py` | 13 fixture tests pass; 4 real-data tests skipped pending download |
| Leakage pre-check | Done (code) | `src/data_loader.py` | Exact-match only, by design. Never run on real data |
| Preprocessing | Not started | — | Phase 1. Specified in the synopsis; no code written |
| Exploratory data analysis | Not started | — | Phase 1 |
| Class distribution analysis | Not started | — | Phase 1 |
| Train / validation / test split | Not started | — | Phase 1. Note: the synopsis specifies a shared split but no validation split; a three-way split is planned |

## Models

| Module | Status | Evidence | Notes |
|---|---|---|---|
| TF-IDF features | Not started | — | Phase 2. Must be fit on train only |
| Logistic Regression | Not started | — | Phase 2 |
| SVM | Not started | — | Phase 2 |
| Random Forest | Not started | — | Phase 2 |
| BERT fine-tuning | Not started | — | Phase 3. Checkpoint not yet specified in any project document; `bert-base-uncased` proposed |
| RoBERTa | Future | — | Semester 8 in the synopsis; lowest priority |
| MentalBERT | Future | — | Semester 8; cheap to add once Phase 3 is complete |
| Model training runs | Not started | — | No training has been performed |
| Model validation | Not started | — | |
| Model testing | Not started | — | Test split to be used exactly once |

## Evaluation

| Module | Status | Evidence | Notes |
|---|---|---|---|
| Accuracy | Not started | — | No value exists |
| Precision | Not started | — | No value exists |
| Recall | Not started | — | No value exists |
| F1 (macro and weighted) | Not started | — | No value exists |
| Confusion matrices | Not started | — | No value exists |
| Model comparison | Not started | — | Requires all four models on one split |
| Error analysis | Not started | — | Phase 10 |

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
| Testing | Not started | — | Test plan exists in the implementation plan |
| Experiment log | Done (format) | `docs/experiment-log.md` | Format defined; no experiments recorded |
| Research evidence collection | Not started | — | `evidence/` is empty by design |

---

## Known documentation conflicts

Recorded rather than silently resolved.

1. **Frontend framework.** The synopsis specifies React; the only working prototype is plain HTML. Unresolved — open decision 2.
2. **Database.** The synopsis specifies PostgreSQL; the prototype uses browser storage. Unresolved — open decision 3.
3. **Explainability timing.** The synopsis places SHAP and LIME in Semester 8. Since explainability is in the project title and is objective 3, bringing it forward is proposed. Needs the guide's agreement.
4. **Second review status claims.** The Review 2 presentation asserts that preprocessing is coded, a normaliser is drafted and baseline training is in progress. None of these is substantiated by any artefact. Treated as `Unverified` and excluded from this table until confirmed.
