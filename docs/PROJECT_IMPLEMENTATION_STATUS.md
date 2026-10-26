# Project Implementation Status and Remaining Work

**Project:** Mental Health Sentiment Analysis and Early Risk Prediction Using Explainable NLP
**Institution:** ABES Engineering College, Ghaziabad · CSE · **Guide:** Ms. Aditi Arora
**Audit date:** 2026-10-26 · **Workspace audited:** `repo/` (branch `main`, last commit `914480b`, Phase 2 work uncommitted)

> Point-in-time audit snapshot. It is the baseline the follow-up work was planned against and is not updated afterwards; `docs/implementation-status.md` is the live status.

## 1. Objective and overall status

**Near-term goals:** (a) a local dashboard demo that runs the saved model on entered text, shows a prediction with an explanation, and displays the verified evaluation results; (b) a research paper grounded in the actual experiments.

**Overall status:** The data pipeline and the TF-IDF + LinearSVC baseline are **implemented and independently verified**. The **project is not demo-ready**: no UI code exists in this workspace, no per-prediction explanation is implemented, and the Phase 2 work is not committed. The four labels (Anxiety, Depression, Normal, Suicidal) are dataset categories, **not clinical diagnoses or risk levels**.

## 2. Implementation status

| # | Component | Status | Evidence | Remaining |
|---|---|---|---|---|
| 1 | Dataset selection & acquisition | Implemented, verified | `docs/DATASET_SELECTION.md`, `DATASET_CARD.md`, 3 CSVs in `data/raw/` | Licences of the 3 upstream sources are **[NOT VERIFIED]** (`DATASET_CARD.md:44`) |
| 2 | Validation, cleaning, duplicates, conflicts | Implemented, verified | `src/data_loader.py`, `src/preprocess.py`, `evidence/data/*.json`; 24 conflicting rows excluded, 654 duplicates removed | Anxiety machine-translation artefact unresolved (`PREPROCESSING_DECISIONS.md` §5) |
| 3 | Split & leakage checks | Implemented, verified | 39,148 / 4,893 / 4,893; independently re-checked: 0 exact-text overlap in all split pairs | — |
| 4 | Baseline training & selection | Implemented, verified | `src/baseline.py`; selection on validation macro-F1 only; test loaded after selection | SVC beat LR by only **0.0006** val macro-F1, which is effectively a tie |
| 5 | Metrics & confusion matrix | Implemented, verified | `evidence/experiments/baseline_results.json`, test CSVs/PNG; all metrics recomputed from the CM (diff ≤ 1e-16) | Qualitative error analysis not done |
| 6 | Saved model & reproducibility | Implemented, needs housekeeping | Model reproduces the saved test CM exactly; vectorizer IDF matches a train+val fit | Saved with sklearn **1.9.1**, `requirements.txt` pins `~=1.5.0`; model and CSVs are **gitignored** |
| 7 | Explainability | Partially implemented | Only global top-20 coefficients per class stored in `baseline_results.json` (`extract_top_features`) | No per-prediction explanation; SHAP/LIME not installed or run |
| 8 | Interactive UI/dashboard | Pending | No UI code in workspace. The HTML prototype described in `docs/architecture.md` is **not present** here (rule-based stub, no model) | Build a minimal Streamlit app (installed locally: 1.37.1, not in `requirements.txt`) |
| 9 | UI ↔ model integration | Pending | — | Load the joblib pipeline in the app |
| 10 | End-to-end tests & demo readiness | Partially implemented | `pytest tests/`: **45 passed** (17 loader, 6 preprocess, 22 baseline) | No app/inference tests; no demo script |
| 11 | Docs & Git housekeeping | Partially implemented | `docs/experiment-log.md` corrected (EXP-001/020/021) | Phase 2 uncommitted; `docs/implementation-status.md` has stale rows (e.g. Testing "Not started", "no experiments recorded"); CRLF JSON files |
| 12 | Research paper | Pending | Methods/results material exists in docs & evidence | No draft, no reference list in repo (synopsis §1.2 cited but not in repo) |

## 3. Current verified results (test set, TF-IDF + LinearSVC, trained on train+val)

| Test samples | Accuracy | Macro-P | Macro-R | Macro-F1 | Weighted-F1 |
|---:|---:|---:|---:|---:|---:|
| 4,893 | 79.81% | 79.39% | 77.87% | 78.54% | 79.62% |

Per-class F1: Normal 0.918 · Anxiety 0.813 · Depression 0.708 · Suicidal 0.702. The main error is **Depression ↔ Suicidal** confusion (293 and 270 test samples). All values were confirmed against `evidence/experiments/` and by re-running the saved model.

## 4. Minimum guide-demo (shortest path)

One file, `app/streamlit_app.py`, run locally with `streamlit run`. No database, auth, API or deployment.

1. **Text box + "Classify" button** → `model.predict` on the saved pipeline → predicted category, plus LinearSVC decision scores for the four classes, labelled as uncalibrated scores rather than probabilities.
2. **Explanation:** per-input feature contributions = TF-IDF value × class coefficient, top ± terms shown. Exact for a linear model; labelled "model coefficient contributions — not SHAP/LIME".
3. **Results tab:** metrics table and `test_confusion_matrix.png` read from `evidence/experiments/` (never recomputed or hard-coded).
4. **About tab:** dataset, split, model, selection-on-validation, single test evaluation, Anxiety artefact caveat.
5. **Disclaimer** on every view: academic project; not a clinical diagnosis or validated suicide-risk tool; no data stored.

## 5. Prioritised remaining work

| P | Task | Why | Dependency | Done when |
|---|---|---|---|---|
| P0 | Commit Phase 2 code/docs; decide whether model + result CSVs are versioned | Evidence must be traceable to a commit | Decision B3 | `git status` clean; log cites a clean commit |
| P0 | Resolve the sklearn version mismatch (pin 1.9.1 or document) | Model must load warning-free in the demo env | Decision B2 | Model loads with no `InconsistentVersionWarning` |
| P0 | Per-prediction coefficient explanation function in `src/` + tests | Core of "explainable" demo | — | Function returns top terms; contributions sum to decision score (tested) |
| P0 | Streamlit dashboard (§4) + `streamlit` in `requirements.txt` | Guide demo | Two items above | App runs locally; shows prediction, explanation, metrics, CM, disclaimer |
| P0 | Smoke test for app/inference + short demo script | Reliable demo | Dashboard | Test passes; 5 prepared example texts |
| P0 | Paper draft of sections answerable now (§6) | Second deliverable | — | Draft with methods, results, limitations |
| P1 | Update `docs/implementation-status.md` | Single source of truth is stale | — | Rows match this audit |
| P1 | Error analysis (Depression↔Suicidal samples, Anxiety artefact check) | Credible discussion section | — | Documented sample set + findings |
| P1 | Verify upstream licences; build verified reference list | Paper ethics/citation integrity | Source access | Each source & citation checked against original |
| P1 | LIME/SHAP on the baseline (optional for demo) | Title claims explainability | Guide agreement (B4) | Run logged as EXP-08x with evidence |
| P2 | BERT/MentalBERT, risk banding, temporal tracking, backend/DB | Synopsis scope | Must not delay P0 | — |

**Recommended order:** commit + version fix → explanation function → Streamlit app → smoke test/demo script → paper draft → P1 items.

## 6. Research-paper readiness

| Section | Status |
|---|---|
| Problem & motivation | **Draftable now** (README, project-overview) |
| Related work | **Needs research**: seven studies in the synopsis, not in the repo and not re-verified |
| Dataset, source, licensing, limitations | Draftable now; licence of upstream sources **unresolved**, so state it as a limitation |
| Preprocessing & leakage prevention | **Draftable now** (strong evidence, incl. 50% overlap found in the provider test file) |
| Methods & setup | **Draftable now** (config in `experiment_config.json`, EXP-020/021) |
| Results | Draftable now; error analysis needs P1 work |
| Explainability methodology & evidence | **Depends on implementation**: only global coefficients exist today |
| Ethics & limitations | Draftable now (non-clinical labels, Anxiety artefact, single dataset, near-tie model selection) |
| References | **Pending**: none verified in repo |
| Abstract & conclusion | Write last, from verified results only; no clinical or novelty claims |

## 7. Immediate next three actions

1. Decide B2 and B3 (below), then commit the Phase 2 work.
2. Implement and test the per-prediction coefficient explanation function.
3. Build the minimal Streamlit dashboard reading only saved model and evidence files.

**Decisions needed (blockers):**
- **B1** Dataset provenance: upstream source licences unverified. Proceed with caveat or verify first?
- **B2** Pin `scikit-learn==1.9.1`, or retrain under 1.5.x (results would change slightly and need a new log entry)?
- **B3** Commit `models/*.joblib` and evidence CSVs (currently gitignored), or keep them local with recorded hashes?
- **B4** With the guide: is coefficient-based explanation acceptable for the demo, with SHAP/LIME later? Is "risk prediction" framed as category classification only?

## Demo readiness verdict

**Not ready yet.** The model and its results are verified and reproducible, but there is no interface, no per-input explanation, and the work is uncommitted. Following the P0 path in §4 requires no retraining or new data; the only new code is one explanation function and one Streamlit file.
