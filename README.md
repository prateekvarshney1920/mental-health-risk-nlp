# Mental Health Risk NLP

**Mental Health Sentiment Analysis and Early Risk Prediction Using Explainable NLP**

B.Tech Major Project · Department of Computer Science & Engineering · ABES Engineering College, Ghaziabad · Session 2026-27

> **Status: Phases 2, 4 (experimental), 5 and 6 (experimental) done for the baseline.** Data pipeline, three TF-IDF baselines, a saved LinearSVC model, an experimental calibrated Low / Moderate / High risk indicator, coefficient / LIME / SHAP explanations with a faithfulness evaluation, an experimental session trend view, and a local Streamlit demo. BERT-base is fine-tuned on Colab (EXP-040): test macro-F1 0.863 against 0.785 for the TF-IDF SVM, a significant gain (McNemar p = 2e-35). The backend is not built. See [Current Implementation Status](#5-current-implementation-status).

---

## 1. Project Overview

This project aims to develop an AI-assisted screening and awareness prototype that reads voluntarily written text and produces three things: a graded mental health risk indicator, a word-level explanation of how that indicator was reached, and a view of how the indicator moves across successive entries.

The project is a research and application project carried out over two semesters. Semester 7 covers the literature survey, dataset work, baseline models and transformer fine-tuning. Semester 8 covers explainability integration, temporal monitoring, the dashboard and evaluation.

**This system is not a diagnostic tool.** See [Ethical and Safety Boundary](#10-ethical-and-safety-boundary).

## 2. Problem Statement

Stress, anxiety and depression have risen among students and young working professionals, while help-seeking remains low because of stigma, cost and a shortage of counsellors. At the same time, a large part of everyday emotional expression has moved into written text — posts, anonymous forums, digital journals and chat messages.

Traditional sentiment analysis is not sufficient for this setting. It was developed for product reviews, where positive, negative or neutral is enough. In mental health text, a sentence such as "I am fine, everyone should just stop asking" reads as neutral while actually being concerning. Sarcasm and code-mixed Hindi–English text reduce accuracy further. A polarity label also conveys neither how serious a situation is nor whether it is getting worse.

What is needed is a graded early risk indicator rather than simple polarity detection, accompanied by an explanation a human can inspect and overrule.

## 3. Research Objectives

The approved scope consists of four objectives.

| # | Objective | Expected outcome |
|---|---|---|
| 1 | Develop a BERT-based sentiment analysis model for mental-health-related text | Contextual sentiment classification, compared against lexicon and TF-IDF baselines |
| 2 | Predict early mental health risk and classify it as Low, Moderate or High | A risk score with three-level classification and a confidence value |
| 3 | Integrate explainable AI using SHAP and LIME | Keyword importance and an explanation for every prediction |
| 4 | Develop a web-based prototype dashboard and evaluate it using standard metrics | A working prototype and an evaluation report with comparative results |

## 4. Proposed System

A six-stage pipeline. Each stage has a fixed input and output so that the two team members can work on different stages and test them independently.

1. **Data collection** — publicly available datasets only, with licences recorded and identifiers stripped. No data collected from individuals.
2. **Preprocessing** — cleaning, normalisation, tokenisation, lemmatisation, emoji conversion. Pronouns and negation words are retained because they carry emotional meaning. Stopwords are removed only on the baseline branch.
3. **Model development** — TF-IDF baselines (Logistic Regression, SVM, Random Forest), then a fine-tuned BERT model on the same split.
4. **Risk prediction** — model output mapped to a score in [0,1], then to Low / Moderate / High. Near-boundary predictions are flagged borderline rather than forced into a class, and confidence is always displayed.
5. **Explainable AI** — SHAP and LIME attribution behind every prediction.
6. **Web dashboard** — text entry, risk result, explanation panel and a trend view across entries in the same session.

Full detail in [`docs/architecture.md`](docs/architecture.md).

## 5. Current Implementation Status

This section is the authoritative statement of what exists. It is deliberately conservative.

### Currently implemented

- Architecture design (`docs/architecture.md`) and scope and ethics boundary. The literature survey, gap analysis (G1–G4) and risk band specification are in the project synopsis, which is not in this repository
- Dataset acquisition and validation layer with leakage pre-check (`src/data_loader.py`)
- Cleaning, duplicate and conflicting-label handling, stratified 80/10/10 split with zero cross-split text overlap (`src/preprocess.py`)
- TF-IDF + Logistic Regression and TF-IDF + LinearSVC baselines, selection on validation macro-F1, single held-out test evaluation (`src/baseline.py`)
- Lexicon baselines: VADER sentiment and a mental-health keyword lexicon (`src/lexicon_baseline.py`, EXP-024)
- Local backend API (FastAPI) with score-only, hashed-token session storage (`src/api.py`, `src/session_store.py`, `docs/API.md`)
- TF-IDF + Random Forest baseline, compared on validation only so the test split stays single-use (`src/random_forest.py`, EXP-022)
- Saved baseline model (`models/baseline_linear_svc.joblib`) and evaluation evidence (`evidence/experiments/`)
- Per-prediction explanation by exact linear decomposition (`src/explain.py`)
- Experimental risk layer: calibrated probabilities, risk score in [0, 1], Low / Moderate / High with borderline flag, band confidence, abstention, and an independent crisis-language rule (`src/risk.py`, `docs/RISK_LAYER.md`, EXP-060/061). Not clinically validated
- Experimental session trend: EWMA smoothing and rise/fall detection over a dashboard session's entries, settings chosen by simulation (`src/temporal.py`, `docs/TEMPORAL_ANALYSIS.md`, EXP-100). Tuned on synthetic sessions; no real per-person data
- LIME and SHAP explanations (`src/xai.py`) and their evaluation against the exact decomposition: deletion faithfulness, agreement, additivity (`src/xai_evaluation.py`, `docs/EXPLAINABILITY.md`, EXP-080)
- Local Streamlit demo dashboard (`app/streamlit_app.py`, `docs/DEMO_GUIDE.md`)
- Fine-tuned BERT served as an **optional** second model in the API and dashboard: temperature-calibrated risk layer (EXP-062), LIME and SHAP explanations, chosen per request (`src/bert_service.py`). Everything still runs without it
- Verified support resource: Tele-MANAS (Govt. of India), checked on the official site with source and date (`VERIFIED_RESOURCES` in `src/risk.py`)
- One-command setup (`scripts/setup.sh`, `Makefile`)
- Depression ↔ Suicidal error analysis (`docs/ERROR_ANALYSIS.md`) and Anxiety translation-artefact check (`docs/ANXIETY_ARTIFACT_INVESTIGATION.md`)
- Automated tests (`tests/`)

See `docs/implementation-status.md` for the per-module status table.

### Verified baseline result

TF-IDF + LinearSVC, retrained on train+val, evaluated once on the 4,893-row held-out test split: accuracy 79.81%, macro-F1 78.54%, weighted-F1 79.62% (`evidence/experiments/baseline_results.json`, run EXP-021 in `docs/experiment-log.md`). LinearSVC was selected over Logistic Regression by a validation macro-F1 margin of only 0.0006; Random Forest, added later, reached only 0.6133 validation macro-F1 (EXP-022). The four labels (Anxiety, Depression, Normal, Suicidal) are dataset categories, not clinical diagnoses or risk levels.

### Verified transformer result

BERT-base (bert-base-uncased, max 256 tokens), fine-tuned on Google Colab on the same fingerprinted splits and evaluated once on the same test split: accuracy 86.74%, macro-F1 86.27% (95% bootstrap interval 85.29–87.22%), weighted-F1 86.76% (`evidence/experiments/bert_bert-base-uncased_results.json`, EXP-040). Against the SVM on the same rows: +7.7 macro-F1 points (paired interval +6.4 to +9.0; exact McNemar p = 2×10⁻³⁵), with Suicidal posts mistaken for Depression falling from 270 to 169 (`evidence/experiments/bert_vs_svm.json`). The training run stopped during its third epoch when the Colab runtime ended; the best checkpoint saved so far (most likely epoch 2) is the one evaluated, so a complete run may score slightly differently.

With the same risk-layer settings, BERT's temperature-scaled probabilities agree with the label-implied band on 88.0% of test texts (SVM 81.5%) and band 81.6% of Suicidal-labelled texts High (SVM 63.6%); see EXP-062 (`evidence/risk/bert_risk_evaluation.json`).

### Not yet implemented

a complete 3-epoch BERT run (EXP-040 stopped during epoch 3) · faithfulness evaluation of LIME/SHAP on BERT (EXP-080 covers the SVM only) · temporal analysis on real per-person data · production deployment of the API (authentication, rate limits) · review of the helpline list by the project guide before each demo

### Explicitly future work

RoBERTa and MentalBERT comparison · code-mixed Hindi–English handling · multi-axis distress profiling · global attribution bias audit · counsellor review workflow

## 6. Planned Technology Stack

Everything in this table is **planned** unless the status column says otherwise. The stack is introduced phase by phase rather than installed up front.

| Area | Technology | Status | Introduced in |
|---|---|---|---|
| Language | Python 3.12 | In use | Phase 0 |
| Data handling | pandas, NumPy 2.x | In use | Phase 1 |
| Classical ML | scikit-learn 1.9.1 | In use (TF-IDF, Logistic Regression, LinearSVC, Random Forest) | Phase 2 |
| Plotting | matplotlib | In use (confusion matrices) | Phase 2 |
| NLP preprocessing | NLTK | Installed, not used (preprocessing is NFKC + whitespace only) | Phase 1 |
| Notebooks | JupyterLab | Installed, not used | Phase 1 |
| Deep learning | PyTorch 2.x | In use (separate environment, `requirements-bert.txt`) | Phase 3 |
| Transformers | Hugging Face Transformers 4.x | In use (pipeline ready; full training on Colab) | Phase 3 |
| Explainability | Linear coefficient decomposition (`src/explain.py`) | In use | Demo |
| Explainability | SHAP 0.54, LIME 0.2 (`src/xai.py`) | In use | Phase 5 |
| Backend | FastAPI 0.165, uvicorn (`src/api.py`) | In use (local) | Phase 7 |
| Database | SQLite for score-only sessions (`src/session_store.py`); PostgreSQL decision pending | In use (prototype) | Phase 7 |
| Demo dashboard | Streamlit (local only) | In use | Demo |
| Frontend | Plain HTML/CSS/JS or React — decision pending | Planned | Phase 8 |
| Tooling | Git, GitHub, VS Code | In use | Phase 0 |

Two stack decisions are open and need the project guide's confirmation: whether React is a requirement for the dashboard, and whether PostgreSQL is a requirement for storage. The lighter options are preferred on grounds of scope.

## 7. Project Structure

```
mental-health-risk-nlp/
├── README.md
├── requirements.txt              Pinned dependencies (scikit-learn 1.9.1, NumPy 2.x)
├── requirements.lock.txt         Exact verified environment
├── requirements-bert.txt         Separate environment for training BERT (torch, transformers)
├── requirements-bert-extra.txt   Optional extra: serve the trained BERT in this environment
├── scripts/setup.sh, Makefile    One-command setup and run shortcuts
├── notebooks/                    bert_finetune_colab.ipynb
├── app/streamlit_app.py          Local demo dashboard
├── docs/
│   ├── implementation-status.md  Module-by-module status table
│   ├── experiment-log.md         Every experiment run (EXP-001 … EXP-120)
│   ├── EXPLAINABILITY.md         LIME / SHAP / coefficient comparison
│   ├── RISK_LAYER.md             Experimental risk layer design and evaluation
│   ├── TEMPORAL_ANALYSIS.md      Experimental session trend
│   ├── DEMO_GUIDE.md             How to run and present the demo
│   ├── demo/                     Illustrative demo examples
│   └── …                         Dataset card, selection, split and preprocessing decisions
├── data/                         Datasets (gitignored; see data/README.md)
├── src/
│   ├── data_loader.py            Dataset loading, validation, leakage pre-check
│   ├── preprocess.py             Cleaning, deduplication, stratified split
│   ├── baseline.py               TF-IDF baselines, selection, test evaluation
│   ├── bert_train.py             BERT fine-tuning (Phase 3; GPU)
│   ├── bert_model.py             Inference wrapper for a fine-tuned checkpoint
│   ├── bert_service.py           Optional BERT for the API/dashboard: availability, lazy load, temperature
│   ├── bert_risk_evaluation.py   Risk layer on BERT, test evaluation (EXP-062)
│   ├── compare_bert_svm.py       BERT vs SVM: McNemar, paired bootstrap, temperature (EXP-040)
│   ├── api.py, api_client.py     Backend API and the dashboard's client for it
│   ├── session_store.py          Score-only session storage under hashed tokens
│   ├── random_forest.py          Random Forest baseline (validation only)
│   ├── explain.py                Per-prediction coefficient explanations
│   ├── risk.py                   Experimental risk layer and calibrator fit (EXP-060)
│   ├── risk_evaluation.py        Risk layer test evaluation (EXP-061)
│   ├── temporal.py               Session trend: EWMA and change detection
│   ├── temporal_simulation.py    Trend settings by simulation (EXP-100)
│   ├── xai.py                    LIME and SHAP explanations, faithfulness helpers
│   ├── xai_evaluation.py         Coefficient vs LIME vs SHAP evaluation (EXP-080)
│   └── evidence.py               Reads saved evaluation evidence for display
├── models/                       Saved baseline model, risk calibrator and checksums
├── experiments/                  Experiment configs and validation results
├── tests/                        Automated tests
└── evidence/                     Generated artefacts for the paper
```

## 8. Development Roadmap

| Phase | Scope | Status |
|---|---|---|
| 0 | Project foundation: repository, structure, documentation | Done |
| 1 | Dataset acquisition, documentation, preprocessing, EDA, splits | Done (EDA partial) |
| 2 | TF-IDF baselines: Logistic Regression, SVM, Random Forest | Done |
| 3 | BERT fine-tuning | Done (EXP-040; interrupted run, best checkpoint evaluated) |
| 4 | Risk score and banding | Done, experimental (calibration, bands, borderline, abstention, crisis rule); helpline resources pending verification |
| 5 | Explainability: SHAP and LIME | Done for the baseline (coefficient, LIME, SHAP, evaluated in EXP-080); transformer explanations follow Phase 3 |
| 6 | Temporal analysis | Done, experimental (in-session trend; tuned on synthetic sessions; no persistence) |
| 7 | Backend API | Done (local FastAPI service with score-only session storage) |
| 8 | Dashboard | Local Streamlit demo done; full dashboard planned |
| 9 | Integration | Planned |
| 10 | Evaluation and error analysis | Baseline evaluation and error analysis done |
| 11 | Documentation and research evidence | Planned |

## 9. Research Scope

The project performs AI-assisted early risk assessment only. It works on English and lightly code-mixed Hindi–English text. It uses publicly available datasets and collects no data from human subjects.

Restricted datasets requiring a signed data use agreement are documented in `data/README.md` but are not redistributed through this repository under any circumstances.

## 10. Ethical and Safety Boundary

These constraints hold regardless of how well any model performs.

- This is **not** a medical or diagnostic system.
- It does **not** diagnose mental health disorders.
- It does **not** prescribe or suggest treatment.
- It does **not** replace a qualified mental health professional.
- It is intended for research, prototype and awareness purposes only.
- Human judgement remains the deciding factor. The system surfaces information; a person decides.
- Where elevated risk is indicated, the system presents professional helpline resources rather than taking any automated action.
- No human-subject data is collected, and none will be introduced without appropriate institutional approval.
- Crisis resource information must be verified against official sources before it is displayed anywhere.

If you are reading this and need support, please contact a qualified professional or a recognised helpline in your region.

## 11. Reproducibility

Requires **Python 3.12**. The saved model needs scikit-learn **1.9.1** and NumPy **2.x**, which `requirements.txt` pins.

```bash
git clone https://github.com/prateekvarshney1920/mental-health-risk-nlp.git
cd mental-health-risk-nlp
```

Create and activate a virtual environment. If the project sits in a cloud-synced folder (iCloud Desktop & Documents, OneDrive), create the environment outside that folder.

```bash
# Windows (PowerShell)
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1

# Linux / macOS
python3.12 -m venv .venv
source .venv/bin/activate
```

**Quick start (macOS / Linux):** one command creates the environment, installs everything and runs the tests.

```bash
scripts/setup.sh                       # add --with-bert for the optional BERT extra, --venv PATH to place the env elsewhere
```

Add `--accept-license` only if you accept the dataset's licence terms (`docs/DATASET_SELECTION.md` §15); it then downloads the data and rebuilds the fingerprinted splits. Without the data, data-dependent tests skip and the app still runs from the committed model and evidence. Afterwards `make app`, `make api`, `make app-api` and `make test` start each part (`VENV=...` if the env is not `.venv`).

Or step by step: install dependencies and verify.

```bash
pip install --upgrade pip
pip install -r requirements.txt      # or requirements.lock.txt for the exact verified environment (macOS arm64)

python --version                     # expect 3.12
python -m pytest tests/ -q
```

### Fine-tune BERT (Phase 3)

Use a GPU. The simplest path is `notebooks/bert_finetune_colab.ipynb` on Google Colab: it rebuilds the splits, checks them against the recorded fingerprints, runs a smoke test, then the full run (EXP-040), and downloads the results. Locally, use a separate environment:

```bash
python3.12 -m venv .venv-bert && source .venv-bert/bin/activate
pip install -r requirements-bert.txt
python src/bert_train.py --model-name prajjwal1/bert-tiny --limit 400 --epochs 1   # smoke test
python -m pytest tests/test_bert.py -q
```

### Optional: serve BERT in the API and dashboard

BERT is an optional extra. Without it, everything runs on the TF-IDF + LinearSVC model and BERT is simply not offered. To enable it:

```bash
pip install -r requirements.txt -r requirements-bert-extra.txt    # same environment; or scripts/setup.sh --with-bert
```

Then put the EXP-040 checkpoint (about 440 MB, not in Git) in `models/bert/bert-base-uncased/checkpoint/`: see `models/README.md`, "Optional BERT checkpoint". The dashboard then shows a **Model** selector, and API requests accept `"model": "bert"`. BERT loads on first use (about 10 s) and runs on an Apple-silicon GPU, CUDA or CPU. It has no exact coefficient explanation, so only LIME and SHAP explain it.

### Run the backend API

```bash
uvicorn src.api:app --host 127.0.0.1 --port 8000
```

Interactive documentation at http://127.0.0.1:8000/docs; see `docs/API.md`. To run the dashboard on top of the API, so that it only displays and never scores:

```bash
MHRNLP_API_URL=http://127.0.0.1:8000 streamlit run app/streamlit_app.py
```

### Run the demo dashboard

```bash
streamlit run app/streamlit_app.py
```

The app runs locally on http://localhost:8501. See `docs/DEMO_GUIDE.md` for the demo flow, the five illustrative examples and troubleshooting.

Reproducibility commitments for later phases: a fixed random seed recorded with every experiment, split files committed as data rather than regenerated ad hoc, every figure traceable to the script that produced it, and one row in `docs/experiment-log.md` per training run.

## 12. Contributors

| Name | Roll number | Section |
|---|---|---|
| Prateek Varshney | 2300320100187 | C |
| Aryan | 2300320100051 | C |

Project guide: Ms. Aditi Arora, Department of Computer Science & Engineering.

## 13. Academic Context

Submitted as a B.Tech Major Project to the Department of Computer Science & Engineering, ABES Engineering College, Ghaziabad, affiliated to Dr. A.P.J. Abdul Kalam Technical University. Session 2026-27. Project type: Research + Application.

Licensing is not yet decided — see the note in `docs/project-overview.md`. Until a licence is added, default copyright applies and no reuse permission is granted.
