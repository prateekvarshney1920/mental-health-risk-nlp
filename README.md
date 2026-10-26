# Mental Health Risk NLP

**Mental Health Sentiment Analysis and Early Risk Prediction Using Explainable NLP**

B.Tech Major Project · Department of Computer Science & Engineering · ABES Engineering College, Ghaziabad · Session 2026-27

> **Status: Phase 0 — project foundation.** This repository currently contains documentation and project structure only. No dataset, no trained model, no evaluation results. See [Current Implementation Status](#5-current-implementation-status).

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
- Saved baseline model (`models/baseline_linear_svc.joblib`) and evaluation evidence (`evidence/experiments/`)
- Per-prediction explanation by exact linear decomposition (`src/explain.py`)
- Local Streamlit demo dashboard (`app/streamlit_app.py`, `docs/DEMO_GUIDE.md`)
- Depression ↔ Suicidal error analysis (`docs/ERROR_ANALYSIS.md`) and Anxiety translation-artefact check (`docs/ANXIETY_ARTIFACT_INVESTIGATION.md`)
- Automated tests (`tests/`)

See `docs/implementation-status.md` for the per-module status table.

### Verified baseline result

TF-IDF + LinearSVC, retrained on train+val, evaluated once on the 4,893-row held-out test split: accuracy 79.81%, macro-F1 78.54%, weighted-F1 79.62% (`evidence/experiments/baseline_results.json`, run EXP-021 in `docs/experiment-log.md`). LinearSVC was selected over Logistic Regression by a validation macro-F1 margin of only 0.0006. The four labels (Anxiety, Depression, Normal, Suicidal) are dataset categories, not clinical diagnoses or risk levels.

### Not yet implemented

SHAP · LIME · Random Forest · BERT fine-tuning · risk banding on model output · temporal analysis on real data · backend API · database

### Explicitly future work

RoBERTa and MentalBERT comparison · code-mixed Hindi–English handling · multi-axis distress profiling · global attribution bias audit · counsellor review workflow

## 6. Planned Technology Stack

Everything in this table is **planned** unless the status column says otherwise. The stack is introduced phase by phase rather than installed up front.

| Area | Technology | Status | Introduced in |
|---|---|---|---|
| Language | Python 3.12 | In use | Phase 0 |
| Data handling | pandas, NumPy 2.x | In use | Phase 1 |
| Classical ML | scikit-learn 1.9.1 | In use (TF-IDF, Logistic Regression, LinearSVC) | Phase 2 |
| Plotting | matplotlib | In use (confusion matrices) | Phase 2 |
| NLP preprocessing | NLTK | Installed, not used (preprocessing is NFKC + whitespace only) | Phase 1 |
| Notebooks | JupyterLab | Installed, not used | Phase 1 |
| Deep learning | PyTorch | Planned | Phase 3 |
| Transformers | Hugging Face Transformers | Planned | Phase 3 |
| Explainability | Linear coefficient decomposition (`src/explain.py`) | In use | Demo |
| Explainability | SHAP, LIME | Planned, optional | Phase 5 |
| Backend | FastAPI | Planned | Phase 7 |
| Database | SQLite or PostgreSQL — decision pending | Planned | Phase 7 |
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
├── app/streamlit_app.py          Local demo dashboard
├── docs/
│   ├── implementation-status.md  Module-by-module status table
│   ├── experiment-log.md         Every experiment run (EXP-001, EXP-020, EXP-021)
│   ├── DEMO_GUIDE.md             How to run and present the demo
│   ├── demo/                     Illustrative demo examples
│   └── …                         Dataset card, selection, split and preprocessing decisions
├── data/                         Datasets (gitignored; see data/README.md)
├── src/
│   ├── data_loader.py            Dataset loading, validation, leakage pre-check
│   ├── preprocess.py             Cleaning, deduplication, stratified split
│   ├── baseline.py               TF-IDF baselines, selection, test evaluation
│   ├── explain.py                Per-prediction coefficient explanations
│   └── evidence.py               Reads saved evaluation evidence for display
├── models/                       Saved baseline model and its checksum
├── experiments/                  Experiment configs and validation results
├── tests/                        Automated tests
└── evidence/                     Generated artefacts for the paper
```

## 8. Development Roadmap

| Phase | Scope | Status |
|---|---|---|
| 0 | Project foundation: repository, structure, documentation | Done |
| 1 | Dataset acquisition, documentation, preprocessing, EDA, splits | Done (EDA partial) |
| 2 | TF-IDF baselines: Logistic Regression, SVM, Random Forest | Done for LR and LinearSVC; Random Forest deferred |
| 3 | BERT fine-tuning | Planned |
| 4 | Risk score and banding | Planned |
| 5 | Explainability: SHAP and LIME | Coefficient-based per-prediction explanation done; SHAP/LIME planned |
| 6 | Temporal analysis | Planned |
| 7 | Backend API | Planned |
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

Install dependencies and verify.

```bash
pip install --upgrade pip
pip install -r requirements.txt      # or requirements.lock.txt for the exact verified environment (macOS arm64)

python --version                     # expect 3.12
python -m pytest tests/ -q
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
