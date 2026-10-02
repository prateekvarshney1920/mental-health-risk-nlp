# Project Overview

**Mental Health Sentiment Analysis and Early Risk Prediction Using Explainable NLP**

Last updated: 2 October 2026 · Phase 0

---

## Purpose

To build and evaluate a prototype that estimates a graded mental health risk indicator from voluntarily written text, explains each estimate at word level, and tracks how the indicator moves across successive entries — then to present the whole thing in an interface a non-expert can read.

The purpose is research and demonstration. The project does not aim to produce a deployable clinical tool and should not be described as one.

## Research problem

Help-seeking for stress, anxiety and depression is low among students and young working professionals, while emotional expression has largely moved into written text that already exists and costs nothing to analyse.

Polarity-based sentiment analysis does not serve this setting:

- it misses indirect distress, where reassurance and deflection score as neutral;
- it degrades on sarcasm and on code-mixed Hindi–English text;
- a negative label carries no indication of severity;
- a label on a single post carries no indication of direction over time;
- the stronger models that do exist behave as black boxes, which makes them unusable in a domain where a human must take the final decision.

## Objectives

1. Develop a BERT-based sentiment analysis model for mental-health-related text.
2. Predict early mental health risk and classify it as Low, Moderate or High.
3. Integrate explainable AI using SHAP and LIME.
4. Develop a web-based prototype dashboard and evaluate it using standard metrics.

These four are the approved scope. Work that appeared in the second review presentation but is not on this list — code-mixed handling, multi-axis distress profiling, attribution bias auditing, counsellor workflow — is recorded as future work and is not in scope for implementation.

## Proposed pipeline

| Stage | Input | Output |
|---|---|---|
| 1. Data collection | Public dataset sources | Raw corpus with licence record |
| 2. Preprocessing | Raw text | Cleaned, normalised text |
| 3. Model development | Cleaned text + labels | Trained baselines and fine-tuned BERT |
| 4. Risk prediction | Model output | Score in [0,1], band, confidence, borderline flag |
| 5. Explainability | Model + instance | Token attributions and a readable rationale |
| 6. Dashboard | API responses | Entry, result, explanation and trend views |

Preprocessing retains pronouns and negation words, since both carry emotional meaning. Stopword removal is applied only on the baseline branch; the transformer branch keeps full context. All models are evaluated on a single shared split.

## Current implementation status

Summarised here; the authoritative module-level table is in [`implementation-status.md`](implementation-status.md).

**Exists:** literature survey of seven studies, gap analysis G1–G4, architecture design, risk band specification, ethics boundary, a rule-based interface prototype, and this repository foundation.

**Does not exist:** any dataset, any preprocessing code, any trained model, any metric, any confusion matrix, any SHAP or LIME output, any backend, any database.

No performance claim about this project is currently supportable.

## Scope boundaries

- Not a medical or diagnostic system; does not diagnose, does not prescribe, does not replace a professional.
- Publicly available datasets only. No human-subject data collection.
- English and lightly code-mixed Hindi–English text.
- Where elevated risk is indicated, professional helpline resources are presented. No automated action is taken.
- Risk thresholds (0.00–0.33 Low, 0.34–0.66 Moderate, 0.67–1.00 High) are **design parameters** chosen for interpretability. They are not clinically calibrated and must never be described as such.

## Future implementation phases

| Phase | Scope |
|---|---|
| 1 | Dataset acquisition and documentation, preprocessing, EDA, class distribution, splits |
| 2 | TF-IDF baselines: Logistic Regression, SVM, Random Forest |
| 3 | BERT fine-tuning on the same split |
| 4 | Risk score function, banding, confidence, borderline, abstention |
| 5 | SHAP and LIME implementation and analysis |
| 6 | Temporal analysis across successive entries |
| 7 | Backend API |
| 8 | Dashboard against the real model |
| 9 | End-to-end integration |
| 10 | Evaluation, model comparison, error analysis |
| 11 | Documentation and research evidence collection |

## Open decisions

These need the project guide's confirmation and are deliberately left unresolved.

| # | Decision | Options | Current recommendation |
|---|---|---|---|
| 1 | **Repository licence** | MIT / Apache-2.0 / no licence / institution-specified | **Not set.** College or university policy may govern IP in a submitted major project. No licence file has been added; until one is, default copyright applies and no reuse is permitted. Confirm with the guide or the department before adding one. |
| 2 | Frontend framework | React vs plain HTML/CSS/JS | Plain HTML, unless React is a stated requirement |
| 3 | Database | PostgreSQL vs SQLite | SQLite, unless PostgreSQL is a stated requirement |
| 4 | Primary dataset | Open corpus vs restricted corpus under DUA | Open corpus first; restricted corpora only if agreements are granted in time |
