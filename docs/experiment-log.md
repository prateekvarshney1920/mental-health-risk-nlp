# Experiment Log

Last updated: 2 October 2026 · Phase 0

**No experiments have been run. This file currently defines the recording format only.**

Every training or evaluation run gets one entry, written at the time the run finishes — not reconstructed later. An unrecorded run is a run that cannot go into the paper, because its configuration cannot be stated honestly.

---

## Rules

1. One entry per run. A re-run with any changed setting is a new entry with a new ID.
2. Written when the run completes, not afterwards from memory.
3. Every entry names the commit it was run at. If the working tree was dirty, say so.
4. Numbers are copied from the output file, never retyped from a screen.
5. A failed or abandoned run is still logged. Failures are evidence too, and they are what the paper's limitations section is built from.
6. The test split is used exactly once, at the end. The entry that uses it says so explicitly.

## Entry format

```
### EXP-NNN — <short name>

Date:              YYYY-MM-DD
Experiment ID:     EXP-NNN
Objective:         What question this run answers
Dataset:           Name, version, split files used
Preprocessing:     Which pipeline version, which branch (baseline / transformer)
Model:             Exact model or checkpoint name
Configuration:     All hyperparameters. Seed. Hardware. Runtime.
Result:            Metrics, copied from the output file
Observations:      What happened, including anything unexpected
Evidence location: Path under evidence/ or results/
Git commit:        <hash>, clean / dirty working tree
```

## Example of a completed entry

Illustrative formatting only. These are not results from this project, and no value below describes anything that has been run.

```
### EXP-000 — Format example (not a real run)

Date:              YYYY-MM-DD
Experiment ID:     EXP-000
Objective:         Illustrate the log format
Dataset:           <name> v<version>, splits/train.csv + splits/val.csv
Preprocessing:     preprocess.py v1, baseline branch (stopwords removed)
Model:             <model>
Configuration:     <hyperparameters>, seed=42, <hardware>, <runtime>
Result:            See evidence/metrics/<file>.json
Observations:      <what happened>
Evidence location: evidence/metrics/<file>.json
Git commit:        <hash>, clean
```

## Experiment ID allocation

| Range | Phase |
|---|---|
| EXP-001 to EXP-019 | Phase 1 — data preparation and split validation |
| EXP-020 to EXP-039 | Phase 2 — TF-IDF baselines |
| EXP-040 to EXP-059 | Phase 3 — BERT fine-tuning |
| EXP-060 to EXP-079 | Phase 4 — risk layer |
| EXP-080 to EXP-099 | Phase 5 — explainability |
| EXP-100 to EXP-119 | Phase 6 — temporal analysis |
| EXP-120 onward | Phase 10 — final evaluation and error analysis |

---

## Log

### EXP-001 — Stratified 80/10/10 Split and Deduplication Verification

Date:              2026-10-26
Experiment ID:     EXP-001
Objective:         Create leakage-safe train/val/test splits with zero cross-split exact-text overlap, resolving duplicates and label contradictions.
Dataset:           Combined raw corpus (49,612 rows) -> Clean corpus (48,934 rows). Splits: train (39,148), val (4,893), test (4,893).
Preprocessing:     Unicode NFKC, whitespace collapse and trim; case preserved (lowercasing happens later, inside the TF-IDF vectorizer). Excluded 10 conflicting-label groups (24 rows), deduplicated 511 consistent-label duplicate groups (1,165 rows; 654 redundant rows removed).
Model:             N/A (Data split and validation)
Configuration:     Class-stratified deterministic split (per-class shuffle via numpy.random.RandomState in src/preprocess.py), seed=42, ratios=0.80/0.10/0.10
Result:            Exact normalized-text overlap across all split pairs = 0. Label distribution preserved within 0.01% of clean population. 23/23 tests passed (tests/test_data_loader.py: 17, tests/test_preprocess.py: 6; the suite at the time of this run, before Phase 2 tests were added).
Observations:      Provider test set was found in Phase 1A to have 50.0% overlap with main set; split was reconstructed from scratch from unified clean pool to guarantee validity.
Evidence location: evidence/data/preprocessing_report.json, docs/DATA_SPLIT_METHODOLOGY.md
Git commit:        914480b, dirty working tree

---

### EXP-020 — TF-IDF Baseline Validation & Model Selection (Logistic Regression vs Linear SVC)

Date:              2026-10-26
Experiment ID:     EXP-020
Objective:         Compare linear baselines (Logistic Regression with L-BFGS vs Linear Support Vector Classifier with hinge loss) on validation set to select best model by Macro-F1.
Dataset:           data/processed/train.csv (39,148 rows) for training, data/processed/val.csv (4,893 rows) for validation.
Preprocessing:     TF-IDF word n-gram (1, 2), min_df=3, max_df=0.95, sublinear_tf=True, max_features=100,000. Fitted on train only.
Model:             (a) LogisticRegression(C=1.0, max_iter=1000, solver='lbfgs')
                   (b) LinearSVC(C=1.0, max_iter=2000, dual='auto')
Configuration:     Seed=42, class_weight=None, platform=Windows-11, Python 3.12.10, scikit-learn 1.9.1.
Result:
- Logistic Regression: Accuracy=0.7907, Macro-P=0.7886, Macro-R=0.7588, Macro-F1=0.7712, Weighted-F1=0.7879
  - Anxiety: F1=0.7719 (P=0.8558, R=0.7030, Support=532)
  - Depression: F1=0.7146 (P=0.7085, R=0.7209, Support=1426)
  - Normal: F1=0.9144 (P=0.8786, R=0.9532, Support=1815)
  - Suicidal: F1=0.6837 (P=0.7114, R=0.6580, Support=1120)
- Linear SVC: Accuracy=0.7872, Macro-P=0.7799, Macro-R=0.7653, Macro-F1=0.7717, Weighted-F1=0.7847
  - Anxiety: F1=0.7972 (P=0.8368, R=0.7613, Support=532)
  - Depression: F1=0.6984 (P=0.7077, R=0.6893, Support=1426)
  - Normal: F1=0.9168 (P=0.8859, R=0.9499, Support=1815)
  - Suicidal: F1=0.6746 (P=0.6890, R=0.6607, Support=1120)
Observations:      Linear SVC achieved higher Macro-F1 (0.7717 vs 0.7712), primarily due to significantly higher recall on the minority Anxiety class (76.13% vs 70.30%, F1 0.7972 vs 0.7719). Major source of error across both models is confusion between Depression and Suicidal classes (294 Suicidal samples predicted as Depression; 292 Depression samples predicted as Suicidal by LinearSVC).
Model selected:    Linear SVC chosen based on validation Macro-F1.
Evidence location: evidence/experiments/baseline_results.json, evidence/experiments/val_confusion_matrix_lr.png, evidence/experiments/val_confusion_matrix_svm.png
Git commit:        914480b, dirty working tree

---

### EXP-021 — Phase 2 Final Test Evaluation: TF-IDF + Linear SVC

Date:              2026-10-26
Experiment ID:     EXP-021
Objective:         Single un-peeked evaluation of the selected baseline (Linear SVC) on held-out test split, retrained on combined train+val (44,041 records) with vectorizer fit on train+val.
Dataset:           data/processed/train.csv + data/processed/val.csv (44,041 rows) for fitting; data/processed/test.csv (4,893 rows) for evaluation.
Preprocessing:     TF-IDF word n-gram (1, 2), min_df=3, max_df=0.95, sublinear_tf=True, max_features=100,000 (vocabulary size=100,000; the cap is binding, since train+val yields 136,935 terms after min_df/max_df). Fit on train+val only.
Model:             LinearSVC(C=1.0, max_iter=2000, dual='auto', random_state=42)
Configuration:     Seed=42, test split evaluated exactly once. Trained and saved with scikit-learn 1.9.1 (Python 3.12.10, Windows-11).
Version note:      At the time of this run requirements.txt pinned scikit-learn~=1.5.0, which did not match the version used to save the model. Loading under 1.5.1 raises InconsistentVersionWarning, and refitting the vectorizer under 1.5.1 selects a different subset of the 19,902 terms tied at the max_features cutoff (count=4), so exact re-training requires scikit-learn 1.9.1. Resolved 2026-10-26: requirements.txt now pins scikit-learn==1.9.1 and numpy>=2,<3 (the pickle references numpy._core); requirements.lock.txt records the full environment. In that environment (macOS arm64, Python 3.12.6) the model loads with no warnings and reproduces the saved test confusion matrix exactly. Model SHA-256 recorded in models/README.md.
Result:
- Test Accuracy: 0.7981 (79.81%)
- Test Macro Precision: 0.7939
- Test Macro Recall:    0.7787
- Test Macro F1:        0.7854
- Test Weighted F1:     0.7962
- Per-class breakdown:
  - Anxiety:    Precision=0.8580, Recall=0.7726, F1=0.8131 (Support=532)
  - Depression: Precision=0.7240, Recall=0.6935, F1=0.7085 (Support=1426)
  - Normal:     Precision=0.8907, Recall=0.9477, F1=0.9183 (Support=1815)
  - Suicidal:   Precision=0.7028, Recall=0.7009, F1=0.7018 (Support=1120)
Observations:      Test performance aligns closely with validation expectations (macro-F1 0.7854 vs val 0.7717, benefiting modestly from +4,893 training instances). Normal remains easiest to discriminate (F1=0.9183). Anxiety achieves strong F1 (0.8131) though lexical translation artefacts remain a caveat. Confusion between Depression and Suicidal remains the primary error mode: 270 Suicidal instances misclassified as Depression (24.1% false negative on Suicidal towards Depression) and 293 Depression instances misclassified as Suicidal (20.5%).
Model artifact:    models/baseline_linear_svc.joblib
Evidence location: evidence/experiments/baseline_results.json, evidence/experiments/test_classification_report.csv, evidence/experiments/test_confusion_matrix.csv, evidence/experiments/test_confusion_matrix.png
Git commit:        914480b, dirty working tree

---

### EXP-002 — Anxiety-Class Translation-Artefact Check

Date:              2026-10-26
Experiment ID:     EXP-002
Objective:         Measure the suspected machine-translation artefact in the Anxiety class on all usable rows, instead of relying on a reading of preview rows.
Dataset:           data/processed/train.csv + val.csv + test.csv (48,934 rows). Post-hoc recall check on test.csv only.
Preprocessing:     None beyond Phase 1 cleaning. No rows removed or relabelled.
Model:             None trained. Saved models/baseline_linear_svc.joblib used for the post-hoc recall check only.
Configuration:     Fixed Indonesian marker list (src/anxiety_artifact_check.py), "X and X" repetition regex, keyword "restless". scikit-learn 1.9.1, Python 3.12.6, macOS arm64.
Result:            Indonesian markers in 4 of 5,325 Anxiety texts (0.08%), versus 13 of 18,151 Normal texts. "X and X" repetition: Anxiety 3.15%, Depression 3.30%, Suicidal 3.78%, Normal 0.45%. "restless": Anxiety 5.28%, Depression 0.12%, Suicidal 0.05%, Normal 0.01%. Test Anxiety recall: 100% with "restless" (n=31), 75.8% without (n=501).
Observations:      Overt untranslated text is negligible, and the repetition pattern is not specific to Anxiety. "restless" is a strong class-specific cue the model relies on, consistent with a translation artefact or source-specific vocabulary; the data cannot separate the two. 9,600 raw rows (19.4%) have no Unique_ID, and there is no source column, so rows cannot be traced upstream. Status: unresolved but bounded.
Evidence location: evidence/data/anxiety_artifact_check.json, docs/ANXIETY_ARTIFACT_INVESTIGATION.md
Git commit:        cd3879e, dirty working tree (script added in the same session; committed with this entry)

---

### EXP-120 — Depression ↔ Suicidal Error Analysis (TF-IDF + LinearSVC)

Date:              2026-10-26
Experiment ID:     EXP-120
Objective:         Characterise the main error mode of the saved baseline on the held-out test split.
Dataset:           data/processed/test.csv (4,893 rows). Post-hoc; not used for model selection or tuning.
Preprocessing:     As EXP-021.
Model:             Saved models/baseline_linear_svc.joblib (SHA-256 ec8004a2…2675), per-term contributions from src/explain.py.
Configuration:     Sample of 10 errors per direction, seed=42, identified by test.csv row position and text hash. scikit-learn 1.9.1, Python 3.12.6, macOS arm64.
Result:            Depression→Suicidal 293/1,426 (20.5%); Suicidal→Depression 270/1,120 (24.1%); together 57% of the 988 test errors. Median wrong-minus-true score gap 0.54 and 0.51; 24–27% of these errors have a gap below 0.25. 14.5% of Depression-labelled texts contain suicide phrases, and 11.2% of Suicidal-labelled texts mention depression.
Observations:      Errors towards Suicidal are driven by explicit suicide vocabulary; errors towards Depression by depression vocabulary and frequent function words. The labels overlap in content, and some errors look like label ambiguity (judgement from a small sample, not annotated). Length is not a factor.
Evidence location: evidence/errors/depression_suicidal_error_analysis.json, docs/ERROR_ANALYSIS.md
Git commit:        cd3879e, dirty working tree (script added in the same session; committed with this entry)
