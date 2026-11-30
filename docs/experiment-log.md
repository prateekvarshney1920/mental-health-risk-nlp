# Experiment Log

Last updated: 27 November 2026 · Phase 2 complete, Phase 5 explainability

Runs recorded: EXP-001, EXP-002, EXP-020, EXP-021, EXP-022, EXP-023, EXP-024, EXP-040, EXP-060, EXP-061, EXP-062, EXP-080, EXP-100, EXP-120.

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

---

### EXP-022 — TF-IDF + Random Forest, Validation-Only Comparison

Date:              2026-11-27
Experiment ID:     EXP-022
Objective:         Complete the Phase 2 baseline set with the Random Forest named in the synopsis, without touching the test split that EXP-021 already used once.
Dataset:           data/processed/train.csv (39,148 rows) for fitting; data/processed/val.csv (4,893 rows) for scoring. Test split not loaded.
Preprocessing:     Identical TF-IDF to EXP-020 (word 1-2-grams, min_df=3, max_df=0.95, sublinear_tf=True, max_features=100,000), fitted on train only.
Model:             RandomForestClassifier(n_estimators=300, max_features='sqrt', max_depth=None, min_samples_leaf=1, class_weight=None, random_state=42)
Configuration:     Seed=42, n_jobs=-1, no hyperparameter search (default-configuration comparison, as for LR and LinearSVC). scikit-learn 1.9.1, Python 3.12.6, macOS arm64 (Apple M1, 8 GB). Fit time 53 s. Mean tree depth 941, mean 26,277 nodes per tree.
Result:
- Random Forest: Accuracy=0.6918, Macro-P=0.7604, Macro-R=0.5957, Macro-F1=0.6133, Weighted-F1=0.6713
  - Anxiety:    F1=0.4305 (P=0.9735, R=0.2763, Support=532)
  - Depression: F1=0.6398 (P=0.5506, R=0.7637, Support=1426)
  - Normal:     F1=0.8558 (P=0.7937, R=0.9284, Support=1815)
  - Suicidal:   F1=0.5270 (P=0.7239, R=0.4143, Support=1120)
- Validation macro-F1 ranking (LR and LinearSVC read from EXP-020): LinearSVC 0.7717 > Logistic Regression 0.7712 > Random Forest 0.6133.
Observations:      Random Forest is 0.158 macro-F1 below the linear models. It is precise but low-recall on the minority classes (Anxiety recall 27.6%, Suicidal 41.4%) and over-predicts Depression and Normal. With ~316 of 100,000 sparse features sampled per split, most candidate features are zero for most rows, so trees grow very deep (mean depth 941) and fit idiosyncratic terms. This is the expected behaviour of tree ensembles on high-dimensional sparse text and supports the choice of a linear model. Selection is unchanged; no test evaluation was run.
Evidence location: evidence/experiments/random_forest_validation.json, evidence/experiments/val_confusion_matrix_rf.png
Git commit:        7531b6a, dirty working tree (src/random_forest.py added in the same session; to be committed with this entry)

---

### EXP-080 — LIME and SHAP vs Coefficient Explanations: Faithfulness and Agreement

Date:              2026-11-27
Experiment ID:     EXP-080
Objective:         Add SHAP and LIME (synopsis objective 3) to the saved baseline and measure, rather than assume, how faithful each explanation is and how far the methods agree.
Dataset:           data/processed/test.csv, stratified sample of 400 texts (100 per true class, seed 42, at least 5 distinct words). Post-hoc; not used for model selection or tuning.
Preprocessing:     As EXP-021.
Model:             Saved models/baseline_linear_svc.joblib (EXP-021). Explained quantity: raw LinearSVC decision score of the predicted class (no probabilities are produced or implied).
Configuration:     (a) Coefficient decomposition, src/explain.py, bigram contributions split equally between their words. (b) LIME 0.2.0.1, LimeTextExplainer(bow=True), num_samples=1000, seed 42, all words as features. (c) SHAP 0.54.1, Explainer with maskers.Text(r"\W+") (Partition explainer, Owen values), max_evals = 3 x tokens clipped to [500, 4000]. (d) Random words, seed 42, as reference. Deletion of the top-k words (k = 1, 3, 5) that each method credits for the predicted class; agreement as top-5 Jaccard and Spearman correlation over shared words. scikit-learn 1.9.1, Python 3.12.6, macOS arm64.
Result:
- Mean drop in predicted-class score after deleting the top-k words (prediction changed):
  - k=1: Coefficient 0.415 (24.0%) · LIME 0.425 (25.0%) · SHAP 0.378 (22.0%) · Random 0.027 (3.5%)
  - k=3: Coefficient 0.735 (44.8%) · LIME 0.777 (48.5%) · SHAP 0.655 (36.8%) · Random 0.059 (7.8%)
  - k=5: Coefficient 0.936 (57.8%) · LIME 0.980 (61.5%) · SHAP 0.825 (46.8%) · Random 0.087 (10.0%)
- Agreement (mean top-5 Jaccard / Spearman): Coefficient-LIME 0.631 / 0.890 · Coefficient-SHAP 0.530 / 0.760 · LIME-SHAP 0.477 / 0.700
- Coefficient-SHAP top-5 Jaccard by length: <=50 words 0.687 (n=169), 51-150 words 0.455 (n=148), >150 words 0.345 (n=83). Coefficient-LIME stays 0.60-0.65 across lengths.
- LIME surrogate weighted R^2: mean 0.850, minimum 0.000 (4 of 400 texts below 0.5, all short). SHAP additivity error at most 1.8e-15; coefficient additivity error at most 4.7e-15.
- Mean time per explanation: Coefficient 0.06 s, LIME 0.06 s, SHAP 0.09 s (max 3.75 s on the longest text).
Observations:      All three methods identify words the model really relies on: deleting their top-5 words drops the score about 10x more than deleting 5 random words. LIME is slightly the most faithful under this word-deletion test, which matches its design (it is fitted to the effect of deleting words); the exact coefficient decomposition is close behind, and differs mainly because removing a word also removes its bigrams and changes TF-IDF normalisation. SHAP's Partition explainer is the least faithful and agrees least with the others on long texts, because its hierarchical masking credits groups of neighbouring tokens; a larger evaluation budget narrows the gap (tested on the longest text: top-5 overlap 0.11 at 500 evals, 0.25 at 2000-5000). For this linear model the coefficient decomposition remains the reference explanation; LIME and SHAP are reported because they are model-agnostic and will carry over unchanged to the Phase 3 transformer. On a demo sentence containing "restless", all three methods rank it first for Anxiety, the cue identified in EXP-002.
Evidence location: evidence/explainability/xai_evaluation.json, evidence/explainability/deletion_curves.png, docs/EXPLAINABILITY.md
Git commit:        7531b6a, dirty working tree (src/xai.py, src/xai_evaluation.py added in the same session; to be committed with this entry)

---

### EXP-060 — Risk Layer Calibration (Experimental)

Date:              2026-11-27
Experiment ID:     EXP-060
Objective:         Turn the uncalibrated LinearSVC decision scores into probabilities for the experimental risk layer, without using the test split.
Dataset:           data/processed/train.csv + val.csv (44,041 rows). Test split not loaded.
Preprocessing:     As EXP-021.
Model:             5-fold stratified CV (seed 42) refits of the EXP-021 pipeline produce out-of-fold decision scores; LogisticRegression(C=1.0, multinomial, lbfgs, max_iter=1000) fitted on them. Applied to the saved models/baseline_linear_svc.joblib.
Configuration:     Risk design values fixed in src/risk.py before any test evaluation: weights Normal 0, Anxiety 0.5, Depression 0.5, Suicidal 1; thresholds 0.25 / 0.75; borderline margin 0.05; confidence floor 0.5. scikit-learn 1.9.1, Python 3.12.6, macOS arm64. Runtime 31 s.
Result:
- Out-of-fold calibration (softmax of raw scores -> calibrated): ECE 0.1765 -> 0.0030; Brier 0.3528 -> 0.2897; log loss 0.6809 -> 0.5135. Calibrated metrics are in-sample for the 20-parameter calibrator.
- Out-of-fold bands: agreement with label-implied band 80.65%, band macro-F1 0.7865; Suicidal banded High 60.0%, banded Low 3.0%; borderline 11.6%; abstention 6.2%.
- Confidence-floor sensitivity (abstained / agreement when banded): 0.4: 3.8% / 82.8%; 0.5: 6.2% / 83.8%; 0.6: 16.3% / 87.2%; 0.7: 28.1% / 90.8%. The floor stays at the a-priori 0.5.
Observations:      Raw scores are strongly under-confident when passed through a softmax. A small calibrator fixes this almost completely on out-of-fold data.
Model artifact:    models/risk_calibrator.joblib (SHA-256 in models/README.md)
Evidence location: evidence/risk/calibration_fit.json
Git commit:        7531b6a, dirty working tree (src/risk.py added in the same session; to be committed with this entry)

---

### EXP-061 — Risk Layer Test Evaluation (Experimental)

Date:              2026-11-27
Experiment ID:     EXP-061
Objective:         Single held-out evaluation of the experimental risk layer: calibration, band distribution against the label-implied band, borderline and abstention behaviour, and the crisis-rule OR-gate.
Dataset:           data/processed/test.csv (4,893 rows). First use of the test split for the risk layer; design values were fixed beforehand and nothing was tuned afterwards. (The reliability plot was re-drawn once to hide bins with fewer than 20 texts; the numbers did not change.)
Preprocessing:     As EXP-021.
Model:             Saved LinearSVC (EXP-021) + calibrator (EXP-060).
Configuration:     As EXP-060. Crisis rule: 11 regular expressions in src/risk.py. scikit-learn 1.9.1, Python 3.12.6, macOS arm64.
Result:
- Calibration (softmax -> calibrated): ECE 0.1763 -> 0.0098; Brier 0.3356 -> 0.2731; log loss 0.6510 -> 0.4836. Mean top-category confidence 0.622 -> 0.797 (accuracy 0.7981 -> 0.8032).
- Bands: Low 1,750 · Moderate 2,176 · High 967. Agreement with label-implied band 81.52%, band macro-F1 0.7982.
- Suicidal banded High 63.57%, banded Low 2.41%. Normal banded High 0.61%.
- Borderline 11.16% (agreement 54.58% inside vs 84.91% outside). Abstention (confidence floor) 5.76% (agreement 84.58% when banded, 31.56% when abstained). 24 texts have no vocabulary word.
- Crisis rule fires on: Normal 0.11%, Anxiety 1.69%, Depression 18.16%, Suicidal 47.41%. It catches 130 of the 408 Suicidal texts not banded High; support information is shown for 75.18% of Suicidal texts.
Observations:      Test results match the out-of-fold estimates closely, so the calibration transfers to the saved model. Band disagreement is dominated by the Depression <-> Suicidal confusion already seen in EXP-120. About a third of Suicidal-labelled texts are not banded High; this, and the unvalidated design values, are why the layer stays labelled experimental.
Evidence location: evidence/risk/risk_evaluation.json, evidence/risk/reliability_diagram.png, evidence/risk/risk_score_by_label.png, docs/RISK_LAYER.md
Git commit:        7531b6a, dirty working tree (src/risk_evaluation.py added in the same session; to be committed with this entry)

---

### EXP-062 — Risk Layer on BERT, Test Evaluation (Experimental)

Date:              2026-11-30
Experiment ID:     EXP-062
Objective:         Single held-out evaluation of the unchanged risk layer when its probabilities come from the fine-tuned BERT (EXP-040) instead of the calibrated SVM, so that serving BERT in the API and dashboard rests on measured numbers.
Dataset:           data/processed/test.csv (4,893 rows) through the saved EXP-040 test logits; their argmax is checked against the predictions recorded in bert_vs_svm.json. First use of the test split for the risk layer on BERT.
Preprocessing:     As EXP-040.
Model:             EXP-040 checkpoint; probabilities softmax(logits / T), T = 1.306 fitted on validation logits (src/compare_bert_svm.py).
Configuration:     Every risk-layer value as fixed in EXP-060 (weights, thresholds 0.25/0.75, borderline 0.05, confidence floor 0.5, crisis patterns). Nothing tuned. src/bert_risk_evaluation.py. Python 3.12.6, macOS arm64.
Result:
- Bands: Low 1,761 · Moderate 1,948 · High 1,184. Agreement with the label-implied band 88.02% (SVM 81.52%); band macro-F1 0.871 (SVM 0.798).
- Suicidal banded High 81.6% (SVM 63.6%), banded Low 1.3% (SVM 2.4%). Normal banded High 0.8% (SVM 0.6%).
- Borderline 6.6% (SVM 11.2%); agreement 55.4% inside vs 90.3% outside. Abstention 1.5% (SVM 5.8%); agreement 88.9% when banded.
- 206 Suicidal texts are not banded High (SVM 408); the crisis rule catches 45 of them. Support information is shown for 85.6% of Suicidal texts (SVM 75.2%) and 0.9% of Normal texts (SVM 0.7%).
- Calibration on test: ECE 0.0134, NLL 0.3293 (as EXP-040).
Observations:      With the same design values, BERT's probabilities make the bands agree more with the labels, halve the Suicidal texts that miss the High band, and leave false alarms on Normal texts about where they were. The layer remains experimental: the weights and thresholds are design assumptions, not clinical cut-offs, and the labels are forum categories.
Evidence location: evidence/risk/bert_risk_evaluation.json
Git commit:        633add7, dirty working tree (src/bert_risk_evaluation.py added in the same session; to be committed with this entry)

---

### EXP-100 — Session Trend Settings by Simulation (Experimental)

Date:              2026-11-27
Experiment ID:     EXP-100
Objective:         Choose the trend smoothing (EWMA alpha) and change threshold (delta) for the session trend view, and measure false alarms against detection delay.
Dataset:           Selection: out-of-fold risk scores over train+val (44,041 posts; 5-fold, seed 42, as EXP-060). Check: risk scores of test posts (4,893), used once after selection. The dataset has no per-person sequences: sessions are synthetic, 20 entries drawn at random from posts of a given label, switching label at entry 11 in the shift scenarios. 2,000 sessions per scenario, seed 42.
Preprocessing:     As EXP-021.
Model:             Saved LinearSVC (EXP-021) + calibrator (EXP-060) for test scores; fold models for out-of-fold scores.
Configuration:     Grid alpha 0.1-1.0 (step 0.1) x delta {0.15, 0.20, 0.25, 0.30, 0.35, 0.40}. Rule: false-alarm rate <= 10% in each of the stable Normal, Anxiety and Depression scenarios; then lowest mean detection delay over Normal->Depression, Normal->Suicidal, Depression->Suicidal (miss = 11). Rise = smoothed score >= delta above its minimum since the last flag, from entry 3. Python 3.12.6, macOS arm64.
Design history:    The first rule (flag when the smoothed band rises) was fixed before any run and proved infeasible on out-of-fold data: stable-Normal sessions crossed into Moderate in 10.9%-85.9% of sessions across alpha, and at alpha 0.1 Normal->Suicidal never reached High within 10 entries (Suicidal scores average ~0.77, next to the 0.75 threshold). It was replaced by the rise-from-baseline rule before the test split was used. Its grid is kept under "rejected_band_crossing".
Result:
- Chosen: alpha = 0.2, delta = 0.25 (12 of 60 settings met the false-alarm limit).
- False rise alerts, out-of-fold / test: Normal 1.5% / 2.6%; Anxiety 5.7% / 3.8%; Depression 8.7% / 8.3%; Suicidal (unconstrained) 15.1% / 14.4%.
- Detection (flagged, mean entries), out-of-fold / test: Normal->Depression 99.95%, 2.81 / 99.9%, 2.83; Normal->Suicidal 100%, 2.16 / 100%, 2.13; Depression->Suicidal 41.6%, 8.99 / 48.5%, 8.62.
- Without smoothing (alpha 1.0, delta 0.25, out-of-fold): false alerts 78.1%-100%; detection 1.1-2.4 entries.
Observations:      Smoothing is essential: single posts are too noisy to trend on directly. Abrupt shifts from Normal are caught within 2-3 entries; Depression->Suicidal is mostly missed, reflecting the classifier's main confusion (EXP-120). Test results match out-of-fold. All of this is on synthetic sessions and does not show how real writing changes over time.
Evidence location: evidence/temporal/temporal_simulation.json, evidence/temporal/alpha_tradeoff.png, docs/TEMPORAL_ANALYSIS.md
Git commit:        7531b6a, dirty working tree (src/temporal.py, src/temporal_simulation.py added in the same session; to be committed with this entry)

---

### EXP-040 — BERT-base Fine-Tuning (interrupted run; best checkpoint evaluated)

Date:              2026-11-28
Experiment ID:     EXP-040
Objective:         Fine-tune a transformer (synopsis objective 1) on the same splits as the baselines and compare it with the TF-IDF + LinearSVC baseline.
Dataset:           data/processed/{train,val,test}.csv rebuilt on Colab by src/download_dataset.py + src/preprocess.py; content fingerprints checked by src/bert_train.py (39,148 / 4,893 / 4,893).
Preprocessing:     Same normalisation as the baselines; bert-base-uncased WordPiece, max 256 tokens (5.4% of training texts truncated).
Model:             bert-base-uncased + 4-way classification head.
Configuration:     3 epochs planned, batch 16, AdamW lr 2e-5, weight decay 0.01, 10% linear warm-up, grad-norm clip 1.0, fp16 autocast, seed 42. Google Colab, Tesla T4, torch 2.14.1+cu130, transformers 4.57.6, Python 3.13. Commit 812af60 (training) and d2fd74c (evaluation) on branch phase3-bert-and-api.
Run history:       (1) A first run (2026-11-27) completed training but its Colab runtime ended when the browser tab closed; nothing had been saved off the runtime and no result was recorded. (2) A second run (2026-11-28) saved its best checkpoint to Google Drive; the runtime ended during epoch 3. The checkpoint was last written 16:57, about 77 minutes after training started, consistent with the end of epoch 2 (~40 min per epoch). Per-epoch scores were not saved. (3) That checkpoint (best validation macro-F1 among the completed epochs) was scored with --evaluate-checkpoint: validation, then the test split once.
Result:
- Validation (selection split, optimistic): accuracy 0.8494, macro-F1 0.8399, weighted-F1 0.8496.
- Test: accuracy 0.8674, macro-P 0.8603, macro-R 0.8665, macro-F1 0.8627, weighted-F1 0.8676.
  - Anxiety F1 0.9025 (P 0.8917, R 0.9135); Depression 0.7983 (P 0.8271, R 0.7714); Normal 0.9590 (P 0.9638, R 0.9543); Suicidal 0.7911 (P 0.7584, R 0.8268).
  - Bootstrap 95% CI (2,000 resamples): macro-F1 [0.8529, 0.8722]; accuracy [0.8573, 0.8766].
- Against LinearSVC on the same test rows: macro-F1 +0.0773 (paired bootstrap 95% CI [+0.0644, +0.0895]); accuracy +0.0693 [+0.0574, +0.0805]. Exact McNemar: only BERT correct on 553 rows, only SVM on 214, p = 2.1e-35.
- Depression->Suicidal errors 264 (SVM 293); Suicidal->Depression 169 (SVM 270); total errors 649 (SVM 988).
- Calibration of BERT's softmax on test: ECE 0.0330, NLL 0.3380; temperature scaling (T = 1.306, fitted on validation logits) gives ECE 0.0134, NLL 0.3293.
Observations:      BERT is clearly better than every baseline, and the gain is far outside test-sample noise. The largest gain is on Suicidal-labelled posts mistaken for Depression (270 -> 169), but the Depression/Suicidal boundary remains the main error. The result comes from a checkpoint that most likely completed 2 of 3 planned epochs, so it may understate a full run. Validation scores were used to pick the checkpoint and are not an unbiased estimate; the test split was used once.
Evidence location: evidence/experiments/bert_bert-base-uncased_results.json, evidence/experiments/test_confusion_matrix_bert_bert-base-uncased.png, evidence/experiments/bert_vs_svm.json (src/compare_bert_svm.py). Logits in models/bert/bert-base-uncased/ (gitignored); checkpoint on Google Drive (not in the repository).
Git commit:        d2fd74c, results added in the following commit
---

### EXP-023 — Bootstrap Confidence Intervals for the Baseline Test Metrics

Date:              2026-11-27
Experiment ID:     EXP-023
Objective:         Quantify the uncertainty of the single-run test metrics reported in EXP-021.
Dataset:           data/processed/test.csv (4,893 rows). Post hoc: no retraining, tuning or selection.
Model:             Saved models/baseline_linear_svc.joblib (EXP-021).
Configuration:     Nonparametric percentile bootstrap, 2,000 resamples of the 4,893 test rows with replacement, seed 42, 95% intervals. src/bootstrap_ci.py. Python 3.12.6, macOS arm64.
Result:
- Accuracy 0.7981 [0.7872, 0.8097]; macro-F1 0.7854 [0.7735, 0.7974]; weighted-F1 0.7962 [0.7853, 0.8081].
- Per-class F1: Anxiety 0.8131 [0.7867, 0.8390]; Depression 0.7085 [0.6890, 0.7283]; Normal 0.9183 [0.9085, 0.9276]; Suicidal 0.7018 [0.6793, 0.7227].
Observations:      Point estimates reproduce EXP-021 exactly. Intervals are about ±0.012 for the headline metrics; Anxiety is widest (smallest class). Depression and Suicidal F1 intervals overlap, consistent with their confusion (EXP-120). The same script provides a paired bootstrap for the BERT comparison once EXP-040 exists.
Evidence location: evidence/experiments/bootstrap_ci.json
Git commit:        7531b6a, dirty working tree (src/bootstrap_ci.py added in the same session)

---

### EXP-024 — Lexicon Baselines (VADER Sentiment and Keyword Lexicon), Validation Only

Date:              2026-11-27
Experiment ID:     EXP-024
Objective:         Supply the "lexicon baseline" named in the synopsis, and test the project's premise that polarity sentiment is not enough to separate the categories.
Dataset:           data/processed/train.csv (39,148) for fitting; data/processed/val.csv (4,893) for scoring. Test split not loaded (selection closed in EXP-020).
Preprocessing:     None beyond Phase 1 cleaning. Features: (a) VADER 3.3.2 neg/neu/pos/compound; (b) matches per 100 tokens for four keyword lists (anxiety, depression, suicide/self-harm, wellbeing) fixed in src/lexicon_baseline.py before any result, excluding the artefact word "restless"; (c) both.
Model:             StandardScaler + multinomial LogisticRegression(C=1.0, max_iter=1000, random_state=42) per feature set.
Configuration:     Seed 42. Python 3.12.6, macOS arm64.
Result:
- Validation macro-F1 / accuracy: VADER 0.2851 / 0.4633; keywords 0.5203 / 0.5720; VADER + keywords 0.5280 / 0.5739. TF-IDF LinearSVC 0.7717 (EXP-020).
- VADER per-class recall: Anxiety 0.000, Depression 0.568, Normal 0.786, Suicidal 0.028.
- Training-set VADER compound mean (share negative): Anxiety -0.218 (63.3%), Depression -0.295 (65.7%), Normal +0.096 (27.4%), Suicidal -0.410 (72.0%).
- Share of posts with at least one keyword: Anxiety 80.7%, Depression 73.8%, Suicidal 65.6%, Normal 12.6%.
Observations:      Polarity separates Normal from distress but not the distress categories from each other: a VADER-only model never predicts Anxiety and almost never Suicidal. A small clinical keyword lexicon nearly doubles macro-F1 but stays 0.24 below TF-IDF. Supports the premise that sentiment alone is insufficient for risk screening.
Evidence location: evidence/experiments/lexicon_baseline.json
Git commit:        7531b6a, dirty working tree (src/lexicon_baseline.py added in the same session)
