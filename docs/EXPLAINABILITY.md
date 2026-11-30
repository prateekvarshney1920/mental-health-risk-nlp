# Explainability: Coefficient, LIME and SHAP

Run EXP-080 · Code: `src/explain.py`, `src/xai.py`, `src/xai_evaluation.py` · Evidence: `evidence/explainability/`

This document covers synopsis objective 3 ("integrate explainable AI using SHAP and LIME") for the saved TF-IDF + LinearSVC baseline. Every number below is copied from `evidence/explainability/xai_evaluation.json`.

## 1. What is explained

All three methods explain the **raw LinearSVC decision score** of one category for one text. The model produces no probabilities, and the four categories are dataset labels, not diagnoses or risk levels. An explanation shows how *this model* reacted to the words; it is not evidence about the writer's mental state.

The three methods share one reference point. With every word removed or masked, no vocabulary term remains, and the model returns its class intercept. So the coefficient intercept, the SHAP base value and an "empty text" are the same number, and each method distributes the difference between that and the actual score across the words.

| Method | How it works | Unit | Exact? |
|---|---|---|---|
| Coefficient decomposition | score = intercept + Σ TF-IDF value × coefficient | Words and two-word phrases | Yes, for this linear model |
| LIME | Deletes random word subsets, re-scores, fits a weighted linear surrogate | Words | No; quality reported as surrogate R² |
| SHAP (Partition, Text masker) | Masks token groups along a hierarchical clustering; Owen values | Tokens | Approximate Shapley values; additive by construction |
| Random words | k words drawn at random | Words | Reference only |

Configuration: LIME `num_samples=1000`, seed 42. SHAP `max_evals` = 3 × tokens, clipped to [500, 4000]. Libraries: `lime` 0.2.0.1, `shap` 0.54.1.

## 2. How it was evaluated

400 test texts, 100 per true category (seed 42, at least 5 distinct words). Post-hoc: not used for selection or tuning. Raw text is not stored in the evidence; texts are identified by row position and a 12-character SHA-256 prefix.

- **Deletion faithfulness.** Delete the k words each method credits most for the predicted category, re-score, and record the score drop and whether the prediction changed. A bigger drop means the explanation better reflects what the model relies on.
- **Agreement.** Top-5 word overlap (Jaccard) and Spearman correlation of word weights, for each pair of methods.
- **Sanity checks.** SHAP additivity, coefficient additivity, LIME surrogate fit.

## 3. Results

### Deletion faithfulness

Mean drop in the predicted category's score (share of texts whose prediction changed):

| Words deleted | Coefficient | LIME | SHAP | Random |
|---:|---:|---:|---:|---:|
| 1 | 0.415 (24.0%) | 0.425 (25.0%) | 0.378 (22.0%) | 0.027 (3.5%) |
| 3 | 0.735 (44.8%) | 0.777 (48.5%) | 0.655 (36.8%) | 0.059 (7.8%) |
| 5 | 0.936 (57.8%) | 0.980 (61.5%) | 0.825 (46.8%) | 0.087 (10.0%) |

![Deletion curves](../evidence/explainability/deletion_curves.png)

### Agreement between methods

| Pair | Top-5 Jaccard | Spearman |
|---|---:|---:|
| Coefficient vs LIME | 0.631 | 0.890 |
| Coefficient vs SHAP | 0.530 | 0.760 |
| LIME vs SHAP | 0.477 | 0.700 |

Agreement with SHAP falls with text length (coefficient vs SHAP top-5 Jaccard: 0.687 for ≤50 words, 0.455 for 51–150, 0.345 for >150). Coefficient vs LIME stays between 0.60 and 0.65.

### Sanity checks and cost

- SHAP values plus base value equal the model score to within 1.8e-15; the coefficient decomposition to within 4.7e-15.
- LIME surrogate R²: mean 0.850. Four of 400 texts fall below 0.5, all of them very short (4–15 words), where one word dominates and a linear surrogate fits poorly.
- Mean time per explanation: coefficient 0.06 s, LIME 0.06 s, SHAP 0.09 s (longest text: 3.75 s).

## 4. Findings

1. **All three explanations are informative.** Deleting each method's top 5 words lowers the score about ten times more than deleting 5 random words.
2. **LIME is marginally the most faithful under word deletion.** This is partly by design: LIME is fitted to the effect of deleting words, which is exactly what the test measures. The coefficient decomposition is close behind. It differs because deleting a word also removes its two-word phrases and changes the TF-IDF normalisation of the remaining terms.
3. **SHAP (Partition) is the least faithful and the least consistent on long texts.** Its hierarchical masking assigns credit to groups of neighbouring tokens, and with a bounded evaluation budget long texts are attributed coarsely. A larger budget helps (on the longest test text, top-5 overlap with the coefficient view rose from 0.11 at 500 evaluations to 0.25 at 2,000–5,000).
4. **For this linear model, the coefficient decomposition remains the reference.** It is exact, deterministic and as fast as LIME. LIME and SHAP are kept because they are model-agnostic: the same code will explain the Phase 3 transformer, where no exact decomposition exists, and EXP-080 provides the baseline to compare against.
5. **Explanations expose dataset artefacts.** For the demo sentence "I can't stop worrying and my chest feels tight all the time. I feel restless before every exam.", all three methods put "restless" first for Anxiety (weights 1.56 coefficient, 2.00 LIME, 2.61 SHAP), ahead of "worrying". This is the cue identified in EXP-002 (`docs/ANXIETY_ARTIFACT_INVESTIGATION.md`). An explanation that is faithful to the model is not necessarily clinically meaningful.

## 5. Limitations

- Faithfulness is measured by word deletion only. Deleting words creates unnatural text, and the test favours methods built on deletion (LIME).
- One model, one dataset, one seed per method. LIME and SHAP outputs vary with the random seed and evaluation budget.
- Agreement is measured at word level. The coefficient view also scores two-word phrases; they are split equally between their words for comparison.
- No human evaluation of whether explanations are understandable or useful.
- **BERT.** The same LIME and SHAP functions explain the optional BERT model (`src/bert_service.py`), on its raw logits, with smaller budgets (500 LIME samples, at most 1,000 SHAP evaluations; about 2 to 20 s per text on an Apple-silicon GPU). There is no exact decomposition to compare them with, and the deletion-faithfulness evaluation above has not been repeated on BERT. For BERT, SHAP's reference is a text of "..." placeholders rather than an intercept.

## 6. Reproducing

```bash
python src/xai_evaluation.py              # about 1 minute on an Apple M1
python -m pytest tests/test_xai.py -q
```

In the dashboard, classify a text and press **Run LIME and SHAP** under the coefficient explanation. The **Model results** tab shows the tables above, read from the evidence file.
