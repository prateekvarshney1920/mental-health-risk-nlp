# Error Analysis — Depression ↔ Suicidal Confusion

Run EXP-120 · 2026-10-26 · Script: `src/error_analysis.py` · Evidence: `evidence/errors/depression_suicidal_error_analysis.json`

## Scope and rules

- **Post-hoc.** This analyses the saved TF-IDF + LinearSVC model's predictions on the held-out test split (4,893 rows). Nothing here was used to change the model, its hyperparameters or the reported results.
- **No personal text is published.** Sampled rows are recorded by their position in `data/processed/test.csv` and a 12-character SHA-256 of the text. The texts can be inspected locally; they are not reproduced here or in the evidence file.
- **No clinical claims.** "Depression" and "Suicidal" are dataset categories inherited from the source forums. An "error" means disagreement with the dataset label, not a missed diagnosis.

## Size of the problem

| Direction | True-class rows | Errors | Error rate |
|---|---:|---:|---:|
| Depression → predicted Suicidal | 1,426 | 293 | 20.5% |
| Suicidal → predicted Depression | 1,120 | 270 | 24.1% |

These 563 errors are 57% of all 988 test errors.

## Findings

**1. The labels overlap in vocabulary.** Among test texts, 14.5% of Depression-labelled posts contain explicit suicide-related words ("suicide/suicidal", "kill myself", "want to die", "end my life"), and 11.2% of Suicidal-labelled posts mention depression words. 58.8% of Suicidal-labelled posts contain none of those suicide phrases. The label alone does not determine whether such language is present. (Patterns are in the evidence file. Keyword matching is approximate.)

**2. Depression → Suicidal errors are driven by explicit suicide vocabulary.** Summed over these errors, the terms that moved the score most towards Suicidal were *suicide, kill, die, suicidal, do it, kill myself, going to, want, anymore, end*. On reading the sampled rows locally, they include Depression-labelled posts that state suicidal thoughts directly, hyperbolic "kill myself" phrasing about everyday frustration, and very short help-seeking posts.

**3. Suicidal → Depression errors are driven by depression vocabulary and generic words.** The top terms towards Depression were *depression, and, to, feel, just, but, depressed, that, it, in*. Sampled rows are mostly long descriptions of low mood, lost motivation or a depression diagnosis, where the wish to die is stated briefly or indirectly. Common function words ("and", "to") carry weight because they are more frequent in long Depression-labelled posts. This is a known weakness of bag-of-words models.

**4. Many errors are near-ties.** The median gap between the wrong winning score and the true class's score is 0.54 (Depression → Suicidal) and 0.51 (Suicidal → Depression). 24–27% of these errors have a gap below 0.25, and 47–49% below 0.5.

**5. Length is not the explanation.** Median word counts of misclassified and correctly classified texts differ by only 5–6 words in each direction (96 vs 91, and 90 vs 84).

## Interpretation and limits

The two categories are distinguished in this data largely by which forum a post came from, and the post contents overlap. Some errors look like label ambiguity rather than model failure. That judgement is ours, based on a small sample, and was not checked by annotators. A bag-of-words model cannot represent negation scope, irony or hyperbole, which accounts for some errors in both directions.

**What this does not show.** It does not estimate how a clinician would label these texts, and it does not justify any statement about risk to real individuals.

## Possible follow-ups (not done)

- Inter-annotator relabelling of a small sample, to measure label ambiguity.
- A contextual model (Phase 3) evaluated on the same split, with the same analysis repeated.
- Reporting Depression and Suicidal as one combined category in a supplementary table.

## Reproduce

```bash
python src/error_analysis.py
```

Requires `data/processed/test.csv` and the pinned environment. It overwrites the evidence JSON with identical values for the same model and data.
