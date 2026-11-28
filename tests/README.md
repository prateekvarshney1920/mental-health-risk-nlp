# tests/

Tests are written alongside the code they cover, not in advance of it.

A placeholder test that asserts nothing is worse than no test, because a green suite that checks nothing is misleading.

## Planned coverage

| Area | What it checks | Phase |
|---|---|---|
| Preprocessing | Known inputs produce documented outputs; negation and pronouns retained; emoji conversion | 1 |
| Data validation | Split sizes, class proportions hold across splits, no train/test leakage by text hash | 1 |
| Model inference | A saved checkpoint loads and reproduces recorded metrics | 3 |
| Risk mapping | Correct bands either side of each threshold; borderline flag at edges; abstention below the confidence floor | 4 |
| Crisis rule | Fires on known expressions; fires even when the model score is low | 4 |
| Explainability | Attributions returned with the correct method name; LIME stable across repeated runs on one instance | 5 |
| API | Valid request returns a schema-valid response; empty and oversized input handled; missing model produces a clean error and never a silent fallback | 7 |
| Dashboard integration | Every interface state renders; API failure preserves the user's text | 8 |

## Priorities

Four tests matter more than the rest, because failing them silently would invalidate results rather than merely break a feature:

1. **No train/test leakage.** Would inflate every reported metric.
2. **No silent fallback when the model is missing.** Would let an untrained demonstration pass as a trained one.
3. **Crisis rule fires independently of the model score.** A safety requirement.
4. **Stored data contains no entry text.** A privacy requirement.

## Running

```bash
pytest tests/ -v
```

`pytest` is added to `requirements.txt` in Phase 1, alongside the first tests.

## Status

| File | Covers |
|---|---|
| `test_data_loader.py` | Dataset validation and leakage pre-check |
| `test_preprocess.py` | Cleaning, deduplication, split overlap |
| `test_baseline.py` | Baseline pipelines, metrics, evidence |
| `test_explain.py` | Coefficient decomposition adds up to `decision_function` |
| `test_xai.py` | LIME reproducibility, SHAP additivity, shared baseline, deletion faithfulness, Random Forest and XAI evidence |
| `test_risk.py` | Band thresholds on both sides, borderline, abstention, calibration metrics, crisis rule fires independently of the band, calibrator/model match, risk evidence |
| `test_temporal.py` | EWMA, rise/fall thresholds on both sides, minimum entries, summary text, simulation evidence matches settings and rule |
| `test_bert.py` | Split fingerprints (line-ending independent), end-to-end training of a tiny local BERT, inference wrapper. Needs `requirements-bert.txt`; skipped otherwise, no network |
| `test_api.py` | API: no stored text or token, 503 instead of fallback, explanation method named, crisis support without unverified numbers, sessions, input limits |
| `test_api_client.py` | API results identical to in-process; dashboard in API mode; error and no local scoring when the API is down |
| `test_lexicon.py`, `test_bootstrap_ci.py` | Lexicon features and evidence; bootstrap intervals and paired differences |
| `test_bert_comparison.py` | EXP-040 results honest about the interrupted run; stored predictions reproduce both models' results; paired statistics consistent |
| `test_analysis.py` | Error analysis and Anxiety artefact evidence |
| `test_app.py` | Dashboard smoke tests (headless), including the LIME/SHAP panel, risk indicator and session trend |
