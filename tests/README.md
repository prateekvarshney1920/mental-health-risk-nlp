# tests/

Tests. **None exist yet** — tests are written alongside the code they cover, not in advance of it.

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

Once tests exist:

```bash
pytest tests/ -v
```

`pytest` is added to `requirements.txt` in Phase 1, alongside the first tests.

## Status

Phase 0: empty by design.
