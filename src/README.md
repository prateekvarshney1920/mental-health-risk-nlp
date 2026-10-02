# src/

Source modules. **No implementation code exists yet** — modules are added when their phase begins.

The intended structure is documented here so that files land in the right place rather than accumulating at the top level.

## Intended structure

```
src/
├── preprocessing/     text cleaning, normalisation, tokenisation      Phase 1
├── models/            baseline training, BERT fine-tuning, inference  Phases 2-3
├── evaluation/        metrics, confusion matrices, comparison         Phase 2 onward
├── risk/              score function, banding, confidence, crisis     Phase 4
├── explainability/    SHAP and LIME wrappers                          Phase 5
└── utils/             config loading, seeding, paths, logging         Phase 1
```

## Module responsibilities

| Package | Responsibility | Phase |
|---|---|---|
| `preprocessing` | Produce exactly the text form used in training. Imported by both training scripts and, later, the API | 1 |
| `models` | Training entry points and an inference wrapper. Text in, logits out — no business logic | 2-3 |
| `evaluation` | One evaluation path used by every model, so comparisons are fair by construction | 2 |
| `risk` | Logits to score, band, confidence, borderline flag, abstention. Crisis rule layer, OR-gated | 4 |
| `explainability` | SHAP and LIME wrappers. Every return value carries the name of the method that produced it | 5 |
| `utils` | Seeding, config loading, path resolution. No domain logic | 1 |

## Principles

**One preprocessing implementation.** Training and serving import the same module. Two implementations drift, and when they drift the reported metrics stop describing the running system.

**Models do not know about risk bands.** A model returns logits. Mapping to a risk score and a band is the `risk` package's job. Keeping these apart means the banding policy can change without retraining.

**Explanations are labelled at the source.** An explainability function returns its method name alongside its values. The interface renders whatever it receives, so it cannot misattribute.

**Deterministic by default.** Every entry point accepts a seed and records it.

**No placeholder implementations.** An empty or stubbed module is worse than a missing one, because it looks finished. Modules appear when they work.

## Status

Phase 0: empty by design. `preprocessing/` and `utils/` arrive first, in Phase 1.
