# notebooks/

Jupyter notebooks for exploration and analysis. Each is created when its phase begins.

## Planned notebooks

| Notebook | Phase | Purpose |
|---|---|---|
| `01_data_exploration.ipynb` | 1 | Inspect the raw dataset: row counts, label values, text length, duplicates, sample reading |
| `02_preprocessing_validation.ipynb` | 1 | Verify the preprocessing pipeline on known inputs; before/after comparison |
| `03_baseline_models.ipynb` | 2 | TF-IDF baselines, metrics, confusion matrices |
| `bert_finetune_colab.ipynb` | 3 | **Exists.** Runs `src/bert_train.py` on a Colab GPU: rebuild splits, smoke test, EXP-040, download outputs |
| `05_model_evaluation.ipynb` | 10 | Comparison across all models on the shared split |
| `06_explainability.ipynb` | 5 | SHAP and LIME worked examples and agreement analysis |
| `07_error_analysis.ipynb` | 10 | Categorisation of misclassified instances |

## Conventions

**Notebooks explore; `src/` implements.** Anything that will be run more than once, or that the API depends on, moves into `src/` and is imported back into the notebook. A notebook is not a place for code the system depends on.

**Clear outputs before committing.** Cell outputs bloat diffs and can leak dataset content into Git history. Use `jupyter nbconvert --clear-output --inplace <notebook>` before staging, or configure `nbstripout`.

**Figures are saved, not just displayed.** Anything destined for the paper is written to `evidence/figures/` by the cell that produces it, so it can be regenerated.

**Run order matters.** A notebook should run top to bottom on a fresh kernel. Restart and run all before committing.

**Record the seed.** Any notebook producing numbers states its random seed in the first cell.

## Status

Phase 0: empty by design.
