# Data Split Methodology

Phase 1B · Prepared 26 October 2026

This document specifies the dataset partitioning protocol used to produce independent training, validation, and testing sets for all subsequent model development and evaluation.

---

## 1. Scientific Justification for a New Split

The upstream repository provided a held-out test file, `data/raw/mental_health_combined_test.csv` (992 rows, 248 balanced per class).

During our Phase 1A integrity audit (`src/data_loader.py`), an exact-match cross-split check revealed that **496 texts (50.0% of the upstream test file)** are exact duplicates of rows present in the primary training corpus (`mental_heath_unbanlanced.csv`).

Evaluating models on the vendor-provided test set would introduce massive test-set contamination and yield non-reproducible, artificially inflated performance metrics. Consequently, the vendor test file is retired as a benchmark reference and retained solely as an audit artifact.

---

## 2. Partitioning Strategy

1. **Clean Corpus Base:** Partitioning is performed strictly on the clean, deduplicated, conflict-free dataset (48,934 samples).
2. **Stratification:** Class proportions are strictly preserved across partitions to mirror the natural class distribution:
   - Normal: ~37.1%
   - Depression: ~29.1%
   - Suicidal: ~22.9%
   - Anxiety: ~10.9%
3. **Partition Ratios:**
   - **Train:** 80% (39,148 samples)
   - **Validation:** 10% (4,893 samples)
   - **Test:** 10% (4,893 samples)
4. **Reproducibility:** Seeded deterministically using `seed = 42` via `numpy.random.RandomState`.
5. **Zero Overlap Guarantee:** Grouped by normalized text to ensure that identical texts never appear in multiple splits. Cross-split intersection size is verified to be exactly 0.

---

## 3. Split Counts and Class Distributions

Execution-derived statistics from `evidence/data/split_report.json`:

| Split | Anxiety | Depression | Normal | Suicidal | Total Rows | % of Clean Corpus |
|---|---|---|---|---|---|---|
| **Train** | 4,261 (10.88%) | 11,406 (29.14%) | 14,521 (37.09%) | 8,960 (22.89%) | **39,148** | 80.00% |
| **Validation** | 532 (10.87%) | 1,426 (29.14%) | 1,815 (37.09%) | 1,120 (22.89%) | **4,893** | 10.00% |
| **Test** | 532 (10.87%) | 1,426 (29.14%) | 1,815 (37.09%) | 1,120 (22.89%) | **4,893** | 10.00% |
| **Total** | **5,325** | **14,258** | **18,151** | **11,200** | **48,934** | **100.00%** |

---

## 4. Leakage Verification

Cross-partition exact text overlap counts computed on `clean_text`:

- **Train ∩ Validation Overlap:** `0`
- **Train ∩ Test Overlap:** `0`
- **Validation ∩ Test Overlap:** `0`

---

## 5. Usage Rules for Future Phases

1. **Hyperparameter Tuning:** All model tuning, threshold selection, and feature selection must occur exclusively on the **Train** set and be validated against the **Validation** set.
2. **One-Time Evaluation:** The **Test** split must be evaluated strictly once at final evaluation to assess genuine generalization.
3. **Git Policy:** Processed CSV files reside in `data/processed/` and remain ignored by Git pursuant to project privacy and licensing policies.
