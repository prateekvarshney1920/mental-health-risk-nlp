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

*No entries yet. The first will be written in Phase 1.*
