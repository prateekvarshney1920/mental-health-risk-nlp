# data/raw/

Raw dataset files, exactly as downloaded. **Nothing here is committed to GitHub** — `.gitignore` excludes the whole directory except this file.

Files in this directory are **never modified**. Phase 1B writes its output to `data/processed/`.

## Status

**Empty.** The dataset has not been downloaded.

The environment used for Phase 1A blocks outbound connections to `huggingface.co` (`x-deny-reason: host_not_allowed`), so acquisition must be run on a machine with network access.

## Source

| Field | Value |
|---|---|
| Dataset | Mental Health Text Classification Dataset (4-Class) |
| Repository | `ourafla/Mental-Health_Text-Classification_Dataset` |
| URL | https://huggingface.co/datasets/ourafla/Mental-Health_Text-Classification_Dataset |
| License | `cc-by-4.0` as tagged. Upstream licensing **not verified** — see `docs/DATASET_SELECTION.md` §15 |
| Acquisition date | Not yet acquired |

## Download method

```bash
pip install -r requirements.txt
python src/download_dataset.py --accept-license
```

The `--accept-license` flag is required. Running without it prints the licence notice and exits, so that acquiring this data is a deliberate act rather than a side effect.

To pin an exact revision:

```bash
python src/download_dataset.py --accept-license --revision <commit-sha>
```

The script writes `data/raw/ACQUISITION.json` recording the repository, requested and resolved revision, acquisition timestamp, and the size and SHA-256 of every file retrieved. That file is the reproducibility record and is also gitignored.

## Expected files

| Filename | Reported contents |
|---|---|
| `mental_heath_unbanlanced.csv` | Main corpus, reported 48,945 rows |
| `mental_health_combined_test.csv` | Balanced test split, reported 992 rows |
| `mental_health_feature_engineered.csv` | Feature-engineered subset |

The first filename misspells both "health" and "unbalanced". That is the provider's actual filename — do not correct it in code.

## Actual files

**None.** To be filled from `ACQUISITION.json` after download:

| Filename | Size (bytes) | SHA-256 | Status |
|---|---|---|---|
| `mental_heath_unbanlanced.csv` | — | — | Not acquired |
| `mental_health_combined_test.csv` | — | — | Not acquired |
| `mental_health_feature_engineered.csv` | — | — | Not acquired |

## After downloading

```bash
python src/data_loader.py --json evidence/data/validation_report.json
pytest tests/ -v
```

The four real-data tests are skipped while this directory is empty and run automatically once the main file is present.
