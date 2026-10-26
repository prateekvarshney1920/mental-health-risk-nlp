# Dataset Card

Phase 1A · Prepared 2 October 2026 · Updated 26 October 2026 with measurements from the downloaded files (`evidence/data/validation_report.json`, `evidence/data/preprocessing_report.json`)

Fields marked **[NOT VERIFIED]** could not be checked against the source. Measured values come from the local copies, whose SHA-256 checksums are recorded in `evidence/data/preprocessing_report.json`.

| Field | Value | Status |
|---|---|---|
| Dataset name | Mental Health Text Classification Dataset (4-Class) | Source fact |
| Source | Hugging Face Hub | Source fact |
| URL | https://huggingface.co/datasets/ourafla/Mental-Health_Text-Classification_Dataset | Source fact |
| Repository id | `ourafla/Mental-Health_Text-Classification_Dataset` | Source fact |
| Provider | Attributed on the page to Mukherjee, P. (2025) | Source fact |
| License | `cc-by-4.0` as tagged on the repository | Source fact |
| Version / revision | Revision `e47ef4f68a0d28d9f174cb8af2323400b14f1a73` appears in the page's dataset-viewer error output. **Whether this is the current HEAD is [NOT VERIFIED]** — record the resolved SHA at download time | Partly verified |
| Language | Tagged English. See the translation-artefact note in `DATASET_SELECTION.md` §5 | Source fact + inference |
| Task | 4-class text classification | Source fact |
| Labels | `Suicidal`, `Depression`, `Anxiety`, `Normal` | Source fact |
| Record count | Reported 48,945 (main) + 992 (test). Measured: main file 49,612 rows with 48,945 unique texts; test file 992 rows | Measured |
| Columns | Main file: `Unique_ID`, `text`, `status`. Test file: `text`, `status`. **9,600 main-file rows (19.4%) have an empty `Unique_ID`**, so rows cannot all be traced by ID | Measured |
| Total size | Reported 50.1 MB across the repository | Source fact |
| Downloads | Page reported 333 downloads in the preceding month, as observed 2 Oct 2026 | Source fact |

## Files

| Filename | Reported contents | Reported columns |
|---|---|---|
| `mental_heath_unbanlanced.csv` | 48,945 samples, natural class imbalance | `text`, `status` |
| `mental_health_combined_test.csv` | 992 samples, 248 per class | `text`, `status` |
| `mental_health_feature_engineered.csv` | Feature-engineered subset | `Unique_ID`, `text`, `status` + engineered features |

The filename `mental_heath_unbanlanced.csv` contains the provider's typographical errors in both "health" and "unbalanced". Code must reference it exactly as published.

## Provenance

A derived dataset. The provider states it collects no new data from individuals and is assembled by downloading, cleaning and merging three public resources, then relabelling into a unified four-class scheme. Only processed, relabelled and re-split samples are redistributed; users are directed to obtain raw data from the original sources.

| Source dataset | Attributed to | URL |
|---|---|---|
| Suicide and Depression Detection | Nikhileswar Komati (Kaggle) | https://www.kaggle.com/datasets/nikhileswarkomati/suicide-watch |
| Sentiment Analysis for Mental Health | Suchintika Sarkar (Kaggle) | https://www.kaggle.com/datasets/suchintikasarkar/sentiment-analysis-for-mental-health |
| Reddit Mental Health Classification | Murarka, Radhakrishnan & Ravichandran (2021) | https://github.com/amurark/mental-health-detection |

**[NOT VERIFIED]** The licences of these three sources, and whether they permit the redistribution performed by the derived dataset. License/provenance requires further verification.

## Preprocessing already performed by the provider

As described on the dataset page:

- Rows with missing `text` or `status` dropped
- Texts deduplicated within and across sources
- Regex-based normalisation: whitespace cleanup, formatting fixes
- Extremely short and excessively long texts filtered out
- Original labels mapped to four classes; unmappable labels — stress, bipolar, personality disorder, PTSD, mixed, ambiguous — discarded
- Main file preserves natural imbalance; test file built from a held-out pool, deduplicated, then each class downsampled to 248

**[INFERENCE]** Because filtering by length has already been applied upstream, the length distribution we observe will be truncated and will not represent the original posts. Worth stating when we report length statistics.

## Limitations stated by the provider

- Labels derive from subreddit context and creators' heuristics, not clinical diagnoses
- Mostly Reddit and similar platforms; limited generalisation to other domains
- No demographic metadata; bias cannot be quantified
- Text may contain distressing content including self-harm and suicide mentions

## Limitations identified by this project

- Possible machine-translation artefacts concentrated in the Anxiety class — see `DATASET_SELECTION.md` §5. Unmeasured.
- Published column list for the feature-engineered file is incomplete — see `DATASET_SELECTION.md` §14.
- Two of three sources are Reddit suicide-related corpora; cross-source overlap not independently confirmed.

## Ethical considerations

The provider directs users to confine use to controlled research and educational environments, to avoid auto-labelling individuals in high-stakes contexts without expert oversight, and to follow institutional ethics guidance.

This project adds: no data is redistributed through our repository; no human-subject data is collected; the four labels are treated as classification categories and never as diagnoses or severity levels.

## Intended use in this project

Training and comparative evaluation of text classifiers for an academic research prototype. Not deployed. Not clinical.

`mental_health_feature_engineered.csv` will **not** be used for model training — its `polarity`, `subjectivity` and `has_*_keyword` columns are pre-computed sentiment and lexicon signals, and training on them would not test our research question.

## Citation

The provider asks that both the original datasets and the derived dataset be cited.

**Original datasets, as listed by the provider:**

- Komati, N. *Suicide and Depression Detection* [Dataset]. Kaggle. https://www.kaggle.com/datasets/nikhileswarkomati/suicide-watch
- Sarkar, S. *Sentiment Analysis for Mental Health* [Dataset]. Kaggle. https://www.kaggle.com/datasets/suchintikasarkar/sentiment-analysis-for-mental-health
- Murarka, A., Radhakrishnan, B., & Ravichandran, S. (2021). *Detection and Classification of Mental Illnesses on Social Media using RoBERTa* [Dataset and code]. GitHub. https://github.com/amurark/mental-health-detection

**Derived dataset, as stated on the page:**

- Mukherjee, P. (2025). *Mental Health Text Classification Dataset (4-Class)* [Dataset]. Hugging Face Hub. https://huggingface.co/datasets/ourafla/Mental-Health_Text-Classification_Dataset

**[NOT VERIFIED]** No DOI is published for the derived dataset. The Murarka et al. paper should be located and cited in its published form before it appears in our references — we have not done so, and the citation above is the provider's wording, not a verified bibliographic record.
