# Dataset Selection

Phase 1A · Prepared 2 October 2026

Every statement below is tagged:

- **[SOURCE FACT]** — stated on the dataset's own documentation page, quoted or paraphrased from it
- **[PROJECT DECISION]** — a choice made by this project team
- **[INFERENCE]** — our reading of the evidence, which could be wrong
- **[NOT VERIFIED]** — we have not been able to check this

---

## 1. Dataset name

**[SOURCE FACT]** Mental Health Text Classification Dataset (4-Class)

## 2. Source

**[SOURCE FACT]** Hugging Face Hub, repository `ourafla/Mental-Health_Text-Classification_Dataset`. Attributed on the dataset page to Mukherjee, P. (2025).

## 3. Official dataset URL

**[SOURCE FACT]** https://huggingface.co/datasets/ourafla/Mental-Health_Text-Classification_Dataset

## 4. License

**[SOURCE FACT]** The repository is tagged `cc-by-4.0`.

**[SOURCE FACT]** The dataset page states that only processed, relabelled and re-split samples are redistributed there, and that users must obtain the original raw data from the source links if needed.

**[NOT VERIFIED]** Whether the three underlying source datasets permit the redistribution that this derived dataset performs. See §15.

## 5. Language

**[SOURCE FACT]** Tagged English.

**[INFERENCE — IMPORTANT]** The preview rows for the Anxiety class read as machine-translated Indonesian rather than natively written English. Observed in the public preview: untranslated Indonesian tokens (`GAMAU`, `GUNDAH GULANA`, `bgsd`, `ngde`, `cak`, `wehhh`), Indonesian discourse particles, and phrasing patterns characteristic of automatic translation ("restless and restless", "Already worried about picking up the phone"). This is our reading of 100 preview rows, not a measured finding. See §13 and the open question in §18.

## 6. Task

**[SOURCE FACT]** Text classification, 4-class.

## 7. Labels

**[SOURCE FACT]** `Suicidal`, `Depression`, `Anxiety`, `Normal`.

**[SOURCE FACT]** Label derivation, as described by the provider: Suicidal from posts explicitly labelled suicide or suicidal ideation; Depression from posts labelled depression; Anxiety from anxiety-related categories; Normal from control or non-suicide posts. Samples whose original labels could not be clearly mapped — stress, bipolar, personality disorder, PTSD, mixed or ambiguous — were discarded.

## 8. Reported dataset size

**[SOURCE FACT]** As stated on the dataset page:

| File | Reported size | Reported contents |
|---|---|---|
| `mental_heath_unbanlanced.csv` | 48,945 samples | Main training corpus, natural class imbalance. Columns `text`, `status` |
| `mental_health_combined_test.csv` | 992 samples, 248 per class | Balanced held-out test split. Columns `text`, `status` |
| `mental_health_feature_engineered.csv` | Not stated | Feature-engineered subset. Columns `Unique_ID`, `text`, `status` plus numeric features |

**[SOURCE FACT]** Total file size reported as 50.1 MB. Size category tagged `10K<n<100K`.

Note the filename `mental_heath_unbanlanced.csv` — the provider's spelling of both "health" and "unbalanced" is incorrect in the actual filename. Code must use the misspelling.

## 9. Actual downloaded dataset size

**[NOT VERIFIED]** The dataset has not been downloaded. The development environment used for this phase blocks outbound connections to `huggingface.co` (`x-deny-reason: host_not_allowed`), so no file has been retrieved or inspected.

Every actual count — rows, columns, label frequencies, missing values, duplicates, text lengths — is therefore **unverified**. `src/data_loader.py` exists to produce these numbers and must be run on a machine with network access before Phase 1B begins.

## 10. Dataset provenance

**[SOURCE FACT]** A derived dataset. The provider states it does not collect new data from individuals, and is built by downloading, cleaning and merging three existing public resources, then relabelling into a unified four-class scheme.

## 11. Original datasets named by the provider

**[SOURCE FACT]**

| Source | Attributed to | Described as | URL |
|---|---|---|---|
| Suicide and Depression Detection | Nikhileswar Komati, Kaggle | Reddit posts from suicide-related communities, labelled suicidal vs non-suicidal / depression vs control | https://www.kaggle.com/datasets/nikhileswarkomati/suicide-watch |
| Sentiment Analysis for Mental Health | Suchintika Sarkar, Kaggle | Short statements labelled normal, depression, suicide, anxiety, stress, bipolarity, personality disorder and others | https://www.kaggle.com/datasets/suchintikasarkar/sentiment-analysis-for-mental-health |
| Reddit Mental Health Classification | Murarka, Radhakrishnan & Ravichandran (2021) | Reddit posts labelled ADHD, Anxiety, Bipolar, Depression, PTSD, None. Released with "Detection and Classification of Mental Illnesses on Social Media using RoBERTa" | https://github.com/amurark/mental-health-detection |

**[NOT VERIFIED]** None of the three source datasets has been independently inspected by this project. Their individual licences have not been checked.

## 12. Intended use

**[SOURCE FACT]** The provider states the dataset is intended for research and education only, and that it is not a clinical tool and must not be used for real-world diagnosis, triage or crisis intervention.

**[SOURCE FACT]** Out-of-scope uses listed by the provider: clinical decision-making, diagnosis or risk assessment; any deployment influencing real-world medical, therapeutic or crisis-intervention workflows; individual-level profiling, surveillance or moderation without appropriate human review and safeguards.

**[PROJECT DECISION]** Our intended use — training and comparing text classifiers for an academic research prototype, with no deployment and no human-subject data — falls inside the provider's stated primary uses.

## 13. Known limitations

**[SOURCE FACT]** Limitations stated by the provider:

- Labels are derived from subreddit context and dataset creators' heuristics, not formal clinical diagnoses.
- Content is mostly from Reddit and similar platforms; models may not generalise to clinical notes, private messages or other domains.
- No reliable demographic metadata exists, so demographic, cultural or linguistic bias cannot be quantified.
- Text may contain distressing content including mentions of self-harm or suicide.

**[INFERENCE]** Three further limitations we identify, each requiring verification once the files are in hand:

1. **Possible translation artefacts in the Anxiety class.** See §5. If one class originates from translated text and the others do not, a classifier can separate the classes on translation style rather than on emotional content. This would inflate every metric we report and would be invisible without explicitly checking for it. This is precisely the spurious-correlation failure our project's motivation section argues against, so finding it in our own training data would be a serious problem — and an interesting one to report.
2. **Possible overlap between source corpora.** Two of the three sources are Reddit suicide-related corpora. The provider states deduplication was applied, but we have not confirmed it across the released files.
3. **Documentation does not match the file.** See §14.

## 14. Documentation discrepancy found

**[SOURCE FACT]** The dataset page lists seven feature columns for `mental_health_feature_engineered.csv`: `text_length`, `word_count`, `num_urls`, `num_emojis`, `num_special_chars`, `num_excess_punct`, `avg_word_length`.

**[SOURCE FACT]** The dataset viewer error on the same page reports the file actually carrying 18 feature columns beyond `Unique_ID`, `text` and `status`, naming additionally: `stopword_ratio`, `type_token_ratio`, `polarity`, `subjectivity`, `noun_ratio`, `verb_ratio`, `adj_ratio`, `adv_ratio`, `has_suicidal_keyword`, `has_stress_keyword`, `has_help_keyword`.

**[SOURCE FACT]** The same error reports `has_suicidal_keyword`, `has_stress_keyword` and `has_help_keyword` typed as string, not boolean.

**[INFERENCE]** The published column list is incomplete. This matters for two reasons. First, any work relying on the documented column list will break. Second, `polarity` and `subjectivity` are sentiment scores and the three `has_*_keyword` columns are lexicon flags — if either were ever used as model input, the model would be partly reading a pre-computed sentiment signal rather than the text, which would not be a fair test of our research question.

**[PROJECT DECISION]** We will not use `mental_health_feature_engineered.csv` for model training. Our project trains on raw text. The file may be inspected during EDA for cross-checking, but its engineered features will not enter any model.

## 15. Redistribution considerations

**[SOURCE FACT]** The derived dataset is tagged CC BY 4.0, which on its face permits redistribution with attribution.

**[NOT VERIFIED]** Whether that tag is compatible with the terms of the three underlying sources. Kaggle datasets carry their own per-dataset licences, which we have not checked; the Murarka et al. repository carries its own terms, which we have not checked. A CC BY 4.0 tag applied by a downstream re-publisher does not by itself establish that the upstream terms permitted the redistribution.

**License/provenance requires further verification.**

**[PROJECT DECISION]** Regardless of how that resolves, this project does not redistribute the dataset. No data file is committed to our repository. `.gitignore` excludes the `data/` directory. Anyone reproducing our work downloads from the original source themselves. This keeps us outside the unresolved question entirely.

## 16. Why this dataset is relevant

**[PROJECT DECISION]** Four reasons:

1. It is openly available with no data use agreement, unlike SMHD, RSDD and CLPsych 2019, all of which require signed agreements we may not obtain within the project timeline.
2. Its four classes support multi-class rather than binary classification, which matches our objective of graded output rather than polarity.
3. It is large enough to fine-tune a transformer and small enough to train on Google Colab.
4. It ships a pre-balanced held-out test file, which gives a clean evaluation surface alongside the naturally imbalanced training corpus.

## 17. Why this dataset does NOT establish clinical risk

**[SOURCE FACT]** The provider states the labels are not formal diagnoses and that the dataset is not a clinical tool.

**[PROJECT DECISION]** The four labels are **classification labels describing the forum or category a post came from**. They are not severity levels, not diagnoses, and not risk levels. Specifically, this project will **not** map:

```
Anxiety    → Moderate risk      NOT PERMITTED
Depression → High risk          NOT PERMITTED
Suicidal   → High risk          NOT PERMITTED
```

Such a mapping would assert a severity ordering the dataset does not contain and the provider explicitly disclaims. Any risk-scoring methodology this project later adopts will be designed and justified separately, in Phase 4, and documented as a research construct.

Until then, the project's output is a four-class text classification, described as such.

## 18. Decision status

**[PROJECT DECISION]** **Accepted as the primary dataset candidate, conditional on verification.**

Three conditions must be satisfied before Phase 1B closes:

| # | Condition | Resolves |
|---|---|---|
| C1 | Download the files and run `src/data_loader.py`; record every actual count | §9 |
| C2 | Check the Anxiety class for translation artefacts against the other three classes | §5, §13 |
| C3 | Record the resolved revision SHA at download time | Reproducibility |

**Open question requiring the project guide's input:** if C2 confirms that the Anxiety class is systematically translated while the others are not, we should decide whether to proceed with all four classes and report the confound as a limitation, or drop to three classes. Our preliminary view is that proceeding and reporting it is the more honest and more interesting option, but this is a decision that affects every downstream result and should not be made silently.

---

## Status

Phase 1A: documentation complete, acquisition blocked, validation code written and unit-tested against fixtures. No real data has been inspected.
