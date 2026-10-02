# Data Dictionary

Phase 1A · 2 October 2026

> **Status: NOT VERIFIED AGAINST THE ACTUAL FILES.**
> The dataset has not been downloaded — `huggingface.co` is unreachable from the
> environment used for this phase. Everything below is compiled from the dataset
> page and from the column schema exposed in that page's dataset-viewer error
> output. **It is a provisional dictionary.** Run `python src/data_loader.py`
> after downloading and correct every entry against what the files actually hold.

---

## `mental_heath_unbanlanced.csv` — main corpus

Reported 48,945 rows. Actual: **[NOT VERIFIED]**

| Column | Reported dtype | Description | Missing-value behaviour | Example value type | Possible values |
|---|---|---|---|---|---|
| `text` | string | Cleaned post or statement text | Provider states rows with missing text were dropped. **Unverified** | Free text, English as tagged | Unbounded |
| `status` | string | Final 4-class label | Provider states rows with missing labels were dropped. **Unverified** | Categorical string | `Suicidal`, `Depression`, `Anxiety`, `Normal` |

## `mental_health_combined_test.csv` — balanced test split

Reported 992 rows, 248 per class. Actual: **[NOT VERIFIED]**

Same two columns, same types, as reported.

## `mental_health_feature_engineered.csv` — feature-engineered subset

Row count not reported. Actual: **[NOT VERIFIED]**

The published column list for this file is **incomplete**. The dataset page documents 7 feature columns; the viewer error reports 21 columns in total. The table below merges both, and the Source column records where each came from.

| Column | Reported dtype | Description | Possible values | Source of this entry |
|---|---|---|---|---|
| `Unique_ID` | double | Row identifier | Numeric | Viewer schema |
| `text` | string | Cleaned post | Free text | Both |
| `status` | string | 4-class label | `Suicidal`, `Depression`, `Anxiety`, `Normal` | Both |
| `text_length` | double | Number of characters | Non-negative | Both |
| `word_count` | double | Whitespace-separated tokens | Non-negative | Both |
| `num_urls` | double | Count of URL patterns | Non-negative | Both |
| `num_emojis` | double | Count of emoji characters | Non-negative | Both |
| `num_special_chars` | double | Count of non-alphanumeric characters | Non-negative | Both |
| `num_excess_punct` | double | Repeated punctuation sequences | Non-negative | Both |
| `avg_word_length` | double | Mean characters per word | Non-negative | Both |
| `stopword_ratio` | double | Proportion of stopwords | **[NOT VERIFIED]**, presumably 0–1 | Viewer schema only |
| `type_token_ratio` | double | Lexical diversity | **[NOT VERIFIED]**, presumably 0–1 | Viewer schema only |
| `polarity` | double | Sentiment polarity score | **[NOT VERIFIED]**, tool not documented | Viewer schema only |
| `subjectivity` | double | Sentiment subjectivity score | **[NOT VERIFIED]**, tool not documented | Viewer schema only |
| `noun_ratio` | double | Proportion of nouns | **[NOT VERIFIED]** | Viewer schema only |
| `verb_ratio` | double | Proportion of verbs | **[NOT VERIFIED]** | Viewer schema only |
| `adj_ratio` | double | Proportion of adjectives | **[NOT VERIFIED]** | Viewer schema only |
| `adv_ratio` | double | Proportion of adverbs | **[NOT VERIFIED]** | Viewer schema only |
| `has_suicidal_keyword` | **string** | Lexicon flag | **[NOT VERIFIED]** — typed string, not boolean; actual values unknown | Viewer schema only |
| `has_stress_keyword` | **string** | Lexicon flag | **[NOT VERIFIED]** | Viewer schema only |
| `has_help_keyword` | **string** | Lexicon flag | **[NOT VERIFIED]** | Viewer schema only |

### Note on this file

`polarity` and `subjectivity` are pre-computed sentiment scores, and the three `has_*_keyword` columns are pre-computed lexicon flags. The tools that produced them are not documented.

**Project decision:** this file is not used for model training. Training on a pre-computed sentiment score would mean the model partly reads another tool's sentiment judgement rather than the text, which does not test our research question. The file may be read during EDA for cross-checking only.

## Columns to confirm on download

`src/data_loader.py` reports the actual column list for every file. Confirm in particular:

1. Whether the two main files carry only `text` and `status`, or additional columns
2. Whether `Unique_ID` is unique, and whether it is stable across files
3. The actual values in the three `has_*_keyword` string columns
4. Whether any column contains missing values despite the provider's stated cleaning
