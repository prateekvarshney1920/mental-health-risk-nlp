# data/

Datasets live here locally. **Nothing in this directory is committed to GitHub** apart from this file.

`.gitignore` excludes every data file by default. If you ever find a dataset staged for commit, something has gone wrong — stop and check before pushing.

## Why datasets are not committed

1. **Licensing.** Most mental health corpora are distributed under terms that forbid redistribution. Pushing them to a public repository breaches those terms.
2. **Restricted corpora.** SMHD, RSDD and the CLPsych shared-task data require a signed data use agreement with the holding institution. These must **never** appear in this repository, in any form, including samples or derived files containing original text.
3. **Privacy.** Social media corpora contain text written by real people who did not consent to its appearance in a student repository.
4. **Size.** Git handles large binary and text corpora badly.

## What gets committed instead

- This README
- `DATASET_CARD.md` — written in Phase 1, describing what was used and where to get it
- Split definition files, **if** they contain row identifiers only and no original text
- Aggregate statistics: class counts, length distributions

## Directory layout, from Phase 1

```
data/
├── README.md              this file
├── DATASET_CARD.md        written in Phase 1
├── raw/                   as downloaded, never modified
├── processed/             output of preprocessing
└── splits/                train / validation / test
```

## What the dataset card must record

Phase 1 is not complete until every line below is filled.

| Field | Why |
|---|---|
| Dataset name | Identification |
| Version or release | Datasets change; a result without a version is not reproducible |
| Source URL | Provenance |
| Download / access date | Pins which version was used |
| Licence and terms | Determines what may be published and redistributed |
| DUA status | Applied, granted, refused, or not required |
| Number of records | Reported in the paper |
| Label schema | What the classes mean |
| Class distribution | Reported, and it determines whether class weighting is needed |
| Text length statistics | Informs the maximum sequence length |
| Known limitations | Label noise, platform bias, self-reported diagnoses |
| File hashes | Confirms the same file is in use later |

## Obtaining datasets

Datasets are downloaded by hand by a team member, who records the access date and reads the licence. No download script is committed, because a script invites someone to acquire data without reading the terms attached to it.

Restricted corpora requiring a data use agreement are requested through the project guide, and the request date and outcome are recorded in the dataset card whether or not access is granted.

## Status

**Phase 0: this directory is empty by design.** No dataset has been acquired. Acquisition begins in Phase 1.
