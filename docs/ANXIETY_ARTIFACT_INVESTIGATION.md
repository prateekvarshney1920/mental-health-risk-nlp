# Anxiety Class — Possible Translation Artefact

Run EXP-002 · 2026-10-26 · Script: `src/anxiety_artifact_check.py` · Evidence: `evidence/data/anxiety_artifact_check.json`

## Question

`docs/DATASET_SELECTION.md` §5 reported that preview rows of the Anxiety class read like machine-translated Indonesian: untranslated tokens and phrasing such as "restless and restless". That was a reading of 100 preview rows. This investigation measures the suspicion on all 48,934 usable rows. **No data was removed or relabelled.**

## Measurements (all usable rows)

| Signal | Anxiety | Depression | Normal | Suicidal |
|---|---:|---:|---:|---:|
| Rows | 5,325 | 14,258 | 18,151 | 11,200 |
| Texts with ≥1 Indonesian marker word | 0.08% (4) | 0.02% (3) | 0.07% (13) | 0.00% |
| Texts with ≥2 distinct markers | 0.02% (1) | 0 | 0 | 0 |
| "X and X" self-repetition (e.g. "restless and restless") | 3.15% | 3.30% | 0.45% | 3.78% |
| Texts containing "restless" | **5.28%** | 0.12% | 0.01% | 0.05% |
| Median length (words) | 98 | 88 | 12 | 81 |

Marker words are a fixed list of distinctively Indonesian or colloquial tokens (`INDONESIAN_MARKERS` in the script). Per-word counts are in the evidence file. The tokens quoted in the dataset selection notes (*gamau, gundah, gulana, bgsd, ngde, wehhh*) all occur in a single Anxiety text.

**Post-hoc model check (test split, saved model, not used for any model choice).** Anxiety recall is 100% for the 31 Anxiety test texts containing "restless" and 75.8% for the other 501.

## What the evidence supports

1. **Untranslated Indonesian text is rare.** Confirmed, but at about 0.1% of Anxiety texts, with similar rates in Normal. Untranslated text cannot account for the Anxiety class's behaviour.
2. **The "restless and restless" repetition is not distinctive of Anxiety.** The "X and X" pattern is as common in Depression and Suicidal. As a class-level signal it is not evidence of translation.
3. **"restless" is a strong, class-specific lexical cue.** It is about 44 times more frequent in Anxiety than in Depression, it is the model's highest-weighted Anxiety feature (`baseline_results.json`), and texts containing it are always classified as Anxiety. This is consistent with a translation artefact (for example, one Indonesian word rendered consistently as "restless"), but also with a community or source-specific vocabulary. The data cannot tell these apart.
4. **The upstream source of each row is unknown.** The files have no source column, and 9,600 of the 49,612 raw rows (19.4%) have no `Unique_ID`. Rows cannot be traced to one of the three upstream datasets.

## Status

**Unresolved, but bounded.** Overt untranslated text is negligible. A dataset-specific shortcut ("restless") is measurable and affects about 5% of Anxiety texts, which raises the Anxiety score. Anxiety results and explanations should be reported with this caveat. The 100% vs 75.8% recall gap shows that part of the Anxiety F1 (0.813) rests on this cue.

## Not done, and why

- **No removal or relabelling.** There is no reliable row-level criterion, and removal would change the evaluation population after the fact.
- **No retraining without the cue.** An ablation (training without "restless") would be a new experiment with its own log entry. It is a reasonable follow-up for the paper, but out of scope for the demo.
- **No contact with the upstream provider** to confirm the provenance of the Anxiety rows.

## Reproduce

```bash
python src/anxiety_artifact_check.py
```
