# Risk Layer (Experimental)

Runs EXP-060 (calibration) and EXP-061 (test evaluation) · Code: `src/risk.py`, `src/risk_evaluation.py` · Evidence: `evidence/risk/` · Calibrator: `models/risk_calibrator.joblib`

> **Experimental, not clinically validated.** The model's four outputs are dataset categories from forum sources, not diagnoses, and they have no validated severity order. This layer adds an explicit design assumption on top of them so that the synopsis's Low / Moderate / High indicator can be built and measured. A Low band never means a person is safe, and a High band is not a suicide-risk assessment.

Every number below is copied from `evidence/risk/calibration_fit.json` or `evidence/risk/risk_evaluation.json`.

## 1. Design

The structure follows `docs/architecture.md` (risk layer and crisis rule layer). All design values were fixed before the test split was used.

| Step | Definition | Value |
|---|---|---|
| Calibration | Multinomial logistic regression on the four LinearSVC decision scores, fitted on 5-fold out-of-fold scores over train+val | 20 parameters, seed 42 |
| Risk score | Σ calibrated probability × category weight | Normal 0, Anxiety 0.5, Depression 0.5, Suicidal 1 |
| Band | Thresholds on the score | Low < 0.25 ≤ Moderate < 0.75 ≤ High |
| Borderline | Score within a margin of a threshold | ± 0.05 |
| Band confidence | Probability of the categories behind the band | Low: Normal · Moderate: Anxiety + Depression · High: Suicidal |
| Abstention | No band shown | confidence < 0.5, or no input word in the vocabulary |
| Crisis rule | Regular expressions for explicit self-harm language, OR-gated with the band | 11 patterns (`CRISIS_PATTERNS`) |

**Why these values.** The weights give the score a fixed meaning: 0 looks like Normal text, 0.5 like Anxiety or Depression text, 1 like Suicidal text. The thresholds are the midpoints between those anchors, so a text split between two neighbouring anchors gets the band of the more probable one (tested in `tests/test_risk.py`). Anxiety and Depression share a weight because the data gives no basis to order them. The confidence floor of 0.5 means a band is shown only when its own categories hold a majority of the probability.

**Why calibrate.** LinearSVC scores are not probabilities. The saved model was trained on all of train+val, so there was no held-out data left to calibrate it on. Instead, the same pipeline was refitted in 5 folds, and each text's scores came from the fold that did not train on it. The calibrator was fitted to those scores and then applied to the saved model. The test split was not used.

**The crisis rule never changes the band.** It decides only whether support information is shown. A model false negative cannot suppress it. Negated phrases ("I'm not suicidal") also match, deliberately: a false alarm only shows a supportive message. No helpline numbers are shown, because README §10 requires them to be verified against official sources first. `VERIFIED_RESOURCES` in `src/risk.py` is where verified entries go.

## 2. Calibration

| Data | Probabilities | ECE (top label) | Brier | Log loss |
|---|---|---:|---:|---:|
| Train+val, out-of-fold (44,041) | Softmax of raw scores | 0.1765 | 0.3528 | 0.6809 |
| | Calibrated | 0.0030 | 0.2897 | 0.5135 |
| **Test (4,893)** | Softmax of raw scores | 0.1763 | 0.3356 | 0.6510 |
| | **Calibrated** | **0.0098** | **0.2731** | **0.4836** |

The raw scores are under-confident (mean top probability 0.62 for 79.8% accuracy). After calibration, mean confidence is 0.80 for 80.3% accuracy. The calibrator's most probable category matches the LinearSVC prediction on 95.4% of test texts (227 texts differ), and its accuracy is slightly higher (80.32% vs 79.81%). The dashboard notes when the two disagree. This is a by-product of calibration, not a new model result.

![Reliability diagram](../evidence/risk/reliability_diagram.png)

## 3. Bands on the test split (EXP-061)

"Expected band" comes from the dataset label (Normal → Low, Anxiety/Depression → Moderate, Suicidal → High). This is the same assumption the layer makes, so agreement measures consistency with the dataset labels, not clinical validity.

| Dataset label | Low | Moderate | High | Mean score |
|---|---:|---:|---:|---:|
| Normal | 1,643 | 161 | 11 | 0.077 |
| Anxiety | 21 | 508 | 3 | 0.479 |
| Depression | 59 | 1,126 | 241 | 0.598 |
| Suicidal | 27 | 381 | 712 | 0.773 |

| Measure | Test | Out-of-fold (train+val) |
|---|---:|---:|
| Band agreement | 81.5% | 80.7% |
| Band macro-F1 | 0.798 | 0.787 |
| Suicidal texts banded High | 63.6% | 60.0% |
| Suicidal texts banded Low | 2.4% | 3.0% |
| Normal texts banded High | 0.6% | 0.4% |
| Borderline | 11.2% (agreement 54.6% vs 84.9% elsewhere) | 11.6% |
| Abstained (confidence floor) | 5.8% | 6.2% |
| Agreement when a band is shown / when abstained | 84.6% / 31.6% | 83.8% / 33.9% |

The borderline flag and the abstention state both pick out the uncertain cases: agreement is much lower inside them. Abstention also improves the agreement of what remains, so both numbers are reported, as `docs/architecture.md` requires. The abstention rate above counts the confidence floor only. A further 24 test texts (0.5%) contain no vocabulary word; the dashboard abstains on those too.

Sensitivity of the confidence floor, measured on out-of-fold data only (the floor was not tuned on test):

| Floor | Abstained | Agreement when banded | Agreement when abstained |
|---:|---:|---:|---:|
| 0.4 | 3.8% | 82.8% | 25.5% |
| **0.5 (used)** | **6.2%** | **83.8%** | **33.9%** |
| 0.6 | 16.3% | 87.2% | 47.3% |
| 0.7 | 28.1% | 90.8% | 54.7% |

![Risk score by dataset label](../evidence/risk/risk_score_by_label.png)

## 4. Crisis rule (OR-gate)

| Dataset label | Rule fires | Support shown (rule or High band) |
|---|---:|---:|
| Normal | 0.1% | 0.7% |
| Anxiety | 1.7% | 2.3% |
| Depression | 18.2% | 28.1% |
| Suicidal | 47.4% | 75.2% |

Of the 408 Suicidal-labelled test texts that the score did not band High, the rule caught 130. That raises the share of Suicidal texts that show support information from 63.6% to 75.2%. It also fires on 18% of Depression texts, which mention self-harm often (EXP-120 found suicide phrases in 14.5% of them).

### Support resources

When support is shown, the message is followed by resources from `VERIFIED_RESOURCES` in `src/risk.py`. Each entry carries the official source URL and the date it was checked:

| Resource | Contact | Source | Verified |
|---|---|---|---|
| Tele-MANAS, National Tele Mental Health Programme (Govt. of India) | Toll-free 14416 or 1-800-891-4416 | https://telemanas.mohfw.gov.in/home | 2026-11-30 |

Only official government pages count as a source. Re-check the page before every demo and have the project guide confirm the list; numbers change.

## 4a. The same layer on BERT (EXP-062)

The fine-tuned BERT can feed the layer instead of the SVM (`src/bert_service.py`). Its probabilities are softmax(logits / T), T = 1.306 fitted on the validation logits (test ECE 0.013). Every other value is unchanged, and nothing was tuned on test.

| Test split, n = 4,893 | BERT | SVM (EXP-061) |
|---|---:|---:|
| Agreement with label-implied band | 88.0% | 81.5% |
| Band macro-F1 | 0.871 | 0.798 |
| Suicidal banded High | 81.6% | 63.6% |
| Suicidal banded Low | 1.3% | 2.4% |
| Normal banded High | 0.8% | 0.6% |
| Borderline | 6.6% | 11.2% |
| Abstained (confidence floor) | 1.5% | 5.8% |
| Suicidal not banded High (caught by crisis rule) | 206 (45) | 408 (130) |
| Support shown, Suicidal / Normal texts | 85.6% / 0.9% | 75.2% / 0.7% |

A sub-word model has no out-of-vocabulary case, so BERT abstains only through the confidence floor. Evidence: `evidence/risk/bert_risk_evaluation.json`.

## 5. Findings

1. Calibration works and holds on unseen data: test ECE drops from 0.176 to 0.010.
2. Bands agree with the dataset labels on 81.5% of test texts. Most disagreement is Depression ↔ Suicidal, which is the classifier's main error (EXP-120). The risk layer cannot fix what the classifier confuses.
3. **About one Suicidal-labelled text in three (36%) is not banded High**, and 2.4% are banded Low. The crisis rule recovers about a third of the missed ones. Neither is a safety guarantee, and this is the main reason the indicator must stay experimental.
4. Uncertainty is visible: borderline and abstained texts are the ones most likely to be wrong.
5. A better classifier helps the layer directly: on BERT, the share of Suicidal texts that miss the High band falls from 36% to 18%, with almost no change in false alarms on Normal texts (EXP-062). It is still not a safety guarantee.

## 6. Limitations

- The weights, thresholds, margin and floor are design values with no clinical validation. The "expected band" used for evaluation comes from the same assumption.
- One dataset, labels from forum categories, single run.
- The crisis rule is a short English pattern list. It misses indirect or code-mixed language and fires on negations.
- Only one verified resource (Tele-MANAS, India) is listed. Users elsewhere need their local services, which the general support message points to.

## 7. Reproducing

```bash
python src/risk.py               # EXP-060: fit the calibrator (about 30 s)
python src/risk_evaluation.py    # EXP-061: test evaluation and figures
python src/bert_risk_evaluation.py   # EXP-062: the layer on BERT (needs the saved EXP-040 test logits)
python -m pytest tests/test_risk.py -q
```
