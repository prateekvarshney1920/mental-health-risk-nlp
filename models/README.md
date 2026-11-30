# models/

## baseline_linear_svc.joblib

The Phase 2 baseline used by the demo dashboard: a scikit-learn `Pipeline` of
`TfidfVectorizer` (word 1–2-grams, `min_df=3`, `max_df=0.95`, `sublinear_tf=True`,
`max_features=100000`) and `LinearSVC(C=1.0, max_iter=2000, dual="auto", random_state=42)`.

| Field | Value |
|---|---|
| Produced by | `python src/baseline.py` (run EXP-021 in `docs/experiment-log.md`) |
| Trained on | `data/processed/train.csv` + `data/processed/val.csv` (44,041 rows) |
| Evaluated on | `data/processed/test.csv` (4,893 rows), results in `evidence/experiments/` |
| Class order (`clf.classes_`) | Anxiety, Depression, Normal, Suicidal |
| Saved with | scikit-learn 1.9.1, NumPy 2.x, Python 3.12.10 (Windows 11) |
| Size | 7,175,176 bytes |
| SHA-256 | `ec8004a2d84fdca202d7c6459ea12a80d1fadefdc902ff539d138dccbdfd2675` |

### Why it is tracked in Git

It is small (about 7 MB), the dashboard needs it, and it cannot be re-created
bit-for-bit under a different scikit-learn version: 19,902 terms tie at the
`max_features` cutoff, and other versions break those ties differently.

### Loading requirements

Use the pinned environment (`requirements.txt` / `requirements.lock.txt`):
scikit-learn **1.9.1** and NumPy **2.x**. The pickle references `numpy._core`, so it
cannot be loaded under NumPy 1.x, and other scikit-learn versions raise
`InconsistentVersionWarning`.

Verify the file before use:

```bash
shasum -a 256 models/baseline_linear_svc.joblib
```

### Re-creating it

`python src/baseline.py` (scikit-learn 1.9.1, processed splits present) retrains both
baselines, re-runs selection on validation and overwrites this file and the evidence.
Check the new SHA-256 and confusion matrix against the values above before relying on
it. A re-run is a new experiment and gets a new log entry.

## risk_calibrator.joblib

The experimental risk layer's calibrator (`docs/RISK_LAYER.md`): a dict holding a
multinomial `LogisticRegression` that maps the baseline's four decision scores to
probabilities, plus the base model's file name and class order.

| Field | Value |
|---|---|
| Produced by | `python src/risk.py` (run EXP-060) |
| Fitted on | 5-fold out-of-fold LinearSVC scores over train+val (44,041 rows); test not used |
| Applies to | `baseline_linear_svc.joblib` only (checked on load) |
| Saved with | scikit-learn 1.9.1, NumPy 2.x, Python 3.12.6 (macOS arm64) |
| Size | 1,330 bytes |
| SHA-256 | `93dc3a9766ec182503dbce8be3b5ebb738c29122c5b21935faf8725eeda0caf1` |

Not clinically validated. Refitting reproduces it under the pinned environment.

## Optional BERT checkpoint (EXP-040)

Fine-tuned `bert-base-uncased`, needed only to serve BERT in the API and dashboard
(`src/bert_service.py`). **Not tracked in Git** (about 440 MB; `models/*` is ignored).
Without it, BERT is simply not offered and everything else works.

| Field | Value |
|---|---|
| Produced by | `src/bert_train.py` on Google Colab (T4), EXP-040; best checkpoint of a run that stopped during epoch 3 |
| Location | `models/bert/bert-base-uncased/checkpoint/` |
| Files | `config.json`, `model.safetensors`, `tokenizer.json`, `tokenizer_config.json`, `special_tokens_map.json`, `vocab.txt` (plus `val_logits.npy`, `test_logits.npy`) |
| Class order (`id2label`) | Anxiety, Depression, Normal, Suicidal (checked on load) |
| `model.safetensors` size | 437,964,800 bytes |
| `model.safetensors` SHA-256 | `2a05f3d712aafe906abf99256e6f90cd6c6b8f40ef85a7d0ab16924e77b4c5a9` |
| Risk calibration | softmax(logits / T), T = 1.306, read from `evidence/experiments/bert_vs_svm.json` |
| Local check | Loaded on macOS (MPS), the first 256 test texts give the same predicted class as the Colab logits (max logit difference 0.03) |

### Getting it

The team's copy is in the project Google Drive folder `mental-health-risk-nlp/EXP-040/checkpoint`.
Download the `checkpoint` folder (Drive zips it), then extract it so the files land in
`models/bert/bert-base-uncased/checkpoint/`. Or re-create it with
`notebooks/bert_finetune_colab.ipynb` (a new run will differ slightly).

Verify:

```bash
shasum -a 256 models/bert/bert-base-uncased/checkpoint/model.safetensors
python -m pytest tests/test_bert_serving.py -q     # includes a check against the saved test logits
```
