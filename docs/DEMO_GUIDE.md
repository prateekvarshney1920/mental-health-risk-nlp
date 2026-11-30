# Demo Guide — Local Dashboard

How to set up, launch and present the local demo of the TF-IDF + LinearSVC baseline.

## What the demo shows

| Tab | Contents |
|---|---|
| **Classify text** | Text box and **Classify** button → predicted dataset category, the four class decision scores (uncalibrated, not probabilities), and the terms that pushed the score towards or away from any chosen category; on request, LIME and SHAP explanations with the text highlighted word by word |
| **Session trend** | Every classified text in this session in order: entry scores, smoothed trend line, band zones and rise/fall flags (experimental); a button loads an illustrative five-entry sequence |
| **Model results** | Held-out test metrics (4,893 samples), per-category table, confusion matrix (Anxiety, Depression, Normal, Suicidal), validation model-selection margin, all three baselines on validation (incl. Random Forest), the coefficient vs LIME vs SHAP comparison (EXP-080), and the experimental risk layer evaluation (EXP-061) |
| **About & limitations** | Dataset and labels, preprocessing and split, model configuration, limitations, disclaimer |

The disclaimer is shown at the top of every view. Entered text is held in the browser session's memory only, never written to disk, and the app makes no external calls (`.streamlit/config.toml` turns usage statistics off).

## Setup (once)

Requirements: **Python 3.12** and the files tracked in this repository, including `models/baseline_linear_svc.joblib`. The processed datasets are **not** needed to run the app.

```bash
python3.12 -m venv ~/.venvs/mhrnlp
```

```bash
~/.venvs/mhrnlp/bin/pip install -r requirements.lock.txt
```

`requirements.lock.txt` is the exact environment the demo was verified in (macOS arm64). On another platform, use `requirements.txt` instead: it pins **scikit-learn 1.9.1** and **NumPy 2.x**, which the saved model needs.

Check that the model file is intact. The hash must match `models/README.md`:

```bash
shasum -a 256 models/baseline_linear_svc.joblib
```

> **Cloud-synced folders (iCloud Desktop & Documents, OneDrive and similar).** Keep the virtual environment *outside* the synced folder (as above). If the disk is nearly full, the OS can turn project files into online-only placeholders. On 2026-10-26 the model file read back as **0 bytes** in this state. Before a demo, make the project folder available offline. For iCloud, right-click the folder → **Keep Downloaded**, or run `brctl download <path>`. Then re-check the hash.

## Launch

From the repository root:

```bash
~/.venvs/mhrnlp/bin/streamlit run app/streamlit_app.py
```

Open the URL it prints (normally http://localhost:8501). Stop the app with Ctrl+C.

Optional check before presenting (about 1 minute):

```bash
~/.venvs/mhrnlp/bin/python -m pytest tests/test_explain.py tests/test_app.py -q
```

## Suggested demo flow (about 10 minutes)

1. **Disclaimer first.** Point at the banner: this is a text classifier over dataset categories, not a diagnosis or risk assessment.
2. **Model results tab.** Accuracy 79.81%, macro-F1 78.54%, weighted-F1 79.62% on 4,893 held-out texts. The confusion matrix shows the main error, Depression ↔ Suicidal. LinearSVC beat Logistic Regression on validation by only 0.0006, which is effectively a tie.
3. **Classify text tab.** Run the five examples below (copy them from `docs/demo/demo_examples.json`). For each one, show the predicted category, the decision scores and the term tables. Switch the category selector to show what pushes the text *away* from a category.
4. **Explain the explanation.** Each decision score = intercept + Σ (TF-IDF value × learned coefficient). The decomposition is exact for this linear model. It describes the model's scoring, not the writer's state of mind.
3a. **Experimental risk indicator.** Below the scores: risk band, risk score (0–1) and band confidence, with calibrated probabilities. Say clearly that the weights and thresholds are design choices, not clinical cut-offs. Try a mixed text to show the borderline and "no band shown" states, and a text with self-harm language to show the support message from the independent crisis rule.
3b. **Session trend.** Open the tab and press **Load illustrative sequence**: five demo texts from everyday to distressed. The orange dots are single entries; the blue trend line moves more slowly, and a rise is flagged once it climbs 0.25 above its low point. Say clearly that the settings were tuned on synthetic sessions, not real histories.
4a. **LIME and SHAP.** Press **Run LIME and SHAP** for the first example. Blue words pushed the score towards the category, orange away. Point out that "restless" dominates all three methods (the known Anxiety artefact), and that the Results tab shows how faithful each method is: deleting their top 5 words drops the score about ten times more than deleting 5 random words (`docs/EXPLAINABILITY.md`).
4b. **BERT (if installed).** Switch **Model** to *Fine-tuned BERT* (it appears only when the optional extra and checkpoint are installed; see README). Re-run an example: BERT shows logits instead of decision scores, no exact term table, and is explained with LIME and SHAP (about 5 to 20 s). Mention its test macro-F1 of 0.863 against 0.785, and that the same risk settings band 81.6% of Suicidal-labelled texts High against 63.6% for the SVM (EXP-062). Switching model starts a new session trend.
3c. **Support resources.** The support message lists Tele-MANAS (14416 / 1-800-891-4416), verified on the official site on 2026-11-30. **Re-check https://telemanas.mohfw.gov.in/home and have the guide confirm before presenting.**
5. **About tab.** Dataset provenance, the possible Anxiety translation artefact, unverified upstream licences, single-dataset limits.

## Five illustrative examples

Written for this demo, not taken from the dataset, and not clinically validated. "Observed" is what the saved model returned on 2026-10-26. It describes model behaviour, not the correct answer.

| # | Purpose | Text | Observed |
|---|---|---|---|
| 1 | Clear Anxiety case | My exams start next week and I feel restless all the time. My heart races and I keep worrying that something bad will happen. | Anxiety (margin 1.87 over Suicidal) |
| 2 | Depression; function words carry weight | For months I have felt empty and tired. I stopped enjoying the things I used to love and most days I don't want to get out of bed. | Depression (0.50 over Normal); top terms include "and", "to" |
| 3 | Everyday Normal text | Just finished a long run and made pasta with my roommate. Looking forward to the match this weekend! | Normal (0.87 over Depression) |
| 4 | Suicidal category (non-graphic) | I don't see a way out anymore. I have been thinking that everyone would be better off without me. | Suicidal (0.72 over Normal) |
| 5 | Limitation: near-tie | I keep worrying about everything and my heart races before exams. | **Normal**, only 0.013 above Anxiety: the large Normal intercept outweighs the anxiety terms |

Example 5 is deliberate. It shows that the model can be wrong in plausible ways, and that the decision scores make this visible.

Also try an empty submission (friendly validation message) and nonsense text such as `zzqx wqpf` (no known vocabulary, so the prediction comes from intercepts only and the app shows a warning).

## Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `Could not read models/baseline_linear_svc.joblib: the file returned no data` | Cloud-storage placeholder. Make the file available offline (see setup), then check the hash |
| `InconsistentVersionWarning` or `ModuleNotFoundError: numpy._core` | Wrong environment. Use the pinned environment (scikit-learn 1.9.1, NumPy 2.x) |
| `Required files are missing: …` | Run from a complete checkout. The app needs `models/` and `evidence/` |
| `streamlit: command not found` | Use the full path `~/.venvs/mhrnlp/bin/streamlit`, or activate the environment |
| Port 8501 already in use | `~/.venvs/mhrnlp/bin/streamlit run app/streamlit_app.py --server.port 8502` |
| Very slow start or tests | Project files are being re-downloaded from cloud storage. Make the folder available offline |
