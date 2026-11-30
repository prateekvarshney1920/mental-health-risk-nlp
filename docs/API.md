# Backend API

Phase 7 · Code: `src/api.py`, `src/session_store.py`, `src/bert_service.py` · Tests: `tests/test_api.py`, `tests/test_bert_serving.py`

A local HTTP service that exposes the saved model, its explanations, the experimental risk layer and the session trend. It is a research prototype: every response carries the disclaimer, and nothing it returns is a diagnosis.

```bash
uvicorn src.api:app --host 127.0.0.1 --port 8000
```

Interactive documentation: http://127.0.0.1:8000/docs. Set `MHRNLP_SESSION_DB` to move the session database (default `data/api_sessions.sqlite3`, gitignored).

## Endpoints

| Method | Path | Purpose |
|---|---|---|
| GET | `/v1/health` | Whether the model and calibrator loaded; `models.bert` says whether BERT can be used and, if not, why |
| GET | `/v1/model?name=svm\|bert` | Model description and verified test metrics, read from evidence files |
| POST | `/v1/analyze` | Category, decision scores, risk indicator, support flag, explanation |
| POST | `/v1/sessions` | Start a session; returns a token shown once |
| POST | `/v1/sessions/entries` | Analyse a text and add its score to the session; returns the trend |
| GET | `/v1/sessions/trend` | The session's trend so far |
| DELETE | `/v1/sessions` | Delete the session and all its entries |
| POST | `/v1/explain` | Full-detail explanation as the dashboard shows it: `coefficient` (every category) or `lime`/`shap` (one category, per-token weights) |
| POST | `/v1/risk` | The full experimental risk assessment |

Session endpoints take the token in the `X-Session-Token` header.

`POST /v1/analyze` body:

```json
{"text": "My exams start next week and I feel restless all the time.", "explain": "coefficient", "top_n": 10}
```

`explain` is `none`, `coefficient` (exact, fast), `lime` or `shap` (a second or two). `text` is 1–5,000 characters.

### Choosing the model

Every scoring request (`/v1/analyze`, `/v1/explain`, `/v1/risk`, `/v1/sessions/entries`) accepts `"model": "svm"` (default) or `"model": "bert"`, and every response names the model that scored it.

- BERT is the optional extra (README, "Optional: serve BERT"). It loads on the first request that asks for it (about 10 s). If torch, transformers or the checkpoint are missing, BERT requests get **503** with the reason; the API never answers them with the SVM instead.
- For BERT, `decision_scores` are logits, `known_terms` is `null` (a sub-word model has no vocabulary-coverage check), and `explain` defaults to `none`. `coefficient` is rejected with **422**: that exact decomposition exists only for the linear model. `lime` and `shap` work, with capped budgets (500 LIME samples, at most 1,000 SHAP evaluations): about 2 to 20 s on an Apple-silicon GPU.
- Risk probabilities for BERT are `softmax(logits / T)` with T = 1.306 fitted on validation logits. Weights, thresholds, abstention and the crisis rule are unchanged (EXP-062).
- A session should use one model throughout; the dashboard starts a new session when the model is switched.

Response (abridged):

```json
{
  "category": "Anxiety",
  "decision_scores": {"Anxiety": 1.70, "Depression": -1.28, "Normal": -2.29, "Suicidal": -1.11},
  "known_terms": 18,
  "risk": {"score": 0.50, "band": "Moderate", "score_band": "Moderate", "confidence": 1.00,
           "borderline": false, "abstained": false, "abstain_reason": null,
           "probabilities": {"Anxiety": 1.00, "Depression": 0.00, "Normal": 0.00, "Suicidal": 0.00},
           "note": "Experimental indicator, not clinically validated. …"},
  "model": "svm",
  "support": {"show": false, "reason": "none", "message": null, "resources": []},
  "explanation": {"method": "coefficient", "label": "Anxiety",
                  "towards": [{"term": "restless", "weight": 1.99}],
                  "away": [{"term": "my exams", "weight": -0.06}], "note": "…"},
  "disclaimer": "Academic research prototype. …"
}
```

Values are rounded to two decimals, from the saved model with `top_n` 1. The sentence contains the Anxiety artefact word "restless" (`docs/ANXIETY_ARTIFACT_INVESTIGATION.md`), which is why the model is so confident.

## Privacy and safety rules

| Rule | How it is enforced | Test |
|---|---|---|
| Text is never stored | The session table has no text column; only score, band, abstained and crisis flags are written | `test_session_flow_stores_no_text`, `test_store_keeps_only_hashed_token_and_scores` |
| Text and tokens never in logs or URLs | No path parameters; token in a header; the app logs nothing itself | `test_session_token_required_and_not_in_urls`; uvicorn access log checked by hand |
| A database copy cannot reach a session | Only the SHA-256 of the token is stored | `test_store_keeps_only_hashed_token_and_scores` |
| Sessions do not linger | 24-hour expiry, purged on every access; client can delete | `test_store_expiry_and_delete` |
| No silent fallback | Missing model or calibrator → 503 on scoring endpoints | `test_no_silent_fallback_when_model_missing` |
| Explanations are labelled | Every explanation carries `method` | `test_explanation_methods_are_named` |
| No unverified crisis numbers | `resources` come only from `VERIFIED_RESOURCES` (src/risk.py), each with its official source URL and verification date (Tele-MANAS, checked 2026-11-30 on telemanas.mohfw.gov.in) | `test_crisis_language_shows_support_with_only_verified_resources` |
| No silent model switch | BERT unavailable → 503 with the reason; SVM unaffected | `test_bert_unavailable_is_503_never_a_fallback` |
| Localhost only | Binds to 127.0.0.1; no CORS headers | — |

## Dashboard in API mode

```bash
uvicorn src.api:app --host 127.0.0.1 --port 8000
MHRNLP_API_URL=http://127.0.0.1:8000 streamlit run app/streamlit_app.py
```

With `MHRNLP_API_URL` set, every score, explanation and trend comes from the API (`src/api_client.py`) and the dashboard only displays them; it shows "Scoring: backend API" under the title. If the API is unreachable or reports the model unavailable, the dashboard stops with an error and offers no text box: it never scores text itself. Without the variable it runs in-process, as before. Results are identical in both modes (`tests/test_api_client.py`). In API mode the trend's scores live in the API's session store; the text previews in the trend table stay in the browser session only.

## Not yet

- No authentication or rate limiting: do not expose it beyond the local machine.
- SQLite is a prototype store; the PostgreSQL decision is open.
- BERT inference is synchronous: a long LIME/SHAP request on BERT holds a worker for up to about 20 s.
