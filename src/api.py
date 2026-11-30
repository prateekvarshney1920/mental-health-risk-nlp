"""Backend API (Phase 7): the model, explanations, risk layer and session trend as a
local HTTP service.

Run from the repository root:

    uvicorn src.api:app --host 127.0.0.1 --port 8000

Interactive documentation is served at http://127.0.0.1:8000/docs.

Design rules (docs/architecture.md)
-----------------------------------
- All scoring happens here; a client only displays. If the model or calibrator cannot
  be loaded the service answers 503: it never falls back to another scorer.
- Every explanation carries the name of the method that produced it.
- Text is processed in memory and never stored or logged. Sessions store scores only,
  under a hashed token (src/session_store.py). The token travels in the
  `X-Session-Token` header, never in a URL, so it does not end up in access logs.
- Every response carries the disclaimer. Support information comes from the
  independent crisis rule and the High band; helpline numbers are returned only from
  `VERIFIED_RESOURCES` in src/risk.py (official source and verification date each).
- Two models: `svm` (TF-IDF + LinearSVC, default, always required) and `bert`
  (optional extra, src/bert_service.py). BERT loads on first use; if its packages or
  checkpoint are missing, requests for it get 503 with the reason. Never a silent
  switch to the other model: every response names the model that scored it.
- Binds to localhost by default and adds no CORS headers.
"""

from __future__ import annotations

import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from pydantic import BaseModel, Field, field_validator

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.explain import DEFAULT_MODEL_PATH, explain_prediction, load_model  # noqa: E402
from src.bert_service import BERT_NOTE, LazyBert, method_kwargs  # noqa: E402
from src.risk import (  # noqa: E402
    CALIBRATOR_PATH,
    CLASSES,
    RISK_NOTE,
    SUPPORT_MESSAGE,
    VERIFIED_RESOURCES,
    assess_from_probabilities,
    assess_risk,
    assess_risk_logits,
    load_calibrator,
)
from src.session_store import MAX_ENTRIES, SessionFull, SessionNotFound, SessionStore  # noqa: E402
from src.temporal import TREND_ALPHA, TREND_DELTA, TREND_NOTE, analyse_trend, summarise_trend  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DB = REPO_ROOT / "data" / "api_sessions.sqlite3"  # data/ is gitignored
MAX_CHARS = 5000
API_VERSION = "1.1.0"
ModelName = Literal["svm", "bert"]
MODEL_DESCRIPTIONS = {"svm": "TF-IDF (word 1-2-grams) + LinearSVC", "bert": "Fine-tuned bert-base-uncased"}
DISCLAIMER = (
    "Academic research prototype. Outputs are dataset categories and an experimental, not "
    "clinically validated indicator. Not a diagnosis, not a suicide-risk assessment and not "
    "a substitute for professional support."
)


# ---------------------------------------------------------------------------
# Schemas
# ---------------------------------------------------------------------------
class TextIn(BaseModel):
    text: str = Field(..., min_length=1, max_length=MAX_CHARS, description="Text to analyse; never stored.")
    model: ModelName = Field("svm", description="'svm' (default) or 'bert' (optional; 503 if not installed).")

    @field_validator("text")
    @classmethod
    def not_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("Text is empty.")
        return v


class AnalyzeIn(TextIn):
    # Default: 'coefficient' for svm, 'none' for bert (no exact decomposition exists for it).
    explain: Literal["none", "coefficient", "lime", "shap"] | None = None
    top_n: int = Field(10, ge=1, le=25)


class ExplainIn(TextIn):
    """Full-detail explanation, as the dashboard displays it."""
    method: Literal["coefficient", "lime", "shap"] = "coefficient"
    label: Literal["Anxiety", "Depression", "Normal", "Suicidal"] | None = None  # lime/shap; default: predicted
    top_n: int = Field(10, ge=1, le=100)


class Term(BaseModel):
    term: str
    weight: float


class Explanation(BaseModel):
    method: Literal["coefficient", "lime", "shap"]
    label: str
    towards: list[Term]
    away: list[Term]
    note: str


class Support(BaseModel):
    show: bool
    reason: Literal["crisis_language", "high_band", "none"]
    message: str | None
    resources: list[dict[str, str]]


class Risk(BaseModel):
    score: float
    band: Literal["Low", "Moderate", "High"] | None
    score_band: Literal["Low", "Moderate", "High"]
    confidence: float
    borderline: bool
    abstained: bool
    abstain_reason: str | None
    probabilities: dict[str, float]
    note: str


class AnalyzeOut(BaseModel):
    model: ModelName
    category: str
    decision_scores: dict[str, float]  # svm: LinearSVC scores; bert: logits
    known_terms: int | None  # svm only: input terms in the TF-IDF vocabulary
    risk: Risk
    support: Support
    explanation: Explanation | None
    disclaimer: str = DISCLAIMER


class SessionOut(BaseModel):
    session_token: str
    expires_at: str
    max_entries: int = MAX_ENTRIES
    note: str = "Keep this token: it is shown once and is the only way to reach this session."


class TrendPointOut(BaseModel):
    index: int
    score: float
    smoothed: float
    band: str
    smoothed_band: str
    event: Literal["rise", "fall"] | None
    abstained: bool


class TrendOut(BaseModel):
    points: list[TrendPointOut]
    summary: str
    settings: dict[str, float]
    note: str = TREND_NOTE


class EntryOut(BaseModel):
    analysis: AnalyzeOut
    trend: TrendOut


# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------
def _iso(ts: float) -> str:
    return datetime.fromtimestamp(ts, tz=timezone.utc).isoformat()


def create_app(model=None, calibrator=None, store: SessionStore | None = None, bert=None) -> FastAPI:
    """``bert``: an object with ``get() -> (model, calibrator)``, ``loaded`` and
    ``unavailable_reason()``; defaults to the lazily loaded checkpoint."""
    app = FastAPI(
        title="Mental Health Sentiment and Early Risk Prediction API",
        version=API_VERSION,
        description=DISCLAIMER,
    )
    state = {"model": model, "calibrator": calibrator, "error": None,
             "store": store or SessionStore(os.environ.get("MHRNLP_SESSION_DB", DEFAULT_DB)),
             "bert": bert if bert is not None else LazyBert()}
    if model is None:
        try:
            state["model"] = load_model(DEFAULT_MODEL_PATH)
            state["calibrator"] = load_calibrator(CALIBRATOR_PATH)
        except Exception as e:  # reported by /v1/health and as 503 on scoring endpoints
            state["error"] = f"{type(e).__name__}: {e}"
    app.state.svc = state

    def scorer(s, name: str):
        """(model, calibrator) for the requested model, or 503 with the reason."""
        if name == "svm":
            if s["model"] is None or s["calibrator"] is None:
                raise HTTPException(503, f"Model not available ({s['error'] or 'not loaded'}). No fallback scoring is used.")
            return s["model"], s["calibrator"]
        try:
            return s["bert"].get()
        except RuntimeError as e:
            raise HTTPException(503, f"{e}. Install requirements-bert.txt and the EXP-040 checkpoint "
                                     "(see README), or use model 'svm'. No fallback scoring is used.")

    def check_method(name: str, method: str | None) -> None:
        if name == "bert" and method == "coefficient":
            raise HTTPException(422, "The exact coefficient explanation exists only for the linear 'svm' "
                                     "model. Use 'lime' or 'shap' for 'bert'.")

    def analyse(s, text: str, explain: str | None, top_n: int, name: str = "svm") -> AnalyzeOut:
        explain = explain or ("coefficient" if name == "svm" else "none")
        check_method(name, explain)
        m_obj, cal = scorer(s, name)
        if name == "svm":
            exp = explain_prediction(m_obj, text, top_n=top_n)
            r = assess_risk(m_obj, cal, text)
            label, scores, known = exp.predicted_label, exp.decision_scores, exp.n_known_terms
        else:
            from src.preprocess import normalize_text

            model_input = normalize_text(text)
            if not model_input:
                raise HTTPException(422, "Text is empty after normalisation.")
            logits = m_obj.decision_function([model_input])
            probs = cal.predict_proba(logits)[0]
            r = assess_from_probabilities(dict(zip(CLASSES, map(float, probs))), model_input)
            scores = {str(c): float(v) for c, v in zip(m_obj.classes_, logits[0])}
            label, known = max(scores, key=scores.get), None
        if r.crisis_flag:
            support = Support(show=True, reason="crisis_language", message=SUPPORT_MESSAGE,
                              resources=[{"name": n, "contact": c, "source": src, "verified": v}
                                         for n, c, src, v in VERIFIED_RESOURCES])
        elif r.show_support:
            support = Support(show=True, reason="high_band", message=SUPPORT_MESSAGE,
                              resources=[{"name": n, "contact": c, "source": src, "verified": v}
                                         for n, c, src, v in VERIFIED_RESOURCES])
        else:
            support = Support(show=False, reason="none", message=None, resources=[])
        explanation = None
        if explain == "coefficient":
            c = exp.per_class[label]
            explanation = Explanation(
                method="coefficient", label=label,
                towards=[Term(term=t.term, weight=t.contribution) for t in c.positive[:top_n]],
                away=[Term(term=t.term, weight=t.contribution) for t in c.negative[:top_n]],
                note=exp.note)
        elif explain in ("lime", "shap"):
            from src.xai import XAI_NOTE, lime_explain, shap_explain

            m = (lime_explain if explain == "lime" else shap_explain)(m_obj, text, label=label,
                                                                    **method_kwargs(name, explain, text))
            explanation = Explanation(
                method=explain, label=label,
                towards=[Term(term=w.word, weight=w.weight) for w in m.positive[:top_n]],
                away=[Term(term=w.word, weight=w.weight) for w in m.negative[:top_n]],
                note=XAI_NOTE)
        return AnalyzeOut(
            model=name,
            category=label,
            decision_scores=scores,
            known_terms=known,
            risk=Risk(score=r.risk_score, band=r.band, score_band=r.score_band, confidence=r.confidence,
                      borderline=r.borderline, abstained=r.abstained, abstain_reason=r.abstain_reason,
                      probabilities=r.probabilities, note=RISK_NOTE),
            support=support,
            explanation=explanation,
        )

    def trend(s, token: str) -> TrendOut:
        stored = s["store"].entries(token)
        pts = analyse_trend([e.risk_score for e in stored])
        return TrendOut(
            points=[TrendPointOut(index=p.index, score=p.score, smoothed=p.smoothed, band=p.band,
                                  smoothed_band=p.smoothed_band, event=p.event, abstained=e.abstained)
                    for p, e in zip(pts, stored)],
            summary=summarise_trend(pts),
            settings={"alpha": TREND_ALPHA, "delta": TREND_DELTA},
        )

    def session_token(x_session_token: str = Header(..., alias="X-Session-Token", min_length=16, max_length=128)) -> str:
        return x_session_token

    @app.get("/", include_in_schema=False)
    def root():
        return {"service": app.title, "version": API_VERSION, "docs": "/docs", "health": "/v1/health",
                "disclaimer": DISCLAIMER}

    @app.get("/v1/health")
    def health(request: Request):
        s = request.app.state.svc
        ok = s["model"] is not None and s["calibrator"] is not None
        reason = s["bert"].unavailable_reason()
        return {"status": "ok" if ok else "unavailable", "model_loaded": ok, "error": s["error"], "version": API_VERSION,
                "models": {"svm": {"available": ok, "loaded": ok, "reason": s["error"]},
                           "bert": {"available": reason is None, "loaded": s["bert"].loaded, "reason": reason}}}

    @app.get("/v1/model")
    def model_info(request: Request, name: ModelName = "svm"):
        from src.evidence import EvidenceError, load_test_results

        s = request.app.state.svc
        if name == "bert":
            import json

            from src.bert_service import BERT_COMPARISON

            reason = s["bert"].unavailable_reason()
            info = {"model": MODEL_DESCRIPTIONS["bert"], "classes": CLASSES, "experiment": "EXP-040",
                    "available": reason is None, "reason": reason, "note": BERT_NOTE, "disclaimer": DISCLAIMER}
            if BERT_COMPARISON.exists():
                d = json.loads(BERT_COMPARISON.read_text())
                info["test_metrics"] = {k: d["bert"]["test_metrics"][k] for k in ("accuracy", "macro_f1", "weighted_f1")
                                        if k in d["bert"]["test_metrics"]}
                info["temperature"] = d["bert_calibration"]["temperature"]
            return info
        scorer(s, "svm")
        info = {"model": MODEL_DESCRIPTIONS["svm"], "classes": [str(c) for c in s["model"].named_steps["clf"].classes_],
                "experiment": "EXP-021", "disclaimer": DISCLAIMER}
        try:
            t = load_test_results()
            info["test_metrics"] = {k: t.metrics[k] for k in ("accuracy", "macro_f1", "weighted_f1")}
            info["test_samples"] = t.n_samples
        except EvidenceError as e:
            info["test_metrics_error"] = str(e)
        return info

    @app.post("/v1/analyze", response_model=AnalyzeOut)
    def analyze(body: AnalyzeIn, request: Request):
        return analyse(request.app.state.svc, body.text, body.explain, body.top_n, body.model)

    @app.post("/v1/explain")
    def explain_full(body: ExplainIn, request: Request):
        """Coefficient (svm only): every category's exact decomposition. LIME/SHAP: one
        category, with per-token weights for highlighting. Always names the method and model."""
        s = request.app.state.svc
        check_method(body.model, body.method)
        m_obj, _ = scorer(s, body.model)
        if body.method == "coefficient":
            return {"method": "coefficient", "model": "svm", **explain_prediction(m_obj, body.text, top_n=body.top_n).to_dict()}
        from dataclasses import asdict

        from src.xai import lime_explain, shap_explain

        m = (lime_explain if body.method == "lime" else shap_explain)(
            m_obj, body.text, label=body.label, **method_kwargs(body.model, body.method, body.text))
        return {**asdict(m), "model": body.model}

    @app.post("/v1/risk")
    def risk_full(body: TextIn, request: Request):
        """The full experimental risk assessment for one text."""
        m_obj, cal = scorer(request.app.state.svc, body.model)
        r = assess_risk(m_obj, cal, body.text) if body.model == "svm" else assess_risk_logits(m_obj, cal, body.text)
        return {**r.to_dict(), "model": body.model}

    @app.post("/v1/sessions", response_model=SessionOut, status_code=201)
    def create_session(request: Request):
        token, expires = request.app.state.svc["store"].create()
        return SessionOut(session_token=token, expires_at=_iso(expires))

    @app.post("/v1/sessions/entries", response_model=EntryOut, status_code=201)
    def add_entry(body: AnalyzeIn, request: Request, token: str = Depends(session_token)):
        s = request.app.state.svc
        result = analyse(s, body.text, body.explain, body.top_n, body.model)
        try:
            s["store"].add(token, result.risk.score, result.risk.score_band, result.risk.abstained,
                           result.support.reason == "crisis_language")
            return EntryOut(analysis=result, trend=trend(s, token))
        except SessionNotFound:
            raise HTTPException(401, "Unknown or expired session.")
        except SessionFull as e:
            raise HTTPException(409, str(e))

    @app.get("/v1/sessions/trend", response_model=TrendOut)
    def get_trend(request: Request, token: str = Depends(session_token)):
        try:
            return trend(request.app.state.svc, token)
        except SessionNotFound:
            raise HTTPException(401, "Unknown or expired session.")

    @app.delete("/v1/sessions", status_code=204)
    def delete_session(request: Request, token: str = Depends(session_token)):
        try:
            request.app.state.svc["store"].delete(token)
        except SessionNotFound:
            raise HTTPException(401, "Unknown or expired session.")

    return app


app = create_app()
