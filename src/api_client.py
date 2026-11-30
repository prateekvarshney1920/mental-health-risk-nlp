"""Client for the backend API (src/api.py), used by the dashboard in API mode.

It returns the same objects the in-process functions return (PredictionExplanation,
RiskAssessment, MethodExplanation, TrendPoint), so the dashboard renders both modes with
one code path. It never scores anything itself: if the API cannot be reached or answers
with an error, it raises ApiError and the dashboard shows that error (no fallback).
"""

from __future__ import annotations

from typing import Any

import httpx

from src.explain import ClassExplanation, PredictionExplanation, TermContribution
from src.risk import RiskAssessment
from src.temporal import TrendPoint
from src.xai import MethodExplanation, WordWeight

TIMEOUT_S = 120.0  # LIME/SHAP on BERT re-score the text hundreds of times
# Tests set this to a fastapi TestClient so the dashboard can be exercised without a server.
_OVERRIDE_HTTP: httpx.Client | None = None


class ApiError(RuntimeError):
    """The API was unreachable or returned an error. Never answered by local scoring."""


def _terms(items: list[dict[str, Any]]) -> list[TermContribution]:
    return [TermContribution(t["term"], t["tfidf"], t["coefficient"], t["contribution"]) for t in items]


def prediction_from_dict(d: dict[str, Any]) -> PredictionExplanation:
    per_class = {
        label: ClassExplanation(label, c["decision_score"], c["intercept"], c["contribution_total"],
                                _terms(c["positive"]), _terms(c["negative"]))
        for label, c in d["per_class"].items()
    }
    return PredictionExplanation(d["input_text"], d["model_input"], d["predicted_label"], list(d["classes"]),
                                 dict(d["decision_scores"]), int(d["n_known_terms"]), per_class, d["note"])


def risk_from_dict(d: dict[str, Any]) -> RiskAssessment:
    keys = ("probabilities", "predicted_label", "risk_score", "score_band", "band", "confidence", "borderline",
            "nearest_threshold", "abstained", "abstain_reason", "crisis_matches", "note")
    return RiskAssessment(**{k: d[k] for k in keys})


def method_from_dict(d: dict[str, Any]) -> MethodExplanation:
    return MethodExplanation(
        method=d["method"], label=d["label"],
        words=[WordWeight(w["word"], w["weight"]) for w in d["words"]],
        tokens=[(t[0], t[1]) for t in d["tokens"]],
        base_value=d["base_value"], model_score=d["model_score"], fit_quality=d["fit_quality"], seconds=d["seconds"],
    )


def bert_prediction_from_dict(d: dict[str, Any], text: str) -> PredictionExplanation:
    """A /v1/analyze answer for model 'bert' in the same shape as src.bert_service.bert_prediction."""
    from src.preprocess import normalize_text

    scores = {str(k): float(v) for k, v in d["decision_scores"].items()}
    return PredictionExplanation(text, normalize_text(text), d["category"], list(scores), scores, -1, {},
                                 "Fine-tuned BERT logits; explained with LIME and SHAP only.")


class ApiClient:
    def __init__(self, base_url: str, http: httpx.Client | None = None, model: str = "svm"):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.http = http or _OVERRIDE_HTTP or httpx.Client(base_url=self.base_url, timeout=TIMEOUT_S)

    def _call(self, method: str, path: str, token: str | None = None, **kw) -> Any:
        headers = {"X-Session-Token": token} if token else None
        try:
            r = self.http.request(method, path, headers=headers, **kw)
        except httpx.HTTPError as e:
            raise ApiError(f"Cannot reach the API at {self.base_url}: {type(e).__name__}") from e
        if r.status_code >= 400:
            try:
                detail = r.json().get("detail")
            except ValueError:
                detail = r.text[:200]
            raise ApiError(f"API error {r.status_code}: {detail}")
        return r.json() if r.content else None

    # ---- scoring -----------------------------------------------------------
    def health(self) -> dict[str, Any]:
        return self._call("GET", "/v1/health")

    def explain_prediction(self, text: str, top_n: int = 10) -> PredictionExplanation:
        if self.model == "bert":
            d = self._call("POST", "/v1/analyze", json={"text": text, "model": "bert", "explain": "none"})
            return bert_prediction_from_dict(d, text)
        return prediction_from_dict(self._call("POST", "/v1/explain", json={"text": text, "method": "coefficient", "top_n": top_n}))

    def assess_risk(self, text: str) -> RiskAssessment:
        return risk_from_dict(self._call("POST", "/v1/risk", json={"text": text, "model": self.model}))

    def method(self, name: str, text: str, label: str) -> MethodExplanation:
        return method_from_dict(self._call("POST", "/v1/explain", json={"text": text, "method": name, "label": label,
                                                                       "top_n": 100, "model": self.model}))

    # ---- sessions ------------------------------------------------------------
    def new_session(self) -> str:
        return self._call("POST", "/v1/sessions")["session_token"]

    def add_entry(self, token: str, text: str) -> None:
        self._call("POST", "/v1/sessions/entries", token=token, json={"text": text, "explain": "none", "model": self.model})

    def trend(self, token: str) -> tuple[list[TrendPoint], list[bool], str]:
        d = self._call("GET", "/v1/sessions/trend", token=token)
        points = [TrendPoint(p["index"], p["score"], p["smoothed"], p["band"], p["smoothed_band"], p["event"])
                  for p in d["points"]]
        return points, [p["abstained"] for p in d["points"]], d["summary"]

    def delete_session(self, token: str) -> None:
        self._call("DELETE", "/v1/sessions", token=token)
