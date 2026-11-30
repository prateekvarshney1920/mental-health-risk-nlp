"""Local demo dashboard for the TF-IDF + LinearSVC baseline and, when installed, the
fine-tuned BERT model (optional extra, src/bert_service.py).

Run from the repository root:

    streamlit run app/streamlit_app.py

Everything runs locally: the saved model is loaded from models/, results are read
from evidence/, and entered text is classified in memory only. Nothing is written to
disk, nothing is retrained, and no external service is called.
"""

from __future__ import annotations

import html
import json
import os
import sys
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.evidence import (  # noqa: E402
    RISK_RELIABILITY_PNG,
    RISK_SCORES_PNG,
    TEMPORAL_TRADEOFF_PNG,
    TEST_CM_PNG,
    XAI_DELETION_PNG,
    EvidenceError,
    load_baseline_comparison,
    load_data_summary,
    load_model_config,
    load_model_selection,
    load_risk_summary,
    load_temporal_summary,
    load_test_results,
    load_xai_summary,
    missing_files,
)
from src.explain import DEFAULT_MODEL_PATH, explain_prediction, load_model  # noqa: E402
from src.risk import (  # noqa: E402
    BORDERLINE_MARGIN,
    CALIBRATOR_PATH,
    CONFIDENCE_FLOOR,
    RISK_NOTE,
    RISK_WEIGHTS,
    SUPPORT_MESSAGE,
    THRESHOLDS,
    VERIFIED_RESOURCES,
    assess_risk,
    assess_risk_logits,
    load_calibrator,
)
from src.bert_service import BERT_NOTE, LazyBert, bert_prediction, method_kwargs, missing_requirements  # noqa: E402
from src.temporal import (  # noqa: E402
    MIN_ENTRIES_FOR_TREND,
    TREND_ALPHA,
    TREND_DELTA,
    TREND_NOTE,
    analyse_trend,
    summarise_trend,
)
from src.xai import XAI_NOTE, lime_explain, shap_explain  # noqa: E402
from src.api_client import ApiClient, ApiError  # noqa: E402

# Scoring mode. With MHRNLP_API_URL set (e.g. http://127.0.0.1:8000) every score,
# explanation and trend comes from the backend API and this app only displays them;
# if the API fails, the app shows an error and never scores text itself.
API_URL = os.environ.get("MHRNLP_API_URL", "").strip()

TOP_N = 10
MODEL_DISPLAY_NAMES = {
    "linear_svc": "LinearSVC",
    "logistic_regression": "Logistic Regression",
    "random_forest": "Random Forest",
}
METHOD_NAMES = {"coefficient": "Coefficient (exact)", "lime": "LIME", "shap": "SHAP", "random": "Random words"}
# Blue = pushes towards the category, orange = pushes away (colour-blind safe pair).
TOWARDS_RGB, AWAY_RGB = (33, 102, 172), (230, 97, 1)
# Trend chart: categorical slots 1 and 2 of the reference palette; neutral band zones.
TREND_COLOR, ENTRY_COLOR = "#2a78d6", "#eb6834"
TEXT_SECONDARY = "#52514e"
DEMO_EXAMPLES = REPO_ROOT / "docs" / "demo" / "demo_examples.json"
DEMO_SEQUENCE = [2, 4, 0, 1, 3]  # Normal-sounding first, then increasingly distressed

DISCLAIMER = (
    "**Academic text-classification prototype.** It assigns text to one of four "
    "dataset categories learned from public forum posts. It is **not** a clinical "
    "diagnosis, **not** a validated suicide-risk assessment, and **not** a substitute "
    "for professional support. If you or someone you know is in distress, contact a "
    "qualified professional or local emergency services."
)

st.set_page_config(
    page_title="Mental Health Text Classification — Demo",
    layout="wide",
    initial_sidebar_state="collapsed",
)


@st.cache_resource(show_spinner="Loading saved model…")
def get_model():
    return load_model(DEFAULT_MODEL_PATH)


@st.cache_resource(show_spinner="Loading risk calibrator…")
def get_calibrator():
    """The experimental risk layer is optional: None if the calibrator is absent."""
    if not CALIBRATOR_PATH.exists():
        return None
    return load_calibrator(CALIBRATOR_PATH)


@st.cache_resource(show_spinner="Loading the fine-tuned BERT model (about 10 seconds)…")
def get_bert():
    return LazyBert().get()


class LocalBackend:
    """In-process scoring, for running the dashboard on its own."""

    mode = "in-process"

    def __init__(self, model, calibrator, name="svm"):
        self.model, self.calibrator, self.name = model, calibrator, name
        self.has_risk = calibrator is not None

    def explain(self, text, top_n):
        if self.name == "bert":
            return bert_prediction(self.model, text)
        return explain_prediction(self.model, text, top_n=top_n)

    def risk(self, text):
        if self.name == "bert":
            return assess_risk_logits(self.model, self.calibrator, text)
        return assess_risk(self.model, self.calibrator, text)

    def method(self, name, text, label):
        fn = lime_explain if name == "lime" else shap_explain
        return fn(self.model, text, label=label, **method_kwargs(self.name, name, text))

    def record(self, text):  # the local trend is computed from the in-memory history
        pass

    def reset_session(self):
        pass

    def trend(self, history):
        points = analyse_trend([h["score"] for h in history])
        return points, [h["abstained"] for h in history], summarise_trend(points)


class ApiBackend:
    """All scoring through the backend API; this app only displays."""

    mode = "api"
    has_risk = True

    def __init__(self, client: ApiClient):
        self.client = client
        self.name = client.model

    def explain(self, text, top_n):
        return self.client.explain_prediction(text, top_n)

    def risk(self, text):
        return self.client.assess_risk(text)

    def method(self, name, text, label):
        return self.client.method(name, text, label)

    def _token(self):
        if "api_session" not in st.session_state:
            st.session_state["api_session"] = self.client.new_session()
        return st.session_state["api_session"]

    def record(self, text):
        self.client.add_entry(self._token(), text)

    def reset_session(self):
        token = st.session_state.pop("api_session", None)
        if token:
            try:
                self.client.delete_session(token)
            except ApiError:
                pass  # expired or already gone: nothing stored to delete

    def trend(self, history):
        if "api_session" not in st.session_state:
            return [], [], "No entries yet."
        return self.client.trend(st.session_state["api_session"])


@st.cache_data
def get_evidence():
    return load_test_results(), load_model_selection(), load_model_config(), load_data_summary()


@st.cache_data
def get_optional_evidence():
    try:
        return load_baseline_comparison(), load_xai_summary(), load_risk_summary(), load_temporal_summary()
    except (EvidenceError, KeyError) as e:
        return None, None, None, None, str(e)


def history_entry(text: str, risk, predicted: str) -> dict:
    """One session entry. Held in browser-session memory only; never written to disk."""
    preview = " ".join(text.split())
    return {
        "preview": preview[:70] + ("…" if len(preview) > 70 else ""),
        "predicted": predicted,
        "score": risk.risk_score,
        "band": risk.score_band,
        "abstained": risk.abstained,
    }


def trend_chart(points, history) -> alt.LayerChart:
    rows = []
    for p, h in zip(points, history):
        common = {"Entry": p.index, "Text": h["preview"], "Category": h["predicted"],
                  "Entry score": round(p.score, 3), "Trend": round(p.smoothed, 3),
                  "Entry band": p.band + (" (no band shown)" if h["abstained"] else ""),
                  "Flag": {"rise": "Rise flagged", "fall": "Fall flagged"}.get(p.event, "—")}
        rows.append({**common, "Series": "Entry score", "Value": p.score})
        rows.append({**common, "Series": f"Trend (EWMA, alpha {TREND_ALPHA})", "Value": p.smoothed})
    df = pd.DataFrame(rows)
    series = ["Entry score", f"Trend (EWMA, alpha {TREND_ALPHA})"]
    color = alt.Color("Series:N", scale=alt.Scale(domain=series, range=[ENTRY_COLOR, TREND_COLOR]),
                      legend=alt.Legend(orient="top", title=None))
    x = alt.X("Entry:Q", axis=alt.Axis(tickMinStep=1, format="d", title="Entry", grid=False),
              scale=alt.Scale(domain=[0.5, max(len(points), 2) + 0.5], nice=False))
    y = alt.Y("Value:Q", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(title="Risk score", values=[0, 0.25, 0.5, 0.75, 1], format=".2f"))
    tooltip = ["Entry:Q", "Text:N", "Category:N", "Entry score:Q", "Entry band:N", "Trend:Q", "Flag:N"]

    zones = pd.DataFrame([
        {"lo": 0.0, "hi": 0.25, "Zone": "Low", "fill": "#f6f6f4"},
        {"lo": 0.25, "hi": 0.75, "Zone": "Moderate", "fill": "#eeeeeb"},
        {"lo": 0.75, "hi": 1.0, "Zone": "High", "fill": "#e3e3df"},
    ])
    zone_rects = alt.Chart(zones).mark_rect().encode(
        y="lo:Q", y2="hi:Q", fill=alt.Fill("fill:N", scale=None, legend=None))
    zone_labels = alt.Chart(zones).mark_text(align="left", baseline="top", dx=6, dy=4,
                                             color=TEXT_SECONDARY, fontSize=11).encode(
        y="hi:Q", x=alt.value(0), text="Zone:N")
    line = alt.Chart(df[df.Series == series[1]]).mark_line(strokeWidth=2).encode(x=x, y=y, color=color)
    trend_pts = alt.Chart(df[df.Series == series[1]]).mark_point(filled=True, size=40).encode(
        x=x, y=y, color=color, tooltip=tooltip)
    entry_pts = alt.Chart(df[df.Series == series[0]]).mark_point(
        filled=True, size=90, stroke="white", strokeWidth=2, opacity=1).encode(
        x=x, y=y, color=color, tooltip=tooltip)
    flags = df[(df.Series == series[1]) & (df.Flag != "—")].assign(
        Mark=lambda d: d.Flag.map({"Rise flagged": "▲ rise", "Fall flagged": "▼ fall"}))
    flag_text = alt.Chart(flags).mark_text(dy=-16, fontSize=12, fontWeight="bold", color="#0b0b0b").encode(
        x=x, y=y, text="Mark:N", tooltip=tooltip)
    return (zone_rects + zone_labels + line + trend_pts + entry_pts + flag_text).properties(height=320)


def highlight_html(tokens: list[tuple[str, float]]) -> str:
    """Text with each token shaded by its weight (blue towards, orange away)."""
    peak = max((abs(w) for _, w in tokens), default=0.0) or 1.0
    parts = []
    for tok, w in tokens:
        alpha = min(abs(w) / peak, 1.0) * 0.75
        rgb = TOWARDS_RGB if w > 0 else AWAY_RGB
        style = f"background: rgba({rgb[0]},{rgb[1]},{rgb[2]},{alpha:.2f}); border-radius: 3px;"
        if alpha > 0.45:
            style += " color: white;"
        title = f"{w:+.4f}" if w else ""
        parts.append(f'<span style="{style}" title="{title}">{html.escape(tok)}</span>' if w else html.escape(tok))
    return (
        '<div style="line-height: 1.9; padding: 0.6rem 0.8rem; border: 1px solid rgba(128,128,128,0.3); '
        'border-radius: 6px; max-height: 18rem; overflow-y: auto;">' + "".join(parts) + "</div>"
    )


def words_table(words) -> pd.DataFrame:
    return pd.DataFrame([{"Word": w.word, "Weight": round(w.weight, 4)} for w in words])


def pct(x: float) -> str:
    return f"{x * 100:.2f}%"


def terms_table(items) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "Term": t.term,
                "TF-IDF value": round(t.tfidf, 4),
                "Coefficient": round(t.coefficient, 4),
                "Contribution": round(t.contribution, 4),
            }
            for t in items
        ]
    )


# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
st.title("Mental Health Text Classification")
st.caption(
    "Explainable NLP · TF-IDF + LinearSVC baseline, optional fine-tuned BERT · "
    "Major project, CSE, ABES Engineering College, Ghaziabad"
)
st.warning(DISCLAIMER, icon="⚠️")

absent = missing_files()
if absent or not DEFAULT_MODEL_PATH.exists():
    names = [str(p.relative_to(REPO_ROOT)) for p in absent]
    if not DEFAULT_MODEL_PATH.exists():
        names.append(str(DEFAULT_MODEL_PATH.relative_to(REPO_ROOT)))
    st.error("Required files are missing: " + ", ".join(names))
    st.stop()

MODEL_CHOICES = {"svm": "TF-IDF + LinearSVC (baseline)", "bert": "Fine-tuned BERT"}
try:
    test_results, selection, model_config, data_summary = get_evidence()
    if API_URL:
        health = ApiClient(API_URL).health()
        if health.get("status") != "ok":
            raise ApiError(f"API reports {health.get('status')}: {health.get('error')}")
        bert_info = health.get("models", {}).get("bert", {"available": False, "reason": "API predates BERT support"})
        bert_reason = None if bert_info.get("available") else bert_info.get("reason")
    else:
        missing = missing_requirements()
        bert_reason = ("missing " + ", ".join(missing)) if missing else None
    choices = ["svm"] if bert_reason else ["svm", "bert"]
    if st.session_state.get("model_choice") not in choices:
        st.session_state["model_choice"] = "svm"
    model_name = st.radio("Model", choices, format_func=MODEL_CHOICES.get, horizontal=True, key="model_choice",
                          help="Both models feed the same risk layer, crisis rule and trend. Switching "
                          "model starts a new session, so a trend never mixes the two.")
    if bert_reason:
        st.caption(f"BERT is an optional extra and is not available here ({bert_reason}). See README → Optional BERT.")
    if API_URL:
        backend = ApiBackend(ApiClient(API_URL, model=model_name))
    elif model_name == "bert":
        backend = LocalBackend(*get_bert(), name="bert")
    else:
        backend = LocalBackend(get_model(), get_calibrator())
    if st.session_state.get("active_model", "svm") != model_name:
        backend.reset_session()
        for key in ("explanation", "risk", "xai", "history"):
            st.session_state.pop(key, None)
    st.session_state["active_model"] = model_name
except ApiError as e:
    st.error(f"Scoring service unavailable: {e}. This dashboard is set to use the API and does not score text itself.")
    st.stop()
except (EvidenceError, RuntimeError, TypeError, ValueError, OSError) as e:
    st.error(f"Could not load the model or evidence: {e}")
    st.stop()
st.caption(
    f"Scoring: backend API at {API_URL}" if backend.mode == "api"
    else "Scoring: in-process (set MHRNLP_API_URL to use the backend API)"
)

tab_classify, tab_trend, tab_results, tab_about = st.tabs(
    ["Classify text", "Session trend", "Model results", "About & limitations"]
)

# ---------------------------------------------------------------------------
# A + B. Classification and explanation
# ---------------------------------------------------------------------------
with tab_classify:
    st.subheader("Classify a piece of text")
    st.write(
        "Enter English text. The saved model assigns it to one of four dataset "
        "categories: **Anxiety, Depression, Normal, Suicidal**. Text is processed in "
        "memory only and is not stored."
    )
    with st.form("classify"):
        text = st.text_area(
            "Text to classify",
            height=160,
            placeholder="Type or paste a sentence or short paragraph…",
        )
        submitted = st.form_submit_button("Classify", type="primary")

    if submitted:
        if not text or not text.strip():
            st.session_state.pop("explanation", None)
            st.info("Please enter some text before clicking **Classify**.")
        else:
            # Kept in this browser session's memory only, so changing the category
            # selector below does not discard the result. Never written to disk.
            try:
                st.session_state["explanation"] = backend.explain(text, TOP_N)
                st.session_state["xai"] = {}  # LIME/SHAP results for this text, per category
                st.session_state["risk"] = backend.risk(text) if backend.has_risk else None
                if st.session_state["risk"] is not None:
                    backend.record(text)
                    st.session_state.setdefault("history", []).append(
                        history_entry(text, st.session_state["risk"], st.session_state["explanation"].predicted_label)
                    )
            except ApiError as e:
                for key in ("explanation", "risk"):
                    st.session_state.pop(key, None)
                st.error(f"Scoring service error: {e}")

    exp = st.session_state.get("explanation")
    if exp is not None:
        left, right = st.columns([1, 2])
        with left:
            st.metric("Predicted dataset category", exp.predicted_label)
            if exp.per_class:
                st.caption(
                    f"{exp.n_known_terms} word/phrase feature(s) from this text are in "
                    "the model vocabulary."
                )
            else:
                st.caption(BERT_NOTE)
        with right:
            if exp.per_class:
                st.markdown("**Class decision scores** (uncalibrated LinearSVC scores, not probabilities)")
            else:
                st.markdown("**Class logits** (uncalibrated BERT scores, not probabilities)")
            # A table rather than a bar chart: scores are often all negative, and
            # bars drawn from zero would make the lowest score look the largest.
            ranked = sorted(exp.decision_scores.items(), key=lambda kv: -kv[1])
            top = ranked[0][1]
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "Category": label,
                            "Decision score": round(score, 4),
                            "Gap to top score": round(score - top, 4),
                        }
                        for label, score in ranked
                    ]
                ),
                hide_index=True,
            )
            st.caption(
                "Sorted from highest to lowest; the highest score is the prediction. "
                "Scores are relative, have no fixed scale and can all be negative. A small "
                "gap means the model was close to choosing the next category."
            )

        if exp.per_class and not exp.has_known_terms:
            st.warning(
                "None of the words in this text are in the model vocabulary, so the "
                "prediction comes only from the class intercepts (the model's default "
                "leaning). Treat it as uninformative."
            )

        # ---- Experimental risk indicator (Phase 4) ----
        risk = st.session_state.get("risk")
        if risk is not None:
            st.divider()
            st.subheader("Experimental risk indicator")
            st.caption(RISK_NOTE)
            if risk.show_support:
                st.error(SUPPORT_MESSAGE, icon="💬")
                for name, contact, source, verified in VERIFIED_RESOURCES:
                    st.markdown(f"- **{name}**: {contact} (source: {source}, verified {verified})")
                if risk.crisis_flag:
                    st.caption(
                        "Shown because the text contains self-harm language "
                        f"({', '.join(risk.crisis_matches)}). This rule works independently of "
                        "the model, so it appears even when the model's band is lower."
                    )
                else:
                    st.caption("Shown because the risk score is in the High range.")
            cols = st.columns(3)
            if risk.abstained:
                cols[0].metric("Risk band", "Not shown")
            else:
                cols[0].metric("Risk band", risk.band + (" (borderline)" if risk.borderline else ""))
            cols[1].metric("Risk score", f"{risk.risk_score:.2f}")
            cols[2].metric("Band confidence", f"{risk.confidence:.0%}")
            if risk.abstained:
                st.info(f"**No band is shown.** {risk.abstain_reason}", icon="ℹ️")
            elif risk.borderline:
                st.warning(
                    f"Borderline: the score is within {BORDERLINE_MARGIN} of the "
                    f"{risk.nearest_threshold} threshold, so the text sits between two bands.",
                    icon="↔️",
                )
            left, right = st.columns([1, 1])
            with left:
                st.markdown("**Calibrated category probabilities**")
                st.dataframe(
                    pd.DataFrame(
                        [
                            {"Category": c, "Probability": f"{p:.1%}", "Weight": RISK_WEIGHTS[c]}
                            for c, p in sorted(risk.probabilities.items(), key=lambda kv: -kv[1])
                        ]
                    ),
                    hide_index=True,
                )
                if risk.predicted_label != exp.predicted_label:
                    st.caption(
                        f"After calibration the most probable category is {risk.predicted_label}, "
                        f"while the raw decision scores rank {exp.predicted_label} first: the "
                        "two were close."
                    )
            with right:
                low, high = THRESHOLDS
                st.markdown(
                    "**How it is computed**\n\n"
                    "- Risk score = Σ probability × weight, so it runs from 0 to 1.\n"
                    f"- Low below {low}, Moderate {low} to {high}, High from {high}.\n"
                    "- Band confidence = probability of the categories behind the band "
                    "(Low: Normal; Moderate: Anxiety + Depression; High: Suicidal). "
                    f"Below {CONFIDENCE_FLOOR:.0%} no band is shown.\n"
                    "- Weights and thresholds are design choices, not clinical cut-offs."
                )

        st.divider()
        st.subheader("Why the model scored it this way")
        explain_label = st.selectbox(
            "Show explanation for category",
            exp.classes,
            index=exp.classes.index(exp.predicted_label),
            help="Defaults to the predicted category. Pick another to see what "
            "pushed the text towards or away from it.",
        )
        c = exp.per_class.get(explain_label)
        if c is None:
            st.info(
                "BERT has no exact word-by-word decomposition: its score comes from many "
                "layers of interactions between words. Use LIME and SHAP below, which "
                "estimate each word's effect by removing or masking it.",
                icon="ℹ️",
            )
        else:
            st.markdown(
                f"Decision score for **{explain_label}** = intercept "
                f"`{c.intercept:+.4f}` + sum of word contributions "
                f"`{c.contribution_total:+.4f}` = **`{c.decision_score:+.4f}`**"
            )
            col_pos, col_neg = st.columns(2)
            with col_pos:
                st.markdown(f"**Terms pushing towards {explain_label}**")
                if c.positive:
                    st.dataframe(terms_table(c.positive), hide_index=True)
                else:
                    st.caption("None.")
            with col_neg:
                st.markdown(f"**Terms pushing away from {explain_label}**")
                if c.negative:
                    st.dataframe(terms_table(c.negative), hide_index=True)
                else:
                    st.caption("None.")
            st.info(
                "Contribution = the term's TF-IDF value in this text × the coefficient the "
                "model learned for that term and category. This is an exact decomposition "
                "of the linear model's score (not SHAP or LIME). It shows how the **model** "
                "scored the words. It does not reveal the writer's actual mental state or "
                "the cause of their feelings.",
                icon="ℹ️",
            )

        # ---- LIME and SHAP (model-agnostic, computed on request) ----
        st.divider()
        st.subheader(f"LIME and SHAP explanations for {explain_label}")
        st.write(
            "Both methods treat the model as a black box: they remove or mask words, "
            "re-score the text, and estimate how much each word moved the "
            f"**{explain_label}** decision score. They take a second or two for the "
            "baseline and around 5 to 20 seconds for BERT, so they run only when requested."
        )
        xai_cache = st.session_state.setdefault("xai", {})
        if st.button(f"Run LIME and SHAP for {explain_label}", key="run_xai"):
            with st.spinner("Perturbing the text and re-scoring it…"):
                try:
                    xai_cache[explain_label] = {
                        "lime": backend.method("lime", exp.model_input, explain_label),
                        "shap": backend.method("shap", exp.model_input, explain_label),
                    }
                except ApiError as e:
                    st.error(f"Scoring service error: {e}")
        results = xai_cache.get(explain_label)
        if results is not None:
            for key in ("lime", "shap"):
                r = results[key]
                if key == "lime":
                    st.markdown(
                        f"**LIME** · surrogate fit R² = `{r.fit_quality:.3f}` "
                        f"(1 = the local linear surrogate matches the model exactly) · "
                        f"{r.seconds:.1f}s"
                    )
                else:
                    st.markdown(
                        f"**SHAP** · base value `{r.base_value:+.4f}` + sum of token values "
                        f"`{sum(v for _, v in r.tokens):+.4f}` = model score "
                        f"`{r.model_score:+.4f}` · {r.seconds:.1f}s"
                    )
                st.markdown(highlight_html(r.tokens), unsafe_allow_html=True)
                col_pos, col_neg = st.columns(2)
                with col_pos:
                    st.caption(f"{METHOD_NAMES[key]}: words pushing towards {explain_label}")
                    if r.positive:
                        st.dataframe(words_table(r.positive[:TOP_N]), hide_index=True)
                    else:
                        st.caption("None.")
                with col_neg:
                    st.caption(f"{METHOD_NAMES[key]}: words pushing away from {explain_label}")
                    if r.negative:
                        st.dataframe(words_table(r.negative[:TOP_N]), hide_index=True)
                    else:
                        st.caption("None.")
            st.caption(
                "Shading: blue pushed the score towards the category, orange away from it; "
                "darker means a larger effect. Hover a word to see its weight."
            )
            st.info(XAI_NOTE, icon="ℹ️")

# ---------------------------------------------------------------------------
# Session trend (Phase 6, experimental)
# ---------------------------------------------------------------------------
with tab_trend:
    st.subheader("Session trend (experimental)")
    st.write(
        "Every text classified in this browser session is added here in order. The trend "
        "line smooths the entries' risk scores, and a **rise** or **fall** is flagged when it "
        f"moves by {TREND_DELTA} or more from its level since the last flag. Entered text "
        "lives in this browser session's memory only; with the backend API, the service keeps "
        "the scores (never the text) under a hashed session token for up to 24 hours."
    )
    st.caption(TREND_NOTE)
    if not backend.has_risk:
        st.info("The risk calibrator (models/risk_calibrator.joblib) is missing, so no trend is available.")
    else:
        c1, c2, _ = st.columns([2, 1, 2])
        if c1.button("Load illustrative sequence", key="load_demo_sequence",
                     help="Replaces this session's entries with the five demo examples, ordered from "
                     "everyday text to distressed text. Illustrative only, written for the demo."):
            examples = json.loads(DEMO_EXAMPLES.read_text(encoding="utf-8"))["examples"]
            seq = [examples[i]["text"] for i in DEMO_SEQUENCE]
            try:
                backend.reset_session()
                history = []
                for t in seq:
                    history.append(history_entry(t, backend.risk(t), backend.explain(t, 1).predicted_label))
                    backend.record(t)
                st.session_state["history"] = history
            except ApiError as e:
                st.error(f"Scoring service error: {e}")
        if c2.button("Clear session", key="clear_history"):
            backend.reset_session()
            st.session_state["history"] = []
        history = st.session_state.get("history", [])
        if not history:
            st.info("No entries yet. Classify some text, or load the illustrative sequence.")
        else:
            try:
                points, abstained, summary = backend.trend(history)
            except ApiError as e:
                st.error(f"Scoring service error: {e}. Clear the session to start a new one.")
                st.stop()
            if len(points) != len(history):
                st.warning("The stored session and this page are out of step (for example, the session "
                           "expired). Clear the session to start again.")
                st.stop()
            st.markdown(f"**{summary}**")
            if len(points) < MIN_ENTRIES_FOR_TREND:
                st.caption(f"Rises and falls are flagged from entry {MIN_ENTRIES_FOR_TREND} onward.")
            st.altair_chart(trend_chart(points, history), use_container_width=True, theme=None)
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "Entry": p.index,
                            "Text": h["preview"],
                            "Category": h["predicted"],
                            "Entry score": round(p.score, 3),
                            "Entry band": "Not shown" if h["abstained"] else p.band,
                            "Trend": round(p.smoothed, 3),
                            "Flag": {"rise": "▲ rise", "fall": "▼ fall"}.get(p.event, ""),
                        }
                        for p, h in zip(points, history)
                    ]
                ),
                hide_index=True,
            )

# ---------------------------------------------------------------------------
# C. Verified results
# ---------------------------------------------------------------------------
with tab_results:
    model_name = MODEL_DISPLAY_NAMES.get(test_results.model_name, test_results.model_name)
    st.subheader(f"Held-out test results — TF-IDF + {model_name}")
    st.write(
        "Read from `evidence/experiments/` (run EXP-021). The model was selected on the "
        "validation split, retrained on train + validation, and evaluated once on the "
        "held-out test split."
    )
    m = test_results.metrics
    cols = st.columns(4)
    cols[0].metric("Test samples", f"{test_results.n_samples:,}")
    cols[1].metric("Accuracy", pct(m["accuracy"]))
    cols[2].metric("Macro-F1", pct(m["macro_f1"]))
    cols[3].metric("Weighted-F1", pct(m["weighted_f1"]))
    cols = st.columns(4)
    cols[0].metric("Macro precision", pct(m["macro_precision"]))
    cols[1].metric("Macro recall", pct(m["macro_recall"]))
    cols[2].metric("Weighted precision", pct(m["weighted_precision"]))
    cols[3].metric("Weighted recall", pct(m["weighted_recall"]))

    st.markdown("**Per-category results**")
    st.dataframe(
        pd.DataFrame(
            [
                {
                    "Category": label,
                    "Precision": pct(v["precision"]),
                    "Recall": pct(v["recall"]),
                    "F1": pct(v["f1"]),
                    "Support": int(v["support"]),
                }
                for label, v in test_results.per_class.items()
            ]
        ),
        hide_index=True,
    )

    st.markdown("**Confusion matrix** (rows: true category · columns: predicted category)")
    cm_df = pd.DataFrame(
        test_results.confusion_matrix,
        index=pd.Index(test_results.labels, name="True"),
        columns=pd.Index(test_results.labels, name="Predicted"),
    )
    left, right = st.columns([1, 1])
    with left:
        st.dataframe(cm_df)
        st.caption(
            "The main error is between Depression and Suicidal: "
            f"{cm_df.loc['Depression', 'Suicidal']} Depression texts were predicted as "
            f"Suicidal and {cm_df.loc['Suicidal', 'Depression']} Suicidal texts as Depression."
        )
    with right:
        st.image(str(TEST_CM_PNG), caption="Saved figure: evidence/experiments/test_confusion_matrix.png")

    st.markdown("**Model selection on the validation split**")
    st.write(
        f"Criterion: validation {selection.criterion.replace('_', '-')}. "
        f"{MODEL_DISPLAY_NAMES.get(selection.selected_model)}: "
        f"{selection.selected_val_macro_f1:.4f} · "
        f"{MODEL_DISPLAY_NAMES.get(selection.runner_up_model)}: "
        f"{selection.runner_up_val_macro_f1:.4f} · margin **{selection.margin:.4f}**. "
        "The margin is too small to claim that one model is clearly better."
    )

    comparison, xai_summary, risk_summary, temporal_summary, *opt_error = get_optional_evidence()
    if opt_error:
        st.error(f"Could not read the Random Forest or explainability evidence: {opt_error[0]}")

    if comparison is not None:
        st.markdown("**All three TF-IDF baselines on the validation split**")
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Model": MODEL_DISPLAY_NAMES.get(r["model"], r["model"]),
                        "Run": r["experiment"],
                        "Accuracy": pct(r["accuracy"]),
                        "Macro-F1": pct(r["macro_f1"]),
                        "Weighted-F1": pct(r["weighted_f1"]),
                        **{f"F1 {c}": pct(v) for c, v in r["per_class_f1"].items()},
                    }
                    for r in comparison
                ]
            ),
            hide_index=True,
        )
        st.caption(
            "Random Forest (300 trees, EXP-022) was added after selection and scored on "
            "validation only, so the test split is still used just once. It does not "
            "change the selection."
        )

    if xai_summary is not None:
        st.markdown(
            f"**Explanation methods compared** (EXP-080, {xai_summary['sample']['n_texts']} "
            "test texts, post-hoc)"
        )
        st.write(
            "For each text, the top-k words each method credits for the predicted "
            "category are deleted and the text is re-scored. A larger score drop means "
            "the explanation better reflects what the model actually relies on. Randomly "
            "chosen words are the reference."
        )
        ks = [str(k) for k in xai_summary["deletion_k"]]
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Method": METHOD_NAMES[m],
                        **{
                            f"Score drop, top-{k}": round(xai_summary["deletion"][k][m]["mean_score_drop"], 3)
                            for k in ks
                        },
                        f"Prediction changed, top-{ks[-1]}": pct(xai_summary["deletion"][ks[-1]][m]["flip_rate"]),
                    }
                    for m in METHOD_NAMES
                ]
            ),
            hide_index=True,
        )
        left, right = st.columns([1, 1])
        with left:
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "Pair": " vs ".join(METHOD_NAMES[x] for x in p.split("_vs_")),
                            "Top-5 overlap (Jaccard)": round(v["mean_top5_jaccard"], 3),
                            "Rank correlation (Spearman)": round(v["mean_spearman"], 3),
                        }
                        for p, v in xai_summary["agreement"].items()
                    ]
                ),
                hide_index=True,
            )
            st.caption(
                f"LIME surrogate fit: mean R² {xai_summary['lime_mean_r2']:.3f}. SHAP values "
                "add up to the model score (max error "
                f"{xai_summary['max_shap_additivity_error']:.1e})."
            )
        with right:
            if XAI_DELETION_PNG.exists():
                st.image(str(XAI_DELETION_PNG), caption="Saved figure: evidence/explainability/deletion_curves.png")

    if risk_summary is not None:
        b, c, cr = risk_summary["bands"], risk_summary["calibration"], risk_summary["crisis_rule"]
        st.markdown(
            f"**Experimental risk layer** (EXP-060 calibration, EXP-061 single test evaluation, "
            f"{risk_summary['n']:,} texts)"
        )
        st.write(
            "The design values were fixed before this evaluation. The expected band for each "
            "test text comes from its dataset label (Normal → Low, Anxiety/Depression → "
            "Moderate, Suicidal → High), so agreement measures consistency with the dataset "
            "labels, not clinical validity."
        )
        cols = st.columns(4)
        cols[0].metric("Band agreement", pct(b["band_agreement"]))
        cols[1].metric("Suicidal texts banded High", pct(b["suicidal_banded_high"]))
        cols[2].metric("Suicidal texts banded Low", pct(b["suicidal_banded_low"]))
        cols[3].metric("Normal texts banded High", pct(b["normal_banded_high"]))
        cols = st.columns(4)
        cols[0].metric("Borderline", pct(b["borderline_rate"]))
        cols[1].metric("Abstained (no band)", pct(b["abstention_rate"]))
        cols[2].metric("Agreement when banded", pct(b["band_agreement_non_abstained"]))
        cols[3].metric("Support shown, Suicidal texts", pct(cr["support_shown_rate_by_true_label"]["Suicidal"]))
        left, right = st.columns([1, 1])
        with left:
            st.dataframe(
                pd.DataFrame(b["true_label_by_band"]).T.rename_axis("Dataset label"),
            )
            st.caption("Rows: dataset label · columns: risk band from the score.")
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "Probabilities": name,
                            "ECE": round(c[key]["ece_top_label"], 4),
                            "Brier": round(c[key]["brier"], 4),
                            "Log loss": round(c[key]["nll"], 4),
                        }
                        for key, name in [("uncalibrated_softmax", "Softmax of raw scores"),
                                          ("calibrated", "Calibrated")]
                    ]
                ),
                hide_index=True,
            )
            st.caption(
                f"The crisis rule caught {cr['suicidal_not_banded_high_caught_by_rule']} of the "
                f"{cr['suicidal_not_banded_high']} Suicidal-labelled texts that the score did not "
                "band High."
            )
        with right:
            if RISK_RELIABILITY_PNG.exists():
                st.image(str(RISK_RELIABILITY_PNG), caption="Saved figure: evidence/risk/reliability_diagram.png")
        if RISK_SCORES_PNG.exists():
            st.image(str(RISK_SCORES_PNG), caption="Saved figure: evidence/risk/risk_score_by_label.png")

    if temporal_summary is not None:
        t = temporal_summary
        st.markdown(
            f"**Session trend settings** (EXP-100, synthetic sessions): alpha {t['chosen']['alpha']}, "
            f"rise/fall threshold {t['chosen']['delta']}"
        )
        st.write(
            "The dataset has no per-person histories, so 20-entry sessions were assembled from "
            "independent posts (switching label at entry 11 for the shift scenarios). Settings "
            "were chosen on cross-validated scores and checked once on test posts."
        )
        names = {
            "stable_normal": "20 Normal posts", "stable_anxiety": "20 Anxiety posts",
            "stable_depression": "20 Depression posts", "stable_suicidal": "20 Suicidal posts",
            "normal_to_depression": "Normal → Depression", "normal_to_suicidal": "Normal → Suicidal",
            "depression_to_suicidal": "Depression → Suicidal",
        }
        rows = []
        for key, name in names.items():
            v = t["test_chosen"][key]
            nos = t["oof_no_smoothing_same_delta"][key]
            if "false_alarm_rate" in v:
                rows.append({"Session": name, "Measure": "False rise alert",
                             "With smoothing (test)": pct(v["false_alarm_rate"]),
                             "No smoothing (cross-val.)": pct(nos["false_alarm_rate"])})
            else:
                rows.append({"Session": name, "Measure": "Rise flagged / mean entries to flag",
                             "With smoothing (test)": f"{pct(v['detected_rate'])} / {v['mean_delay']:.1f}",
                             "No smoothing (cross-val.)": f"{pct(nos['detected_rate'])} / {nos['mean_delay']:.1f}"})
        st.dataframe(pd.DataFrame(rows), hide_index=True)
        if TEMPORAL_TRADEOFF_PNG.exists():
            st.image(str(TEMPORAL_TRADEOFF_PNG), caption="Saved figure: evidence/temporal/alpha_tradeoff.png")

# ---------------------------------------------------------------------------
# D. About and limitations
# ---------------------------------------------------------------------------
with tab_about:
    d = data_summary
    sizes = d["split_sizes"]
    st.subheader("Dataset")
    st.markdown(
        "Mental Health Text Classification Dataset (4-Class), Hugging Face "
        "`ourafla/Mental-Health_Text-Classification_Dataset` (tagged CC-BY-4.0). It is a "
        "derived dataset that merges three public sources (Kaggle and Reddit-based) and "
        "relabels them into four categories: **Anxiety, Depression, Normal, Suicidal**. "
        "These are dataset categories from the sources, **not clinically validated "
        "diagnoses or risk levels**, and they have no severity order."
    )
    dist = d["clean_class_distribution"]
    st.dataframe(
        pd.DataFrame(
            [{"Category": k, "Rows after cleaning": dist[k]} for k in sorted(dist)]
        ),
        hide_index=True,
    )

    st.subheader("Preprocessing and split")
    st.markdown(
        f"- {d['raw_rows']:,} raw rows → {d['usable_rows']:,} usable rows.\n"
        f"- {d['conflicting_rows_removed']} rows in {d['conflicting_groups']} groups with the "
        "same text but different labels were excluded.\n"
        f"- {d['duplicate_rows_removed']} redundant duplicate rows were removed.\n"
        f"- Normalization: {'; '.join(r[0].lower() + r[1:] for r in d['normalization_rules'])}.\n"
        f"- Stratified split (seed {d['random_seed']}): train {sizes['train']:,} · "
        f"validation {sizes['validation']:,} · test {sizes['test']:,}. Exact-text overlap "
        f"between splits: {sum(d['overlap_counts'].values())}."
    )

    st.subheader("Model")
    tf = model_config["tfidf"]
    svc = model_config["linear_svc"]
    st.markdown(
        f"- TF-IDF word n-grams {tuple(tf['ngram_range'])}, min_df={tf['min_df']}, "
        f"max_df={tf['max_df']}, sublinear_tf={tf['sublinear_tf']}, "
        f"max_features={tf['max_features']:,}.\n"
        f"- LinearSVC, C={svc['C']}, class_weight={svc['class_weight']}, "
        f"seed {model_config['random_seed']}, scikit-learn {model_config['sklearn_version']}.\n"
        "- Logistic Regression and LinearSVC were compared on the validation split by "
        f"macro-F1. LinearSVC was ahead by only {selection.margin:.4f}. A Random Forest "
        "added later (validation only) scored well below both.\n"
        "- The selected model was retrained on train + validation and evaluated once "
        "on the test split. The vectorizer never saw test data."
    )

    st.subheader("Limitations")
    st.markdown(
        "- **Possible translation artefact in Anxiety.** Some Anxiety texts read like "
        "machine translation. Untranslated Indonesian words are rare (4 of 5,325 texts), "
        "but the word *restless* is about 44 times more frequent in Anxiety than in "
        "Depression and is the model's strongest Anxiety cue. This is unresolved, and "
        "Anxiety results and explanations should be read with caution "
        "(docs/ANXIETY_ARTIFACT_INVESTIGATION.md).\n"
        "- **Upstream licensing and provenance are not verified.** The licences of the "
        "three source datasets have not been checked against the originals.\n"
        "- **Single dataset, single run.** No external validation, and no confidence "
        "intervals across seeds.\n"
        "- **Depression and Suicidal overlap substantially** in this data, and are the "
        "main source of errors.\n"
        "- **Bag-of-words model.** It scores word and phrase frequency, not meaning, "
        "context or negation scope.\n"
        "- **Explanations are approximations of model behaviour.** The coefficient "
        "view is exact for this linear model; LIME and SHAP are sampling-based and can "
        "disagree with it and with each other, especially on long texts. None of them "
        "shows clinical meaning.\n"
        "- **The risk indicator is experimental.** Low / Moderate / High comes from fixed "
        "design weights over dataset categories that have no validated severity order. It "
        "has not been validated against any clinical instrument, and a Low band never means "
        "a person is safe.\n"
        "- **The session trend is tuned on synthetic sessions.** The dataset has no "
        "per-person histories, so how well it tracks real change over time is unknown.\n"
        "- Raw decision scores are not probabilities. The risk layer uses a separate "
        "calibration step, fitted on cross-validated training scores."
    )
    st.warning(DISCLAIMER, icon="⚠️")
