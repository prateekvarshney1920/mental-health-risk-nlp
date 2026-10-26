"""Local demo dashboard for the TF-IDF + LinearSVC baseline.

Run from the repository root:

    streamlit run app/streamlit_app.py

Everything runs locally: the saved model is loaded from models/, results are read
from evidence/, and entered text is classified in memory only. Nothing is written to
disk, nothing is retrained, and no external service is called.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.evidence import (  # noqa: E402
    TEST_CM_PNG,
    EvidenceError,
    load_data_summary,
    load_model_config,
    load_model_selection,
    load_test_results,
    missing_files,
)
from src.explain import DEFAULT_MODEL_PATH, explain_prediction, load_model  # noqa: E402

TOP_N = 10
MODEL_DISPLAY_NAMES = {"linear_svc": "LinearSVC", "logistic_regression": "Logistic Regression"}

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


@st.cache_data
def get_evidence():
    return load_test_results(), load_model_selection(), load_model_config(), load_data_summary()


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
    "Explainable NLP baseline · TF-IDF + LinearSVC · "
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

try:
    model = get_model()
    test_results, selection, model_config, data_summary = get_evidence()
except (EvidenceError, RuntimeError, TypeError, ValueError) as e:
    st.error(f"Could not load the model or evidence: {e}")
    st.stop()

tab_classify, tab_results, tab_about = st.tabs(
    ["Classify text", "Model results", "About & limitations"]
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
            st.session_state["explanation"] = explain_prediction(model, text, top_n=TOP_N)

    exp = st.session_state.get("explanation")
    if exp is not None:
        left, right = st.columns([1, 2])
        with left:
            st.metric("Predicted dataset category", exp.predicted_label)
            st.caption(
                f"{exp.n_known_terms} word/phrase feature(s) from this text are in "
                "the model vocabulary."
            )
        with right:
            st.markdown("**Class decision scores** (uncalibrated LinearSVC scores, not probabilities)")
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

        if not exp.has_known_terms:
            st.warning(
                "None of the words in this text are in the model vocabulary, so the "
                "prediction comes only from the class intercepts (the model's default "
                "leaning). Treat it as uninformative."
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
        c = exp.per_class[explain_label]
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
        f"macro-F1. LinearSVC was ahead by only {selection.margin:.4f}.\n"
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
        "- Decision scores are not calibrated probabilities, and the app does **not** "
        "map categories to low, moderate or high risk."
    )
    st.warning(DISCLAIMER, icon="⚠️")
