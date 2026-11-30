"""Phase 4 risk layer (EXPERIMENTAL): calibrated probabilities -> risk score -> band.

EXPERIMENTAL, NOT CLINICALLY VALIDATED
--------------------------------------
The four model outputs are dataset categories from forum sources (Anxiety, Depression,
Normal, Suicidal). They are not diagnoses and have no validated severity order. This
module imposes an explicit, documented design assumption on top of them so that the
synopsis's Low / Moderate / High indicator can be built and evaluated. The weights,
thresholds, margin and confidence floor below are design values chosen before looking
at test data. They have not been validated against any clinical instrument.

Pipeline (docs/architecture.md, "Risk layer" and "Crisis rule layer")
--------------------------------------------------------------------
1. Calibration. LinearSVC gives uncalibrated decision scores. A multinomial logistic
   regression maps the four scores to probabilities. It is fitted on out-of-fold scores
   from 5-fold cross-validation over train+val, using the same pipeline as the saved
   model, so the calibrator never sees a score the model produced on its own training
   text. The test split is not used.
2. Risk score in [0, 1]: the expected category weight,
       score = 0 x P(Normal) + 0.5 x (P(Anxiety) + P(Depression)) + 1 x P(Suicidal).
3. Band: Low (< 0.25), Moderate (0.25 to < 0.75), High (>= 0.75). The thresholds are the
   midpoints between the anchor weights 0, 0.5 and 1, so for a text split between two
   neighbouring anchors the band follows the more probable one.
4. Borderline: within 0.05 of a threshold. Shown, never hidden or forced.
5. Confidence: the probability mass of the categories anchored to the assigned band
   (Low: Normal; Moderate: Anxiety + Depression; High: Suicidal).
6. Abstention: no band is shown if confidence < 0.5 (the band's own categories do not
   hold a majority of the probability) or if no input word is in the model vocabulary.
7. Crisis rule: independent regular-expression match on explicit self-harm language,
   OR-gated with the band. It never changes the band; it only decides whether support
   information is shown, so a model false negative cannot suppress it.

Usage
-----
    python src/risk.py          # fit and save the calibrator (EXP-060)
"""

from __future__ import annotations

import json
import platform
import re
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.explain import DEFAULT_MODEL_PATH, _check_pipeline  # noqa: E402
from src.preprocess import normalize_text  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
CALIBRATOR_PATH = REPO_ROOT / "models" / "risk_calibrator.joblib"
RISK_EVIDENCE = REPO_ROOT / "evidence" / "risk"
FIT_REPORT = RISK_EVIDENCE / "calibration_fit.json"

CLASSES = ["Anxiety", "Depression", "Normal", "Suicidal"]
BANDS = ["Low", "Moderate", "High"]
RISK_WEIGHTS = {"Normal": 0.0, "Anxiety": 0.5, "Depression": 0.5, "Suicidal": 1.0}
BAND_CATEGORIES = {"Low": ["Normal"], "Moderate": ["Anxiety", "Depression"], "High": ["Suicidal"]}
EXPECTED_BAND = {c: b for b, cs in BAND_CATEGORIES.items() for c in cs}  # for evaluation only
THRESHOLDS = (0.25, 0.75)  # Low | Moderate | High
BORDERLINE_MARGIN = 0.05
CONFIDENCE_FLOOR = 0.5
N_FOLDS = 5
SEED = 42

RISK_NOTE = (
    "Experimental indicator, not clinically validated. It combines the model's calibrated "
    "category probabilities with fixed design weights (Normal 0, Anxiety 0.5, Depression "
    "0.5, Suicidal 1). It is not a diagnosis, not a suicide-risk assessment, and says "
    "nothing certain about the writer."
)

# Explicit first-person self-harm language. Deliberately broad: a false alarm only shows
# support information, while a miss could hide it. Negations ("I'm not suicidal") also
# match, by design.
CRISIS_PATTERNS: dict[str, re.Pattern[str]] = {
    name: re.compile(p, re.IGNORECASE)
    for name, p in {
        "suicide": r"\bsuicid(e|al)\b",
        "kill myself": r"\bkill(ing)?\s+my\s*self\b",
        "end my life": r"\bend(ing)?\s+(my\s+(own\s+)?life|it\s+all)\b",
        "take my life": r"\btak(e|ing)\s+my\s+(own\s+)?life\b",
        "want to die": r"\bwant(ed|s)?\s+to\s+die\b",
        "don't want to live": r"\bdon'?t\s+want\s+to\s+(live|be\s+alive|exist)\b",
        "better off without me": r"\bbetter\s+off\s+(dead|without\s+me)\b",
        "no reason to live": r"\bno\s+(reason|point)\s+(to|in)\s+liv(e|ing)\b",
        "self-harm": r"\bself[\s-]?harm(ing)?\b",
        "hurt myself": r"\b(hurt|harm|cut)(ting|ing)?\s+my\s*self\b",
        "overdose": r"\boverdos(e|ed|ing)\b",
    }.items()
}

SUPPORT_MESSAGE = (
    "If you are struggling or thinking about harming yourself, please reach out now to "
    "someone you trust, a qualified mental health professional, or your local emergency "
    "services. You do not have to deal with this alone."
)
# README §10: crisis resources are shown only after verification against an official
# source. Each entry is (name, contact, source URL, date verified). Re-check the source
# before every demo, and have the project guide confirm the list; numbers change.
# Tele-MANAS: National Tele Mental Health Programme of India (Ministry of Health and
# Family Welfare). Both numbers read from the official site's home page on 2026-11-30.
VERIFIED_RESOURCES: list[tuple[str, str, str, str]] = [
    ("Tele-MANAS (National Tele Mental Health Programme, Govt. of India)",
     "Toll-free 14416 or 1-800-891-4416",
     "https://telemanas.mohfw.gov.in/home",
     "2026-11-30"),
]


# ---------------------------------------------------------------------------
# Scoring primitives
# ---------------------------------------------------------------------------
def risk_score(probabilities: dict[str, float]) -> float:
    return float(sum(RISK_WEIGHTS[c] * probabilities[c] for c in CLASSES))


def band_for_score(score: float) -> str:
    if not 0.0 <= score <= 1.0 + 1e-9:
        raise ValueError(f"Risk score must be in [0, 1], got {score}.")
    low, high = THRESHOLDS
    return "Low" if score < low else "Moderate" if score < high else "High"


def nearest_threshold(score: float) -> float:
    return min(THRESHOLDS, key=lambda t: abs(score - t))


def is_borderline(score: float) -> bool:
    return abs(score - nearest_threshold(score)) < BORDERLINE_MARGIN


def band_confidence(probabilities: dict[str, float], band: str) -> float:
    return float(sum(probabilities[c] for c in BAND_CATEGORIES[band]))


def crisis_matches(text: str) -> list[str]:
    t = (text or "").replace("’", "'")
    return [name for name, p in CRISIS_PATTERNS.items() if p.search(t)]


# ---------------------------------------------------------------------------
# Calibration
# ---------------------------------------------------------------------------
def softmax(scores: np.ndarray) -> np.ndarray:
    z = scores - scores.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def out_of_fold_scores(texts: list[str], labels: list[str], config: dict) -> np.ndarray:
    """Decision scores for every text from a pipeline that did not train on it."""
    from src.baseline import build_svm_pipeline

    y = np.asarray(labels)
    oof = np.zeros((len(texts), len(CLASSES)))
    folds = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    for i, (tr, te) in enumerate(folds.split(texts, y), start=1):
        pipe = build_svm_pipeline(config).fit([texts[j] for j in tr], y[tr])
        assert list(pipe.named_steps["clf"].classes_) == CLASSES
        oof[te] = pipe.decision_function([texts[j] for j in te])
        print(f"  fold {i}/{N_FOLDS} done")
    return oof


def fit_calibrator(scores: np.ndarray, labels: list[str]) -> LogisticRegression:
    cal = LogisticRegression(C=1.0, max_iter=1000, random_state=SEED)
    cal.fit(scores, labels)
    assert list(cal.classes_) == CLASSES
    return cal


def calibration_metrics(probs: np.ndarray, labels: list[str], n_bins: int = 15) -> dict[str, float]:
    """Negative log-likelihood, multiclass Brier score and top-label ECE."""
    y = np.array([CLASSES.index(lbl) for lbl in labels])
    onehot = np.eye(len(CLASSES))[y]
    p = np.clip(probs, 1e-12, 1.0)
    conf = probs.max(axis=1)
    correct = (probs.argmax(axis=1) == y).astype(float)
    edges = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            ece += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return {
        "nll": float(-np.log(p[np.arange(len(y)), y]).mean()),
        "brier": float(((probs - onehot) ** 2).sum(axis=1).mean()),
        "ece_top_label": float(ece),
        "accuracy": float(correct.mean()),
        "mean_confidence": float(conf.mean()),
    }


def reliability_bins(probs: np.ndarray, labels: list[str], n_bins: int = 10) -> list[dict[str, float]]:
    y = np.array([CLASSES.index(lbl) for lbl in labels])
    conf = probs.max(axis=1)
    correct = probs.argmax(axis=1) == y
    out = []
    edges = np.linspace(0, 1, n_bins + 1)
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            out.append({"lo": float(lo), "hi": float(hi), "n": int(m.sum()),
                        "mean_confidence": float(conf[m].mean()), "accuracy": float(correct[m].mean())})
    return out


def load_calibrator(path: str | Path = CALIBRATOR_PATH) -> LogisticRegression:
    bundle = joblib.load(path)
    cal = bundle["calibrator"]
    if list(cal.classes_) != CLASSES or bundle.get("base_model") != DEFAULT_MODEL_PATH.name:
        raise ValueError("Calibrator does not match the saved baseline model.")
    return cal


# ---------------------------------------------------------------------------
# Band summaries (shared by the fit report and the test evaluation)
# ---------------------------------------------------------------------------
def assess_probabilities(probs: np.ndarray) -> dict[str, np.ndarray]:
    """Vectorised score, band, borderline and confidence for rows of probabilities."""
    w = np.array([RISK_WEIGHTS[c] for c in CLASSES])
    scores = probs @ w
    bands = np.array([band_for_score(min(max(s, 0.0), 1.0)) for s in scores])
    conf = np.array([
        probs[i, [CLASSES.index(c) for c in BAND_CATEGORIES[b]]].sum() for i, b in enumerate(bands)
    ])
    borderline = np.array([is_borderline(s) for s in scores])
    return {"score": scores, "band": bands, "confidence": conf, "borderline": borderline}


def band_summary(probs: np.ndarray, labels: list[str], floor: float = CONFIDENCE_FLOOR) -> dict[str, Any]:
    """Band agreement with the label-implied band, abstention and safety counts."""
    from sklearn.metrics import f1_score

    a = assess_probabilities(probs)
    expected = np.array([EXPECTED_BAND[lbl] for lbl in labels])
    labels_arr = np.asarray(labels)
    kept = a["confidence"] >= floor
    crosstab = {
        lbl: {b: int(((labels_arr == lbl) & (a["band"] == b)).sum()) for b in BANDS} for lbl in CLASSES
    }
    sui = labels_arr == "Suicidal"
    nor = labels_arr == "Normal"
    return {
        "n": len(labels),
        "band_distribution": {b: int((a["band"] == b).sum()) for b in BANDS},
        "true_label_by_band": crosstab,
        "band_agreement": float((a["band"] == expected).mean()),
        "band_macro_f1": float(f1_score(expected, a["band"], labels=BANDS, average="macro")),
        "suicidal_banded_high": float((a["band"][sui] == "High").mean()) if sui.any() else None,
        "suicidal_banded_low": float((a["band"][sui] == "Low").mean()) if sui.any() else None,
        "normal_banded_high": float((a["band"][nor] == "High").mean()) if nor.any() else None,
        "borderline_rate": float(a["borderline"].mean()),
        "band_agreement_borderline": float((a["band"] == expected)[a["borderline"]].mean()) if a["borderline"].any() else None,
        "band_agreement_not_borderline": float((a["band"] == expected)[~a["borderline"]].mean()) if (~a["borderline"]).any() else None,
        "confidence_floor": floor,
        "abstention_rate": float(1 - kept.mean()),
        "band_agreement_non_abstained": float((a["band"] == expected)[kept].mean()) if kept.any() else None,
        "band_agreement_abstained": float((a["band"] == expected)[~kept].mean()) if (~kept).any() else None,
        "mean_score_by_true_label": {lbl: float(a["score"][labels_arr == lbl].mean()) for lbl in CLASSES},
    }


# ---------------------------------------------------------------------------
# Per-text assessment
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class RiskAssessment:
    probabilities: dict[str, float]  # calibrated, sums to 1
    predicted_label: str
    risk_score: float
    score_band: str  # band implied by the score, before abstention
    band: str | None  # None when abstained
    confidence: float  # probability mass of the score band's categories
    borderline: bool
    nearest_threshold: float
    abstained: bool
    abstain_reason: str | None
    crisis_matches: list[str]
    note: str = field(default=RISK_NOTE)

    @property
    def crisis_flag(self) -> bool:
        return bool(self.crisis_matches)

    @property
    def show_support(self) -> bool:
        """OR-gate: the rule layer or an elevated score band shows support information."""
        return self.crisis_flag or self.score_band == "High"

    def to_dict(self) -> dict[str, Any]:
        d = dict(vars(self))
        d.update(crisis_flag=self.crisis_flag, show_support=self.show_support)
        return d


def assess_from_probabilities(probabilities: dict[str, float], model_input: str,
                              no_vocabulary: bool = False) -> RiskAssessment:
    """Band, confidence, abstention and crisis rule for one text's calibrated
    probabilities. Shared by every model, so the rules cannot drift between them."""
    p = {c: float(probabilities[c]) for c in CLASSES}
    score = min(max(risk_score(p), 0.0), 1.0)
    score_band = band_for_score(score)
    conf = band_confidence(p, score_band)
    reason = None
    if no_vocabulary:
        reason = "None of the words are in the model vocabulary."
    elif conf < CONFIDENCE_FLOOR:
        reason = (
            f"The {score_band} band's categories hold only {conf:.0%} of the probability "
            f"(floor {CONFIDENCE_FLOOR:.0%}); the text is too mixed to band reliably."
        )
    return RiskAssessment(
        probabilities=p,
        predicted_label=max(p, key=p.get),
        risk_score=score,
        score_band=score_band,
        band=None if reason else score_band,
        confidence=conf,
        borderline=is_borderline(score),
        nearest_threshold=nearest_threshold(score),
        abstained=reason is not None,
        abstain_reason=reason,
        crisis_matches=crisis_matches(model_input),
    )


def assess_risk(model: Pipeline, calibrator: LogisticRegression, text: str) -> RiskAssessment:
    """Risk assessment with the TF-IDF + LinearSVC model and its calibrator."""
    _check_pipeline(model)
    model_input = normalize_text(text)
    if not model_input:
        raise ValueError("Input text is empty.")
    x = model.named_steps["tfidf"].transform([model_input])
    scores = model.named_steps["clf"].decision_function(x)
    probs = calibrator.predict_proba(scores)[0]
    p = {c: float(v) for c, v in zip(calibrator.classes_, probs)}
    return assess_from_probabilities(p, model_input, no_vocabulary=x.nnz == 0)


def assess_risk_logits(model: Any, calibrator: Any, text: str) -> RiskAssessment:
    """Risk assessment for a model that exposes ``classes_`` and ``decision_function``
    (the BERT wrapper) with a calibrator mapping its scores to probabilities
    (src/bert_service.TemperatureCalibrator). A subword model has no out-of-vocabulary
    case, so only the confidence floor can make it abstain."""
    model_input = normalize_text(text)
    if not model_input:
        raise ValueError("Input text is empty.")
    if [str(c) for c in model.classes_] != CLASSES:
        raise ValueError(f"Model classes {list(model.classes_)} differ from {CLASSES}.")
    probs = calibrator.predict_proba(model.decision_function([model_input]))[0]
    return assess_from_probabilities(dict(zip(CLASSES, map(float, probs))), model_input)


# ---------------------------------------------------------------------------
# CLI: fit the calibrator (EXP-060)
# ---------------------------------------------------------------------------
def main() -> None:
    from src.baseline import CONFIG, load_split

    t0 = time.perf_counter()
    train_texts, train_labels = load_split(CONFIG["train_path"], CONFIG)
    val_texts, val_labels = load_split(CONFIG["val_path"], CONFIG)
    texts, labels = train_texts + val_texts, train_labels + val_labels
    print(f"Out-of-fold scores on train+val ({len(texts)} rows, {N_FOLDS} folds)")
    oof = out_of_fold_scores(texts, labels, CONFIG)
    cal = fit_calibrator(oof, labels)
    probs = cal.predict_proba(oof)

    RISK_EVIDENCE.mkdir(parents=True, exist_ok=True)
    joblib.dump({"calibrator": cal, "base_model": DEFAULT_MODEL_PATH.name, "classes": CLASSES,
                 "fitted_on": "out-of-fold LinearSVC scores, train+val, 5-fold, seed 42"},
                CALIBRATOR_PATH)
    report = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "experiment_id": "EXP-060",
        "procedure": (
            "5-fold stratified CV over train+val with the EXP-021 pipeline; a multinomial "
            "LogisticRegression(C=1) is fitted on the out-of-fold decision scores. The test "
            "split was not loaded. Metrics below are on the same out-of-fold scores "
            "(in-sample for the 20-parameter calibrator)."
        ),
        "n_rows": len(texts),
        "calibrator": {"coef": cal.coef_.tolist(), "intercept": cal.intercept_.tolist(), "classes": CLASSES},
        "design": {
            "risk_weights": RISK_WEIGHTS, "thresholds": list(THRESHOLDS),
            "borderline_margin": BORDERLINE_MARGIN, "confidence_floor": CONFIDENCE_FLOOR,
            "band_categories": BAND_CATEGORIES,
            "status": "Design values fixed before test evaluation; not clinically validated.",
        },
        "oof_calibration": {
            "uncalibrated_softmax": calibration_metrics(softmax(oof), labels),
            "calibrated": calibration_metrics(probs, labels),
        },
        "oof_band_summary": band_summary(probs, labels),
        "oof_confidence_floor_sensitivity": {
            str(f): {k: band_summary(probs, labels, floor=f)[k]
                     for k in ("abstention_rate", "band_agreement_non_abstained", "band_agreement_abstained")}
            for f in (0.4, 0.5, 0.6, 0.7)
        },
        "seconds": round(time.perf_counter() - t0, 1),
        "sklearn_version": sklearn.__version__,
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
    }
    with open(FIT_REPORT, "w", encoding="utf-8", newline="\n") as f:
        json.dump(report, f, indent=2)
    oc = report["oof_calibration"]
    print(f"OOF ECE {oc['uncalibrated_softmax']['ece_top_label']:.4f} -> {oc['calibrated']['ece_top_label']:.4f}; "
          f"NLL {oc['uncalibrated_softmax']['nll']:.4f} -> {oc['calibrated']['nll']:.4f}")
    s = report["oof_band_summary"]
    print(f"OOF band agreement {s['band_agreement']:.4f}, abstention {s['abstention_rate']:.4f}, "
          f"borderline {s['borderline_rate']:.4f}")
    print(f"Saved {CALIBRATOR_PATH.relative_to(REPO_ROOT)} and {FIT_REPORT.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
