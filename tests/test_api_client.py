"""The dashboard in API mode (src/api_client.py + app/streamlit_app.py).

Key properties: results through the API are identical to in-process scoring; the
dashboard in API mode scores nothing itself, so an unavailable API produces an error,
never a local fallback; and the API's session store never receives text.
"""

from __future__ import annotations

import sqlite3
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

import src.api_client as api_client  # noqa: E402
from src.api import create_app  # noqa: E402
from src.api_client import ApiClient, ApiError  # noqa: E402
from src.explain import DEFAULT_MODEL_PATH, explain_prediction, load_model  # noqa: E402
from src.risk import CALIBRATOR_PATH, assess_risk, load_calibrator  # noqa: E402
from src.session_store import SessionStore  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
APP_PATH = REPO_ROOT / "app" / "streamlit_app.py"
TEXTS = [
    "My exams start next week and I feel restless all the time.",
    "Had a great lunch with friends, the weather was lovely today.",
    "I do not want to be here anymore, I have thought about ending it.",
]


@pytest.fixture(scope="module")
def parts():
    if not (DEFAULT_MODEL_PATH.exists() and CALIBRATOR_PATH.exists()):
        pytest.skip("Saved model or calibrator not present")
    return load_model(), load_calibrator()


@pytest.fixture()
def served(parts, tmp_path):
    model, cal = parts
    db = tmp_path / "s.sqlite3"
    http = TestClient(create_app(model=model, calibrator=cal, store=SessionStore(db)))
    return ApiClient("http://testserver", http=http), db


@pytest.mark.parametrize("text", TEXTS)
def test_api_results_identical_to_in_process(served, parts, text):
    client, _ = served
    model, cal = parts
    assert client.explain_prediction(text, 10) == explain_prediction(model, text, top_n=10)
    assert client.assess_risk(text) == assess_risk(model, cal, text)


def test_api_lime_and_shap_match_in_process(served, parts):
    pytest.importorskip("lime")
    pytest.importorskip("shap")
    from src.xai import lime_explain, shap_explain

    client, _ = served
    model, _ = parts
    for name, fn in (("lime", lime_explain), ("shap", shap_explain)):
        remote = client.method(name, TEXTS[0], "Anxiety")
        local = fn(model, TEXTS[0], label="Anxiety")
        assert remote.method == name and remote.label == "Anxiety"
        assert [(w.word, round(w.weight, 9)) for w in remote.words] == [(w.word, round(w.weight, 9)) for w in local.words]
        assert [t for t, _ in remote.tokens] == [t for t, _ in local.tokens]


def test_session_roundtrip_and_no_text_stored(served):
    client, db = served
    token = client.new_session()
    for t in TEXTS:
        client.add_entry(token, t)
    points, abstained, summary = client.trend(token)
    assert [p.index for p in points] == [1, 2, 3] and len(abstained) == 3 and "After 3 entries" in summary
    dump = "\n".join(sqlite3.connect(db).iterdump())
    assert "restless" not in dump and "lunch" not in dump and token not in dump
    client.delete_session(token)
    with pytest.raises(ApiError, match="401"):
        client.trend(token)


def test_unreachable_api_raises_and_never_scores_locally():
    client = ApiClient("http://127.0.0.1:9")  # discard port: nothing listens
    with pytest.raises(ApiError, match="Cannot reach"):
        client.explain_prediction("hello", 5)


# ---------------------------------------------------------------------------
# The dashboard in API mode (headless)
# ---------------------------------------------------------------------------
def _run_app(monkeypatch, http):
    st_testing = pytest.importorskip("streamlit.testing.v1")
    monkeypatch.setenv("MHRNLP_API_URL", "http://testserver")
    monkeypatch.setattr(api_client, "_OVERRIDE_HTTP", http)
    return st_testing.AppTest.from_file(str(APP_PATH), default_timeout=180).run()


def test_dashboard_uses_api_for_everything(monkeypatch, parts, tmp_path):
    model, cal = parts
    db = tmp_path / "dash.sqlite3"
    at = _run_app(monkeypatch, TestClient(create_app(model=model, calibrator=cal, store=SessionStore(db))))
    assert not at.exception
    assert any("Scoring: backend API" in c.value for c in at.caption)
    at.text_area[0].input(TEXTS[0])
    at.button[0].click().run()
    assert not at.exception
    predicted = [m.value for m in at.metric if m.label == "Predicted dataset category"]
    assert predicted == [model.predict([TEXTS[0]])[0]]
    assert any(m.label == "Risk band" for m in at.metric)
    next(b for b in at.button if b.key == "load_demo_sequence").click().run()
    assert not at.exception
    tables = [d.value for d in at.dataframe if "Trend" in d.value.columns]
    assert tables and len(tables[0]) == 5
    dump = "\n".join(sqlite3.connect(db).iterdump())
    assert "restless" not in dump  # the API stored scores only


def test_dashboard_stops_with_error_when_api_unavailable(monkeypatch, parts, tmp_path):
    app = create_app(model=None, calibrator=None, store=SessionStore(tmp_path / "x.sqlite3"))
    app.state.svc.update(model=None, calibrator=None, error="FileNotFoundError: test")
    at = _run_app(monkeypatch, TestClient(app))
    assert not at.exception
    assert any("Scoring service unavailable" in e.value for e in at.error)
    assert not any(m.label == "Predicted dataset category" for m in at.metric)
    assert not at.text_area  # stopped before any input: no local scoring path
