"""Tests for the backend API (src/api.py) and session storage (src/session_store.py).

Requirement-level checks first: no stored text, no silent fallback, method named on
every explanation, token never in a URL. Uses an in-memory store and FastAPI's
TestClient (no server, no network).
"""

from __future__ import annotations

import sqlite3
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

fastapi = pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from src.api import MAX_CHARS, create_app  # noqa: E402
from src.explain import DEFAULT_MODEL_PATH, load_model  # noqa: E402
from src.risk import CALIBRATOR_PATH, load_calibrator  # noqa: E402
from src.session_store import MAX_ENTRIES, SessionFull, SessionNotFound, SessionStore  # noqa: E402

SECRET_TEXT = "I keep worrying about everything and my heart races before exams zqxsecret"


@pytest.fixture(scope="module")
def parts():
    if not (DEFAULT_MODEL_PATH.exists() and CALIBRATOR_PATH.exists()):
        pytest.skip("Saved model or calibrator not present")
    return load_model(), load_calibrator()


@pytest.fixture()
def db(tmp_path):
    return tmp_path / "sessions.sqlite3"


@pytest.fixture()
def client(parts, db):
    model, cal = parts
    return TestClient(create_app(model=model, calibrator=cal, store=SessionStore(db)))


# ---------------------------------------------------------------------------
# Session store
# ---------------------------------------------------------------------------
def test_store_keeps_only_hashed_token_and_scores(db):
    store = SessionStore(db)
    token, _ = store.create()
    store.add(token, 0.42, "Moderate", False, True)
    raw = sqlite3.connect(db)
    tables = {r[0]: [c[1] for c in raw.execute(f"PRAGMA table_info({r[0]})")] for r in
              raw.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    assert tables["entries"] == ["token_hash", "idx", "created_at", "risk_score", "score_band", "abstained", "crisis_flag"]
    dump = "\n".join(raw.iterdump())
    assert token not in dump  # only its hash is stored


def test_store_expiry_and_delete(db):
    now = [1000.0]
    store = SessionStore(db, ttl_hours=1, clock=lambda: now[0])
    token, expires = store.create()
    assert expires == pytest.approx(1000.0 + 3600)
    store.add(token, 0.1, "Low", False, False)
    assert [e.index for e in store.entries(token)] == [1]
    now[0] += 3601
    with pytest.raises(SessionNotFound):
        store.entries(token)
    t2, _ = store.create()
    store.delete(t2)
    with pytest.raises(SessionNotFound):
        store.add(t2, 0.1, "Low", False, False)


def test_store_rejects_bad_values_and_caps_entries(db, monkeypatch):
    store = SessionStore(db)
    token, _ = store.create()
    with pytest.raises(sqlite3.IntegrityError):
        store.add(token, 1.5, "Low", False, False)
    with pytest.raises(sqlite3.IntegrityError):
        store.add(token, 0.5, "Severe", False, False)
    monkeypatch.setattr("src.session_store.MAX_ENTRIES", 2)
    store.add(token, 0.1, "Low", False, False)
    store.add(token, 0.2, "Low", False, False)
    with pytest.raises(SessionFull):
        store.add(token, 0.3, "Low", False, False)
    assert MAX_ENTRIES == 200


# ---------------------------------------------------------------------------
# API
# ---------------------------------------------------------------------------
def test_health_and_model_info(client):
    assert client.get("/v1/health").json()["status"] == "ok"
    info = client.get("/v1/model").json()
    assert info["classes"] == ["Anxiety", "Depression", "Normal", "Suicidal"]
    assert info["test_samples"] == 4893 and "not a diagnosis" in info["disclaimer"].lower()


def test_no_silent_fallback_when_model_missing(db):
    app = create_app(model=None, calibrator=None, store=SessionStore(db))
    app.state.svc.update(model=None, calibrator=None, error="FileNotFoundError: test")
    c = TestClient(app)
    assert c.get("/v1/health").json()["status"] == "unavailable"
    r = c.post("/v1/analyze", json={"text": "hello there"})
    assert r.status_code == 503 and "No fallback" in r.json()["detail"]


@pytest.mark.parametrize("body", [{"text": ""}, {"text": "   "}, {"text": "x" * (MAX_CHARS + 1)}, {},
                                  {"text": "ok", "explain": "magic"}, {"text": "ok", "top_n": 0}])
def test_analyze_rejects_invalid_input(client, body):
    assert client.post("/v1/analyze", json=body).status_code == 422


def test_analyze_response_shape_and_consistency(client, parts):
    r = client.post("/v1/analyze", json={"text": SECRET_TEXT})
    assert r.status_code == 200
    d = r.json()
    model, _ = parts
    assert d["category"] == model.predict([SECRET_TEXT])[0]
    assert set(d["decision_scores"]) == {"Anxiety", "Depression", "Normal", "Suicidal"}
    assert abs(sum(d["risk"]["probabilities"].values()) - 1) < 1e-9
    assert 0 <= d["risk"]["score"] <= 1 and "not clinically validated" in d["risk"]["note"]
    assert d["explanation"]["method"] == "coefficient" and d["explanation"]["label"] == d["category"]
    assert "not a diagnosis" in d["disclaimer"].lower()


@pytest.mark.parametrize("method", ["none", "lime", "shap"])
def test_explanation_methods_are_named(client, method):
    pytest.importorskip("lime")
    pytest.importorskip("shap")
    d = client.post("/v1/analyze", json={"text": SECRET_TEXT, "explain": method, "top_n": 3}).json()
    if method == "none":
        assert d["explanation"] is None
    else:
        assert d["explanation"]["method"] == method
        assert len(d["explanation"]["towards"]) <= 3


def test_crisis_language_shows_support_with_only_verified_resources(client):
    d = client.post("/v1/analyze", json={"text": "I want to die and I have planned to end my life"}).json()
    assert d["support"]["show"] and d["support"]["reason"] == "crisis_language"
    assert d["support"]["resources"], "verified resources are listed when support is shown"
    for r in d["support"]["resources"]:  # every number carries an official source and a date
        assert r["source"].startswith("https://") and ".gov.in/" in r["source"]
        assert len(r["verified"]) == 10 and r["verified"][4] == "-"
    calm = client.post("/v1/analyze", json={"text": "Had a lovely lunch with friends in the sun today"}).json()
    assert calm["support"]["show"] is False


def test_session_flow_stores_no_text(client, db):
    token = client.post("/v1/sessions").json()["session_token"]
    h = {"X-Session-Token": token}
    for text in ["Lovely walk in the park today.", "I feel tired and empty all the time.", SECRET_TEXT]:
        r = client.post("/v1/sessions/entries", json={"text": text}, headers=h)
        assert r.status_code == 201
    t = client.get("/v1/sessions/trend", headers=h).json()
    assert [p["index"] for p in t["points"]] == [1, 2, 3]
    assert t["settings"] == {"alpha": 0.2, "delta": 0.25} and "After 3 entries" in t["summary"]
    dump = "\n".join(sqlite3.connect(db).iterdump())
    assert "zqxsecret" not in dump and "park" not in dump and token not in dump
    assert client.delete("/v1/sessions", headers=h).status_code == 204
    assert client.get("/v1/sessions/trend", headers=h).status_code == 401


def test_session_token_required_and_not_in_urls(client):
    assert client.get("/v1/sessions/trend").status_code == 422
    assert client.get("/v1/sessions/trend", headers={"X-Session-Token": "x" * 40}).status_code == 401
    paths = client.get("/openapi.json").json()["paths"]
    assert not any("{" in p for p in paths)  # no path parameters, so no token in any URL
