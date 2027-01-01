"""Tests for the hosted research-demo guardrails."""

from __future__ import annotations

from helpers import FakeModel

from fnd.app import create_app
from fnd.config import Settings
from fnd.detector import Detector
from fnd.security import ConcurrencyGate

ARTICLE = (
    "The ministry of health confirmed that the vaccination campaign will start in "
    "April and that two million doses have been ordered."
)


def _app(settings: Settings):
    detector = Detector(settings, transformer=FakeModel("Fake", 91.5))
    app = create_app(settings, detector=detector)
    app.config.update(TESTING=True)
    return app


def test_from_env_demo_defaults_are_safe(monkeypatch):
    monkeypatch.setenv("FND_DEMO_MODE", "true")
    for name in (
        "FND_RATE_LIMIT_PER_MINUTE",
        "FND_MAX_CONCURRENT_ANALYSES",
        "FND_ANALYSIS_QUEUE_TIMEOUT",
    ):
        monkeypatch.delenv(name, raising=False)
    settings = Settings.from_env()
    assert settings.demo_mode is True
    assert settings.rate_limit_per_minute == 10
    assert settings.max_concurrent_analyses == 2
    assert settings.analysis_queue_timeout == 20.0


def test_from_env_demo_overrides_are_respected(monkeypatch):
    monkeypatch.setenv("FND_DEMO_MODE", "1")
    monkeypatch.setenv("FND_RATE_LIMIT_PER_MINUTE", "33")
    monkeypatch.setenv("FND_MAX_CONCURRENT_ANALYSES", "4")
    monkeypatch.setenv("FND_ANALYSIS_QUEUE_TIMEOUT", "1.5")
    settings = Settings.from_env()
    assert settings.demo_mode is True
    assert settings.rate_limit_per_minute == 33
    assert settings.max_concurrent_analyses == 4
    assert settings.analysis_queue_timeout == 1.5


def test_from_env_non_demo_keeps_existing_defaults(monkeypatch):
    monkeypatch.delenv("FND_DEMO_MODE", raising=False)
    for name in (
        "FND_RATE_LIMIT_PER_MINUTE",
        "FND_MAX_CONCURRENT_ANALYSES",
        "FND_ANALYSIS_QUEUE_TIMEOUT",
    ):
        monkeypatch.delenv(name, raising=False)
    settings = Settings.from_env()
    assert settings.demo_mode is False
    assert settings.rate_limit_per_minute == 60
    assert settings.max_concurrent_analyses == 0
    assert settings.analysis_queue_timeout == 20.0


def test_demo_banner_and_health_metadata():
    app = _app(Settings(demo_mode=True, enable_web_check=False))
    client = app.test_client()
    home = client.get("/")
    assert home.status_code == 200
    assert b'class="demo-banner"' in home.data
    assert b"Research demo." in home.data
    assert b"Do not paste private or sensitive text" in home.data
    health = client.get("/health")
    platform = health.get_json()["platform"]
    assert platform["demo_mode"] is True
    assert platform["analysis_gate"]["limit"] == 0
    ordinary = _app(Settings(enable_web_check=False)).test_client().get("/")
    assert b"demo-banner" not in ordinary.data


def test_demo_banner_appears_on_error_pages():
    app = _app(Settings(demo_mode=True, enable_web_check=False))
    response = app.test_client().get("/missing")
    assert response.status_code == 404
    assert b"Research demo." in response.data


def test_demo_mode_forces_memory_only_audits_and_snapshots(tmp_path):
    settings = Settings(
        demo_mode=True,
        enable_web_check=False,
        audit_sqlite_path=str(tmp_path / "audits.db"),
        audit_dir=str(tmp_path / "exports"),
        database_url="postgresql://unused/db",
        evidence_snapshot_store="local",
        evidence_snapshot_dir=str(tmp_path / "snapshots"),
    )
    app = _app(settings)
    response = app.test_client().post("/predict", data={"news_text": ARTICLE})
    assert response.status_code == 200
    assert app.extensions["audit_store"].persistent is False
    assert app.extensions["evidence_store"].name == "inline"
    assert not (tmp_path / "audits.db").exists()
    assert not (tmp_path / "exports").exists()
    assert not (tmp_path / "snapshots").exists()


def test_demo_rate_limit_returns_429_with_retry_after():
    settings = Settings(
        demo_mode=True,
        enable_web_check=False,
        rate_limit_per_minute=1,
    )
    client = _app(settings).test_client()
    first = client.post("/predict", data={"news_text": ARTICLE})
    second = client.post("/predict", data={"news_text": ARTICLE})
    assert first.status_code == 200
    assert second.status_code == 429
    assert second.headers["Retry-After"]
    assert second.content_type.startswith("text/html")
    api_client = _app(settings).test_client()
    first_api = api_client.post("/api/predict", json={"text": ARTICLE})
    second_api = api_client.post("/api/predict", json={"text": ARTICLE})
    assert first_api.status_code == 200
    assert second_api.status_code == 429
    assert second_api.get_json()["error"] == "rate limit exceeded; try again later"


def test_demo_oversized_input_returns_413():
    settings = Settings(
        demo_mode=True,
        enable_web_check=False,
        max_upload_bytes=1_000,
        max_media_bytes=1_000,
    )
    client = _app(settings).test_client()
    response = client.post("/api/predict", json={"text": "word " * 400})
    assert response.status_code == 413
    assert "too long" in response.get_json()["error"].lower()


def test_demo_caps_batch_size_but_normal_mode_does_not():
    demo_client = _app(
        Settings(demo_mode=True, enable_web_check=False, rate_limit_per_minute=0)
    ).test_client()
    too_many = demo_client.post(
        "/api/predict/batch", json={"items": [ARTICLE] * 4}
    )
    assert too_many.status_code == 413
    assert too_many.get_json()["error"] == "Send at most 3 articles per batch."
    allowed = demo_client.post("/api/predict/batch", json={"items": [ARTICLE] * 3})
    assert allowed.status_code == 200
    assert len(allowed.get_json()["results"]) == 3
    normal_client = _app(
        Settings(enable_web_check=False, rate_limit_per_minute=0)
    ).test_client()
    normal = normal_client.post(
        "/api/predict/batch", json={"items": [ARTICLE] * 4}
    )
    assert normal.status_code == 200
    assert len(normal.get_json()["results"]) == 4


def test_concurrency_gate_limits_and_times_out_queued_work():
    gate = ConcurrencyGate(1, timeout=0.03)
    assert gate.enabled is True
    acquired, waited = gate.acquire()
    assert acquired is True
    assert waited < 0.5
    blocked, blocked_waited = gate.acquire()
    assert blocked is False
    assert blocked_waited >= 0.02
    snapshot = gate.snapshot()
    assert snapshot["active"] == 1
    assert snapshot["waiting"] == 0
    assert snapshot["limit"] == 1
    gate.release()
    assert gate.snapshot()["active"] == 0
    again, _ = gate.acquire()
    assert again is True
    gate.release()


def test_concurrency_gate_disabled_when_limit_is_zero():
    gate = ConcurrencyGate(0, timeout=0.01)
    assert gate.enabled is False
    assert gate.acquire() == (True, 0.0)
    gate.release()
    assert gate.snapshot()["limit"] == 0


def test_busy_analysis_gate_returns_503_and_recovers():
    settings = Settings(
        demo_mode=True,
        offline=True,
        enable_web_check=False,
        max_concurrent_analyses=1,
        analysis_queue_timeout=0.02,
        rate_limit_per_minute=0,
    )
    app = _app(settings)
    gate = app.extensions["analysis_gate"]
    assert gate.enabled is True
    acquired, _ = gate.acquire()
    assert acquired is True
    client = app.test_client()
    try:
        api = client.post("/api/predict", json={"text": ARTICLE})
        assert api.status_code == 503
        assert api.headers["Retry-After"] == "5"
        assert api.get_json()["queue_timeout"] is True
        html = client.post("/predict", data={"news_text": ARTICLE})
        assert html.status_code == 503
        assert b"analysis queue is busy" in html.data
        assert gate.snapshot()["active"] == 1
    finally:
        gate.release()
    ok = client.post("/api/predict", json={"text": ARTICLE})
    assert ok.status_code == 200
    assert gate.snapshot()["active"] == 0


def test_analysis_gate_releases_slot_after_handler_and_on_errors():
    settings = Settings(
        demo_mode=True,
        offline=True,
        enable_web_check=False,
        max_concurrent_analyses=1,
        analysis_queue_timeout=0.02,
        rate_limit_per_minute=0,
    )
    app = _app(settings)
    gate = app.extensions["analysis_gate"]
    client = app.test_client()
    ok = client.post("/api/predict", json={"text": ARTICLE})
    assert ok.status_code == 200
    assert gate.snapshot()["active"] == 0
    missing = client.post("/api/predict", json={})
    assert missing.status_code == 422
    assert gate.snapshot()["active"] == 0
    media = client.post("/api/analyze-media", data={})
    assert media.status_code in {400, 422}
    assert gate.snapshot()["active"] == 0
