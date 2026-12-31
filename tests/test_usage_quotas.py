from __future__ import annotations

import sqlite3
from datetime import UTC, datetime
from unittest.mock import Mock

import fakeredis
import pytest

from fnd import media, security
from fnd.app import create_app
from fnd.config import Settings
from fnd.detector import Verdict
from fnd.security import QuotaRule, UsageTracker

ARTICLE = "The city council approved two new bus routes after a public meeting on Tuesday."
VERDICT = Verdict("Real", 82.0, "Local report", "fixture")


def make_client(**overrides):
    settings = Settings(
        offline=True,
        enable_provenance=False,
        rate_limit_per_minute=0,
        **overrides,
    )
    detector = Mock()
    detector.analyze.return_value = VERDICT
    detector.engine_status.return_value = {"ready": True}
    app = create_app(settings, detector=detector)
    app.config["TESTING"] = True
    return app, app.test_client(), detector.analyze


def test_parse_key_quotas_matches_raw_keys_and_safe_labels_without_logging_secrets(caplog):
    quotas = security.parse_key_quotas(
        "alpha=500/day,key:1=2000/month,unconfigured-secret=1/day,broken=0/day,week=1/week",
        ("alpha", "beta"),
    )
    assert quotas == {
        "key:0": QuotaRule(500, "day"),
        "key:1": QuotaRule(2000, "month"),
    }
    assert "alpha" not in caplog.text
    assert "unconfigured-secret" not in caplog.text


def test_api_key_label_is_resolved_before_label_lookup():
    quotas = security.parse_key_quotas("key:0=5/day", ("key:0",))
    assert quotas == {"key:0": QuotaRule(5, "day")}


def test_usage_endpoint_counts_predict_and_media_checks_per_key(caplog, monkeypatch):
    app, client, analyze = make_client(api_keys=("first-secret", "second-secret"))
    headers = {"X-API-Key": "first-secret"}

    assert client.get("/api/usage").status_code == 401
    assert client.post("/api/predict", json={"text": ARTICLE}, headers=headers).status_code == 200
    assert client.post("/api/predict", json={"text": ARTICLE}, headers=headers).status_code == 200
    assert (
        client.post(
            "/api/predict",
            json={"text": ARTICLE},
            headers={"X-API-Key": "second-secret"},
        ).status_code
        == 200
    )

    monkeypatch.setattr(
        media,
        "analyze_media_base64",
        lambda *_args, **_kwargs: {
            "filename": "note.png",
            "media_type": "image",
            "sha256": "abc",
            "label": "Unknown",
            "method": "provenance",
            "findings": [],
        },
    )
    media_response = client.post(
        "/api/analyze-media",
        json={"filename": "note.png", "data_base64": "eA=="},
        headers=headers,
    )
    assert media_response.status_code == 200

    response = client.get("/api/usage", headers=headers)
    assert response.status_code == 200
    payload = response.get_json()
    assert payload["backend"] == "memory"
    assert payload["quotas_enabled"] is False
    assert [entry["label"] for entry in payload["keys"]] == ["key:0", "key:1"]
    first, second = payload["keys"]
    assert first["day"]["used"] == 3
    assert first["month"]["used"] == 3
    assert first["day"]["limit"] is None
    assert first["day"]["remaining"] is None
    assert first["day"]["rejected"] == 0
    assert first["day"]["resets_in_seconds"] > 0
    assert second["day"]["used"] == 1
    assert analyze.call_count == 3
    body = response.get_data(as_text=True)
    assert "first-secret" not in body
    assert "second-secret" not in body
    assert "first-secret" not in caplog.text


def test_usage_endpoint_is_open_with_no_keys_and_lists_no_labels():
    _, client, _ = make_client()
    response = client.get("/api/usage")
    assert response.status_code == 200
    payload = response.get_json()
    assert payload == {
        "generated_at": payload["generated_at"],
        "backend": "memory",
        "quotas_enabled": False,
        "keys": [],
    }


def test_daily_quota_returns_429_headers_and_rejected_count():
    _, client, analyze = make_client(
        api_keys=("key-one",), api_key_quotas="key-one=2/day"
    )
    headers = {"X-API-Key": "key-one"}
    first = client.post("/api/predict", json={"text": ARTICLE}, headers=headers)
    second = client.post("/api/predict", json={"text": ARTICLE}, headers=headers)
    assert first.status_code == second.status_code == 200
    assert first.headers["X-Quota-Limit"] == "2"
    assert first.headers["X-Quota-Remaining"] == "1"
    assert second.headers["X-Quota-Remaining"] == "0"

    denied = client.post("/api/predict", json={"text": ARTICLE}, headers=headers)
    assert denied.status_code == 429
    assert denied.get_json()["error"] == "API key day quota exceeded; try again later"
    assert int(denied.headers["Retry-After"]) > 0
    assert denied.headers["X-Quota-Limit"] == "2"
    assert denied.headers["X-Quota-Remaining"] == "0"
    assert denied.headers["X-Quota-Reset"] == denied.headers["Retry-After"]
    assert analyze.call_count == 2

    usage = client.get("/api/usage", headers=headers).get_json()
    day = usage["keys"][0]["day"]
    month = usage["keys"][0]["month"]
    assert day["used"] == 2
    assert day["limit"] == 2
    assert day["remaining"] == 0
    assert day["rejected"] == 1
    assert month["used"] == 2
    assert month["limit"] is None
    assert month["remaining"] is None
    assert month["rejected"] == 0


def test_monthly_quota_with_label_alias_and_batch_row_counting():
    _, client, analyze = make_client(
        api_keys=("secret-one",), api_key_quotas="key:0=2/month"
    )
    headers = {"X-API-Key": "secret-one"}
    payload = {"items": [{"text": ARTICLE}, {"text": ARTICLE}]}
    first = client.post("/api/predict/batch", json=payload, headers=headers)
    assert first.status_code == 200
    assert first.headers["X-Quota-Limit"] == "2"
    assert first.headers["X-Quota-Remaining"] == "0"
    assert analyze.call_count == 2

    denied = client.post("/api/predict/batch", json={"items": [{"text": ARTICLE}]}, headers=headers)
    assert denied.status_code == 429
    assert denied.get_json()["error"] == "API key month quota exceeded; try again later"
    assert denied.headers["Retry-After"]
    assert analyze.call_count == 2

    usage = client.get("/api/usage", headers=headers).get_json()
    entry = usage["keys"][0]
    assert entry["day"]["used"] == 2
    assert entry["day"]["limit"] is None
    assert entry["month"]["used"] == 2
    assert entry["month"]["limit"] == 2
    assert entry["month"]["remaining"] == 0
    assert entry["month"]["rejected"] == 1
    assert entry["day"]["rejected"] == 0


def test_batch_quota_rejection_happens_before_any_analysis():
    _, client, analyze = make_client(
        api_keys=("key-one",), api_key_quotas="key-one=2/day"
    )
    headers = {"X-API-Key": "key-one"}
    response = client.post(
        "/api/predict/batch",
        json={"items": [{"text": ARTICLE}] * 3},
        headers=headers,
    )
    assert response.status_code == 429
    assert response.headers["X-Quota-Limit"] == "2"
    assert response.headers["Retry-After"]
    analyze.assert_not_called()
    usage = client.get("/api/usage", headers=headers).get_json()
    assert usage["keys"][0]["day"]["used"] == 0
    assert usage["keys"][0]["day"]["rejected"] == 3


def test_html_form_quota_error_renders_html_429():
    _, client, analyze = make_client(
        api_keys=("key-one",), api_key_quotas="key-one=1/day"
    )
    headers = {"X-API-Key": "key-one"}
    data = {"news_text": ARTICLE}
    first = client.post("/predict", data=data, headers=headers)
    second = client.post("/predict", data=data, headers=headers)
    assert first.status_code == 200
    assert second.status_code == 429
    assert second.content_type.startswith("text/html")
    assert second.headers["Retry-After"]
    assert analyze.call_count == 1


def test_redis_backend_counts_enforces_quota_and_sets_expiry():
    app, client, analyze = make_client(
        api_keys=("key-one",), api_key_quotas="key-one=1/day"
    )
    fake_redis = fakeredis.FakeRedis()
    tracker = app.extensions["usage_tracker"]
    tracker._client = fake_redis
    headers = {"X-API-Key": "key-one"}

    first = client.post("/api/predict", json={"text": ARTICLE}, headers=headers)
    second = client.post("/api/predict", json={"text": ARTICLE}, headers=headers)
    assert first.status_code == 200
    assert second.status_code == 429
    assert analyze.call_count == 1

    usage = client.get("/api/usage", headers=headers).get_json()
    assert usage["backend"] == "redis"
    assert usage["keys"][0]["day"]["used"] == 1
    assert usage["keys"][0]["day"]["rejected"] == 1

    keys = list(fake_redis.scan_iter(match="fnd:usage:*"))
    assert keys
    assert all(fake_redis.ttl(key) > 0 for key in keys)


def test_redis_failure_falls_back_to_memory_without_blocking_a_verdict(caplog):
    class BrokenRedis:
        def eval(self, *_args, **_kwargs):
            raise RuntimeError("redis is down")

        def mget(self, *_args, **_kwargs):
            raise RuntimeError("redis is down")

    _, client, _ = make_client(api_keys=("key-one",))
    tracker = client.application.extensions["usage_tracker"]
    tracker._client = BrokenRedis()
    headers = {"X-API-Key": "key-one"}

    response = client.post("/api/predict", json={"text": ARTICLE}, headers=headers)
    assert response.status_code == 200
    assert "redis is down" in caplog.text

    usage = client.get("/api/usage", headers=headers)
    assert usage.status_code == 200
    assert usage.get_json()["keys"][0]["day"]["used"] == 1


def test_counter_exception_never_blocks_the_verdict(caplog, monkeypatch):
    _, client, _ = make_client(api_keys=("key-one",))
    tracker = client.application.extensions["usage_tracker"]
    headers = {"X-API-Key": "key-one"}

    def broken_consume(*_args, **_kwargs):
        raise RuntimeError("counter exploded")

    monkeypatch.setattr(tracker, "consume", broken_consume)
    response = client.post("/api/predict", json={"text": ARTICLE}, headers=headers)
    assert response.status_code == 200
    assert "Usage counter failed" in caplog.text
    assert "key-one" not in caplog.text


def test_sqlite_usage_persists_across_app_restarts_without_storing_raw_keys(tmp_path):
    database = tmp_path / "usage.db"
    settings = Settings(
        offline=True,
        enable_provenance=False,
        api_keys=("raw-secret-key",),
        api_key_quotas="raw-secret-key=1/day",
        rate_limit_per_minute=0,
        usage_sqlite_path=str(database),
    )
    detector = Mock()
    detector.analyze.return_value = VERDICT
    first_app = create_app(settings, detector=detector)
    first_app.config["TESTING"] = True
    first_client = first_app.test_client()
    headers = {"X-API-Key": "raw-secret-key"}

    assert first_app.extensions["usage_tracker"].backend == "sqlite"
    assert (
        first_client.post("/api/predict", json={"text": ARTICLE}, headers=headers).status_code
        == 200
    )
    first_usage = first_client.get("/api/usage", headers=headers).get_json()
    assert first_usage["backend"] == "sqlite"
    assert first_usage["keys"][0]["day"]["used"] == 1

    second_app = create_app(settings, detector=detector)
    second_app.config["TESTING"] = True
    second_client = second_app.test_client()
    denied = second_client.post("/api/predict", json={"text": ARTICLE}, headers=headers)
    assert denied.status_code == 429
    usage = second_client.get("/api/usage", headers=headers).get_json()
    assert usage["keys"][0]["day"]["used"] == 1
    assert usage["keys"][0]["day"]["rejected"] == 1

    with sqlite3.connect(database) as connection:
        buckets = {
            row[0] for row in connection.execute("SELECT DISTINCT bucket FROM usage_counters")
        }
    assert buckets == {"key:0"}
    assert b"raw-secret-key" not in database.read_bytes()


def test_sqlite_failure_falls_back_to_memory(caplog, monkeypatch, tmp_path):
    app, client, _ = make_client(
        api_keys=("key-one",),
        api_key_quotas="key-one=1/day",
        usage_sqlite_path=str(tmp_path / "usage.db"),
    )
    tracker = app.extensions["usage_tracker"]
    headers = {"X-API-Key": "key-one"}

    def broken_sqlite(*_args, **_kwargs):
        raise RuntimeError("disk full")

    monkeypatch.setattr(tracker, "_consume_sqlite", broken_sqlite)
    monkeypatch.setattr(tracker, "_read_sqlite", broken_sqlite)

    first = client.post("/api/predict", json={"text": ARTICLE}, headers=headers)
    second = client.post("/api/predict", json={"text": ARTICLE}, headers=headers)
    assert first.status_code == 200
    assert second.status_code == 429
    assert "SQLite usage counter failed" in caplog.text

    usage = client.get("/api/usage", headers=headers)
    assert usage.status_code == 200
    assert "SQLite usage read failed" in caplog.text
    assert usage.get_json()["keys"][0]["day"]["used"] == 1


def test_unusable_sqlite_path_falls_back_to_memory(tmp_path, caplog):
    tracker = UsageTracker(sqlite_path=str(tmp_path))
    assert tracker.backend == "memory"
    assert "Usage SQLite store unavailable" in caplog.text
    result = tracker.consume("key:0", quota=QuotaRule(1, "day"))
    assert result.allowed is True


def test_usage_rolls_over_at_utc_midnight_and_month_boundary():
    tracker = UsageTracker()
    quota = QuotaRule(1, "day")
    before_midnight = datetime(2026, 12, 31, 23, 59, 59, tzinfo=UTC)
    first = tracker.consume("key:0", quota=quota, now=before_midnight)
    assert first.allowed is True
    assert first.reset_seconds == 1

    denied = tracker.consume("key:0", quota=quota, now=before_midnight)
    assert denied.allowed is False
    assert denied.rejected == 1

    after_midnight = datetime(2027, 1, 1, 0, 0, 1, tzinfo=UTC)
    next_day = tracker.consume("key:0", quota=quota, now=after_midnight)
    assert next_day.allowed is True
    assert next_day.used == 1

    entries = tracker.snapshot(["key:0"], {"key:0": quota}, now=after_midnight)
    assert entries[0]["day"]["period"] == "2027-01-01"
    assert entries[0]["day"]["used"] == 1
    assert entries[0]["month"]["period"] == "2027-01"
    assert entries[0]["month"]["used"] == 1


def test_tracker_rejects_non_positive_cost_and_invalid_quota():
    tracker = UsageTracker()
    with pytest.raises(ValueError):
        tracker.consume("key:0", cost=0)
    with pytest.raises(ValueError):
        QuotaRule(0, "day")
    with pytest.raises(ValueError):
        QuotaRule(1, "week")


def test_settings_from_env_reads_usage_quotas_and_sqlite_path(tmp_path, monkeypatch):
    monkeypatch.setenv("FND_DISABLE_DOTENV", "1")
    monkeypatch.setenv("FND_API_KEYS", "env-key")
    monkeypatch.setenv("FND_API_KEY_QUOTAS", "env-key=10/day")
    monkeypatch.setenv("FND_USAGE_SQLITE_PATH", str(tmp_path / "usage.db"))
    settings = Settings.from_env()
    assert settings.api_keys == ("env-key",)
    assert settings.api_key_quotas == "env-key=10/day"
    assert settings.usage_sqlite_path == str(tmp_path / "usage.db")


def test_health_reports_usage_backend_and_quotas():
    app, client, _ = make_client(api_keys=("key-one",), api_key_quotas="key-one=5/day")
    payload = client.get("/health").get_json()
    assert payload["platform"]["usage_store"] == "memory"
    assert payload["platform"]["api_key_quotas"] is True
    assert app.extensions["api_key_quotas"] == {"key:0": QuotaRule(5, "day")}
