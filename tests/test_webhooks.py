from __future__ import annotations

import threading
import time
from unittest.mock import Mock

from fnd import media, webhooks
from fnd.app import create_app
from fnd.config import Settings
from fnd.detector import Verdict

ARTICLE = "The city council approved two new bus routes after a public meeting on Tuesday."
VERDICT = Verdict("Real", 82.0, "Local report", "fixture")


def test_send_webhook_posts_payload_and_logs_failure(monkeypatch, caplog):
    caplog.set_level("INFO")
    sent = {}

    class FakeResponse:
        status_code = 200

        def raise_for_status(self):
            return None

    def fake_post(url, json=None, timeout=None):
        sent.update(url=url, json=json, timeout=timeout)
        return FakeResponse()

    monkeypatch.setattr("requests.post", fake_post)
    assert webhooks.send_webhook("http://127.0.0.1:8065/hooks/abc", "hello", timeout=2.5)
    assert sent == {
        "url": "http://127.0.0.1:8065/hooks/abc",
        "json": {
            "text": "hello",
            "content": "hello",
            "title": "Fake News Detection System",
        },
        "timeout": 2.5,
    }

    def broken_post(*_args, **_kwargs):
        raise RuntimeError("connection refused")

    monkeypatch.setattr("requests.post", broken_post)
    assert webhooks.send_webhook("http://127.0.0.1:8065/hooks/abc", "hello") is False
    assert "Webhook notification failed" in caplog.text
    assert webhooks.send_webhook("", "hello") is False


def test_deliver_webhook_retries_transient_failure_then_succeeds():
    attempts = []
    sleeps = []

    def flaky_sender(url, text, *, title, timeout):
        attempts.append((url, text, title, timeout))
        return len(attempts) > 1

    result = webhooks.deliver_webhook(
        "http://127.0.0.1:8065/hooks/abc",
        "hello",
        title="Alert",
        timeout=1.5,
        max_attempts=3,
        backoff=0.25,
        sender=flaky_sender,
        sleep=sleeps.append,
    )
    assert result is True
    assert len(attempts) == 2
    assert attempts[0] == ("http://127.0.0.1:8065/hooks/abc", "hello", "Alert", 1.5)
    assert sleeps == [0.25]


def test_deliver_webhook_gives_up_after_max_attempts_with_backoff(caplog):
    sleeps = []
    calls = []

    def failing_sender(*_args, **_kwargs):
        calls.append(1)
        raise RuntimeError("server down")

    result = webhooks.deliver_webhook(
        "http://127.0.0.1:8065/hooks/abc",
        "hello",
        max_attempts=3,
        backoff=0.5,
        sender=failing_sender,
        sleep=sleeps.append,
    )
    assert result is False
    assert len(calls) == 3
    assert sleeps == [0.5, 1.0]
    assert "failed after 3 attempts" in caplog.text
    assert "server down" in caplog.text


def test_deliver_webhook_treats_plain_false_sender_result_as_retryable():
    sleeps = []
    results = iter([False, True])

    result = webhooks.deliver_webhook(
        "http://127.0.0.1:8065/hooks/abc",
        "hello",
        max_attempts=2,
        backoff=0.1,
        sender=lambda *_args, **_kwargs: next(results),
        sleep=sleeps.append,
    )
    assert result is True
    assert sleeps == [0.1]


def test_deliver_webhook_does_not_retry_permanent_4xx(monkeypatch, caplog):
    calls = []

    class PermanentResponse:
        status_code = 404

        def raise_for_status(self):
            return None

    def fake_post(*_args, **_kwargs):
        calls.append(1)
        return PermanentResponse()

    monkeypatch.setattr("requests.post", fake_post)
    sleeps = []
    result = webhooks.deliver_webhook(
        "http://127.0.0.1:8065/hooks/missing",
        "hello",
        max_attempts=4,
        backoff=0.5,
        sleep=sleeps.append,
    )
    assert result is False
    assert len(calls) == 1
    assert sleeps == []
    assert "failed permanently: HTTP 404" in caplog.text


def test_deliver_webhook_retries_5xx_responses(monkeypatch):
    calls = []

    class ServerErrorResponse:
        status_code = 503

        def raise_for_status(self):
            raise RuntimeError("503 Service Unavailable")

    def fake_post(*_args, **_kwargs):
        calls.append(1)
        return ServerErrorResponse()

    monkeypatch.setattr("requests.post", fake_post)
    sleeps = []
    result = webhooks.deliver_webhook(
        "http://127.0.0.1:8065/hooks/abc",
        "hello",
        max_attempts=3,
        backoff=0.25,
        sleep=sleeps.append,
        sender=lambda url, text, **kwargs: webhooks._send_once(url, text, **kwargs),
    )
    assert result is False
    assert len(calls) == 3
    assert sleeps == [0.25, 0.5]


def test_notify_verdict_enqueues_without_blocking_and_keeps_sync_fallback(monkeypatch):
    class FakeDispatcher:
        def __init__(self):
            self.jobs = []

        def submit(self, url, text, *, title=None):
            self.jobs.append((url, text, title))
            return True

    settings = Settings(webhook_url="http://127.0.0.1:8065/hooks/abc", slack_webhook_url="")
    dispatcher = FakeDispatcher()
    assert webhooks.notify_verdict(
        settings, {"label": "Real", "confidence": 90.0}, dispatcher=dispatcher
    ) is True
    assert dispatcher.jobs[0][0] == "http://127.0.0.1:8065/hooks/abc"
    assert dispatcher.jobs[0][1].startswith("Fake News Detection System: Real (90.0%)")
    assert webhooks.notify_verdict(Settings(), {"label": "Real"}, dispatcher=dispatcher) is False

    sent = []

    def fake_deliver(url, text, **kwargs):
        sent.append((url, text, kwargs))
        return True

    monkeypatch.setattr(webhooks, "deliver_webhook", fake_deliver)
    assert webhooks.notify_verdict(settings, {"label": "Real", "confidence": 90.0}) is True
    assert sent[0][0] == "http://127.0.0.1:8065/hooks/abc"
    assert sent[0][2]["max_attempts"] == 3
    assert sent[0][2]["backoff"] == 0.5


def test_dispatcher_sends_in_background_with_retry_injected_sender():
    calls = []

    def flaky_sender(url, text, *, title, timeout):
        calls.append((url, text, title))
        return len(calls) > 1

    dispatcher = webhooks.WebhookDispatcher(
        max_queue=5,
        max_attempts=3,
        backoff=0.5,
        sender=flaky_sender,
        sleep=lambda _seconds: None,
    )
    try:
        assert dispatcher.submit("http://127.0.0.1:8065/hooks/abc", "hello") is True
        assert dispatcher.wait_idle(timeout=3.0)
        assert dispatcher.stats() == {
            "submitted": 1,
            "delivered": 1,
            "failed": 0,
            "dropped": 0,
            "pending": 0,
        }
        assert len(calls) == 2
        assert calls[0][1] == "hello"
    finally:
        dispatcher.close(timeout=3.0)


def test_dispatcher_bounded_queue_drops_without_blocking():
    started = threading.Event()
    release = threading.Event()

    def blocking_sender(*_args, **_kwargs):
        started.set()
        release.wait(timeout=3.0)
        return True

    dispatcher = webhooks.WebhookDispatcher(
        max_queue=1, max_attempts=1, sender=blocking_sender, sleep=lambda _s: None
    )
    try:
        assert dispatcher.submit("http://127.0.0.1:8065/hooks/abc", "first") is True
        assert started.wait(timeout=2.0)
        assert dispatcher.submit("http://127.0.0.1:8065/hooks/abc", "second") is True
        before = time.monotonic()
        assert dispatcher.submit("http://127.0.0.1:8065/hooks/abc", "third") is False
        assert time.monotonic() - before < 0.5
        assert dispatcher.stats()["dropped"] == 1
        release.set()
        assert dispatcher.wait_idle(timeout=3.0)
        assert dispatcher.stats()["delivered"] == 2
        assert dispatcher.submit("http://127.0.0.1:8065/hooks/abc", "closed") is True
    finally:
        release.set()
        dispatcher.close(timeout=3.0)
    assert dispatcher.submit("http://127.0.0.1:8065/hooks/abc", "after-close") is False


def test_dispatcher_counts_failed_delivery_and_survives_worker_exception():
    def failing_sender(*_args, **_kwargs):
        return False

    dispatcher = webhooks.WebhookDispatcher(
        max_queue=2, max_attempts=2, backoff=0.0, sender=failing_sender, sleep=lambda _s: None
    )
    try:
        assert dispatcher.submit("http://127.0.0.1:8065/hooks/abc", "hello") is True
        assert dispatcher.wait_idle(timeout=3.0)
        stats = dispatcher.stats()
        assert stats["failed"] == 1
        assert stats["delivered"] == 0
    finally:
        dispatcher.close(timeout=3.0)


def test_create_app_queues_predict_and_media_webhooks_in_background(monkeypatch):
    settings = Settings(
        offline=True,
        enable_provenance=False,
        rate_limit_per_minute=0,
        webhook_url="http://127.0.0.1:8065/hooks/abc",
        slack_webhook_url="",
    )
    detector = Mock()
    detector.analyze.return_value = VERDICT
    detector.engine_status.return_value = {"ready": True}
    app = create_app(settings, detector=detector)
    app.config["TESTING"] = True
    real_dispatcher = app.extensions["webhook_dispatcher"]
    assert isinstance(real_dispatcher, webhooks.WebhookDispatcher)
    real_dispatcher.close(timeout=2.0)

    class FakeDispatcher:
        def __init__(self):
            self.jobs = []

        def submit(self, url, text, *, title=None):
            self.jobs.append((url, text))
            return False

    fake = FakeDispatcher()
    app.extensions["webhook_dispatcher"] = fake
    client = app.test_client()
    response = client.post("/api/predict", json={"text": ARTICLE})
    assert response.status_code == 200
    assert len(fake.jobs) == 1
    assert "Real" in fake.jobs[0][1]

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
        "/api/analyze-media", json={"filename": "note.png", "data_base64": "eA=="}
    )
    assert media_response.status_code == 200
    assert len(fake.jobs) == 2
    assert "Unknown" in fake.jobs[1][1]


def test_settings_from_env_reads_webhook_worker_settings(monkeypatch):
    monkeypatch.setenv("FND_DISABLE_DOTENV", "1")
    monkeypatch.setenv("FND_WEBHOOK_URL", "http://127.0.0.1:8065/hooks/abc")
    monkeypatch.setenv("FND_WEBHOOK_TIMEOUT", "2.5")
    monkeypatch.setenv("FND_WEBHOOK_MAX_ATTEMPTS", "5")
    monkeypatch.setenv("FND_WEBHOOK_RETRY_BACKOFF", "0.2")
    monkeypatch.setenv("FND_WEBHOOK_QUEUE_SIZE", "25")
    settings = Settings.from_env()
    assert settings.webhook_url == "http://127.0.0.1:8065/hooks/abc"
    assert settings.webhook_timeout == 2.5
    assert settings.webhook_max_attempts == 5
    assert settings.webhook_retry_backoff == 0.2
    assert settings.webhook_queue_size == 25


def test_deliver_webhook_returns_false_for_empty_url():
    assert webhooks.deliver_webhook("", "hello") is False
    assert webhooks.WebhookDispatcher().close(timeout=1.0) is None
