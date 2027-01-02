"""Offline tests for scripts/chat_slash_bot.py (no real network or Slack calls)."""

from __future__ import annotations

import hashlib
import hmac
import importlib.util
import sys
import urllib.parse
from pathlib import Path

import pytest

SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "chat_slash_bot.py"
_SPEC = importlib.util.spec_from_file_location("chat_slash_bot", SCRIPT_PATH)
assert _SPEC and _SPEC.loader
bot = importlib.util.module_from_spec(_SPEC)
sys.modules["chat_slash_bot"] = bot
_SPEC.loader.exec_module(bot)


def _sign_slack(secret: str, timestamp: str, body: bytes) -> str:
    digest = hmac.new(
        secret.encode("utf-8"),
        f"v0:{timestamp}:".encode() + body,
        hashlib.sha256,
    ).hexdigest()
    return f"v0={digest}"


def _slack_config(**overrides) -> bot.BotConfig:
    data = {
        "api_url": "https://fnd.example.org",
        "api_key": "super-secret-api-key",
        "slack_signing_secret": "slack-signing-secret",
        "mattermost_token": "mm-secret-token",
        "timeout": 5.0,
    }
    data.update(overrides)
    return bot.BotConfig(**data)


def test_config_fails_closed_without_auth(monkeypatch, capsys):
    for key in ("FND_SLACK_SIGNING_SECRET", "FND_MATTERMOST_TOKEN"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("FND_API_URL", "http://127.0.0.1:5000")
    assert bot.main(["--check-config"]) == 1
    assert "fail closed" in capsys.readouterr().err


def test_check_config_succeeds_without_echoing_secrets(monkeypatch, capsys):
    monkeypatch.setenv("FND_API_URL", "https://fnd.example.org")
    monkeypatch.setenv("FND_API_KEY", "do-not-print-key")
    monkeypatch.setenv("FND_SLACK_SIGNING_SECRET", "do-not-print-secret")
    monkeypatch.delenv("FND_MATTERMOST_TOKEN", raising=False)
    assert bot.main(["--check-config"]) == 0
    out = capsys.readouterr().out
    assert "Config OK" in out
    assert "slack" in out
    assert "do-not-print-key" not in out
    assert "do-not-print-secret" not in out


def test_slack_valid_signature_formats_verdict_and_audit_link():
    body = urllib.parse.urlencode({"text": "Breaking claim text"}).encode("utf-8")
    ts = "1700000000"
    sig = _sign_slack("slack-signing-secret", ts, body)
    seen = {}

    def fake_post(url, payload, *, headers, timeout):
        seen.update({"url": url, "payload": payload, "headers": headers, "timeout": timeout})
        return {
            "label": "Fake",
            "confidence": 0.912,
            "method": "evidence+roberta",
            "audit": {"id": "abc123"},
        }

    status, resp = bot.handle_slash_command(
        body,
        {"X-Slack-Signature": sig, "X-Slack-Request-Timestamp": ts},
        _slack_config(),
        poster=fake_post,
        now=1700000010,
    )
    assert status == 200
    assert seen["url"] == "https://fnd.example.org/api/predict"
    assert seen["payload"] == {"text": "Breaking claim text"}
    assert seen["headers"]["X-API-Key"] == "super-secret-api-key"
    assert seen["timeout"] == 5.0
    assert "*Fake*" in resp["text"]
    assert "91.2%" in resp["text"]
    assert "`evidence+roberta`" in resp["text"]
    assert "https://fnd.example.org/api/audit/abc123" in resp["text"]
    assert "super-secret-api-key" not in resp["text"]


@pytest.mark.parametrize("bad_sig,ts_offset", [("v0=deadbeef", 0), (None, 600)])
def test_slack_rejects_bad_signature_and_stale_timestamp(bad_sig, ts_offset):
    body = b"text=hello"
    ts = str(1700000000 - ts_offset)
    sig = bad_sig if bad_sig is not None else _sign_slack("slack-signing-secret", ts, body)
    status, resp = bot.handle_slash_command(
        body,
        {"X-Slack-Signature": sig, "X-Slack-Request-Timestamp": ts},
        _slack_config(),
        now=1700000000,
    )
    assert status == 401
    assert "Unauthorized" in resp["text"]


def test_mattermost_token_auth_and_rejection():
    ok_body = urllib.parse.urlencode({"token": "mm-secret-token", "text": "Check me"}).encode()
    status, resp = bot.handle_slash_command(
        ok_body,
        {},
        _slack_config(),
        poster=lambda *_, **__: {"label": "Real", "confidence": 0.75, "method": "tfidf"},
    )
    assert status == 200
    assert "*Real*" in resp["text"]

    bad_body = urllib.parse.urlencode({"token": "wrong", "text": "Check me"}).encode()
    status, _ = bot.handle_slash_command(bad_body, {}, _slack_config())
    assert status == 401


def test_oversized_payload_and_text_rejected():
    cfg = _slack_config(max_body_bytes=64, max_text_chars=5)
    status, _ = bot.handle_slash_command(b"x" * 65, {}, cfg)
    assert status == 413

    body = urllib.parse.urlencode({"token": "mm-secret-token", "text": "123456"}).encode()
    status, resp = bot.handle_slash_command(body, {}, cfg)
    assert status == 400
    assert "5-character" in resp["text"]


def test_api_error_and_timeout_do_not_leak_secrets():
    body = urllib.parse.urlencode({"token": "mm-secret-token", "text": "Check me"}).encode()

    def raise_api(*_, **__):
        raise bot.PredictError("Prediction API returned HTTP 500.")

    status, resp = bot.handle_slash_command(body, {}, _slack_config(), poster=raise_api)
    assert status == 502
    assert "HTTP 500" in resp["text"]
    assert "super-secret-api-key" not in resp["text"]

    def raise_timeout(*_, **__):
        raise TimeoutError("timed out")

    status, resp = bot.handle_slash_command(body, {}, _slack_config(), poster=raise_timeout)
    assert status == 504
    assert "timed out" in resp["text"]
