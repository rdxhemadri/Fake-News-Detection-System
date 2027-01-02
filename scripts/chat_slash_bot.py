#!/usr/bin/env python3
"""Minimal stdlib-only Slack and Mattermost slash-command bot example.

Verifies incoming Slack signing-secret signatures (HMAC-SHA256 + timestamp replay
window) or Mattermost slash-command tokens, calls ``POST /api/predict`` on a
running Fake News Detection System server, and returns a concise chat message
with the verdict label, confidence, method, and audit link.

No extra runtime dependencies are required (Python standard library only).
"""

from __future__ import annotations

import argparse
import hashlib
import hmac
import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Mapping
from dataclasses import dataclass

DEFAULT_API_URL = "http://127.0.0.1:5000"
DEFAULT_TIMEOUT = 10.0
DEFAULT_MAX_BODY_BYTES = 65_536
DEFAULT_MAX_TEXT_CHARS = 8_000
DEFAULT_MAX_TIMESTAMP_SKEW = 300
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8088


class ConfigError(ValueError):
    """Raised when required slash-command bot configuration is missing or invalid."""


class PredictError(RuntimeError):
    """Raised when calling /api/predict fails."""


@dataclass(frozen=True)
class BotConfig:
    api_url: str = DEFAULT_API_URL
    api_key: str = ""
    slack_signing_secret: str = ""
    mattermost_token: str = ""
    timeout: float = DEFAULT_TIMEOUT
    max_body_bytes: int = DEFAULT_MAX_BODY_BYTES
    max_text_chars: int = DEFAULT_MAX_TEXT_CHARS
    max_timestamp_skew: int = DEFAULT_MAX_TIMESTAMP_SKEW
    host: str = DEFAULT_HOST
    port: int = DEFAULT_PORT

    def validate(self) -> None:
        parsed = urllib.parse.urlparse(self.api_url)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            raise ConfigError("FND_API_URL must be an http:// or https:// URL.")
        if not self.slack_signing_secret and not self.mattermost_token:
            raise ConfigError(
                "Configure FND_SLACK_SIGNING_SECRET and/or FND_MATTERMOST_TOKEN (fail closed)."
            )
        if self.timeout <= 0:
            raise ConfigError("FND_BOT_TIMEOUT must be greater than 0.")
        if self.max_body_bytes <= 0 or self.max_text_chars <= 0:
            raise ConfigError("Payload and text size limits must be greater than 0.")

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> BotConfig:
        source = os.environ if env is None else env
        try:
            timeout = float(source.get("FND_BOT_TIMEOUT", DEFAULT_TIMEOUT))
            max_body_bytes = int(source.get("FND_BOT_MAX_BODY_BYTES", DEFAULT_MAX_BODY_BYTES))
            max_text_chars = int(source.get("FND_BOT_MAX_TEXT_CHARS", DEFAULT_MAX_TEXT_CHARS))
            max_skew = int(source.get("FND_BOT_MAX_TIMESTAMP_SKEW", DEFAULT_MAX_TIMESTAMP_SKEW))
            port = int(source.get("FND_BOT_PORT", DEFAULT_PORT))
        except ValueError as exc:
            raise ConfigError(f"Invalid numeric configuration value: {exc}") from exc
        cfg = cls(
            api_url=source.get("FND_API_URL", DEFAULT_API_URL).strip().rstrip("/"),
            api_key=source.get("FND_API_KEY", "").strip(),
            slack_signing_secret=source.get("FND_SLACK_SIGNING_SECRET", "").strip(),
            mattermost_token=source.get("FND_MATTERMOST_TOKEN", "").strip(),
            timeout=timeout,
            max_body_bytes=max_body_bytes,
            max_text_chars=max_text_chars,
            max_timestamp_skew=max_skew,
            host=source.get("FND_BOT_HOST", DEFAULT_HOST).strip() or DEFAULT_HOST,
            port=port,
        )
        cfg.validate()
        return cfg


def verify_slack_signature(
    signing_secret: str,
    timestamp: str,
    signature: str,
    raw_body: bytes,
    *,
    now: float | None = None,
    max_skew: int = DEFAULT_MAX_TIMESTAMP_SKEW,
) -> bool:
    """Verify Slack v0 HMAC-SHA256 request signature with replay protection."""
    if not signing_secret or not timestamp or not signature:
        return False
    try:
        ts = int(timestamp)
    except ValueError:
        return False
    current = time.time() if now is None else now
    if abs(current - ts) > max_skew:
        return False
    basestring = f"v0:{timestamp}:".encode() + raw_body
    digest = hmac.new(signing_secret.encode("utf-8"), basestring, hashlib.sha256).hexdigest()
    expected = f"v0={digest}"
    return hmac.compare_digest(expected, signature)


def verify_mattermost_token(expected_token: str, provided_token: str) -> bool:
    """Verify Mattermost slash-command token using constant-time comparison."""
    if not expected_token or not provided_token:
        return False
    return hmac.compare_digest(expected_token, provided_token)


def post_predict(
    url: str,
    payload: dict[str, str],
    *,
    headers: dict[str, str],
    timeout: float,
) -> dict:
    """Send one JSON POST request using urllib and return the parsed response dict."""
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310 - scheme validated in BotConfig
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        raise PredictError(f"Prediction API returned HTTP {exc.code}.") from exc
    except TimeoutError as exc:
        raise PredictError("Prediction API request timed out.") from exc
    except urllib.error.URLError as exc:
        if isinstance(exc.reason, TimeoutError):
            raise PredictError("Prediction API request timed out.") from exc
        raise PredictError("Prediction API request failed.") from exc
    except (ValueError, UnicodeDecodeError) as exc:
        raise PredictError("Prediction API returned invalid JSON.") from exc


def format_verdict(result: dict, api_url: str) -> str:
    """Format a /api/predict response for Slack/Mattermost display."""
    label = str(result.get("label") or "Unknown")
    confidence = result.get("confidence")
    conf_text = f"{float(confidence) * 100:.1f}%" if isinstance(confidence, (int, float)) else "n/a"
    method = str(result.get("method") or "unknown")
    parts = [f"Verdict: *{label}* ({conf_text}) via `{method}`"]
    audit = result.get("audit")
    if isinstance(audit, dict) and audit.get("id"):
        audit_id = urllib.parse.quote(str(audit["id"]), safe="")
        parts.append(f"Audit: {api_url.rstrip('/')}/api/audit/{audit_id}")
    return "\n".join(parts)


PosterFn = Callable[..., dict]


def handle_slash_command(
    raw_body: bytes,
    headers: Mapping[str, str],
    config: BotConfig,
    *,
    poster: PosterFn = post_predict,
    now: float | None = None,
) -> tuple[int, dict]:
    """Authenticate, validate, query /api/predict, and build a chat response tuple."""
    if len(raw_body) > config.max_body_bytes:
        return 413, {"response_type": "ephemeral", "text": "Request body is too large."}

    lower_headers = {k.lower(): v for k, v in headers.items()}
    try:
        form = urllib.parse.parse_qs(raw_body.decode("utf-8"), keep_blank_values=True)
    except UnicodeDecodeError:
        return 400, {"response_type": "ephemeral", "text": "Invalid UTF-8 payload."}

    slack_sig = lower_headers.get("x-slack-signature", "")
    slack_ts = lower_headers.get("x-slack-request-timestamp", "")
    mm_token = (form.get("token") or [""])[0]

    authorized = False
    if config.slack_signing_secret and slack_sig:
        authorized = verify_slack_signature(
            config.slack_signing_secret,
            slack_ts,
            slack_sig,
            raw_body,
            now=now,
            max_skew=config.max_timestamp_skew,
        )
    elif config.mattermost_token and mm_token:
        authorized = verify_mattermost_token(config.mattermost_token, mm_token)

    if not authorized:
        return 401, {"response_type": "ephemeral", "text": "Unauthorized slash command request."}

    text = (form.get("text") or [""])[0].strip()
    if not text:
        return 200, {"response_type": "ephemeral", "text": "Usage: /check <claim or headline>"}
    if len(text) > config.max_text_chars:
        return 400, {
            "response_type": "ephemeral",
            "text": f"Text exceeds the {config.max_text_chars}-character limit.",
        }

    req_headers = {"Content-Type": "application/json"}
    if config.api_key:
        req_headers["X-API-Key"] = config.api_key

    try:
        result = poster(
            f"{config.api_url}/api/predict",
            {"text": text},
            headers=req_headers,
            timeout=config.timeout,
        )
    except PredictError as exc:
        return 502, {"response_type": "ephemeral", "text": str(exc)}
    except TimeoutError:
        return 504, {"response_type": "ephemeral", "text": "Prediction API request timed out."}

    return 200, {"response_type": "in_channel", "text": format_verdict(result, config.api_url)}


def _serve(config: BotConfig) -> None:
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer  # noqa: PLC0415

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:  # noqa: N802
            if self.path.split("?", 1)[0] not in {"/", "/slack", "/mattermost"}:
                self._send_json(404, {"error": "Not found."})
                return
            raw_len = self.headers.get("Content-Length")
            try:
                length = int(raw_len) if raw_len is not None else -1
            except ValueError:
                length = -1
            if length < 0:
                self._send_json(400, {"error": "Missing or invalid Content-Length."})
                return
            if length > config.max_body_bytes:
                self._send_json(413, {"error": "Request body is too large."})
                return
            body = self.rfile.read(length)
            status, payload = handle_slash_command(body, dict(self.headers.items()), config)
            self._send_json(status, payload)

        def _send_json(self, status: int, payload: dict) -> None:
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def log_message(self, format: str, *args) -> None:  # noqa: A002
            sys.stderr.write(f"[chat-bot] {self.address_string()} - {format % args}\n")

    server = ThreadingHTTPServer((config.host, config.port), Handler)
    print(f"Listening on http://{config.host}:{config.port} -> {config.api_url}/api/predict")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run a dependency-free Slack/Mattermost slash-command bot for /api/predict."
    )
    parser.add_argument(
        "--check-config",
        action="store_true",
        help="Validate environment configuration and exit without starting the HTTP server.",
    )
    parser.add_argument("--host", help="Bind host override (default: FND_BOT_HOST or 127.0.0.1).")
    parser.add_argument("--port", type=int, help="Bind port override (default: FND_BOT_PORT or 8088).")
    args = parser.parse_args(argv)

    try:
        config = BotConfig.from_env()
        if args.host:
            config = BotConfig(**{**config.__dict__, "host": args.host})
        if args.port is not None:
            config = BotConfig(**{**config.__dict__, "port": args.port})
        config.validate()
    except ConfigError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 1

    if args.check_config:
        modes = []
        if config.slack_signing_secret:
            modes.append("slack")
        if config.mattermost_token:
            modes.append("mattermost")
        print(f"Config OK: api={config.api_url} auth={','.join(modes)} timeout={config.timeout}s")
        return 0

    _serve(config)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
