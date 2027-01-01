"""Flask application factory."""

from __future__ import annotations

import atexit
import csv
import json
import logging
import os
import time
import uuid
from datetime import UTC, datetime
from itertools import islice
from pathlib import Path

from flask import (
    Flask,
    Response,
    current_app,
    g,
    has_app_context,
    jsonify,
    render_template,
    request,
)
from werkzeug.middleware.proxy_fix import ProxyFix

from . import __version__, audit, batch, cache, evidence, media, provenance, security, webhooks
from .config import Settings
from .detector import SCORE_DISCLAIMER, Detector, Verdict
from .resources import resource_root
from .scraper import scrape_url
from .text_utils import normalize_whitespace

logger = logging.getLogger(__name__)

_SINGLE_CHECK_PATHS = frozenset(
    {"/predict", "/api/predict", "/analyze-media", "/api/analyze-media"}
)
_ANALYSIS_PATHS = _SINGLE_CHECK_PATHS | {"/api/predict/batch"}
DEMO_MAX_BATCH_ITEMS = 3


def _configure_logging(debug: bool) -> None:
    level = logging.DEBUG if debug else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)-8s %(name)s: %(message)s",
    )
    for name in ("ddgs", "httpx", "primp"):
        logging.getLogger(name).setLevel(logging.WARNING)


def create_app(
    settings: Settings | None = None,
    *,
    detector: Detector | None = None,
    base_dir: str | os.PathLike | None = None,
) -> Flask:
    """Create the Flask app.

    ``detector`` can be replaced in tests, so the routes are tested without
    torch, transformers or an internet connection.
    """
    settings = settings or Settings.from_env()
    _configure_logging(settings.debug)

    root = Path(base_dir).resolve() if base_dir else resource_root()
    app = Flask(
        __name__,
        template_folder=str(root / "templates"),
        static_folder=str(root / "static"),
    )
    app.config.update(
        MAX_CONTENT_LENGTH=max(settings.max_upload_bytes, settings.max_media_bytes),
        JSON_SORT_KEYS=False,
        SETTINGS=settings,
    )
    if settings.trust_proxy:
        # Trust one reverse-proxy hop for scheme, host and client address.
        app.wsgi_app = ProxyFix(app.wsgi_app, x_for=1, x_proto=1, x_host=1)

    engine = detector or Detector.from_settings(settings, base_dir=root)
    if settings.demo_mode:
        # A public research demo must not persist visitor input to disk, even
        # if a deployment template or local .env sets storage paths.
        audit_store = audit.AuditStore("")
        snapshot_store = evidence.InlineSnapshotStore()
    else:
        audit_store = audit.build_audit_store(settings)
        snapshot_store = evidence.build_snapshot_store(settings)
        if settings.evidence_snapshot_retention_days > 0:
            evidence.purge_expired_snapshots(
                snapshot_store, settings.evidence_snapshot_retention_days
            )
    rate_limiter = security.RateLimiter(
        settings.rate_limit_per_minute, redis_url=settings.redis_url
    )
    analysis_gate = security.ConcurrencyGate(
        settings.max_concurrent_analyses, timeout=settings.analysis_queue_timeout
    )
    app.extensions["analysis_gate"] = analysis_gate
    key_quotas = security.parse_key_quotas(settings.api_key_quotas, settings.api_keys)
    usage_tracker = security.UsageTracker(
        redis_url=settings.redis_url, sqlite_path=settings.usage_sqlite_path
    )
    webhook_dispatcher = None
    if settings.webhook_url or settings.slack_webhook_url:
        webhook_dispatcher = webhooks.WebhookDispatcher(
            max_queue=settings.webhook_queue_size,
            max_attempts=settings.webhook_max_attempts,
            backoff=settings.webhook_retry_backoff,
            timeout=settings.webhook_timeout,
        )
        atexit.register(webhook_dispatcher.close)
    app.extensions["detector"] = engine
    app.extensions["settings"] = settings
    app.extensions["audit_store"] = audit_store
    app.extensions["evidence_store"] = snapshot_store
    app.extensions["rate_limiter"] = rate_limiter
    app.extensions["usage_tracker"] = usage_tracker
    app.extensions["api_key_quotas"] = key_quotas
    app.extensions["webhook_dispatcher"] = webhook_dispatcher
    app.extensions["provenance_cache"] = cache.build_cache(settings)

    @app.context_processor
    def inject_template_flags():
        return {"demo_mode": settings.demo_mode}

    @app.before_request
    def start_request():
        g.request_started = time.perf_counter()
        incoming = request.headers.get("X-Request-ID", "")
        if (
            incoming
            and len(incoming) <= 128
            and all(ch.isalnum() or ch in "-_." for ch in incoming)
        ):
            g.request_id = incoming
        else:
            g.request_id = uuid.uuid4().hex[:16]
        return None

    @app.before_request
    def protect_api():
        is_api = request.path.startswith("/api/")
        is_html_action = request.method == "POST" and request.path in {"/predict", "/analyze-media"}
        if not is_api and not is_html_action:
            return None
        if request.method == "OPTIONS":
            return None
        provided = security.extract_api_key(request.headers)
        if (
            is_api
            and settings.api_auth_enabled
            and not security.key_is_valid(provided, settings.api_keys)
        ):
            if rate_limiter.enabled:
                result = rate_limiter.check("auth:" + (request.remote_addr or "unknown"))
                g.rate_limit_headers = result.headers()
                if not result.allowed:
                    response = jsonify({"error": "rate limit exceeded; try again later"})
                    response.status_code = 429
                    response.headers.update(result.headers())
                    response.headers["Retry-After"] = str(result.reset_seconds)
                    return response
            return (
                jsonify({"error": "invalid or missing API key; use X-API-Key"}),
                401,
                {"WWW-Authenticate": "Bearer"},
            )
        key_bucket = security.api_key_bucket(provided, settings.api_keys)
        g.api_key_bucket = key_bucket
        if rate_limiter.enabled:
            # ProxyFix resolves remote_addr from the trusted hop; never trust the spoofable leftmost X-Forwarded-For entry.
            identifier = request.remote_addr or "unknown"
            if is_api and settings.api_auth_enabled and key_bucket:
                identifier = key_bucket
            g.rate_limit_identifier = identifier
            result = rate_limiter.check(identifier)
            g.rate_limit_headers = result.headers()
            if not result.allowed:
                if is_api:
                    response = jsonify({"error": "rate limit exceeded; try again later"})
                else:
                    response = app.make_response(
                        (
                            render_template(
                                "error.html",
                                code=429,
                                message="Too many requests. Please try again later.",
                            ),
                            429,
                        )
                    )
                response.status_code = 429
                response.headers.update(result.headers())
                response.headers["Retry-After"] = str(result.reset_seconds)
                return response
        if key_bucket and request.path in _SINGLE_CHECK_PATHS:
            # Batch checks count all submitted rows in one call in the batch route.
            try:
                usage_result = usage_tracker.consume(
                    key_bucket, quota=key_quotas.get(key_bucket)
                )
            except Exception as exc:  # noqa: BLE001 - counters are best-effort
                logger.warning("Usage counter failed: %s", exc)
                usage_result = None
            if usage_result is not None:
                g.quota_headers = usage_result.headers()
                if not usage_result.allowed:
                    message = (
                        f"API key {usage_result.period} quota exceeded; try again later"
                    )
                    if is_api:
                        response = jsonify({"error": message})
                    else:
                        response = app.make_response(
                            (
                                render_template(
                                    "error.html",
                                    code=429,
                                    message="API key quota exceeded. Please try again later.",
                                ),
                                429,
                            )
                        )
                    response.status_code = 429
                    response.headers.update(usage_result.headers())
                    response.headers["Retry-After"] = str(usage_result.reset_seconds)
                    return response
        return None

    @app.before_request
    def limit_analysis_concurrency():
        if not analysis_gate.enabled or request.method != "POST":
            return None
        if request.path not in _ANALYSIS_PATHS:
            return None
        acquired, waited = analysis_gate.acquire()
        g.analysis_waited_seconds = waited
        if not acquired:
            message = (
                "The analysis queue is busy. Please try again in a few seconds."
            )
            if request.path.startswith("/api/"):
                response = jsonify({"error": message, "queue_timeout": True})
            else:
                response = app.make_response(
                    (
                        render_template("error.html", code=503, message=message),
                        503,
                    )
                )
            response.status_code = 503
            response.headers["Retry-After"] = "5"
            return response
        g.analysis_slot = True
        return None

    @app.teardown_request
    def release_analysis_slot(_exc):
        if getattr(g, "analysis_slot", False):
            g.analysis_slot = False
            analysis_gate.release()

    @app.after_request
    def add_rate_headers(response):
        for attribute in ("rate_limit_headers", "quota_headers"):
            headers = getattr(g, attribute, None)
            if headers:
                for key, value in headers.items():
                    response.headers.setdefault(key, value)
        return response

    @app.after_request
    def harden_response(response):
        response.headers.setdefault("X-Request-ID", getattr(g, "request_id", ""))
        if settings.security_headers:
            response.headers.setdefault("X-Content-Type-Options", "nosniff")
            response.headers.setdefault("X-Frame-Options", "DENY")
            response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
            response.headers.setdefault(
                "Permissions-Policy", "camera=(), microphone=(), geolocation=()"
            )
            response.headers.setdefault("Cross-Origin-Opener-Policy", "same-origin")
            response.headers.setdefault(
                "Content-Security-Policy",
                "default-src 'self'; img-src 'self' data:; style-src 'self' 'unsafe-inline'; "
                "script-src 'self'; font-src 'self'; connect-src 'self'; object-src 'none'; "
                "base-uri 'self'; frame-ancestors 'none'; form-action 'self'",
            )
            if request.is_secure and not settings.debug:
                response.headers.setdefault(
                    "Strict-Transport-Security", "max-age=31536000; includeSubDomains"
                )
        if (
            settings.request_logging
            and not request.path.startswith("/static/")
            and request.path not in {"/livez", "/health"}
        ):
            started = getattr(g, "request_started", None)
            duration_ms = (time.perf_counter() - started) * 1000 if started else 0.0
            logger.info(
                "request id=%s method=%s path=%s status=%s duration_ms=%.1f",
                getattr(g, "request_id", "-"),
                request.method,
                request.path,
                response.status_code,
                duration_ms,
            )
        return response

    def _engines() -> dict[str, str]:
        return engine.engine_status()

    def _ready(engines: dict[str, str]) -> bool:
        # The AI-text, decision and provenance layers are auxiliary. They do
        # not count as a Real/Fake engine for readiness.
        return any(
            engines.get(name) == "ready"
            for name in ("web", "transformer", "legacy")
        )

    @app.get("/")
    def home():
        return render_template("index.html", engines=_engines(), version=__version__)

    @app.get("/livez")
    def livez():
        return jsonify({"status": "alive", "version": __version__}), 200

    @app.get("/readyz")
    def readyz():
        engines = _engines()
        ready = _ready(engines)
        return (
            jsonify(
                {
                    "status": "ready" if ready else "not_ready",
                    "version": __version__,
                    "engines": engines,
                }
            ),
            200 if ready else 503,
        )

    @app.get("/health")
    def health():
        engines = _engines()
        ready = _ready(engines)
        return (
            jsonify(
                {
                    "status": "ok" if ready else "degraded",
                    "version": __version__,
                    "offline_mode": settings.offline,
                    "engines": engines,
                    "platform": {
                        "demo_mode": settings.demo_mode,
                        "api_keys": settings.api_auth_enabled,
                        "rate_limit_per_minute": settings.rate_limit_per_minute,
                        "analysis_gate": analysis_gate.snapshot(),
                        "redis_cache": bool(settings.redis_url),
                        "usage_store": usage_tracker.backend,
                        "api_key_quotas": bool(key_quotas),
                        "audit_store": audit_store.persistent,
                        "media_check": settings.enable_media_check,
                        "provenance": settings.enable_provenance,
                        "evidence_snapshots": settings.enable_evidence_snapshots,
                        "evidence_store": snapshot_store.name,
                        "agent": bool(engine.agent),
                    },
                }
            ),
            200 if ready else 503,
        )

    @app.post("/predict")
    def predict():
        return _handle(
            engine,
            settings,
            audit_store,
            snapshot_store=snapshot_store,
            json_response=False,
        )

    @app.post("/api/predict")
    def api_predict():
        return _handle(
            engine,
            settings,
            audit_store,
            snapshot_store=snapshot_store,
            json_response=True,
        )

    @app.post("/api/predict/batch")
    def api_predict_batch():
        if request.mimetype not in ("application/json", "text/csv", *batch.JSONL_TYPES):
            return jsonify({"error": "Send JSON, JSONL or CSV."}), 415
        if (request.content_length or 0) > settings.max_upload_bytes:
            return too_large(None)
        data = request.stream.read(settings.max_upload_bytes + 1)
        if len(data) > settings.max_upload_bytes:
            return too_large(None)
        try:
            items = batch.iter_rows(data.decode("utf-8-sig"), request.mimetype)
            rows = list(islice(items, batch.MAX_BATCH_ITEMS + 1))
        except (ValueError, RecursionError, csv.Error):
            message = "Expected UTF-8 JSON with an items array, JSONL or CSV with a text header."
            return jsonify({"error": message}), 422
        if not rows:
            return jsonify({"error": "Provide at least one article."}), 422
        max_items = DEMO_MAX_BATCH_ITEMS if settings.demo_mode else batch.MAX_BATCH_ITEMS
        if len(rows) > max_items:
            message = f"Send at most {max_items} articles per batch."
            return jsonify({"error": message}), 413

        # protect_api charged the first row. Reserve the rest before producing any audits.
        if rate_limiter.enabled and len(rows) > 1:
            limit = rate_limiter.check(g.rate_limit_identifier, cost=len(rows) - 1)
            g.rate_limit_headers = limit.headers()
            if not limit.allowed:
                return (
                    jsonify({"error": "rate limit exceeded; try again later"}),
                    429,
                    {"Retry-After": str(limit.reset_seconds)},
                )

        key_bucket = getattr(g, "api_key_bucket", "")
        if key_bucket:
            try:
                usage_result = usage_tracker.consume(
                    key_bucket, cost=len(rows), quota=key_quotas.get(key_bucket)
                )
            except Exception as exc:  # noqa: BLE001 - counters are best-effort
                logger.warning("Usage counter failed: %s", exc)
                usage_result = None
            if usage_result is not None:
                g.quota_headers = usage_result.headers()
                if not usage_result.allowed:
                    message = (
                        f"API key {usage_result.period} quota exceeded; try again later"
                    )
                    return (
                        jsonify({"error": message}),
                        429,
                        {
                            "Retry-After": str(usage_result.reset_seconds),
                            **usage_result.headers(),
                        },
                    )

        for row, text, error in rows:
            content = normalize_whitespace(text)
            if not error and len(content) < batch.MIN_ARTICLE_CHARS:
                error = "Add at least a few sentences of news text to analyse."
            if not error and len(text) > settings.max_content_chars:
                error = f"Article exceeds {settings.max_content_chars} characters."
            if error:
                row["error"] = error
                continue
            try:
                verdict, payload = _analyse_article(
                    engine, settings, audit_store, content, snapshot_store=snapshot_store
                )
                row.update(payload)
                if verdict.is_error:
                    row["error"] = verdict.reason
            except Exception:  # One failed article must not discard completed results.
                logger.warning("Batch analysis failed at line %d", row["line"])
                row["error"] = "Could not analyse this article."
        return jsonify({"results": [row for row, _, _ in rows]}), 200

    @app.post("/analyze-media")
    def analyze_media_page():
        return _handle_media(engine, settings, audit_store, json_response=False)

    @app.post("/api/analyze-media")
    def api_analyze_media():
        return _handle_media(engine, settings, audit_store, json_response=True)

    @app.get("/api/brain")
    def api_brain():
        from .brain.cli import brain_status  # noqa: PLC0415 - light import

        return jsonify(brain_status(settings)), 200

    @app.get("/api/usage")
    def api_usage():
        buckets = [f"key:{index}" for index in range(len(settings.api_keys))]
        entries = usage_tracker.snapshot(buckets, key_quotas)
        return (
            jsonify(
                {
                    "generated_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "backend": usage_tracker.backend,
                    "quotas_enabled": bool(key_quotas),
                    "keys": entries,
                }
            ),
            200,
        )

    @app.get("/api/audit/<record_id>")
    def api_audit(record_id: str):
        record = audit_store.get(record_id)
        if record is None:
            return jsonify({"error": "audit record not found"}), 404
        valid = audit.verify_audit(record, settings.audit_secret)
        return jsonify({"valid": valid, "record": record}), 200

    @app.get("/api/audit/<record_id>/export")
    def api_audit_export(record_id: str):
        record = audit_store.get(record_id)
        if record is None:
            return jsonify({"error": "audit record not found"}), 404
        valid = audit.verify_audit(record, settings.audit_secret)
        safe_id = "".join(
            ch for ch in str(record.get("id", record_id)) if ch.isalnum() or ch in "-_"
        )
        headers = {"X-Audit-Valid": "true" if valid else "false"}
        if request.args.get("format", "").lower() in {"md", "markdown"}:
            headers["Content-Disposition"] = f'attachment; filename="audit-{safe_id or record_id}.md"'
            return Response(
                audit.render_markdown(record, valid=valid),
                mimetype="text/markdown",
                headers=headers,
            )
        headers["Content-Disposition"] = f'attachment; filename="audit-{safe_id or record_id}.json"'
        return Response(
            json.dumps(record, indent=2, ensure_ascii=False),
            mimetype="application/json",
            headers=headers,
        )

    @app.errorhandler(404)
    def not_found(_error):
        if request.path.startswith("/api/"):
            return jsonify({"error": "not found"}), 404
        return render_template("error.html", code=404, message="This page does not exist."), 404

    @app.errorhandler(413)
    def too_large(_error):
        message = "The submitted content is too large. Use a smaller input or raise the limit."
        if request.path.startswith("/api/"):
            return jsonify({"error": message}), 413
        return render_template("error.html", code=413, message=message), 413

    @app.errorhandler(500)
    def server_error(error):  # pragma: no cover - defensive
        logger.exception("Unhandled error: %s", error)
        if request.path.startswith("/api/"):
            return jsonify({"error": "internal server error"}), 500
        return (
            render_template(
                "error.html", code=500, message="The analysis engine failed. Try again."
            ),
            500,
        )

    return app


def _save_audit(
    store: audit.AuditStore,
    settings: Settings,
    *,
    verdict: dict,
    input_info: dict,
    record_provenance: dict | None = None,
    media_report: dict | None = None,
    decision: dict | None = None,
    claims: list | None = None,
    evidence_snapshots: list | None = None,
) -> dict:
    record = audit.build_audit_record(
        verdict=verdict,
        input_info=input_info,
        provenance=record_provenance,
        media=media_report,
        decision=decision,
        claims=claims,
        evidence_snapshots=evidence_snapshots,
        settings=settings,
    )
    try:
        store.save(record)
        if settings.audit_dir and not settings.demo_mode:
            audit.export_audit_file(record, settings.audit_dir)
    except Exception as exc:  # noqa: BLE001 - audit storage must not fail a check
        logger.warning("Audit save failed: %s", exc)
    return record


_FORM_MIMETYPES = ("multipart/form-data", "application/x-www-form-urlencoded")


def _json_object_body() -> dict | None:
    """Return the JSON body as a dict.

    An absent or blank body, or a form post, gives ``{}``. Any other body must be a JSON
    object, whatever its content type: ``null``, an array, a scalar or malformed JSON
    gives ``None``, so the caller can say "JSON body must be an object."
    """
    if request.mimetype in _FORM_MIMETYPES:
        return {}
    if not request.get_data(cache=True).strip():
        return {}
    raw = request.get_json(silent=True, force=True)
    if isinstance(raw, dict):
        return raw
    return None


def _error_response(message: str, *, json_response: bool, status: int = 422, method: str = "Input check"):
    if json_response:
        return (
            jsonify(
                {
                    "error": message,
                    "abstained": True,
                    "confidence_note": SCORE_DISCLAIMER,
                }
            ),
            status,
        )
    return (
        render_template(
            "prediction.html",
            result="Error",
            confidence=0,
            confidence_note=SCORE_DISCLAIMER,
            reason=message,
            method=method,
            evidence=[],
            trail=[],
            truncated=False,
            ai=None,
            content_type=None,
            content_confidence=0.0,
            claims=[],
            decision=None,
            provenance={},
            audit=None,
            clickbait=None,
            conflict=False,
        ),
        status,
    )


def _analyse_article(
    detector: Detector,
    settings: Settings,
    store: audit.AuditStore,
    content: str,
    url_input: str = "",
    *,
    snapshot_store=None,
) -> tuple[Verdict, dict]:
    verdict = detector.analyze(content)
    verdict_dict = verdict.to_dict()
    record_provenance: dict = {}
    web_checked = any(
        step.get("stage") == "web" and step.get("status") in {"hit", "miss"}
        for step in verdict.trail
    )
    if settings.enable_provenance:
        try:
            provenance_cache = (
                current_app.extensions.get("provenance_cache")
                if has_app_context()
                else None
            )
            record_provenance = provenance.provenance_report(
                text=content,
                url=url_input,
                settings=settings,
                web_evidence=verdict.evidence if web_checked else None,
                web_checked=web_checked,
                cache=provenance_cache,
            )
        except Exception as exc:  # noqa: BLE001 - provenance must not stop a check
            logger.info("Provenance report failed: %s", exc)
            record_provenance = {"error": "Provenance report failed."}

    snapshots: list[dict] = []
    if settings.enable_evidence_snapshots:
        try:
            snapshots = evidence.snapshot_evidence(
                verdict=verdict_dict,
                provenance=record_provenance,
                input_url=url_input,
                input_text=content,
                settings=settings,
                store=snapshot_store,
            )
            evidence.attach_snapshot_refs(
                verdict=verdict_dict,
                provenance=record_provenance,
                snapshots=snapshots,
            )
        except Exception as exc:  # noqa: BLE001 - snapshots must not fail a check
            logger.warning("Evidence snapshot failed: %s", exc)
            snapshots = []

    record = _save_audit(
        store,
        settings,
        verdict=verdict_dict,
        input_info=audit.input_summary(text=content, url=url_input),
        record_provenance=record_provenance,
        decision=verdict.decision,
        claims=list(verdict.claims),
        evidence_snapshots=snapshots,
    )
    webhooks.notify_verdict(
        settings,
        verdict_dict,
        dispatcher=current_app.extensions.get("webhook_dispatcher"),
    )
    return verdict, {**verdict_dict, "provenance": record_provenance, "audit": record}


def _handle(
    detector: Detector,
    settings: Settings,
    store: audit.AuditStore,
    *,
    snapshot_store=None,
    json_response: bool,
):
    """Shared logic for the HTML form and the JSON API."""
    content_length = request.content_length or 0
    if content_length > settings.max_upload_bytes:
        message = "The submitted text is too long. Paste a shorter article."
        if json_response:
            return jsonify({"error": message}), 413
        return render_template("error.html", code=413, message=message), 413

    if json_response:
        payload = _json_object_body()
        if payload is None:
            return _error_response("JSON body must be an object.", json_response=json_response)
        url_input = normalize_whitespace(str(payload.get("url", "")))
        text_input = normalize_whitespace(str(payload.get("text", "")))
    else:
        url_input = normalize_whitespace(request.form.get("news_url", ""))
        text_input = normalize_whitespace(request.form.get("news_text", ""))

    content = ""
    if url_input:
        if settings.offline:
            return _error_response(
                "URL checks are disabled in offline mode. Paste article text instead.",
                json_response=json_response,
                method="URL check",
            )
        article = scrape_url(
            url_input,
            timeout=settings.url_timeout,
            allow_private=settings.allow_private_urls,
        )
        if article is None:
            message = (
                "Could not read that URL. Check that the link is public and reachable."
            )
            return _error_response(message, json_response=json_response, method="URL check")
        content = article.full_text
    else:
        content = text_input

    if len(content) < batch.MIN_ARTICLE_CHARS:
        return _error_response(
            "Add at least a few sentences of news text to analyse.",
            json_response=json_response,
        )

    verdict, payload = _analyse_article(
        detector,
        settings,
        store,
        content,
        url_input,
        snapshot_store=snapshot_store,
    )
    if json_response:
        return jsonify(payload), 200 if not verdict.is_error else 422

    return render_template(
        "prediction.html",
        result=verdict.label,
        confidence=verdict.confidence,
        confidence_note=SCORE_DISCLAIMER,
        reason=verdict.reason,
        method=verdict.method,
        evidence=payload.get("evidence", list(verdict.evidence)),
        snapshots=payload.get("audit", {}).get("evidence_snapshots", []),
        trail=list(verdict.trail),
        truncated=verdict.truncated,
        ai=verdict.ai_generated,
        content_type=verdict.content_type,
        content_confidence=verdict.content_confidence,
        claims=list(verdict.claims),
        decision=verdict.decision,
        provenance=payload["provenance"],
        audit=payload["audit"],
        clickbait=verdict.clickbait,
        conflict=verdict.conflict,
    )


def _handle_media(
    engine: Detector,
    settings: Settings,
    store: audit.AuditStore,
    *,
    json_response: bool,
):
    if not settings.enable_media_check:
        message = "Media analysis is disabled."
        if json_response:
            return jsonify({"error": message}), 503
        return render_template("error.html", code=503, message=message), 503

    filename = ""
    content_type = ""
    data = b""
    if request.files.get("file"):
        upload = request.files["file"]
        filename = upload.filename or "upload.bin"
        content_type = upload.mimetype or ""
        data = upload.read()
    else:
        payload = _json_object_body()
        if payload is None:
            return _media_error(
                "JSON body must be an object.", json_response=json_response, status=422
            )
        filename = str(payload.get("filename", "upload.bin"))
        content_type = str(payload.get("content_type", ""))
        encoded = payload.get("data_base64") or payload.get("data") or ""
        if encoded:
            try:
                result = media.analyze_media_base64(
                    filename, str(encoded), content_type=content_type, settings=settings
                )
                return _finish_media(result, settings, store, json_response=json_response)
            except media.MediaTooLarge:
                return _media_error(
                    f"Media file is larger than the {settings.max_media_bytes} byte limit.",
                    json_response=json_response,
                    status=413,
                )
            except media.MediaFormatError:
                return _media_error(
                    "Invalid base64 media data.",
                    json_response=json_response,
                    status=422,
                )
            except ValueError:
                return _media_error(
                    "Media file is empty or not valid media data.",
                    json_response=json_response,
                    status=422,
                )

    if not data:
        return _media_error(
            "Send a multipart file field named file, or JSON with filename and data_base64.",
            json_response=json_response,
            status=422,
        )
    if len(data) > settings.max_media_bytes:
        return _media_error(
            f"Media file is larger than the {settings.max_media_bytes} byte limit.",
            json_response=json_response,
            status=413,
        )
    try:
        result = media.analyze_media(
            filename, data, content_type=content_type, settings=settings
        )
    except media.MediaTooLarge:
        return _media_error(
            f"Media file is larger than the {settings.max_media_bytes} byte limit.",
            json_response=json_response,
            status=413,
        )
    except ValueError:
        return _media_error(
            "Media file is empty or not valid media data.",
            json_response=json_response,
            status=422,
        )
    return _finish_media(result, settings, store, json_response=json_response)


def _finish_media(
    result: dict,
    settings: Settings,
    store: audit.AuditStore,
    *,
    json_response: bool,
):
    fake_verdict = {
        "label": result.get("label", "Unknown"),
        "confidence": result.get("ai_probability") or 0.0,
        "reason": "; ".join(result.get("findings", [])[:4]),
        "method": result.get("method", ""),
        "evidence": [],
        "trail": [
            {
                "stage": "media",
                "status": "info",
                "detail": result.get("method", ""),
            }
        ],
        "truncated": False,
        "ai_generated": None,
        "content_type": result.get("media_type", "media"),
    }
    record = _save_audit(
        store,
        settings,
        verdict=fake_verdict,
        input_info=audit.input_summary(filename=result.get("filename", "")),
        record_provenance={
            "sha256": result.get("sha256"),
            "metadata": result.get("metadata"),
            "c2pa": result.get("c2pa"),
            "phash": result.get("phash"),
            "reverse_lookup": result.get("reverse_lookup"),
        },
        media_report=result,
    )
    result = dict(result)
    result["audit"] = record
    webhooks.notify_verdict(
        settings,
        fake_verdict,
        dispatcher=current_app.extensions.get("webhook_dispatcher"),
    )
    if json_response:
        return jsonify(result), 200
    return render_template("media_result.html", result=result, version=__version__), 200


def _media_error(message: str, *, json_response: bool, status: int = 422):
    if json_response:
        return jsonify({"error": message}), status
    return render_template("error.html", code=status, message=message), status
