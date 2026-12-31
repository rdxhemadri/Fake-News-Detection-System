"""Optional webhook notifications, with open-source self-hosted options first.

Set ``FND_WEBHOOK_URL`` to post a short summary after each check. The JSON body
has both ``text`` and ``content`` keys, so it works with free and open-source
chat servers (Mattermost, Rocket.Chat, Zulip bridge) and with hosted services
you already use. ``FND_SLACK_WEBHOOK_URL`` still works as an alias.

The Flask app enqueues notifications on a small bounded background worker so a
slow or unavailable webhook never delays a verdict. Transient failures are
retried with exponential backoff up to a configured attempt count. The request
path never waits for the webhook and failures never change the verdict or
status code.
"""

from __future__ import annotations

import logging
import queue
import threading
import time
from dataclasses import dataclass

logger = logging.getLogger(__name__)

DEFAULT_TITLE = "Fake News Detection System"
DEFAULT_TIMEOUT = 4.0
DEFAULT_MAX_ATTEMPTS = 3
DEFAULT_BACKOFF = 0.5
DEFAULT_QUEUE_SIZE = 100


class _WebhookError(Exception):
    """Internal single-attempt failure with a retry classification."""

    def __init__(self, message: str, *, retryable: bool = True) -> None:
        super().__init__(message)
        self.retryable = retryable


def _is_permanent_status(status_code: int | None) -> bool:
    return (
        status_code is not None
        and 400 <= status_code < 500
        and status_code not in {408, 429}
    )


def _response_status(response) -> int | None:
    status = getattr(response, "status_code", None)
    return status if isinstance(status, int) else None


def _send_once(
    webhook_url: str,
    text: str,
    *,
    title: str = DEFAULT_TITLE,
    timeout: float = DEFAULT_TIMEOUT,
) -> bool:
    """Make one delivery attempt, raising ``_WebhookError`` on failure."""
    import requests  # noqa: PLC0415 - optional dependency, imported lazily

    payload = {"text": text, "content": text, "title": title}
    try:
        response = requests.post(webhook_url, json=payload, timeout=timeout)
    except Exception as exc:  # noqa: BLE001 - network errors are retryable
        raise _WebhookError(f"request failed: {exc}") from exc
    status = _response_status(response)
    if _is_permanent_status(status):
        raise _WebhookError(f"HTTP {status}", retryable=False)
    try:
        response.raise_for_status()
    except Exception as exc:  # noqa: BLE001 - classify based on HTTP status
        status = status if status is not None else _response_status(getattr(exc, "response", None))
        raise _WebhookError(
            f"HTTP {status or 'error'}", retryable=not _is_permanent_status(status)
        ) from exc
    return True


def send_webhook(
    webhook_url: str,
    text: str,
    *,
    title: str = DEFAULT_TITLE,
    timeout: float = DEFAULT_TIMEOUT,
) -> bool:
    """Send one notification synchronously. Prefer the app's async dispatcher."""
    if not webhook_url:
        return False
    try:
        return _send_once(webhook_url, text, title=title, timeout=timeout)
    except Exception as exc:  # noqa: BLE001 - best effort, never crash callers
        logger.info("Webhook notification failed: %s", exc)
        return False


def deliver_webhook(
    webhook_url: str,
    text: str,
    *,
    title: str = DEFAULT_TITLE,
    timeout: float = DEFAULT_TIMEOUT,
    max_attempts: int = DEFAULT_MAX_ATTEMPTS,
    backoff: float = DEFAULT_BACKOFF,
    sender=None,
    sleep=time.sleep,
) -> bool:
    """Deliver a notification with retries for transient failures.

    ``sender`` defaults to a single HTTP attempt and may be replaced in tests
    with a callable ``(url, text, *, title=..., timeout=...) -> bool`` that
    returns truthy on success, ``False`` on failure or raises an exception.
    Permanent HTTP failures (4xx except 408/429) are not retried.
    """
    if not webhook_url:
        return False
    attempts = max(1, int(max_attempts))
    delay_base = max(0.0, float(backoff))
    send = sender or _send_once
    for attempt in range(1, attempts + 1):
        error: Exception
        try:
            result = send(webhook_url, text, title=title, timeout=timeout)
            if result is not False:
                return True
            error = _WebhookError("sender returned False")
        except Exception as exc:  # noqa: BLE001 - classify and retry
            error = exc
        retryable = bool(getattr(error, "retryable", True))
        if not retryable:
            logger.warning("Webhook notification failed permanently: %s", error)
            return False
        if attempt >= attempts:
            logger.warning(
                "Webhook notification failed after %d attempts: %s", attempt, error
            )
            return False
        delay = delay_base * (2 ** (attempt - 1))
        logger.info(
            "Webhook attempt %d/%d failed (%s); retrying in %.2fs",
            attempt,
            attempts,
            error,
            delay,
        )
        if delay > 0:
            sleep(delay)
    return False


@dataclass(frozen=True)
class _WebhookJob:
    url: str
    text: str
    title: str = DEFAULT_TITLE


class WebhookDispatcher:
    """Small bounded background queue for webhook notifications.

    One daemon worker processes jobs in submission order. ``submit`` never
    blocks: when the queue is full the notification is dropped and counted,
    with a warning. The queue is in memory, so notifications still pending at
    process exit are lost; retries protect against transient endpoint errors,
    not process crashes.
    """

    def __init__(
        self,
        *,
        max_queue: int = DEFAULT_QUEUE_SIZE,
        max_attempts: int = DEFAULT_MAX_ATTEMPTS,
        backoff: float = DEFAULT_BACKOFF,
        timeout: float = DEFAULT_TIMEOUT,
        title: str = DEFAULT_TITLE,
        sender=None,
        sleep=time.sleep,
    ) -> None:
        self._queue: queue.Queue = queue.Queue(maxsize=max(1, int(max_queue)))
        self._max_attempts = max(1, int(max_attempts))
        self._backoff = max(0.0, float(backoff))
        self._timeout = timeout
        self._title = title
        self._sender = sender
        self._sleep = sleep
        self._condition = threading.Condition()
        self._closed = False
        self._pending = 0
        self._submitted = 0
        self._delivered = 0
        self._failed = 0
        self._dropped = 0
        self._worker = threading.Thread(
            target=self._run, name="fnd-webhook-dispatcher", daemon=True
        )
        self._worker.start()

    def submit(self, webhook_url: str, text: str, *, title: str | None = None) -> bool:
        """Queue a notification without blocking; return True if accepted."""
        if not webhook_url:
            return False
        job = _WebhookJob(webhook_url, text, title or self._title)
        with self._condition:
            if self._closed:
                return False
            try:
                self._queue.put_nowait(job)
            except queue.Full:
                self._dropped += 1
                logger.warning("Webhook queue is full; dropping notification")
                return False
            self._submitted += 1
            self._pending += 1
            return True

    def _run(self) -> None:
        while True:
            job = self._queue.get()
            if job is None:
                self._queue.task_done()
                return
            try:
                ok = deliver_webhook(
                    job.url,
                    job.text,
                    title=job.title,
                    timeout=self._timeout,
                    max_attempts=self._max_attempts,
                    backoff=self._backoff,
                    sender=self._sender,
                    sleep=self._sleep,
                )
                with self._condition:
                    if ok:
                        self._delivered += 1
                    else:
                        self._failed += 1
            except Exception as exc:  # noqa: BLE001 - worker must keep running
                logger.warning("Webhook worker error: %s", exc)
                with self._condition:
                    self._failed += 1
            finally:
                self._queue.task_done()
                with self._condition:
                    self._pending = max(0, self._pending - 1)
                    self._condition.notify_all()

    def wait_idle(self, timeout: float = 5.0) -> bool:
        """Wait until accepted jobs are processed or ``timeout`` expires."""
        deadline = time.monotonic() + max(0.0, float(timeout))
        with self._condition:
            while self._pending > 0:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return False
                self._condition.wait(remaining)
            return True

    def close(self, *, timeout: float = 5.0) -> None:
        """Stop accepting jobs, wait for queued work, and stop the worker."""
        with self._condition:
            if self._closed:
                return
            self._closed = True
        try:
            self._queue.put(None, timeout=timeout)
        except queue.Full:
            logger.warning("Webhook queue is full during shutdown; worker left running")
            return
        self._worker.join(timeout=timeout)

    def stats(self) -> dict[str, int]:
        """Return a snapshot of queue counters."""
        with self._condition:
            return {
                "submitted": self._submitted,
                "delivered": self._delivered,
                "failed": self._failed,
                "dropped": self._dropped,
                "pending": self._pending,
            }


def send_slack(webhook_url: str, text: str, *, timeout: float = DEFAULT_TIMEOUT) -> bool:
    """Backward-compatible alias for a Slack-style incoming webhook."""
    return send_webhook(webhook_url, text, timeout=timeout)


def verdict_summary(verdict: dict) -> str:
    label = verdict.get("label", "Unknown")
    confidence = verdict.get("confidence", 0)
    method = verdict.get("method", "")
    reason = str(verdict.get("reason", ""))[:240]
    content_type = verdict.get("content_type")
    extra = f" | type: {content_type}" if content_type else ""
    return f"Fake News Detection System: {label} ({confidence}%) via {method}{extra}. {reason}"


def notify_verdict(settings, verdict: dict, *, dispatcher: WebhookDispatcher | None = None) -> bool:
    """Queue or deliver a verdict summary.

    With ``dispatcher`` the call only enqueues and returns immediately. Without
    one it delivers synchronously with retries, preserving the original API.
    """
    url = getattr(settings, "webhook_url", "") or getattr(settings, "slack_webhook_url", "")
    if not url:
        return False
    text = verdict_summary(verdict)
    if dispatcher is not None:
        return dispatcher.submit(url, text)
    return deliver_webhook(
        url,
        text,
        timeout=getattr(settings, "webhook_timeout", DEFAULT_TIMEOUT),
        max_attempts=getattr(settings, "webhook_max_attempts", DEFAULT_MAX_ATTEMPTS),
        backoff=getattr(settings, "webhook_retry_backoff", DEFAULT_BACKOFF),
    )
