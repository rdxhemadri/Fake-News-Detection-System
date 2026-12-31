"""Optional API keys and rate limiting.

Both are off by default, so local use and tests need no setup. Set
``FND_API_KEYS`` to require a key, and tune ``FND_RATE_LIMIT_PER_MINUTE`` to
limit API traffic. A Redis URL makes the limiter shared across workers.
"""

from __future__ import annotations

import hmac
import logging
import threading
import time
from collections.abc import Mapping
from dataclasses import dataclass

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class RateLimitResult:
    allowed: bool
    limit: int
    remaining: int
    reset_seconds: int

    def headers(self) -> dict[str, str]:
        return {
            "X-RateLimit-Limit": str(self.limit),
            "X-RateLimit-Remaining": str(self.remaining),
            "X-RateLimit-Reset": str(self.reset_seconds),
        }


def extract_api_key(headers: Mapping[str, str]) -> str:
    """Read a key from ``X-API-Key`` or ``Authorization: Bearer ...``."""
    direct = headers.get("X-API-Key") or headers.get("x-api-key")
    if direct:
        return direct.strip()
    auth = headers.get("Authorization") or headers.get("authorization") or ""
    if auth.lower().startswith("bearer "):
        return auth[7:].strip()
    return ""


def key_is_valid(provided: str, expected: tuple[str, ...]) -> bool:
    if not expected:
        return True
    if not provided:
        return False
    # compare_digest on str raises TypeError for non-ASCII values; compare bytes.
    candidate = provided.encode("utf-8")
    return any(
        hmac.compare_digest(candidate, key.encode("utf-8"))
        for key in expected
    )


def api_key_bucket(provided: str, expected: tuple[str, ...]) -> str:
    """Return a stable, non-secret bucket name for a valid API key.

    The bucket is the key's position in the configured list, so rate-limit and
    usage counters never store or hash the secret itself.
    """
    if not provided or not expected:
        return ""
    candidate = provided.encode("utf-8")
    for index, key in enumerate(expected):
        if hmac.compare_digest(candidate, key.encode("utf-8")):
            return f"key:{index}"
    return ""


_RATE_LIMIT_LUA = """
local count = redis.call('INCRBY', KEYS[1], ARGV[2])
local ttl = redis.call('TTL', KEYS[1])
-- Both new counters and legacy counters without an expiry have TTL -1.
if ttl == -1 then
    redis.call('EXPIRE', KEYS[1], ARGV[1])
    ttl = tonumber(ARGV[1])
end
return {count, ttl}
"""


class RateLimiter:
    """Fixed-window limiter with an optional Redis backend."""

    def __init__(
        self,
        limit_per_minute: int,
        *,
        window_seconds: int = 60,
        redis_url: str = "",
        prefix: str = "fnd:ratelimit:",
    ) -> None:
        self.limit = max(0, limit_per_minute)
        self.window = window_seconds
        self.prefix = prefix
        self._lock = threading.Lock()
        self._hits: dict[str, tuple[int, float]] = {}
        self._client = None
        if self.limit > 0 and redis_url:
            try:
                import redis  # noqa: PLC0415 - optional dependency

                client = redis.from_url(
                    redis_url, socket_timeout=1.0, socket_connect_timeout=1.0
                )
                client.ping()
                self._client = client
            except Exception as exc:  # noqa: BLE001
                logger.warning("Redis rate limiter unavailable (%s); using memory", exc)
                self._client = None

    @property
    def enabled(self) -> bool:
        return self.limit > 0

    def check(self, identifier: str, *, cost: int = 1) -> RateLimitResult:
        if cost < 1:
            raise ValueError("Rate limit cost must be positive.")
        if self.limit <= 0:
            return RateLimitResult(True, 0, 0, 0)
        now = time.time()
        window = self.window
        if self._client is not None:
            try:
                key = self.prefix + identifier
                # Atomic INCRBY + EXPIRE: a crash between two separate calls could
                # leave the counter key in Redis without a TTL forever.
                count, ttl = self._client.eval(
                    _RATE_LIMIT_LUA, 1, key, window, cost
                )
                count, ttl = int(count), int(ttl)
                if ttl < 0:
                    ttl = window
                allowed = count <= self.limit
                return RateLimitResult(
                    allowed,
                    self.limit,
                    max(0, self.limit - count),
                    ttl,
                )
            except Exception as exc:  # noqa: BLE001
                logger.warning("Redis rate limit failed (%s); using memory", exc)
        with self._lock:
            count, reset_at = self._hits.get(identifier, (0, now + window))
            if now >= reset_at:
                count, reset_at = 0, now + window
            count += cost
            self._hits[identifier] = (count, reset_at)
            # Remove expired entries so the dictionary cannot grow forever.
            if len(self._hits) > 2048:
                self._hits = {
                    key: value for key, value in self._hits.items() if value[1] > now
                }
            allowed = count <= self.limit
            return RateLimitResult(
                allowed,
                self.limit,
                max(0, self.limit - count),
                max(0, int(reset_at - now)),
            )

    def reset(self) -> None:
        with self._lock:
            self._hits.clear()
