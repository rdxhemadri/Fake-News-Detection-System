"""Optional API keys and rate limiting.

Both are off by default, so local use and tests need no setup. Set
``FND_API_KEYS`` to require a key, and tune ``FND_RATE_LIMIT_PER_MINUTE`` to
limit API traffic. A Redis URL makes the limiter shared across workers.
"""

from __future__ import annotations

import contextlib
import hmac
import logging
import sqlite3
import threading
import time
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path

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


class ConcurrencyGate:
    """Bounded slots for slow analysis work, with a bounded wait queue.

    Requests beyond the limit wait up to ``timeout`` seconds (the queue). If a
    slot is still unavailable they are rejected so a public demo cannot pile up
    unbounded model or media work. A limit of ``0`` disables the gate.
    """

    def __init__(self, limit: int, *, timeout: float = 20.0) -> None:
        self.limit = max(0, int(limit))
        self.timeout = max(0.0, float(timeout))
        self._semaphore = (
            threading.BoundedSemaphore(self.limit) if self.limit > 0 else None
        )
        self._lock = threading.Lock()
        self._active = 0
        self._waiting = 0

    @property
    def enabled(self) -> bool:
        return self._semaphore is not None

    def acquire(self) -> tuple[bool, float]:
        """Return ``(acquired, waited_seconds)``; call ``release`` when done."""
        if self._semaphore is None:
            return True, 0.0
        started = time.monotonic()
        with self._lock:
            self._waiting += 1
        try:
            if self.timeout <= 0:
                acquired = self._semaphore.acquire(blocking=False)
            else:
                acquired = self._semaphore.acquire(timeout=self.timeout)
        finally:
            with self._lock:
                self._waiting = max(0, self._waiting - 1)
        waited = time.monotonic() - started
        if acquired:
            with self._lock:
                self._active += 1
        return bool(acquired), waited

    def release(self) -> None:
        if self._semaphore is None:
            return
        with self._lock:
            self._active = max(0, self._active - 1)
        self._semaphore.release()

    def snapshot(self) -> dict[str, int | float]:
        with self._lock:
            return {
                "limit": self.limit,
                "active": self._active,
                "waiting": self._waiting,
                "queue_timeout_seconds": self.timeout,
            }


_QUOTA_PERIODS = ("day", "month")

_USAGE_LUA = """
local day_used = tonumber(redis.call('GET', KEYS[1]) or '0')
local month_used = tonumber(redis.call('GET', KEYS[2]) or '0')
local day_rejected = tonumber(redis.call('GET', KEYS[3]) or '0')
local month_rejected = tonumber(redis.call('GET', KEYS[4]) or '0')
local cost = tonumber(ARGV[3])
local limit = tonumber(ARGV[4])
local quota_period = tonumber(ARGV[5])
local day_ttl = tonumber(ARGV[1])
local month_ttl = tonumber(ARGV[2])
if limit > 0 and quota_period == 1 and day_used + cost > limit then
    day_rejected = redis.call('INCRBY', KEYS[3], cost)
    if redis.call('TTL', KEYS[3]) == -1 then
        redis.call('EXPIRE', KEYS[3], day_ttl)
    end
    return {0, day_used, day_rejected, month_used, month_rejected}
end
if limit > 0 and quota_period == 2 and month_used + cost > limit then
    month_rejected = redis.call('INCRBY', KEYS[4], cost)
    if redis.call('TTL', KEYS[4]) == -1 then
        redis.call('EXPIRE', KEYS[4], month_ttl)
    end
    return {0, day_used, day_rejected, month_used, month_rejected}
end
day_used = redis.call('INCRBY', KEYS[1], cost)
if redis.call('TTL', KEYS[1]) == -1 then
    redis.call('EXPIRE', KEYS[1], day_ttl)
end
month_used = redis.call('INCRBY', KEYS[2], cost)
if redis.call('TTL', KEYS[2]) == -1 then
    redis.call('EXPIRE', KEYS[2], month_ttl)
end
return {1, day_used, day_rejected, month_used, month_rejected}
"""


@dataclass(frozen=True)
class QuotaRule:
    """A per-key limit over a UTC calendar period."""

    limit: int
    period: str = "day"

    def __post_init__(self) -> None:
        if self.limit < 1:
            raise ValueError("Quota limit must be positive.")
        if self.period not in _QUOTA_PERIODS:
            raise ValueError("Quota period must be 'day' or 'month'.")


@dataclass(frozen=True)
class UsageResult:
    allowed: bool
    used: int
    limit: int
    remaining: int | None
    rejected: int
    period: str
    reset_seconds: int

    def headers(self) -> dict[str, str]:
        if self.limit <= 0:
            return {}
        remaining = self.remaining if self.remaining is not None else max(0, self.limit - self.used)
        return {
            "X-Quota-Limit": str(self.limit),
            "X-Quota-Remaining": str(remaining),
            "X-Quota-Reset": str(self.reset_seconds),
        }


def parse_key_quotas(raw: str, api_keys: tuple[str, ...]) -> dict[str, QuotaRule]:
    """Parse ``FND_API_KEY_QUOTAS`` into ``bucket -> QuotaRule``.

    Entries are ``<api-key>=<limit>/<day|month>`` or ``key:<index>=...``.
    Raw keys are matched against ``api_keys`` and discarded immediately, so no
    raw key is stored or logged.
    """
    quotas: dict[str, QuotaRule] = {}
    for entry in (raw or "").split(","):
        spec = entry.strip()
        if not spec:
            continue
        target, separator, rule_text = spec.partition("=")
        target = target.strip()
        limit_text, slash, period_text = rule_text.partition("/")
        period = period_text.strip().lower()
        try:
            limit = int(limit_text.strip())
        except ValueError:
            limit = 0
        if not separator or not target or not slash or limit < 1 or period not in _QUOTA_PERIODS:
            logger.warning("Ignoring malformed API key quota entry.")
            continue
        bucket = api_key_bucket(target, api_keys)
        if not bucket and target.startswith("key:"):
            suffix = target[4:]
            if suffix.isdigit():
                index = int(suffix)
                if 0 <= index < len(api_keys):
                    bucket = f"key:{index}"
        if not bucket:
            logger.warning("Ignoring API key quota for an unconfigured key.")
            continue
        quotas[bucket] = QuotaRule(limit, period)
    return quotas


def _utc_periods(now: datetime | None = None) -> tuple[str, str, int, int, int, int]:
    """Return day/month keys and their TTL/reset seconds in UTC."""
    current = now or datetime.now(UTC)
    if current.tzinfo is None:
        current = current.replace(tzinfo=UTC)
    current = current.astimezone(UTC)
    day_key = current.strftime("%Y-%m-%d")
    month_key = current.strftime("%Y-%m")
    next_day = (current + timedelta(days=1)).replace(
        hour=0, minute=0, second=0, microsecond=0
    )
    first_of_month = current.replace(day=1, hour=0, minute=0, second=0, microsecond=0)
    next_month = (first_of_month + timedelta(days=32)).replace(day=1)
    day_reset = max(1, int((next_day - current).total_seconds()))
    month_reset = max(1, int((next_month - current).total_seconds()))
    return day_key, month_key, day_reset, month_reset, day_reset, month_reset


class UsageTracker:
    """Per-key accepted/rejected check counters with quotas.

    Counters are kept in Redis when reachable, otherwise in SQLite when
    ``sqlite_path`` is set, otherwise in memory. Every backend error falls back
    to the in-memory counters and is logged; a counter problem never blocks a
    verdict. Bucket names are ``key:<index>`` labels, never raw API keys.
    """

    def __init__(
        self,
        *,
        redis_url: str = "",
        sqlite_path: str = "",
        prefix: str = "fnd:usage:",
    ) -> None:
        self.prefix = prefix
        self._lock = threading.Lock()
        # (bucket, "day:YYYY-MM-DD" | "month:YYYY-MM") -> [used, rejected]
        self._memory: dict[tuple[str, str], list[int]] = {}
        self._client = None
        self._sqlite_path = ""
        path = (sqlite_path or "").strip()
        if path:
            try:
                Path(path).parent.mkdir(parents=True, exist_ok=True)
                with contextlib.closing(sqlite3.connect(path)) as connection, connection:
                    connection.execute(
                        """
                        CREATE TABLE IF NOT EXISTS usage_counters (
                            bucket TEXT NOT NULL,
                            period_key TEXT NOT NULL,
                            used INTEGER NOT NULL DEFAULT 0,
                            rejected INTEGER NOT NULL DEFAULT 0,
                            PRIMARY KEY (bucket, period_key)
                        )
                        """
                    )
                self._sqlite_path = path
            except Exception as exc:  # noqa: BLE001 - optional persistence
                logger.warning("Usage SQLite store unavailable (%s); using memory", exc)
        if (redis_url or "").strip():
            try:
                import redis  # noqa: PLC0415 - optional dependency

                client = redis.from_url(
                    redis_url, socket_timeout=1.0, socket_connect_timeout=1.0
                )
                client.ping()
                self._client = client
            except Exception as exc:  # noqa: BLE001
                fallback = "SQLite" if self._sqlite_path else "memory"
                logger.warning("Redis usage counter unavailable (%s); using %s", exc, fallback)

    @property
    def backend(self) -> str:
        if self._client is not None:
            return "redis"
        if self._sqlite_path:
            return "sqlite"
        return "memory"

    def _redis_key(self, bucket: str, storage: str, kind: str) -> str:
        return f"{self.prefix}{bucket}:{storage}:{kind}"

    def _redis_keys(
        self, bucket: str, day_key: str, month_key: str
    ) -> tuple[str, tuple[str, str, str, str]]:
        day_used = self._redis_key(bucket, f"day:{day_key}", "used")
        month_used = self._redis_key(bucket, f"month:{month_key}", "used")
        day_rejected = self._redis_key(bucket, f"day:{day_key}", "rejected")
        month_rejected = self._redis_key(bucket, f"month:{month_key}", "rejected")
        return day_used, (day_used, month_used, day_rejected, month_rejected)

    def _consume_redis(
        self,
        bucket: str,
        *,
        day_key: str,
        month_key: str,
        day_ttl: int,
        month_ttl: int,
        day_reset: int,
        month_reset: int,
        cost: int,
        quota: QuotaRule | None,
    ) -> UsageResult:
        _, keys = self._redis_keys(bucket, day_key, month_key)
        limit = quota.limit if quota else 0
        quota_period = 1 if quota and quota.period == "day" else 2 if quota else 0
        payload = self._client.eval(
            _USAGE_LUA, 4, *keys, day_ttl, month_ttl, cost, limit, quota_period
        )
        allowed = bool(int(payload[0]))
        day_used, day_rejected = int(payload[1]), int(payload[2])
        month_used, month_rejected = int(payload[3]), int(payload[4])
        period = quota.period if quota else "day"
        used = day_used if period == "day" else month_used
        rejected = day_rejected if period == "day" else month_rejected
        reset = day_reset if period == "day" else month_reset
        remaining = max(0, limit - used) if limit > 0 else None
        return UsageResult(allowed, used, limit, remaining, rejected, period, reset)

    def _upsert_sqlite(
        self,
        connection: sqlite3.Connection,
        bucket: str,
        storage: str,
        used: int,
        rejected: int,
    ) -> None:
        connection.execute(
            "INSERT INTO usage_counters (bucket, period_key, used, rejected) "
            "VALUES (?, ?, ?, ?) "
            "ON CONFLICT(bucket, period_key) DO UPDATE SET "
            "used = excluded.used, rejected = excluded.rejected",
            (bucket, storage, used, rejected),
        )

    def _consume_sqlite(
        self,
        bucket: str,
        *,
        day_key: str,
        month_key: str,
        day_ttl: int,
        month_ttl: int,
        day_reset: int,
        month_reset: int,
        cost: int,
        quota: QuotaRule | None,
    ) -> UsageResult:
        day_storage, month_storage = f"day:{day_key}", f"month:{month_key}"
        with contextlib.closing(
            sqlite3.connect(self._sqlite_path, timeout=5.0)
        ) as connection, connection:
            connection.execute("BEGIN IMMEDIATE")
            rows = dict(
                (str(period_key), [int(used), int(rejected)])
                for period_key, used, rejected in connection.execute(
                    "SELECT period_key, used, rejected FROM usage_counters "
                    "WHERE bucket = ? AND period_key IN (?, ?)",
                    (bucket, day_storage, month_storage),
                )
            )
            day_entry = rows.get(day_storage, [0, 0])
            month_entry = rows.get(month_storage, [0, 0])
            if quota and quota.period == "day" and day_entry[0] + cost > quota.limit:
                day_entry[1] += cost
                self._upsert_sqlite(
                    connection, bucket, day_storage, day_entry[0], day_entry[1]
                )
                return UsageResult(
                    False, day_entry[0], quota.limit, 0, day_entry[1], "day", day_reset
                )
            if quota and quota.period == "month" and month_entry[0] + cost > quota.limit:
                month_entry[1] += cost
                self._upsert_sqlite(
                    connection, bucket, month_storage, month_entry[0], month_entry[1]
                )
                return UsageResult(
                    False,
                    month_entry[0],
                    quota.limit,
                    0,
                    month_entry[1],
                    "month",
                    month_reset,
                )
            day_entry[0] += cost
            month_entry[0] += cost
            self._upsert_sqlite(connection, bucket, day_storage, day_entry[0], day_entry[1])
            self._upsert_sqlite(
                connection, bucket, month_storage, month_entry[0], month_entry[1]
            )
            period = quota.period if quota else "day"
            used = day_entry[0] if period == "day" else month_entry[0]
            limit = quota.limit if quota else 0
            rejected = day_entry[1] if period == "day" else month_entry[1]
            reset = day_reset if period == "day" else month_reset
            remaining = max(0, limit - used) if limit > 0 else None
            return UsageResult(True, used, limit, remaining, rejected, period, reset)

    def _consume_memory(
        self,
        bucket: str,
        *,
        day_key: str,
        month_key: str,
        day_ttl: int,
        month_ttl: int,
        day_reset: int,
        month_reset: int,
        cost: int,
        quota: QuotaRule | None,
    ) -> UsageResult:
        day_storage, month_storage = f"day:{day_key}", f"month:{month_key}"
        with self._lock:
            day_entry = self._memory.setdefault((bucket, day_storage), [0, 0])
            month_entry = self._memory.setdefault((bucket, month_storage), [0, 0])
            if quota and quota.period == "day" and day_entry[0] + cost > quota.limit:
                day_entry[1] += cost
                return UsageResult(
                    False, day_entry[0], quota.limit, 0, day_entry[1], "day", day_reset
                )
            if quota and quota.period == "month" and month_entry[0] + cost > quota.limit:
                month_entry[1] += cost
                return UsageResult(
                    False,
                    month_entry[0],
                    quota.limit,
                    0,
                    month_entry[1],
                    "month",
                    month_reset,
                )
            day_entry[0] += cost
            month_entry[0] += cost
            if len(self._memory) > 2048:
                current = {day_storage, month_storage}
                self._memory = {
                    key: value for key, value in self._memory.items() if key[1] in current
                }
            period = quota.period if quota else "day"
            used = day_entry[0] if period == "day" else month_entry[0]
            limit = quota.limit if quota else 0
            rejected = day_entry[1] if period == "day" else month_entry[1]
            reset = day_reset if period == "day" else month_reset
            remaining = max(0, limit - used) if limit > 0 else None
            return UsageResult(True, used, limit, remaining, rejected, period, reset)

    def consume(
        self,
        bucket: str,
        *,
        cost: int = 1,
        quota: QuotaRule | None = None,
        now: datetime | None = None,
    ) -> UsageResult:
        """Count ``cost`` accepted checks or reject them against ``quota``."""
        if cost < 1:
            raise ValueError("Usage cost must be positive.")
        day_key, month_key, day_ttl, month_ttl, day_reset, month_reset = _utc_periods(now)
        common = {
            "day_key": day_key,
            "month_key": month_key,
            "day_ttl": day_ttl,
            "month_ttl": month_ttl,
            "day_reset": day_reset,
            "month_reset": month_reset,
            "cost": cost,
            "quota": quota,
        }
        if self._client is not None:
            try:
                return self._consume_redis(bucket, **common)
            except Exception as exc:  # noqa: BLE001 - counters are best-effort
                logger.warning("Redis usage counter failed (%s); using memory", exc)
        elif self._sqlite_path:
            try:
                return self._consume_sqlite(bucket, **common)
            except Exception as exc:  # noqa: BLE001 - counters are best-effort
                logger.warning("SQLite usage counter failed (%s); using memory", exc)
        return self._consume_memory(bucket, **common)

    def _read_sqlite(
        self, bucket: str, day_storage: str, month_storage: str
    ) -> tuple[list[int], list[int]]:
        day_entry, month_entry = [0, 0], [0, 0]
        with contextlib.closing(
            sqlite3.connect(self._sqlite_path, timeout=5.0)
        ) as connection:
            rows = dict(
                (str(period_key), [int(used), int(rejected)])
                for period_key, used, rejected in connection.execute(
                    "SELECT period_key, used, rejected FROM usage_counters "
                    "WHERE bucket = ? AND period_key IN (?, ?)",
                    (bucket, day_storage, month_storage),
                )
            )
        return rows.get(day_storage, day_entry), rows.get(month_storage, month_entry)

    def _read_redis(
        self, bucket: str, day_key: str, month_key: str
    ) -> tuple[list[int], list[int]]:
        _, keys = self._redis_keys(bucket, day_key, month_key)
        values = self._client.mget(keys)
        counts = [int(value or 0) for value in values]
        return [counts[0], counts[2]], [counts[1], counts[3]]

    def _read_memory(
        self, bucket: str, day_storage: str, month_storage: str
    ) -> tuple[list[int], list[int]]:
        with self._lock:
            day_entry = list(self._memory.get((bucket, day_storage), [0, 0]))
            month_entry = list(self._memory.get((bucket, month_storage), [0, 0]))
        return day_entry, month_entry

    def snapshot(
        self,
        buckets: list[str] | tuple[str, ...],
        quotas: Mapping[str, QuotaRule] | None = None,
        *,
        now: datetime | None = None,
    ) -> list[dict]:
        """Return read-only day/month counters for the given key buckets."""
        quotas = quotas or {}
        day_key, month_key, _, _, day_reset, month_reset = _utc_periods(now)
        day_storage, month_storage = f"day:{day_key}", f"month:{month_key}"
        entries: list[dict] = []
        for bucket in buckets:
            if self._client is not None:
                try:
                    day_entry, month_entry = self._read_redis(bucket, day_key, month_key)
                except Exception as exc:  # noqa: BLE001 - counters are best-effort
                    logger.warning("Redis usage read failed (%s); using memory", exc)
                    day_entry, month_entry = self._read_memory(
                        bucket, day_storage, month_storage
                    )
            elif self._sqlite_path:
                try:
                    day_entry, month_entry = self._read_sqlite(
                        bucket, day_storage, month_storage
                    )
                except Exception as exc:  # noqa: BLE001 - counters are best-effort
                    logger.warning("SQLite usage read failed (%s); using memory", exc)
                    day_entry, month_entry = self._read_memory(
                        bucket, day_storage, month_storage
                    )
            else:
                day_entry, month_entry = self._read_memory(
                    bucket, day_storage, month_storage
                )
            quota = quotas.get(bucket)
            item: dict = {"label": bucket}
            for period_name, period_value, entry, reset in (
                ("day", day_key, day_entry, day_reset),
                ("month", month_key, month_entry, month_reset),
            ):
                limit = (
                    quota.limit if quota and quota.period == period_name else None
                )
                item[period_name] = {
                    "period": period_value,
                    "used": entry[0],
                    "limit": limit,
                    "remaining": max(0, limit - entry[0]) if limit is not None else None,
                    "rejected": entry[1],
                    "resets_in_seconds": reset,
                }
            entries.append(item)
        return entries

    def reset(self) -> None:
        with self._lock:
            self._memory.clear()
        if self._client is not None:
            try:
                keys = list(self._client.scan_iter(match=self.prefix + "*"))
                if keys:
                    self._client.delete(*keys)
            except Exception as exc:  # noqa: BLE001
                logger.warning("Redis usage reset failed: %s", exc)
        if self._sqlite_path:
            try:
                with contextlib.closing(
                    sqlite3.connect(self._sqlite_path, timeout=5.0)
                ) as connection, connection:
                    connection.execute("DELETE FROM usage_counters")
            except Exception as exc:  # noqa: BLE001
                logger.warning("SQLite usage reset failed: %s", exc)
