"""Result caches.

The default cache lives in memory. When ``FND_REDIS_URL`` is set and the
optional ``redis`` package is installed, several workers can share one cache.
If Redis is missing or down, the app falls back to the in-memory cache.
"""

from __future__ import annotations

import json
import logging
import threading
import time
from typing import Protocol

logger = logging.getLogger(__name__)


class Cache(Protocol):
    def get(self, key: str): ...  # pragma: no cover - protocol

    def set(self, key: str, value) -> None: ...  # pragma: no cover - protocol

    def clear(self) -> None: ...  # pragma: no cover - protocol


class TTLCache:
    """Small in-memory cache so repeated checks do not hammer an API."""

    def __init__(self, ttl_seconds: int, max_entries: int = 256) -> None:
        self.ttl = max(0, ttl_seconds)
        self.max_entries = max(0, max_entries)
        self._store: dict[str, tuple[float, object]] = {}
        self._lock = threading.Lock()

    def get(self, key: str):
        if self.ttl <= 0:
            return None
        with self._lock:
            entry = self._store.get(key)
            if not entry:
                return None
            stored_at, value = entry
            if time.monotonic() - stored_at > self.ttl:
                self._store.pop(key, None)
                return None
            return value

    def set(self, key: str, value) -> None:
        if self.ttl <= 0 or self.max_entries <= 0:
            return
        now = time.monotonic()
        with self._lock:
            if key not in self._store and len(self._store) >= self.max_entries:
                expired = [k for k, (stored_at, _) in self._store.items() if now - stored_at > self.ttl]
                for k in expired:
                    self._store.pop(k, None)
                if len(self._store) >= self.max_entries:
                    oldest = min(self._store, key=lambda k: self._store[k][0])
                    self._store.pop(oldest, None)
            self._store[key] = (now, value)

    def clear(self) -> None:
        with self._lock:
            self._store.clear()


class RedisCache:
    """Shared TTL cache backed by Redis, with an in-memory fallback."""

    def __init__(
        self,
        url: str,
        ttl_seconds: int,
        *,
        prefix: str = "fnd:v2:",
        max_entries: int = 1024,
    ) -> None:
        self.ttl = max(0, ttl_seconds)
        self.prefix = prefix
        self._fallback = TTLCache(ttl_seconds, max_entries=max_entries)
        self._client = None
        try:
            import redis  # noqa: PLC0415 - optional dependency

            self._client = redis.from_url(url, socket_timeout=1.0, socket_connect_timeout=1.0)
            self._client.ping()
        except Exception as exc:  # noqa: BLE001 - missing package or server down
            logger.warning("Redis cache unavailable (%s); using in-memory cache", exc)
            self._client = None

    @property
    def shared(self) -> bool:
        return self._client is not None

    def get(self, key: str):
        if self.ttl <= 0:
            return None
        if self._client is None:
            return self._fallback.get(key)
        try:
            raw = self._client.get(self.prefix + key)
            if raw is None:
                return None
            return json.loads(raw)
        except Exception as exc:  # noqa: BLE001 - never break a request
            logger.warning("Redis cache get failed (%s); using fallback", exc)
            return self._fallback.get(key)

    def set(self, key: str, value) -> None:
        if self.ttl <= 0:
            return
        if self._client is None:
            self._fallback.set(key, value)
            return
        try:
            self._client.setex(self.prefix + key, self.ttl, json.dumps(value))
        except Exception as exc:  # noqa: BLE001
            logger.warning("Redis cache set failed (%s); using fallback", exc)
            self._fallback.set(key, value)

    def clear(self) -> None:
        self._fallback.clear()
        if self._client is None:
            return
        try:
            keys = list(self._client.scan_iter(match=self.prefix + "*"))
            if keys:
                self._client.delete(*keys)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Redis cache clear failed: %s", exc)


def build_cache(settings) -> Cache:
    """Create the shared cache when configured, else the in-memory cache."""
    ttl = settings.cache_ttl_seconds
    url = getattr(settings, "redis_url", "")
    if url:
        return RedisCache(url, ttl)
    return TTLCache(ttl)
