"""Optional self-hostable reverse-image lookup over a perceptual-hash index.

There is no bundled index and no default network call. Set
``FND_MEDIA_REVERSE_LOOKUP_ENDPOINT`` to a compatible HTTP service and the
media report includes a match list. The adapter only sends the 64-bit dHash
(or a 256-bit hash when supplied) and a query threshold; it never uploads the
image itself.

Request contract (POST JSON)::

    {
      "phash": "0123456789abcdef",
      "algorithm": "dhash64",
      "min_score": 0.9
    }

Response contract (JSON object)::

    {
      "matches": [
        {
          "source": "Example archive",
          "url": "https://example.org/original.jpg",
          "score": 0.97,
          "title": "optional title"
        }
      ]
    }

Scores are similarities in ``[0, 1]`` (higher is closer). A match means the
image (or a very similar one) exists elsewhere, not that it is true or false.
"""

from __future__ import annotations

import logging
import math
import re
from urllib.parse import urlparse

logger = logging.getLogger(__name__)

MIN_SCORE_DEFAULT = 0.9
MAX_MATCHES = 10
MAX_RESPONSE_BYTES = 1_000_000
_HASH_RE = re.compile(r"^[0-9a-f]{16}$|^[0-9a-f]{64}$")


def _result(*, checked: bool, available: bool, matches: list[dict] | None = None, reason: str) -> dict:
    return {
        "checked": checked,
        "available": available,
        "matches": matches or [],
        "reason": reason,
    }


def _algorithm(phash: str) -> str:
    return "dhash64" if len(phash) == 16 else "pdq256"


def _valid_endpoint(endpoint: str) -> bool:
    parsed = urlparse(endpoint)
    return parsed.scheme in {"http", "https"} and bool(parsed.netloc) and "@" not in parsed.netloc


def _normalize_matches(raw_matches, *, min_score: float) -> list[dict]:
    by_url: dict[str, dict] = {}
    for item in raw_matches[:50]:
        if not isinstance(item, dict):
            continue
        url = str(item.get("url", "")).strip()
        if len(url) > 2048:
            continue
        parsed = urlparse(url)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            continue
        if "@" in parsed.netloc:
            continue
        try:
            score = float(item.get("score"))
        except (TypeError, ValueError):
            continue
        if not math.isfinite(score) or score < 0.0 or score > 1.0:
            continue
        if score < min_score:
            continue
        source = str(item.get("source") or parsed.netloc).strip()[:120]
        title = str(item.get("title") or "").strip()[:200]
        candidate = {
            "source": source or parsed.netloc,
            "url": url,
            "score": round(score, 4),
            "title": title,
        }
        previous = by_url.get(url)
        if previous is None or candidate["score"] > previous["score"]:
            by_url[url] = candidate
    ordered = sorted(by_url.values(), key=lambda entry: entry["score"], reverse=True)
    return ordered[:MAX_MATCHES]


def lookup(
    phash: str,
    endpoint: str = "",
    *,
    api_key: str = "",
    timeout: float = 3.0,
    min_score: float = MIN_SCORE_DEFAULT,
    client=None,
) -> dict:
    """Query a configured hash index for similar public images.

    ``client`` may be injected for tests and needs a ``post(url, json=...,
    headers=..., timeout=...)`` method returning a requests-like response.
    Failures are returned as an unavailable result and never raise.
    """
    if not endpoint:
        return _result(checked=False, available=False, reason="not configured")
    if not _valid_endpoint(endpoint):
        return _result(checked=False, available=False, reason="invalid endpoint")
    phash = str(phash or "").strip().lower()
    if not _HASH_RE.fullmatch(phash):
        return _result(checked=False, available=False, reason="invalid perceptual hash")

    try:
        threshold = min(1.0, max(0.0, float(min_score)))
    except (TypeError, ValueError):
        threshold = MIN_SCORE_DEFAULT

    headers = {"Accept": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    payload = {
        "phash": phash,
        "algorithm": _algorithm(phash),
        "min_score": threshold,
    }
    try:
        if client is None:
            import requests  # noqa: PLC0415 - optional at runtime, core dependency
            client = requests
        response = client.post(
            endpoint,
            json=payload,
            headers=headers,
            timeout=max(0.1, float(timeout)),
        )
        response.raise_for_status()
        content = getattr(response, "content", b"")
        if isinstance(content, (bytes, bytearray)) and len(content) > MAX_RESPONSE_BYTES:
            return _result(checked=True, available=False, reason="index response too large")
        data = response.json()
    except Exception as exc:  # noqa: BLE001 - lookup must never break media analysis
        logger.info("Reverse-image index request failed: %s", exc)
        return _result(checked=True, available=False, reason="index unavailable")

    if not isinstance(data, dict) or not isinstance(data.get("matches"), list):
        return _result(checked=True, available=False, reason="invalid index response")
    matches = _normalize_matches(data["matches"], min_score=threshold)
    return _result(
        checked=True,
        available=True,
        matches=matches,
        reason="ok" if matches else "no matches",
    )
