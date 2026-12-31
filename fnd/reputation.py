"""Free, keyless domain reputation lookup.

This uses the open CRED-1 compact dataset (CC BY 4.0, ~170 KB) from
``aloth/cred-1``. It is a small negative-signal list: a domain in the list
has a known category (fake, unreliable, mixed, conspiracy, satire, rumor) and
a credibility score. A domain that is **not** in the list is unknown, not
reliable.

The dataset is fetched once and kept in memory for a TTL. You can also point
``FND_DOMAIN_REPUTATION_FILE`` at a downloaded copy for offline use. Any
network or parse error returns a short note and never stops a check.
"""

from __future__ import annotations

import json
import logging
import threading
import time
from pathlib import Path
from urllib.parse import urlparse

logger = logging.getLogger(__name__)

DEFAULT_CRED1_URL = (
    "https://raw.githubusercontent.com/aloth/cred-1/main/data/cred1_compact.json"
)
SOURCE = "CRED-1 domain credibility list (CC BY 4.0)"
CATEGORY_NAMES = {
    "f": "fake",
    "u": "unreliable",
    "m": "mixed",
    "c": "conspiracy",
    "s": "satire",
    "r": "rumor",
}

_LOCK = threading.Lock()
_CACHE: dict[str, tuple[float, dict]] = {}


def clear_cache() -> None:
    """Drop the in-memory dataset cache. Used by tests."""
    with _LOCK:
        _CACHE.clear()


def _normalise_host(host: str) -> str:
    raw = (host or "").strip().lower()
    if "://" in raw:
        try:
            raw = urlparse(raw).hostname or ""
        except ValueError:
            return ""
    raw = raw.split("/", 1)[0].split(":", 1)[0]
    return raw.removeprefix("www.").rstrip(".")


def _load_dataset(
    *,
    url: str,
    path: str,
    timeout: float,
    ttl: float,
    loader=None,
) -> dict:
    if path:
        target = Path(path)
        stamp = f"file:{target}:{target.stat().st_mtime_ns if target.exists() else 0}"
    else:
        target = None
        stamp = f"url:{url}"
    now = time.monotonic()
    with _LOCK:
        cached = _CACHE.get(stamp)
        if cached is not None and now - cached[0] < ttl:
            return cached[1]

    if loader is not None:
        data = loader()
    elif target is not None:
        data = json.loads(target.read_text(encoding="utf-8"))
    else:
        import requests  # noqa: PLC0415 - optional network call

        response = requests.get(url, timeout=timeout)
        response.raise_for_status()
        data = response.json()
    if not isinstance(data, dict):
        raise ValueError("domain reputation data is not a JSON object")

    with _LOCK:
        _CACHE[stamp] = (time.monotonic(), data)
    return data


def _find_entry(dataset: dict, host: str) -> tuple[str, dict] | None:
    """Match the host itself or a parent domain in the dataset."""
    parts = host.split(".")
    for index in range(len(parts) - 1):
        candidate = ".".join(parts[index:])
        entry = dataset.get(candidate)
        if isinstance(entry, dict):
            return candidate, entry
    return None


def lookup(
    host_or_url: str,
    *,
    url: str = DEFAULT_CRED1_URL,
    path: str = "",
    timeout: float = 5.0,
    ttl: float = 86_400.0,
    loader=None,
) -> dict:
    """Return the CRED-1 reputation entry for a domain, or a clear miss note."""
    host = _normalise_host(host_or_url)
    if not host:
        return {"checked": False, "known": False, "source": SOURCE, "note": "no host"}
    try:
        dataset = _load_dataset(
            url=url or DEFAULT_CRED1_URL,
            path=path,
            timeout=timeout,
            ttl=ttl,
            loader=loader,
        )
    except Exception as exc:  # noqa: BLE001 - optional lookup must not fail a check
        logger.info("Domain reputation lookup failed: %s", exc)
        return {
            "checked": False,
            "known": False,
            "domain": host,
            "source": SOURCE,
            "error": "Domain reputation lookup failed",
        }

    found = _find_entry(dataset, host)
    if found is None:
        return {
            "checked": True,
            "known": False,
            "domain": host,
            "source": SOURCE,
            "note": "Domain is not in the list. Unknown is not the same as reliable.",
        }

    matched, entry = found
    code = str(entry.get("c", "")).lower()
    score = entry.get("s")
    return {
        "checked": True,
        "known": True,
        "domain": host,
        "matched_domain": matched,
        "category": CATEGORY_NAMES.get(code, code or "unknown"),
        "category_code": code,
        "score": float(score) if isinstance(score, (int, float)) else None,
        "source_lists": entry.get("n"),
        "registered": entry.get("d"),
        "tranco_rank": entry.get("r"),
        "source": SOURCE,
    }
