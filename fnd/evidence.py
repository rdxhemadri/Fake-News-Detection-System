"""Bounded evidence snapshots for audit bundles.

A snapshot records what was retrieved at the time of a check: the query or
claim, the URL, where the result came from, when it was fetched, the SHA-256 of
the bounded content and a short excerpt. It proves what the system saw, not
whether the claim is true.

Content is bounded and optionally redacted before it is hashed or stored. The
default backend embeds only the descriptor and bounded excerpt in the audit
bundle, so offline and no-storage deployments keep working. A local directory,
PostgreSQL or an S3-compatible bucket can hold the payload separately through
the pluggable stores below; failures fall back to the inline descriptor.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path

logger = logging.getLogger(__name__)

SNAPSHOT_SCHEMA = "fnd.evidence_snapshot.v1"
SOURCE_KINDS = ("search", "fact_checker", "claimreview_index", "user_url")

_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_BEARER_RE = re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._~+/-]+=*")
_SECRET_QUERY_RE = re.compile(
    r"(?i)([?&](?:token|key|api[_-]?key|access[_-]?token|password|secret|sig|signature)=)[^&#\s]+"
)
_SECRET_KV_RE = re.compile(
    r"(?i)\b(token|key|api[_-]?key|access[_-]?token|password|secret|sig|signature)=[^\s&#]+"
)
_KEYLIKE_RE = re.compile(r"\b(?:sk|pk|ghp|xox[baprs])[-_][A-Za-z0-9_-]{16,}\b")


def _utc_now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _parse_time(value: str) -> datetime | None:
    text = str(value or "").strip()
    if not text:
        return None
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=UTC)
    return parsed.astimezone(UTC)


@dataclass(frozen=True)
class SnapshotPolicy:
    """Bounds and privacy settings for one snapshot run."""

    max_content_bytes: int = 256_000
    max_excerpt_chars: int = 2_000
    fetch_pages: bool = False
    timeout: float = 5.0
    use_wayback: bool = False
    redact: bool = True
    retention_days: int = 365

    @classmethod
    def from_settings(cls, settings) -> SnapshotPolicy:
        return cls(
            max_content_bytes=max(1_000, int(getattr(settings, "evidence_snapshot_max_bytes", 256_000))),
            max_excerpt_chars=max(
                100, int(getattr(settings, "evidence_snapshot_excerpt_chars", 2_000))
            ),
            fetch_pages=bool(getattr(settings, "evidence_snapshot_fetch", False)),
            timeout=float(getattr(settings, "evidence_snapshot_timeout", 5.0)),
            use_wayback=bool(getattr(settings, "evidence_snapshot_wayback", False)),
            redact=bool(getattr(settings, "evidence_snapshot_redact", True)),
            retention_days=max(0, int(getattr(settings, "evidence_snapshot_retention_days", 365))),
        )


def redact_text(text: str) -> tuple[str, bool]:
    """Remove common personal data and secrets before storing snapshot text."""
    value = str(text or "")
    original = value
    value = _BEARER_RE.sub("Bearer [REDACTED]", value)
    value = _EMAIL_RE.sub("[email]", value)
    value = _KEYLIKE_RE.sub("[secret]", value)
    value = _SECRET_QUERY_RE.sub(r"\1[REDACTED]", value)
    value = _SECRET_KV_RE.sub(r"\1=[REDACTED]", value)
    return value, value != original


def redact_url(url: str) -> tuple[str, bool]:
    """Redact credentials and common secret query parameters in a URL."""
    value = str(url or "").strip()
    original = value
    value = _SECRET_QUERY_RE.sub(r"\1[REDACTED]", value)
    # Drop user:pass@ from the authority if one slipped past URL validation.
    value = re.sub(r"(?i)(https?://)[^/@\s]+@", r"\1", value)
    return value, value != original


def _bounded(value: str, max_bytes: int) -> tuple[str, bool]:
    encoded = value.encode("utf-8", errors="replace")
    if len(encoded) <= max_bytes:
        return value, False
    cropped = encoded[:max_bytes].decode("utf-8", errors="ignore")
    return cropped, True


def _hash_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8", errors="replace")).hexdigest()


def _default_fetch(url: str, *, timeout: float, allow_private: bool = False) -> dict:
    """Fetch a URL safely and return status, content type and readable text."""
    from .scraper import fetch_url_pinned  # noqa: PLC0415 - avoid import cycle

    final_url, text, status, content_type = fetch_url_pinned(
        url,
        timeout=timeout,
        allow_private=allow_private,
        include_meta=True,
    )
    return {
        "final_url": final_url,
        "content_type": content_type,
        "http_status": status,
        "text": text,
    }


def _default_wayback(url: str, *, timeout: float) -> str:
    from .provenance import wayback_lookup  # noqa: PLC0415 - avoid import cycle

    result = wayback_lookup(url, timeout=timeout)
    return str(result.get("url") or "") if result.get("available") else ""


def capture_snapshot(
    *,
    url: str,
    source_kind: str,
    query: str = "",
    claim: str = "",
    title: str = "",
    snippet: str = "",
    retrieval_method: str = "",
    fetcher=None,
    archive_fetcher=None,
    allow_private: bool = False,
    policy: SnapshotPolicy | None = None,
    fetched_at: str | None = None,
) -> tuple[dict, str]:
    """Build one snapshot descriptor and its bounded stored content.

    Returns ``(metadata, content)``. ``content`` is the exact text that was
    hashed; it is kept in the audit bundle only as a bounded excerpt and can be
    written to an external store.
    """
    policy = policy or SnapshotPolicy()
    original_url, url_redacted = redact_url(url)
    final_url = original_url
    query_text = str(query or "")
    claim_text = str(claim or "")
    title_text = str(title or "")
    snippet_text = str(snippet or "")
    retrieved_at = fetched_at or _utc_now()
    errors: list[str] = []
    redacted = url_redacted
    http_status: int | None = None
    content_type = ""
    method = retrieval_method or ("search_result" if snippet_text or title_text else "link_only")

    content_text = ""
    if policy.fetch_pages and fetcher is not None:
        method = "http_fetch"
        try:
            fetched = fetcher(final_url) or {}
            http_status = fetched.get("http_status")
            content_type = str(fetched.get("content_type") or "")
            final_url = str(fetched.get("final_url") or final_url)
            content_text = str(fetched.get("text") or "")
        except TimeoutError as exc:  # noqa: BLE001 - network failures are snapshot data
            logger.info("Evidence snapshot fetch timed out: %s", exc)
            errors.append("fetch failed: timed out")
        except Exception as exc:  # noqa: BLE001 - network failures are snapshot data
            logger.info("Evidence snapshot fetch failed: %s", exc)
            errors.append("fetch failed")
    if not content_text:
        content_text = "\n".join(part for part in (title_text, snippet_text) if part)
    if not content_text and not errors:
        method = "link_only"

    if source_kind not in SOURCE_KINDS:
        source_kind = "search"

    if policy.redact:
        content_text, content_redacted = redact_text(content_text)
        title_text, title_redacted = redact_text(title_text)
        query_text, query_redacted = redact_text(query_text)
        claim_text, claim_redacted = redact_text(claim_text)
        final_url, final_redacted = redact_url(final_url)
        redacted = redacted or any(
            (content_redacted, title_redacted, query_redacted, claim_redacted, final_redacted)
        )

    bounded, truncated = _bounded(content_text, policy.max_content_bytes)
    original_bytes = len(content_text.encode("utf-8", errors="replace"))
    excerpt = bounded[: policy.max_excerpt_chars]
    content_sha256 = _hash_text(bounded)

    archive_url = ""
    if policy.use_wayback and archive_fetcher is not None and final_url:
        try:
            archive_url = str(archive_fetcher(final_url) or "")
        except Exception as exc:  # noqa: BLE001
            logger.info("Evidence archive lookup failed: %s", exc)
            errors.append("archive lookup failed")

    snapshot = {
        "id": "snap_" + uuid.uuid4().hex[:20],
        "schema": SNAPSHOT_SCHEMA,
        "url": final_url,
        "original_url": redact_url(url)[0] if policy.redact else str(url or "").strip(),
        "source_kind": source_kind,
        "query": query_text,
        "claim": claim_text,
        "title": title_text,
        "retrieved_at": retrieved_at,
        "retrieval_method": method,
        "http_status": http_status,
        "content_type": content_type,
        "content_sha256": content_sha256,
        "content_bytes": len(bounded.encode("utf-8", errors="replace")),
        "original_bytes": original_bytes,
        "truncated": truncated,
        "excerpt": excerpt,
        "excerpt_complete": excerpt == bounded,
        "archive_url": archive_url,
        "error": "; ".join(errors),
        "redacted": redacted,
        "storage": "inline",
        "storage_key": "",
    }
    return snapshot, bounded


def verify_snapshot(snapshot: dict, content: str | bytes) -> bool:
    """Check that hashed content or stored payload matches a snapshot hash."""
    if not isinstance(snapshot, dict):
        return False
    expected = str(snapshot.get("content_sha256") or "")
    if not expected:
        return False
    raw = content if isinstance(content, bytes) else str(content).encode("utf-8", errors="replace")
    return hashlib.sha256(raw).hexdigest() == expected


class InlineSnapshotStore:
    """Embed snapshots in the audit bundle; no external storage is needed."""

    name = "inline"

    def save(self, snapshot: dict, content: str) -> str:
        return ""

    def get(self, snapshot_id: str) -> dict | None:
        return None

    def purge_expired(self, retention_days: int = 0, *, now: datetime | None = None) -> int:
        return 0


class LocalSnapshotStore:
    """Store full bounded snapshot payloads as JSON files in a local folder."""

    name = "local"

    def __init__(self, directory: str | Path) -> None:
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)

    def _path(self, snapshot_id: str) -> Path:
        safe_id = "".join(ch for ch in str(snapshot_id) if ch.isalnum() or ch in "-_")
        if not safe_id:
            raise ValueError("snapshot id is empty or unsafe")
        return self.directory / f"{safe_id}.json"

    def save(self, snapshot: dict, content: str) -> str:
        path = self._path(snapshot["id"])
        payload = {
            "schema": SNAPSHOT_SCHEMA,
            "snapshot": snapshot,
            "content": content,
        }
        path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        return path.name

    def get(self, snapshot_id: str) -> dict | None:
        try:
            path = self._path(snapshot_id)
            if not path.is_file():
                return None
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError, json.JSONDecodeError):
            return None
        return payload if isinstance(payload, dict) else None

    def purge_expired(self, retention_days: int = 0, *, now: datetime | None = None) -> int:
        if retention_days <= 0:
            return 0
        cutoff = (now or datetime.now(UTC)) - timedelta(days=retention_days)
        removed = 0
        for path in self.directory.glob("*.json"):
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
                snapshot = payload.get("snapshot") if isinstance(payload, dict) else {}
                retrieved = _parse_time((snapshot or {}).get("retrieved_at", ""))
            except (OSError, ValueError, json.JSONDecodeError):
                continue
            if retrieved is not None and retrieved < cutoff:
                try:
                    path.unlink()
                    removed += 1
                except OSError:
                    continue
        return removed


class PostgresSnapshotStore:
    """Store bounded snapshot payloads in PostgreSQL via optional ``psycopg``."""

    name = "postgres"

    def __init__(self, url: str) -> None:
        if not (url or "").strip():
            raise ValueError("PostgreSQL snapshot store needs FND_DATABASE_URL")
        import psycopg  # noqa: PLC0415 - optional dependency

        self.url = url
        with psycopg.connect(self.url) as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS evidence_snapshots (
                    id TEXT PRIMARY KEY,
                    retrieved_at TEXT NOT NULL,
                    url TEXT NOT NULL DEFAULT '',
                    content_sha256 TEXT NOT NULL,
                    metadata JSONB NOT NULL,
                    content TEXT NOT NULL DEFAULT ''
                )
                """
            )

    def save(self, snapshot: dict, content: str) -> str:
        import psycopg  # noqa: PLC0415

        with psycopg.connect(self.url) as connection:
            connection.execute(
                """
                INSERT INTO evidence_snapshots
                    (id, retrieved_at, url, content_sha256, metadata, content)
                VALUES (%s, %s, %s, %s, %s::jsonb, %s)
                ON CONFLICT (id) DO UPDATE SET
                    retrieved_at = EXCLUDED.retrieved_at,
                    url = EXCLUDED.url,
                    content_sha256 = EXCLUDED.content_sha256,
                    metadata = EXCLUDED.metadata,
                    content = EXCLUDED.content
                """,
                (
                    snapshot["id"],
                    snapshot.get("retrieved_at", ""),
                    snapshot.get("url", ""),
                    snapshot.get("content_sha256", ""),
                    json.dumps(snapshot, ensure_ascii=False),
                    content,
                ),
            )
        return str(snapshot["id"])

    def get(self, snapshot_id: str) -> dict | None:
        import psycopg  # noqa: PLC0415

        try:
            with psycopg.connect(self.url) as connection:
                row = connection.execute(
                    "SELECT metadata, content FROM evidence_snapshots WHERE id = %s",
                    (snapshot_id,),
                ).fetchone()
        except Exception as exc:  # noqa: BLE001
            logger.warning("PostgreSQL snapshot lookup failed: %s", exc)
            return None
        if not row:
            return None
        metadata = row[0]
        if isinstance(metadata, str):
            try:
                metadata = json.loads(metadata)
            except json.JSONDecodeError:
                metadata = {}
        return {
            "schema": SNAPSHOT_SCHEMA,
            "snapshot": metadata if isinstance(metadata, dict) else {},
            "content": row[1] or "",
        }

    def purge_expired(self, retention_days: int = 0, *, now: datetime | None = None) -> int:
        if retention_days <= 0:
            return 0
        import psycopg  # noqa: PLC0415

        cutoff = ((now or datetime.now(UTC)) - timedelta(days=retention_days)).strftime(
            "%Y-%m-%dT%H:%M:%SZ"
        )
        try:
            with psycopg.connect(self.url) as connection:
                cursor = connection.execute(
                    "DELETE FROM evidence_snapshots WHERE retrieved_at < %s", (cutoff,)
                )
                return int(cursor.rowcount or 0)
        except Exception as exc:  # noqa: BLE001
            logger.warning("PostgreSQL snapshot retention failed: %s", exc)
            return 0


class S3SnapshotStore:
    """Store bounded snapshot payloads in S3 or an S3-compatible bucket."""

    name = "s3"

    def __init__(self, bucket: str, *, prefix: str = "fnd-evidence/", endpoint_url: str = "") -> None:
        if not (bucket or "").strip():
            raise ValueError("S3 snapshot store needs FND_EVIDENCE_S3_BUCKET")
        try:
            import boto3  # noqa: PLC0415 - optional dependency
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError("boto3 is not installed") from exc
        self.bucket = bucket
        self.prefix = prefix
        self.client = boto3.client("s3", endpoint_url=endpoint_url or None)

    def _key(self, snapshot_id: str) -> str:
        safe_id = "".join(ch for ch in str(snapshot_id) if ch.isalnum() or ch in "-_")
        return f"{self.prefix}{safe_id}.json"

    def save(self, snapshot: dict, content: str) -> str:
        key = self._key(snapshot["id"])
        body = json.dumps(
            {"schema": SNAPSHOT_SCHEMA, "snapshot": snapshot, "content": content},
            ensure_ascii=False,
        ).encode("utf-8")
        self.client.put_object(
            Bucket=self.bucket,
            Key=key,
            Body=body,
            ContentType="application/json",
            ServerSideEncryption="AES256",
        )
        return key

    def get(self, snapshot_id: str) -> dict | None:
        try:
            response = self.client.get_object(Bucket=self.bucket, Key=self._key(snapshot_id))
            return json.loads(response["Body"].read().decode("utf-8"))
        except Exception as exc:  # noqa: BLE001
            logger.warning("S3 snapshot lookup failed: %s", exc)
            return None

    def purge_expired(self, retention_days: int = 0, *, now: datetime | None = None) -> int:
        if retention_days <= 0:
            return 0
        cutoff = (now or datetime.now(UTC)) - timedelta(days=retention_days)
        removed = 0
        try:
            paginator = self.client.get_paginator("list_objects_v2")
            for page in paginator.paginate(Bucket=self.bucket, Prefix=self.prefix):
                for item in page.get("Contents", []):
                    key = item["Key"]
                    if item.get("LastModified") and item["LastModified"] < cutoff:
                        self.client.delete_object(Bucket=self.bucket, Key=key)
                        removed += 1
        except Exception as exc:  # noqa: BLE001
            logger.warning("S3 snapshot retention failed: %s", exc)
        return removed


def build_snapshot_store(settings):
    """Build the configured snapshot store, falling back to inline on failure."""
    configured = (getattr(settings, "evidence_snapshot_store", "") or "").strip().lower()
    directory = (getattr(settings, "evidence_snapshot_dir", "") or "").strip()
    mode = configured or ("local" if directory else "inline")
    if mode in {"inline", "none", ""}:
        return InlineSnapshotStore()
    try:
        if mode in {"local", "file", "directory"}:
            if not directory:
                raise ValueError("FND_EVIDENCE_SNAPSHOT_DIR is required for the local store")
            return LocalSnapshotStore(directory)
        if mode in {"postgres", "postgresql"}:
            return PostgresSnapshotStore(getattr(settings, "database_url", ""))
        if mode in {"s3", "s3-compatible"}:
            return S3SnapshotStore(
                getattr(settings, "evidence_snapshot_s3_bucket", ""),
                prefix=getattr(settings, "evidence_snapshot_s3_prefix", "fnd-evidence/"),
                endpoint_url=getattr(settings, "evidence_snapshot_s3_endpoint", ""),
            )
        raise ValueError(f"unknown evidence snapshot store: {mode}")
    except Exception as exc:  # noqa: BLE001 - snapshots must not stop checks
        logger.warning("Evidence snapshot store %r unavailable (%s); using inline", mode, exc)
        return InlineSnapshotStore()


def _save_to_store(store, snapshot: dict, content: str) -> dict:
    if store is None or getattr(store, "name", "inline") == "inline":
        snapshot["storage"] = "inline"
        snapshot["storage_key"] = ""
        return snapshot
    snapshot["storage"] = store.name
    try:
        snapshot["storage_key"] = store.save(snapshot, content) or ""
    except Exception as exc:  # noqa: BLE001 - keep the audit record usable
        logger.warning("Evidence snapshot storage failed (%s); keeping inline", exc)
        snapshot["storage"] = "inline"
        snapshot["storage_key"] = ""
        snapshot["error"] = (
            f"{snapshot['error']}; store failed" if snapshot.get("error") else "store failed"
        )
    return snapshot


def snapshot_evidence(
    *,
    verdict: dict,
    provenance: dict | None = None,
    input_url: str = "",
    input_text: str = "",
    settings=None,
    store=None,
    policy: SnapshotPolicy | None = None,
    fetcher=None,
    archive_fetcher=None,
    fetcher_available: bool | None = None,
    now: str | None = None,
) -> list[dict]:
    """Capture bounded snapshots for verdict evidence and fact-check matches.

    Nothing is fetched unless ``policy.fetch_pages`` is true. When fetching is
    enabled the injected fetcher is used, or the pinned HTTP fetcher with the
    configured timeout; offline mode never makes a network call.
    """
    if settings is not None and not getattr(settings, "enable_evidence_snapshots", True):
        return []
    policy = policy or (SnapshotPolicy.from_settings(settings) if settings else SnapshotPolicy())
    store = store or (build_snapshot_store(settings) if settings else InlineSnapshotStore())
    offline = bool(getattr(settings, "offline", False)) if settings is not None else False
    allow_private = bool(getattr(settings, "allow_private_urls", False)) if settings is not None else False

    if fetcher is None and policy.fetch_pages and not offline:
        if fetcher_available is None:
            fetcher_available = True
        if fetcher_available:

            def fetcher(url: str) -> dict:
                return _default_fetch(url, timeout=policy.timeout, allow_private=allow_private)

    if archive_fetcher is None and policy.use_wayback and not offline:

        def archive_fetcher(url: str) -> str:
            return _default_wayback(url, timeout=policy.timeout)

    provenance = provenance or {}
    snapshots: list[dict] = []
    seen_urls: set[str] = set()

    def add(
        *,
        url: str,
        source_kind: str,
        query: str = "",
        claim: str = "",
        title: str = "",
        snippet: str = "",
        retrieval_method: str = "",
        pre_content: str | None = None,
    ) -> dict | None:
        clean_url = str(url or "").strip()
        if not clean_url:
            return None
        dedupe = (clean_url, source_kind)
        if dedupe in seen_urls:
            return None
        seen_urls.add(dedupe)
        if pre_content is not None:
            # Already-fetched content (for example the submitted article URL):
            # bound/redact it through the same path without a second request.
            snapshot, content = capture_snapshot(
                url=clean_url,
                source_kind=source_kind,
                query=query,
                claim=claim,
                title=title,
                snippet=pre_content,
                retrieval_method=retrieval_method or "submitted_content",
                fetcher=None,
                archive_fetcher=archive_fetcher,
                policy=policy,
                fetched_at=now,
            )
        else:
            snapshot, content = capture_snapshot(
                url=clean_url,
                source_kind=source_kind,
                query=query,
                claim=claim,
                title=title,
                snippet=snippet,
                retrieval_method=retrieval_method,
                fetcher=None if offline else fetcher,
                archive_fetcher=None if offline else archive_fetcher,
                allow_private=allow_private,
                policy=policy,
                fetched_at=now,
            )
        snapshots.append(_save_to_store(store, snapshot, content))
        return snapshot

    for item in verdict.get("evidence") or []:
        if not isinstance(item, dict):
            continue
        add(
            url=str(item.get("url") or ""),
            source_kind=str(item.get("source_kind") or "search"),
            query=str(item.get("query") or item.get("claim") or ""),
            claim=str(item.get("claim") or ""),
            title=str(item.get("title") or ""),
            snippet=str(item.get("snippet") or ""),
            retrieval_method=str(item.get("retrieval_method") or "search_result"),
        )

    fact_checks = provenance.get("fact_checks") or {}
    if isinstance(fact_checks, dict):
        source = str(fact_checks.get("source") or "")
        kind = "claimreview_index" if source == "claimreview_local_index" else "fact_checker"
        default_query = str(fact_checks.get("query") or "")
        for item in fact_checks.get("results") or []:
            if not isinstance(item, dict):
                continue
            add(
                url=str(item.get("review_url") or ""),
                source_kind=kind,
                query=str(default_query or item.get("text") or ""),
                claim=str(item.get("text") or ""),
                title=str(item.get("publisher") or ""),
                snippet=str(item.get("snippet") or item.get("rating") or ""),
                retrieval_method=str(fact_checks.get("method") or "fact_check_lookup"),
            )

    if input_url:
        # The submitted page content was already retrieved for analysis. Keep a
        # bounded snapshot so the reviewer can see which text was analysed.
        snapshot = add(
            url=input_url,
            source_kind="user_url",
            query="",
            claim="",
            title="",
            pre_content=input_text,
            retrieval_method="submitted_url_content",
        )
        del snapshot

    return snapshots


def attach_snapshot_refs(
    *,
    verdict: dict,
    provenance: dict | None,
    snapshots: list[dict],
) -> None:
    """Add snapshot IDs and hashes next to evidence and fact-check links."""
    by_url = {str(snapshot.get("url") or ""): snapshot for snapshot in snapshots}
    for item in verdict.get("evidence") or []:
        if not isinstance(item, dict):
            continue
        snapshot = by_url.get(str(item.get("url") or ""))
        if snapshot:
            item["snapshot_id"] = snapshot["id"]
            item["snapshot_sha256"] = snapshot["content_sha256"]
    if isinstance(provenance, dict):
        fact_checks = provenance.get("fact_checks") or {}
        if isinstance(fact_checks, dict):
            for item in fact_checks.get("results") or []:
                if not isinstance(item, dict):
                    continue
                snapshot = by_url.get(str(item.get("review_url") or ""))
                if snapshot:
                    item["snapshot_id"] = snapshot["id"]
                    item["snapshot_sha256"] = snapshot["content_sha256"]


def purge_expired_snapshots(store, retention_days: int, *, now: datetime | None = None) -> int:
    """Delete stored snapshot payloads older than ``retention_days``."""
    if store is None or retention_days <= 0:
        return 0
    try:
        return int(store.purge_expired(retention_days, now=now))
    except Exception as exc:  # noqa: BLE001
        logger.warning("Evidence snapshot retention failed: %s", exc)
        return 0


def verify_stored_snapshot(snapshot: dict, store=None) -> bool:
    """Verify a snapshot payload against its recorded content hash.

    For external stores the payload is loaded and hashed. For inline snapshots
    the excerpt is verified when it holds the complete bounded content; a
    partial excerpt is still protected by the audit record hash but cannot be
    re-hashed on its own.
    """
    if not isinstance(snapshot, dict) or not snapshot.get("content_sha256"):
        return False
    storage = str(snapshot.get("storage") or "inline")
    if storage != "inline" and store is not None:
        payload = store.get(str(snapshot.get("id") or ""))
        if not isinstance(payload, dict):
            return False
        stored_snapshot = payload.get("snapshot") or {}
        if stored_snapshot.get("content_sha256") != snapshot.get("content_sha256"):
            return False
        return verify_snapshot(snapshot, payload.get("content", ""))
    if snapshot.get("excerpt_complete"):
        return verify_snapshot(snapshot, snapshot.get("excerpt", ""))
    return True


def verify_audit_snapshots(record: dict, store=None) -> bool:
    """Check every snapshot attached to an audit record."""
    if not isinstance(record, dict):
        return False
    snapshots = record.get("evidence_snapshots")
    if snapshots is None:
        return True
    if not isinstance(snapshots, list):
        return False
    return all(verify_stored_snapshot(snapshot, store) for snapshot in snapshots)


__all__ = [
    "InlineSnapshotStore",
    "LocalSnapshotStore",
    "PostgresSnapshotStore",
    "S3SnapshotStore",
    "SnapshotPolicy",
    "attach_snapshot_refs",
    "build_snapshot_store",
    "capture_snapshot",
    "purge_expired_snapshots",
    "redact_text",
    "redact_url",
    "snapshot_evidence",
    "verify_audit_snapshots",
    "verify_snapshot",
    "verify_stored_snapshot",
]
