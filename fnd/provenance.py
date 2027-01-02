"""Deterministic provenance and OSINT helpers.

This layer uses no machine-learning model. It records file hashes, metadata,
C2PA Content Credentials, domain and TLS details, and open fact-check or
reference lookups. Every helper is optional and offline-safe: a missing
package or network returns a clear note instead of an error.
"""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import logging
import os
import re
import shutil
import socket
import ssl
import subprocess
import tempfile
import threading
import time
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import urlparse

from .claims import best_claim
from .config import DEFAULT_FACT_CHECKERS
from .text_utils import normalize_whitespace

logger = logging.getLogger(__name__)

# Cap decoded image dimensions and total pixels to block decompression bombs.
MAX_IMAGE_PIXELS = 40_000_000
MAX_IMAGE_DIMENSION = 16_384


def open_bounded_image(
    source,
    *,
    max_pixels: int | None = None,
    max_dimension: int | None = None,
):
    """Open an image with Pillow after enforcing pixel and dimension limits.

    Raises ``ValueError`` with a clear message if the image exceeds the bounds.
    """
    from PIL import Image  # noqa: PLC0415 - optional dependency

    pixel_limit = MAX_IMAGE_PIXELS if max_pixels is None else max_pixels
    dim_limit = MAX_IMAGE_DIMENSION if max_dimension is None else max_dimension

    try:
        image = Image.open(source)
    except Exception as exc:  # noqa: BLE001
        if "DecompressionBomb" in exc.__class__.__name__:
            raise ValueError(
                f"Image exceeds the {pixel_limit} pixel limit."
            ) from exc
        raise

    width = getattr(image, "width", None)
    height = getattr(image, "height", None)
    if isinstance(width, int) and isinstance(height, int):
        if width > dim_limit or height > dim_limit:
            close = getattr(image, "close", None)
            if callable(close):
                close()
            raise ValueError(
                f"Image dimensions ({width}x{height}) exceed the {dim_limit}px limit."
            )
        if width * height > pixel_limit:
            close = getattr(image, "close", None)
            if callable(close):
                close()
            raise ValueError(
                f"Image size ({width}x{height}) exceeds the {pixel_limit} pixel limit."
            )
    return image


def _utc_now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data or b"").hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256((text or "").encode("utf-8")).hexdigest()


def sha256_file(path: str | os.PathLike) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def perceptual_hash(
    data: bytes | None = None,
    path: str | os.PathLike | None = None,
    *,
    max_pixels: int | None = None,
    max_dimension: int | None = None,
) -> str | None:
    """Return a 64-bit difference hash for an image, or ``None``.

    Needs Pillow. A perceptual hash finds reposted media that was resized or
    recompressed. It is not a proof of origin.
    """
    try:
        source = path if path is not None else io.BytesIO(data or b"")
        image = open_bounded_image(
            source,
            max_pixels=max_pixels,
            max_dimension=max_dimension,
        )
        try:
            gray = image.convert("L").resize((9, 8))
            pixels = list(gray.getdata())
        finally:
            close = getattr(image, "close", None)
            if callable(close):
                close()
        bits = 0
        for row in range(8):
            for col in range(8):
                left = pixels[row * 9 + col]
                right = pixels[row * 9 + col + 1]
                bits = (bits << 1) | (1 if left > right else 0)
        return f"{bits:016x}"
    except Exception as exc:  # noqa: BLE001 - unreadable or oversized image
        logger.info("Perceptual hash failed: %s", exc)
        return None


def _safe_value(value):
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if isinstance(value, bytes):
        if len(value) > 256:
            return f"<{len(value)} bytes>"
        try:
            return value.decode("utf-8", errors="replace")
        except Exception:  # noqa: BLE001
            return value.hex()
    if isinstance(value, (list, tuple)):
        return [_safe_value(item) for item in value[:20]]
    if isinstance(value, dict):
        return {str(key): _safe_value(item) for key, item in list(value.items())[:40]}
    return str(value)[:256]


def extract_metadata(
    data: bytes,
    filename: str = "",
    content_type: str = "",
    *,
    max_pixels: int | None = None,
    max_dimension: int | None = None,
) -> dict:
    """Read basic file metadata and image EXIF/XMP when Pillow is installed."""
    metadata: dict = {
        "filename": filename,
        "size_bytes": len(data or b""),
        "content_type": content_type,
        "extension": Path(filename).suffix.lower() if filename else "",
    }
    image_meta: dict = {}
    try:
        from PIL import ExifTags  # noqa: PLC0415 - optional dependency

        image = open_bounded_image(
            io.BytesIO(data),
            max_pixels=max_pixels,
            max_dimension=max_dimension,
        )
        try:
            image_meta["format"] = image.format
            image_meta["width"] = image.width
            image_meta["height"] = image.height
            image_meta["mode"] = image.mode
            info = {
                str(key): _safe_value(value)
                for key, value in (image.info or {}).items()
                if key not in {"icc_profile", "exif"}
            }
            if info:
                image_meta["info"] = info
            exif = image.getexif()
            if exif:
                tags = {}
                for tag_id, value in exif.items():
                    name = ExifTags.TAGS.get(tag_id, str(tag_id))
                    if name in {"MakerNote", "UserComment", "PrintImageMatching"}:
                        continue
                    tags[name] = _safe_value(value)
                image_meta["exif"] = tags
        finally:
            close = getattr(image, "close", None)
            if callable(close):
                close()
    except ValueError:
        image_meta["error"] = "Image exceeds the pixel limit or dimension limit."
    except Exception:  # noqa: BLE001 - not an image or Pillow not installed
        pass
    if image_meta:
        metadata["image"] = image_meta

    if not image_meta and shutil.which("ffprobe"):
        metadata["av"] = _ffprobe_metadata(data, filename)
    return metadata


def _ffprobe_metadata(data: bytes, _filename: str = "") -> dict:
    # A fixed suffix keeps user-supplied file names out of temp-file paths.
    temp_name = ""
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".bin") as handle:
            handle.write(data)
            temp_name = handle.name
        completed = subprocess.run(
            [
                "ffprobe",
                "-v",
                "quiet",
                "-print_format",
                "json",
                "-show_format",
                "-show_streams",
                temp_name,
            ],
            capture_output=True,
            text=True,
            timeout=8,
            check=False,
        )
        if completed.returncode != 0 or not completed.stdout.strip():
            return {}
        parsed = json.loads(completed.stdout)
        streams = []
        for stream in parsed.get("streams", [])[:6]:
            streams.append(
                {
                    "codec_type": stream.get("codec_type"),
                    "codec_name": stream.get("codec_name"),
                    "width": stream.get("width"),
                    "height": stream.get("height"),
                    "duration": stream.get("duration"),
                    "sample_rate": stream.get("sample_rate"),
                    "channels": stream.get("channels"),
                }
            )
        fmt = parsed.get("format", {})
        return {
            "format_name": fmt.get("format_name"),
            "duration": fmt.get("duration"),
            "bit_rate": fmt.get("bit_rate"),
            "tags": _safe_value(fmt.get("tags", {})),
            "streams": streams,
        }
    except Exception as exc:  # noqa: BLE001
        logger.info("ffprobe metadata failed: %s", exc)
        return {}
    finally:
        if temp_name:
            with contextlib.suppress(OSError):
                os.unlink(temp_name)


def _parse_c2pa_manifest(store) -> dict:
    """Extract the useful fields from a C2PA manifest store."""
    if isinstance(store, (bytes, bytearray)):
        store = store.decode("utf-8", errors="replace")
    if isinstance(store, str):
        try:
            store = json.loads(store)
        except json.JSONDecodeError:
            return {"found": False, "error": "manifest store was not JSON"}
    if not isinstance(store, dict):
        return {"found": False, "error": "unexpected manifest store type"}

    active_id = store.get("active_manifest") or store.get("activeManifest")
    manifests = store.get("manifests") or {}
    if not manifests:
        return {"found": False}
    manifest = manifests.get(active_id) if isinstance(manifests, dict) and active_id else None
    if manifest is None and isinstance(manifests, dict) and manifests:
        active_id, manifest = next(iter(manifests.items()))
    if not isinstance(manifest, dict):
        return {"found": False}

    actions: list[dict] = []
    training_mining = None
    assertions = manifest.get("assertions") or []
    if isinstance(assertions, dict):
        assertions = list(assertions.values())
    for assertion in assertions:
        if not isinstance(assertion, dict):
            continue
        label = str(assertion.get("label") or "")
        data = assertion.get("data") or assertion.get("value") or {}
        if label.startswith("c2pa.actions") and isinstance(data, dict):
            raw_actions = data.get("actions") or data.get("action") or []
            if isinstance(raw_actions, dict):
                raw_actions = [raw_actions]
            for action in raw_actions:
                if isinstance(action, dict):
                    actions.append(
                        {
                            "action": action.get("action"),
                            "digitalSourceType": action.get("digitalSourceType"),
                            "softwareAgent": _safe_value(action.get("softwareAgent")),
                            "when": action.get("when"),
                        }
                    )
        if "training-mining" in label:
            training_mining = _safe_value(data)

    signature = manifest.get("signature_info") or manifest.get("signatureInfo") or {}
    validation = manifest.get("validation_status") or manifest.get("validationStatus")
    return {
        "found": True,
        "active_manifest": active_id,
        "claim_generator": manifest.get("claim_generator") or manifest.get("claimGenerator"),
        "signer": _safe_value(signature.get("issuer") or signature.get("common_name") or signature),
        "signature_info": _safe_value(signature),
        "validation_status": _safe_value(validation),
        "actions": actions[:30],
        "digital_source_type": next(
            (item.get("digitalSourceType") for item in actions if item.get("digitalSourceType")),
            None,
        ),
        "training_mining": training_mining,
    }


def inspect_c2pa(data: bytes | None = None, *, path: str | os.PathLike | None = None) -> dict:
    """Inspect a C2PA Content Credentials manifest with ``c2pa-python``."""
    result: dict = {
        "available": False,
        "checked": False,
        "found": False,
        "reason": "",
    }
    temp_name = ""
    try:
        try:
            import c2pa  # noqa: PLC0415 - optional dependency
        except Exception:  # noqa: BLE001
            result["reason"] = "c2pa-python not installed"
            return result

        result["available"] = True
        target = path
        if target is None:
            suffix = ".bin"
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as handle:
                handle.write(data or b"")
                temp_name = handle.name
            target = temp_name

        store = None
        try:
            reader = c2pa.Reader(target)  # type: ignore[attr-defined]
            for attr in ("json", "get_manifest_store", "manifest_store"):
                value = getattr(reader, attr, None)
                if callable(value):
                    store = value()
                    break
                if value is not None:
                    store = value
                    break
        except Exception as exc:  # noqa: BLE001 - fall back to module helper
            logger.info("c2pa Reader failed: %s", exc)
            try:
                for name in ("read_file", "read"):
                    helper = getattr(c2pa, name, None)
                    if callable(helper):
                        store = helper(str(target))
                        break
            except Exception as inner:  # noqa: BLE001
                logger.info("C2PA reader failed: %s", inner)
                result["checked"] = True
                result["reason"] = "C2PA read failed"
                return result

        result["checked"] = True
        if store is None:
            result["reason"] = "No C2PA manifest store returned"
            return result
        parsed = _parse_c2pa_manifest(store)
        if isinstance(store, str) and store.strip().startswith("{"):
            with contextlib.suppress(Exception):
                parsed["manifest_store"] = json.loads(store)
        result.update(parsed)
        if not parsed.get("found"):
            result["reason"] = "No C2PA manifest found"
        elif parsed.get("error"):
            result["reason"] = parsed["error"]
        return result
    except Exception as exc:  # noqa: BLE001
        logger.warning("C2PA inspection failed: %s", exc)
        result["reason"] = "C2PA inspection failed"
        return result
    finally:
        if temp_name:
            with contextlib.suppress(OSError):
                os.unlink(temp_name)


def _whois_lookup(host: str, *, timeout: float) -> tuple[object | None, str]:
    """Run python-whois in a daemon thread so a slow registry cannot block a worker."""
    outcome: dict[str, object] = {}

    def worker() -> None:
        try:
            import whois  # noqa: PLC0415 - optional package

            outcome["record"] = whois.whois(host)
        except Exception as exc:  # noqa: BLE001 - optional and often rate-limited
            outcome["error"] = exc

    thread = threading.Thread(target=worker, name="fnd-whois", daemon=True)
    thread.start()
    thread.join(timeout)
    if thread.is_alive():
        return None, "WHOIS lookup timed out"
    if "error" in outcome:
        logger.info("WHOIS lookup failed for %s: %s", host, outcome["error"])
        return None, ""
    return outcome.get("record"), ""


def domain_info(
    url: str,
    *,
    timeout: float = 5.0,
    include_registration: bool = True,
) -> dict:
    """Return host, DNS, TLS and (optionally) RDAP/WHOIS details for a URL.

    ``include_registration`` turns the RDAP and WHOIS registration lookups on or
    off. The provenance report only enables it with ``FND_ENABLE_EXTERNAL_OSINT``
    so a normal check does not wait on extra network calls.
    """
    parsed = urlparse((url or "").strip())
    host = (parsed.hostname or "").lower()
    info: dict = {"url": url, "host": host, "scheme": parsed.scheme}
    if not host:
        info["error"] = "no host"
        return info
    try:
        addresses = []
        for item in socket.getaddrinfo(host, None):
            address = item[4][0]
            if address not in addresses:
                addresses.append(address)
        info["addresses"] = addresses[:8]
    except Exception as exc:  # noqa: BLE001
        logger.info("DNS lookup failed for %s: %s", host, exc)
        info["dns_error"] = "DNS lookup failed"

    if parsed.scheme == "https":
        try:
            context = ssl.create_default_context()
            context.minimum_version = ssl.TLSVersion.TLSv1_2
            with (
                socket.create_connection((host, 443), timeout=timeout) as sock,
                context.wrap_socket(sock, server_hostname=host) as tls,
            ):
                cert = tls.getpeercert() or {}
            not_after = cert.get("notAfter")
            issuer = {
                item[0]: item[1]
                for item in (cert.get("issuer") or ())
                if isinstance(item, tuple) and len(item) == 2
            }
            subject = {
                item[0]: item[1]
                for item in (cert.get("subject") or ())
                if isinstance(item, tuple) and len(item) == 2
            }
            info["tls"] = {
                "not_before": cert.get("notBefore"),
                "not_after": not_after,
                "issuer": issuer.get("commonName") or issuer.get("organizationName") or "",
                "subject": subject.get("commonName") or "",
            }
            if not_after:
                try:
                    expires = ssl.cert_time_to_seconds(not_after)
                    import time  # noqa: PLC0415

                    info["tls"]["days_remaining"] = round((expires - time.time()) / 86400, 1)
                except Exception:  # noqa: BLE001
                    pass
        except Exception as exc:  # noqa: BLE001 - offline or TLS failure
            logger.info("TLS check failed for %s: %s", host, exc)
            info["tls_error"] = "TLS connection failed"

    if include_registration:
        # RDAP is the free, keyless and current registration data source for gTLDs.
        try:
            import requests  # noqa: PLC0415

            response = requests.get(
                f"https://rdap.org/domain/{host}",
                headers={"Accept": "application/rdap+json"},
                timeout=timeout,
            )
            if response.status_code == 200:
                payload = response.json()
                events = {
                    str(item.get("eventAction", "")).lower(): item.get("eventDate", "")
                    for item in payload.get("events", [])
                    if isinstance(item, dict)
                }
                created = events.get("registration") or events.get("registered")
                registrar = ""
                for entity in payload.get("entities", []) or []:
                    if not isinstance(entity, dict):
                        continue
                    roles = entity.get("roles") or []
                    if "registrar" in roles:
                        vcard = entity.get("vcardArray") or []
                        if len(vcard) > 1 and isinstance(vcard[1], list):
                            for entry in vcard[1]:
                                if isinstance(entry, list) and entry and entry[0] == "fn":
                                    registrar = str(entry[3]) if len(entry) > 3 else ""
                                    break
                        break
                info["rdap"] = {
                    "creation_date": str(created or ""),
                    "registrar": registrar,
                }
                if created:
                    try:
                        parsed = datetime.fromisoformat(str(created).replace("Z", "+00:00"))
                        if parsed.tzinfo is None:
                            parsed = parsed.replace(tzinfo=UTC)
                        info["rdap"]["age_days"] = (datetime.now(UTC) - parsed).days
                    except Exception:  # noqa: BLE001 - unusual date format
                        pass
            else:
                info["rdap"] = {"error": f"HTTP {response.status_code}"}
        except Exception as exc:  # noqa: BLE001 - optional and rate-limited
            logger.info("RDAP lookup failed for %s: %s", host, exc)
            info["rdap"] = {"error": "RDAP lookup failed"}

        record, whois_error = _whois_lookup(host, timeout=timeout)
        if whois_error:
            info["whois_error"] = whois_error
        info["whois"] = None
        if record is not None:
            try:
                created = record.get("creation_date")  # type: ignore[union-attr]
            except AttributeError:
                created = None
            if isinstance(created, list):
                created = created[0] if created else None
            try:
                registration = record.get("registrar")  # type: ignore[union-attr]
            except AttributeError:
                registration = None
            info["whois"] = {
                "creation_date": str(created) if created else "",
                "registrar": str(registration) if registration else "",
            }
            if created:
                try:
                    if getattr(created, "tzinfo", None) is None:
                        created = created.replace(tzinfo=UTC)
                    info["whois"]["age_days"] = (datetime.now(UTC) - created).days
                except Exception:  # noqa: BLE001
                    pass
    return info


_FACT_CHECK_RATING_RE = re.compile(
    r"\b(false|fake|hoax|debunked|debunk|misleading|misinformation|satire|no evidence|"
    r"half[- ]true|mostly false|mostly true|pants on fire|unproven|untrue|true|correct)\b",
    re.IGNORECASE,
)


def _host(url: str) -> str:
    try:
        host = url.split("//", 1)[1].split("/", 1)[0]
    except IndexError:
        return ""
    return host.lower().removeprefix("www.").split(":")[0]


def _matches_domain(host: str, domains) -> bool:
    return any(host == item or host.endswith("." + item) for item in domains)


def _fact_check_osint(
    query: str,
    domains=(),
    *,
    limit: int = 5,
) -> dict:
    """Keyless fact-check lookup using the free ``ddgs`` search package.

    It searches fact-checker sites for the claim and reads the rating word from
    the result title or snippet. No account or API key is needed.
    """
    try:
        from ddgs import DDGS  # noqa: PLC0415 - optional but in core requirements
    except Exception:  # noqa: BLE001
        return {
            "enabled": True,
            "source": "ddgs",
            "results": [],
            "note": "ddgs is not installed",
        }

    allowed = tuple(domains) or DEFAULT_FACT_CHECKERS
    # DuckDuckGo occasionally drops the first request under load; one quick
    # retry keeps the keyless fact-check search usable without hiding a real
    # outage (the second failure still returns the error result).
    raw = None
    last_error: Exception | None = None
    for attempt in range(2):
        try:
            raw = list(
                DDGS().text(f"{query[:160]} fact check", max_results=max(limit * 2, 8)) or []
            )
            last_error = None
            break
        except Exception as exc:  # noqa: BLE001 - network failures are expected offline
            last_error = exc
            if attempt == 0:
                time.sleep(0.3)
    if last_error is not None:
        logger.info("Keyless fact-check search failed: %s", last_error)
        return {
            "enabled": True,
            "source": "ddgs",
            "results": [],
            "error": "Keyless fact-check search failed",
        }

    results = []
    for item in raw:
        url = str(item.get("href") or item.get("url") or "").strip()
        host = _host(url)
        if not url or not _matches_domain(host, allowed):
            continue
        title = normalize_whitespace(str(item.get("title") or ""))
        snippet = normalize_whitespace(str(item.get("body") or ""))
        match = _FACT_CHECK_RATING_RE.search(f"{title} {snippet}")
        results.append(
            {
                "text": query[:200],
                "claimant": "",
                "rating": match.group(0) if match else "",
                "publisher": host,
                "review_url": url,
                "review_date": "",
                "language": "",
                "snippet": snippet[:300],
            }
        )
        if len(results) >= limit:
            break
    return {
        "enabled": True,
        "source": "ddgs",
        "method": "Keyless search of fact-checker sites (ddgs)",
        "results": results,
    }


def _fact_check_cache_key(
    query: str,
    *,
    use_api_key: bool,
    domains,
    limit: int,
    index_path: str,
) -> str:
    parts = {
        "query": query.lower(),
        "domains": sorted(str(domain) for domain in domains),
        "limit": limit,
        "index": index_path,
        "provider": "google_fact_check_api" if use_api_key else "keyless",
    }
    digest = hashlib.sha256(
        json.dumps(parts, sort_keys=True).encode("utf-8")
    ).hexdigest()
    return f"factcheck:{digest}"


def fact_check_lookup(
    query: str,
    api_key: str = "",
    *,
    domains=(),
    timeout: float = 6.0,
    limit: int = 5,
    index_path: str = "",
    cache=None,
) -> dict:
    """Look up existing fact-checks for a claim.

    The default path is free and needs no key: it searches fact-checker sites
    with ``ddgs``. If ``FND_FACTCHECK_INDEX`` points at a local SQLite index
    built from the open ClaimReview feed, that index is searched first and
    works offline. If you set ``FND_FACT_CHECK_API_KEY``, the optional Google
    Fact Check Tools API is used instead (bring your own key). Passing a cache
    reuses successful lookups for ``FND_CACHE_TTL`` seconds; errors are not
    cached.
    """
    cleaned = normalize_whitespace(query)
    if not cleaned:
        return {"enabled": True, "results": [], "note": "empty query"}
    cache_key = ""
    if cache is not None:
        cache_key = _fact_check_cache_key(
            cleaned,
            use_api_key=bool(api_key),
            domains=domains,
            limit=limit,
            index_path=index_path,
        )
        cached = cache.get(cache_key)
        if isinstance(cached, dict):
            return cached
    result = _fact_check_lookup_uncached(
        cleaned,
        api_key,
        domains=domains,
        timeout=timeout,
        limit=limit,
        index_path=index_path,
    )
    if cache_key and not result.get("error"):
        cache.set(cache_key, result)
    return result


def _fact_check_lookup_uncached(
    cleaned: str,
    api_key: str,
    *,
    domains=(),
    timeout: float,
    limit: int,
    index_path: str,
) -> dict:
    if index_path:
        from . import factcheck_index  # noqa: PLC0415 - optional local lookup

        local = factcheck_index.search(cleaned, index_path, limit=limit)
        if local:
            return {
                "enabled": True,
                "source": "claimreview_local_index",
                "method": "Local ClaimReview index (SQLite FTS5, offline)",
                "results": local,
            }
    if not api_key:
        return _fact_check_osint(cleaned, domains, limit=limit)
    try:
        import requests  # noqa: PLC0415

        response = requests.get(
            "https://factchecktools.googleapis.com/v1alpha1/claims:search",
            params={"query": cleaned[:200], "key": api_key, "pageSize": limit},
            timeout=timeout,
        )
        response.raise_for_status()
        payload = response.json()
    except Exception as exc:  # noqa: BLE001
        logger.info("Google Fact Check API request failed: %s", exc)
        return {
            "enabled": True,
            "source": "google_fact_check_api",
            "results": [],
            "error": "Fact Check Tools API request failed",
        }

    results = []
    for claim in payload.get("claims", [])[:limit]:
        review = (claim.get("claimReview") or [{}])[0]
        results.append(
            {
                "text": claim.get("text", ""),
                "claimant": claim.get("claimant", ""),
                "rating": review.get("textualRating", ""),
                "publisher": (review.get("publisher") or {}).get("name", ""),
                "review_url": review.get("url", ""),
                "review_date": review.get("reviewDate", ""),
                "language": review.get("languageCode", ""),
            }
        )
    return {
        "enabled": True,
        "source": "google_fact_check_api",
        "results": results,
    }


def wayback_lookup(url: str, *, timeout: float = 5.0) -> dict:
    """Check the free Internet Archive Wayback Machine for saved copies of a URL."""
    cleaned = (url or "").strip()
    if not cleaned:
        return {"available": False, "note": "no URL"}
    try:
        import requests  # noqa: PLC0415

        response = requests.get(
            "https://archive.org/wayback/available",
            params={"url": cleaned},
            timeout=timeout,
        )
        response.raise_for_status()
        snapshot = (response.json().get("archived_snapshots") or {}).get("closest") or {}
    except Exception as exc:  # noqa: BLE001 - offline or rate-limited
        logger.info("Wayback lookup failed: %s", exc)
        return {"available": False, "error": "Wayback lookup failed"}
    return {
        "available": bool(snapshot.get("available")),
        "url": snapshot.get("url", ""),
        "timestamp": snapshot.get("timestamp", ""),
        "status": snapshot.get("status", ""),
        "source": "Internet Archive Wayback Machine",
    }


def _openalex_lookup(query: str, timeout: float = 5.0) -> list[dict]:
    import requests  # noqa: PLC0415

    response = requests.get(
        "https://api.openalex.org/works",
        params={"search": query[:200], "per-page": 3},
        timeout=timeout,
    )
    response.raise_for_status()
    return [
        {
            "title": item.get("display_name", ""),
            "url": item.get("doi") or item.get("id", ""),
            "year": item.get("publication_year"),
            "source": "OpenAlex",
        }
        for item in response.json().get("results", [])[:3]
    ]


def _crossref_lookup(query: str, timeout: float = 5.0) -> list[dict]:
    import requests  # noqa: PLC0415

    response = requests.get(
        "https://api.crossref.org/works",
        params={"query": query[:200], "rows": 3},
        timeout=timeout,
    )
    response.raise_for_status()
    items = response.json().get("message", {}).get("items", [])
    results = []
    for item in items[:3]:
        title = item.get("title") or [""]
        results.append(
            {
                "title": title[0] if isinstance(title, list) else str(title),
                "url": item.get("URL", ""),
                "year": (item.get("issued", {}).get("date-parts") or [[None]])[0][0],
                "source": "Crossref",
            }
        )
    return results


def _wikipedia_lookup(query: str, timeout: float = 5.0) -> list[dict]:
    import requests  # noqa: PLC0415

    response = requests.get(
        "https://en.wikipedia.org/w/api.php",
        params={
            "action": "query",
            "list": "search",
            "srsearch": query[:200],
            "format": "json",
            "srlimit": 3,
        },
        timeout=timeout,
    )
    response.raise_for_status()
    results = []
    for item in response.json().get("query", {}).get("search", [])[:3]:
        title = item.get("title", "")
        results.append(
            {
                "title": title,
                "description": normalize_whitespace(item.get("snippet", ""))[:200],
                "url": "https://en.wikipedia.org/wiki/" + title.replace(" ", "_"),
                "source": "Wikipedia",
            }
        )
    return results


def _gdelt_lookup(query: str, timeout: float = 5.0) -> list[dict]:
    """Search the free GDELT news index (no key) for recent coverage."""
    import requests  # noqa: PLC0415

    response = requests.get(
        "https://api.gdeltproject.org/api/v2/doc/doc",
        params={
            "query": query[:200],
            "mode": "artlist",
            "maxrecords": 3,
            "format": "json",
            "sort": "datedesc",
        },
        timeout=timeout,
    )
    response.raise_for_status()
    try:
        articles = response.json().get("articles", [])
    except ValueError:
        return []
    return [
        {
            "title": item.get("title", ""),
            "url": item.get("url", ""),
            "source": item.get("domain", "") or "GDELT",
            "date": item.get("seendate", ""),
        }
        for item in articles[:3]
    ]


def _wikidata_lookup(query: str, timeout: float = 5.0) -> list[dict]:
    import requests  # noqa: PLC0415

    response = requests.get(
        "https://www.wikidata.org/w/api.php",
        params={
            "action": "wbsearchentities",
            "search": query[:200],
            "language": "en",
            "format": "json",
            "limit": 3,
        },
        timeout=timeout,
    )
    response.raise_for_status()
    return [
        {
            "title": item.get("label") or item.get("id", ""),
            "description": item.get("description", ""),
            "url": item.get("concepturi", ""),
            "source": "Wikidata",
        }
        for item in response.json().get("search", [])[:3]
    ]


def reference_lookup(query: str, *, timeout: float = 5.0) -> dict:
    """Look up science and encyclopedia context on open reference APIs."""
    cleaned = normalize_whitespace(query)
    if not cleaned:
        return {}
    result: dict = {}
    for name, helper in (
        ("openalex", _openalex_lookup),
        ("crossref", _crossref_lookup),
        ("wikidata", _wikidata_lookup),
        ("wikipedia", _wikipedia_lookup),
        ("gdelt", _gdelt_lookup),
    ):
        try:
            result[name] = helper(cleaned, timeout=timeout)
        except Exception as exc:  # noqa: BLE001 - network failures are expected
            logger.info("%s lookup failed: %s", name, exc)
            result[name] = {"error": f"{name} lookup failed"}
    return result


def _fact_checks_from_web_evidence(
    evidence,
    query: str,
) -> dict:
    """Turn the web stage's fact-checker evidence into provenance results.

    The live web check already searched fact-checker domains for the article's
    claims. Reusing its evidence avoids a second synchronous search with
    ``ddgs`` during provenance collection.
    """
    results = []
    seen: set[str] = set()
    for item in evidence or []:
        if not isinstance(item, dict) or item.get("source_kind") != "fact_checker":
            continue
        url = str(item.get("url") or "").strip()
        if not url or url in seen:
            continue
        seen.add(url)
        stance = str(item.get("stance") or "")
        if stance == "contradicts":
            rating = "Refuted"
        elif stance == "supports":
            rating = "Supported"
        else:
            rating = ""
        results.append(
            {
                "text": str(item.get("claim") or query),
                "claimant": "",
                "rating": rating,
                "publisher": str(item.get("source") or ""),
                "review_url": url,
                "review_date": "",
                "language": "",
                "snippet": str(item.get("snippet") or "")[:300],
                "stance": stance,
                "reused_from": "web_stage",
            }
        )
    return {
        "enabled": True,
        "source": "web_stage",
        "method": "Reused live web-check fact-checker results (no second search)",
        "query": query,
        "results": results,
        "reused": True,
    }


def provenance_report(
    *,
    data: bytes | None = None,
    filename: str = "",
    text: str = "",
    url: str = "",
    settings=None,
    web_evidence=None,
    web_checked: bool = False,
    cache=None,
) -> dict:
    """Build the deterministic provenance record for one analysis.

    ``web_checked`` says the live web stage already ran for this input (hit or
    miss). In that case its fact-checker evidence is reused and the second
    ``fact_check_lookup`` search is skipped. Domain registration (RDAP/WHOIS)
    and the other external OSINT lookups only run when
    ``settings.enable_external_osint`` is true.
    """
    report: dict = {"checked_at": _utc_now()}
    if data is not None:
        report["sha256"] = sha256_bytes(data)
        report["size_bytes"] = len(data)
        report["metadata"] = extract_metadata(data, filename)
        if settings is None or settings.enable_c2pa:
            report["c2pa"] = inspect_c2pa(data)
    if text:
        report["text_sha256"] = sha256_text(text)
        report["text_chars"] = len(text)
    external_osint = bool(getattr(settings, "enable_external_osint", False))
    if url:
        host = urlparse(url).hostname or ""
        if settings is not None and settings.offline:
            report["domain"] = {"url": url, "host": host, "offline": True}
        else:
            timeout = getattr(settings, "osint_timeout", 5.0) if settings else 5.0
            domain = domain_info(
                url,
                timeout=timeout,
                include_registration=external_osint,
            )
            if settings is not None and getattr(settings, "enable_domain_reputation", False):
                from . import reputation  # noqa: PLC0415 - optional keyless lookup

                domain["reputation"] = reputation.lookup(
                    host,
                    url=getattr(settings, "domain_reputation_url", ""),
                    path=getattr(settings, "domain_reputation_file", ""),
                    timeout=timeout,
                )
            report["domain"] = domain

    offline = bool(getattr(settings, "offline", False)) if settings else False
    if text and settings is not None and not offline:
        claim = best_claim(text)
        query = claim.query if claim else normalize_whitespace(text)[:200]
        if settings.enable_fact_check_api:
            if web_checked:
                report["fact_checks"] = _fact_checks_from_web_evidence(
                    web_evidence, query
                )
            else:
                report["fact_checks"] = fact_check_lookup(
                    query,
                    settings.fact_check_api_key,
                    domains=settings.fact_checkers,
                    timeout=settings.osint_timeout,
                    index_path=getattr(settings, "factcheck_index_path", ""),
                    cache=cache,
                )
                if isinstance(report["fact_checks"], dict):
                    report["fact_checks"]["query"] = query
        if external_osint:
            report["references"] = reference_lookup(query, timeout=settings.osint_timeout)
            if url:
                report["wayback"] = wayback_lookup(url, timeout=settings.osint_timeout)
    return report
