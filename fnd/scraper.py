"""Article download and extraction, with a guard against unsafe URLs.

A public deployment must never fetch ``http://127.0.0.1``, cloud metadata
endpoints or any other internal host on behalf of a user. ``validate_url``
rejects those targets before a request is made.
"""

from __future__ import annotations

import ipaddress
import logging
import re
import socket
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from urllib.parse import urljoin, urlparse

logger = logging.getLogger(__name__)

USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
)

Resolver = Callable[[str], Iterable[str]]


class UnsafeURLError(ValueError):
    """Raised when a URL is malformed or points at an internal address."""


@dataclass(frozen=True)
class ArticleContent:
    """Text pulled from a news page."""

    url: str
    title: str
    text: str
    authors: tuple[str, ...] = ()
    publish_date: str = ""

    @property
    def full_text(self) -> str:
        if self.title and self.text:
            return f"{self.title}. {self.text}"
        return self.title or self.text


def _default_resolver(host: str) -> list[str]:
    """Resolve a hostname to every IP address it points at."""
    infos = socket.getaddrinfo(host, None)
    addresses = []
    for info in infos:
        address = info[4][0]
        if address not in addresses:
            addresses.append(address)
    return addresses


def _is_blocked_address(address: str) -> bool:
    try:
        ip = ipaddress.ip_address(address)
    except ValueError:
        return False
    return (
        ip.is_private
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_multicast
        or ip.is_reserved
        or ip.is_unspecified
        or not ip.is_global
    )


def _addresses(host, resolver):
    try:
        ipaddress.ip_address(host)
        return [host]
    except ValueError:
        return [str(a) for a in resolver(host)]


def validate_url(
    url: str,
    *,
    allow_private: bool = False,
    resolver: Resolver | None = None,
) -> str:
    """Return the URL when it is safe to fetch, else raise ``UnsafeURLError``.

    ``resolver`` is injectable so tests never touch the network.
    """
    candidate = (url or "").strip()
    if not candidate:
        raise UnsafeURLError("No URL was given.")
    if "://" not in candidate:
        candidate = "https://" + candidate

    parsed = urlparse(candidate)
    if parsed.scheme not in {"http", "https"}:
        raise UnsafeURLError("Only http and https URLs are supported.")
    if not parsed.hostname:
        raise UnsafeURLError("The URL has no host name.")
    if parsed.username or parsed.password:
        raise UnsafeURLError("URLs with embedded credentials are rejected.")

    host = parsed.hostname.strip().lower().rstrip(".")
    if host == "localhost" and not allow_private:
        raise UnsafeURLError("Local addresses are not allowed.")

    if allow_private:
        return candidate

    try:
        addresses = _addresses(host, resolver or _default_resolver)
    except OSError as exc:
        raise UnsafeURLError(f"The host name could not be resolved: {exc}") from exc

    if not addresses:
        raise UnsafeURLError("The host name could not be resolved.")

    for address in addresses:
        if _is_blocked_address(address):
            raise UnsafeURLError("The URL points at a private or reserved address.")
    return candidate


MAX_RESPONSE_BYTES = 5_000_000
_REDIRECTS = {301, 302, 303, 307, 308}
_CHARSET_RE = re.compile(r"charset\s*=\s*['\"]?([^'\"\s;]+)", re.IGNORECASE)


def _resolve_validated(host, port, *, allow_private, resolver):
    addresses = _addresses(host, resolver)
    if not addresses:
        raise UnsafeURLError(f"could not resolve host: {host}")
    if not allow_private:
        for address in addresses:
            if _is_blocked_address(address):
                raise UnsafeURLError(f"URL resolves to a non-public address: {host}")
    return addresses[0]


def fetch_url_pinned(
    url,
    *,
    timeout=15,
    allow_private=False,
    resolver=None,
    transport=None,
    max_redirects=5,
    include_meta=False,
):
    """Fetch *url* connecting only to an IP validated in the same step.

    Every redirect hop is re-validated and re-pinned, closing the
    DNS-rebinding / redirect-to-private TOCTOU gap. ``transport`` is a
    test seam: callable(ip, port, use_tls, host, path, headers, timeout)
    returning (status, headers_dict_lowercase, body_bytes).
    """
    resolver = resolver or _default_resolver
    current = validate_url(url, allow_private=allow_private, resolver=resolver)
    for _ in range(max_redirects + 1):
        parsed = urlparse(current)
        host = parsed.hostname or ""
        port = parsed.port or (443 if parsed.scheme == "https" else 80)
        ip = _resolve_validated(host, port, allow_private=allow_private, resolver=resolver)
        path = parsed.path or "/"
        if parsed.query:
            path += "?" + parsed.query
        headers = {"Host": host, "User-Agent": USER_AGENT, "Accept": "text/html,application/xhtml+xml"}
        if transport is not None:
            status, resp_headers, body = transport(ip, port, parsed.scheme == "https", host, path, headers, timeout)
        else:
            status, resp_headers, body = _http_transport(ip, port, parsed.scheme == "https", host, path, headers, timeout)
        if status in _REDIRECTS:
            location = resp_headers.get("location")
            if not location:
                raise UnsafeURLError("redirect without a Location header")
            current = validate_url(urljoin(current, location), allow_private=allow_private, resolver=resolver)
            continue
        if status >= 400:
            raise UnsafeURLError(f"fetch failed with HTTP {status}")
        if len(body) > MAX_RESPONSE_BYTES:
            raise UnsafeURLError("response body too large")
        charset = "utf-8"
        ctype = resp_headers.get("content-type", "")
        match = _CHARSET_RE.search(ctype)
        if match:
            charset = match.group(1)
        try:
            text = body.decode(charset, errors="replace")
        except LookupError:
            text = body.decode("utf-8", errors="replace")
        if include_meta:
            return current, text, status, ctype
        return current, text
    raise UnsafeURLError("too many redirects")


def _http_transport(ip, port, use_tls, host, path, headers, timeout):
    import http.client
    import ssl

    parsed_ip = ipaddress.ip_address(ip)
    safe_ip = parsed_ip.compressed
    safe_port = int(port)
    if not (1 <= safe_port <= 65535):
        raise UnsafeURLError(f"Invalid port: {port}")
    safe_path = path if path.startswith("/") else "/" + path
    if "\r" in safe_path or "\n" in safe_path:
        raise UnsafeURLError("Invalid characters in request path")

    if use_tls:
        context = ssl.create_default_context()
        context.minimum_version = ssl.TLSVersion.TLSv1_2
        raw = socket.create_connection((safe_ip, safe_port), timeout=timeout)
        sock = context.wrap_socket(raw, server_hostname=host)
        conn = http.client.HTTPSConnection(host, safe_port, timeout=timeout, context=context)
        conn.sock = sock
    else:
        conn = http.client.HTTPConnection(safe_ip, safe_port, timeout=timeout)
    try:
        conn.request("GET", safe_path, headers=headers)
        response = conn.getresponse()
        body = response.read(MAX_RESPONSE_BYTES + 1)
        return response.status, {k.lower(): v for k, v in response.getheaders()}, body
    finally:
        conn.close()


def scrape_url(
    url: str,
    *,
    timeout: float = 10.0,
    allow_private: bool = False,
    resolver: Resolver | None = None,
) -> ArticleContent | None:
    """Download a page and return its readable text, or ``None`` on failure."""
    try:
        safe_url = validate_url(url, allow_private=allow_private, resolver=resolver)
    except UnsafeURLError as exc:
        logger.warning("Rejected URL %r: %s", url, exc)
        return None

    try:
        from newspaper import Article, Config
    except Exception as exc:  # noqa: BLE001 - optional dependency
        logger.error("newspaper3k is not installed, cannot scrape URLs: %s", exc)
        return None

    config = Config()
    config.browser_user_agent = USER_AGENT
    config.request_timeout = timeout
    config.fetch_images = False

    try:
        final_url, html = fetch_url_pinned(safe_url, timeout=timeout, allow_private=allow_private, resolver=resolver)
        article = Article(final_url, config=config)
        article.set_html(html)
        article.parse()
    except Exception as exc:  # noqa: BLE001 - network and parser errors are expected
        logger.warning("Could not scrape %s: %s", safe_url, exc)
        return None

    title = (article.title or "").strip()
    text = (article.text or "").strip()
    if not title and not text:
        logger.warning("Scraped page had no usable text: %s", safe_url)
        return None

    publish_date = ""
    if article.publish_date:
        publish_date = article.publish_date.strftime("%Y-%m-%d")

    return ArticleContent(
        url=safe_url,
        title=title,
        text=text,
        authors=tuple(article.authors or ()),
        publish_date=publish_date,
    )
