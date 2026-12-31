"""Offline coverage for fnd/scraper.py URL safety, charset handling and extraction."""

from __future__ import annotations

import builtins
import sys
import types
from datetime import datetime

import pytest

from fnd import scraper
from fnd.scraper import (
    MAX_RESPONSE_BYTES,
    ArticleContent,
    UnsafeURLError,
    fetch_url_pinned,
    scrape_url,
    validate_url,
)

PUBLIC = "93.184.216.34"


def fixed_resolver(address: str = PUBLIC):
    return lambda _host: [address]


def ok_transport(_ip, _port, _use_tls, _host, _path, _headers, _timeout):
    return 200, {"content-type": "text/html; charset=utf-8"}, b"<html>ok</html>"


@pytest.mark.parametrize("url", ["https://", "http:///path"])
def test_url_without_hostname_is_rejected(url):
    with pytest.raises(UnsafeURLError, match="no host name"):
        validate_url(url, resolver=fixed_resolver())


def test_trailing_dot_hostname_is_normalized_for_resolution():
    seen = []

    def resolver(host):
        seen.append(host)
        return [PUBLIC]

    assert (
        validate_url("https://Example.COM./story", resolver=resolver)
        == "https://Example.COM./story"
    )
    assert seen == ["example.com"]


def test_empty_resolver_result_is_rejected():
    with pytest.raises(UnsafeURLError, match="could not be resolved"):
        validate_url("https://example.com/", resolver=lambda _host: [])


def test_allow_private_skips_resolver():
    def broken(_host):
        raise AssertionError("resolver must not be called")

    assert validate_url("http://127.0.0.1:8000/story", allow_private=True, resolver=broken) == (
        "http://127.0.0.1:8000/story"
    )


@pytest.mark.parametrize(
    "address",
    ["224.0.0.1", "240.0.0.1", "0.0.0.0", "192.0.2.1", "::", "2001:db8::1"],
)
def test_reserved_multicast_and_unspecified_addresses_are_blocked(address):
    with pytest.raises(UnsafeURLError, match="private or reserved"):
        validate_url("https://news.example/", resolver=fixed_resolver(address))


def test_literal_public_ip_is_validated_without_resolver():
    def broken(_host):
        raise AssertionError("resolver must not be called")

    assert validate_url("https://1.1.1.1/story", resolver=broken) == "https://1.1.1.1/story"


def test_non_ip_resolver_answer_is_not_crashed_on():
    assert validate_url("https://example.com/", resolver=fixed_resolver("not-an-ip")) == (
        "https://example.com/"
    )


@pytest.mark.parametrize(
    "ctype,body,expected",
    [
        ('text/html; CHARSET="latin-1"', "café".encode("latin-1"), "café"),
        ("text/html; charset='utf-8'", "café".encode(), "café"),
        ("text/html; charset=no-such-charset", "café".encode(), "café"),
        ("text/html; charset=utf-8", b"bad \xff bytes", "bad \ufffd bytes"),
    ],
)
def test_charset_handling(ctype, body, expected):
    def transport(*args):
        return 200, {"content-type": ctype}, body

    _, text = fetch_url_pinned(
        "https://example.com/", resolver=fixed_resolver(), transport=transport
    )
    assert text == expected


def test_include_meta_returns_status_and_content_type():
    _, text, status, ctype = fetch_url_pinned(
        "https://example.com/a?b=1",
        include_meta=True,
        resolver=fixed_resolver(),
        transport=ok_transport,
    )
    assert status == 200 and ctype == "text/html; charset=utf-8" and "ok" in text


def test_query_string_is_forwarded_to_transport():
    seen = []

    def transport(_ip, _port, _use_tls, _host, path, _headers, _timeout):
        seen.append(path)
        return 200, {}, b"ok"

    fetch_url_pinned(
        "https://example.com/search?q=news", resolver=fixed_resolver(), transport=transport
    )
    assert seen == ["/search?q=news"]


def test_redirect_is_revalidated_and_repinned():
    seen = []

    def resolver(host):
        return [PUBLIC] if host == "example.com" else ["8.8.8.8"]

    def transport(ip, _port, _use_tls, _host, path, _headers, _timeout):
        seen.append((ip, path))
        if path == "/old":
            return 301, {"location": "https://cdn.example.net/new"}, b""
        return 200, {}, b"final"

    url, text = fetch_url_pinned("https://example.com/old", resolver=resolver, transport=transport)
    assert url == "https://cdn.example.net/new" and text == "final"
    assert seen == [(PUBLIC, "/old"), ("8.8.8.8", "/new")]


def test_redirect_without_location_is_rejected():
    def transport(*args):
        return 302, {}, b""

    with pytest.raises(UnsafeURLError, match="without a Location"):
        fetch_url_pinned("https://example.com/", resolver=fixed_resolver(), transport=transport)


def test_http_error_status_is_rejected():
    def transport(*args):
        return 404, {}, b""

    with pytest.raises(UnsafeURLError, match="HTTP 404"):
        fetch_url_pinned("https://example.com/", resolver=fixed_resolver(), transport=transport)


def test_oversized_response_is_rejected():
    def transport(*args):
        return 200, {}, b"x" * (MAX_RESPONSE_BYTES + 1)

    with pytest.raises(UnsafeURLError, match="too large"):
        fetch_url_pinned("https://example.com/", resolver=fixed_resolver(), transport=transport)


def test_too_many_redirects_is_rejected():
    def transport(*args):
        return 302, {"location": "/loop"}, b""

    with pytest.raises(UnsafeURLError, match="too many redirects"):
        fetch_url_pinned(
            "https://example.com/loop",
            resolver=fixed_resolver(),
            transport=transport,
            max_redirects=2,
        )


@pytest.mark.parametrize(
    "ip,port,path",
    [("not-an-ip", 443, "/"), (PUBLIC, 0, "/"), (PUBLIC, 443, "/bad\r\nHeader: x")],
)
def test_http_transport_validates_ip_port_and_path_without_connecting(ip, port, path):
    with pytest.raises((ValueError, UnsafeURLError)):
        scraper._http_transport(ip, port, True, "example.com", path, {}, 5)


def test_article_content_full_text():
    assert ArticleContent("u", "Title", "Body").full_text == "Title. Body"
    assert ArticleContent("u", "Title", "").full_text == "Title"
    assert ArticleContent("u", "", "Body").full_text == "Body"
    assert ArticleContent("u", "", "").full_text == ""


def test_scrape_url_rejects_unsafe_url_without_importing_newspaper():
    assert scrape_url("http://127.0.0.1/admin", resolver=fixed_resolver()) is None


def test_scrape_url_without_newspaper_returns_none(monkeypatch):
    real_import = builtins.__import__

    def no_newspaper(name, *args, **kwargs):
        if name.startswith("newspaper"):
            raise ImportError("no newspaper")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", no_newspaper)
    assert scrape_url("https://example.com/story", resolver=fixed_resolver()) is None


class _FakeArticle:
    def __init__(self, url, config=None):
        self.url = url
        self.config = config
        self.title = "Headline"
        self.text = "Article body."
        self.authors = ["Ada"]
        self.publish_date = datetime(2026, 1, 2, 3, 4)

    def set_html(self, html):
        self.html = html

    def parse(self):
        pass


def test_scrape_url_returns_article_content_using_fakes(monkeypatch):
    fake_pkg = types.ModuleType("newspaper")
    fake_pkg.Article = _FakeArticle
    fake_pkg.Config = lambda: types.SimpleNamespace()
    monkeypatch.setitem(sys.modules, "newspaper", fake_pkg)
    monkeypatch.setattr(
        scraper, "fetch_url_pinned", lambda *a, **k: ("https://example.com/story", "<html>")
    )

    result = scrape_url("https://example.com/story", resolver=fixed_resolver())
    assert isinstance(result, ArticleContent)
    assert result.title == "Headline" and result.text == "Article body."
    assert result.authors == ("Ada",) and result.publish_date == "2026-01-02"


def test_scrape_url_returns_none_when_page_has_no_text(monkeypatch):
    class EmptyArticle(_FakeArticle):
        def __init__(self, url, config=None):
            super().__init__(url, config)
            self.title = ""
            self.text = "  "

    fake_pkg = types.ModuleType("newspaper")
    fake_pkg.Article = EmptyArticle
    fake_pkg.Config = lambda: types.SimpleNamespace()
    monkeypatch.setitem(sys.modules, "newspaper", fake_pkg)
    monkeypatch.setattr(
        scraper, "fetch_url_pinned", lambda *a, **k: ("https://example.com/", "<html>")
    )

    assert scrape_url("https://example.com/", resolver=fixed_resolver()) is None


def test_scrape_url_returns_none_when_fetch_fails(monkeypatch):
    def fail(*a, **k):
        raise UnsafeURLError("fetch failed")

    monkeypatch.setattr(scraper, "fetch_url_pinned", fail)
    fake_pkg = types.ModuleType("newspaper")
    fake_pkg.Article = _FakeArticle
    fake_pkg.Config = lambda: types.SimpleNamespace()
    monkeypatch.setitem(sys.modules, "newspaper", fake_pkg)

    assert scrape_url("https://example.com/", resolver=fixed_resolver()) is None


def test_scrape_url_handles_article_without_publish_date(monkeypatch):
    class NoDateArticle(_FakeArticle):
        def __init__(self, url, config=None):
            super().__init__(url, config)
            self.publish_date = None

    fake_pkg = types.ModuleType("newspaper")
    fake_pkg.Article = NoDateArticle
    fake_pkg.Config = lambda: types.SimpleNamespace()
    monkeypatch.setitem(sys.modules, "newspaper", fake_pkg)
    monkeypatch.setattr(
        scraper, "fetch_url_pinned", lambda *a, **k: ("https://example.com/", "<html>")
    )

    result = scrape_url("https://example.com/", resolver=fixed_resolver())
    assert result is not None and result.publish_date == ""
