from __future__ import annotations

import hashlib
import io
import json
import sys
import threading
import types
from datetime import datetime

import pytest
import requests

from fnd import factcheck_index, provenance, reputation
from fnd.config import Settings


def _png(size=(4, 4), mode="RGB", color=(10, 20, 30)):
    from PIL import Image

    buffer = io.BytesIO()
    Image.new(mode, size, color).save(buffer, format="PNG")
    return buffer.getvalue()


def _pattern_png(left: int, right: int) -> bytes:
    from PIL import Image

    image = Image.new("L", (8, 8))
    for x in range(8):
        for y in range(8):
            image.putpixel((x, y), left if x < 4 else right)
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def _png_with_metadata() -> bytes:
    from PIL import Image, PngImagePlugin

    buffer = io.BytesIO()
    image = Image.new("RGB", (4, 4), (10, 20, 30))
    info = PngImagePlugin.PngInfo()
    info.add_text("Author", "Test")
    exif = Image.Exif()
    exif[0x010F] = "TestMake"
    image.save(buffer, format="PNG", pnginfo=info, exif=exif)
    return buffer.getvalue()


def _quiet_dns(monkeypatch):
    monkeypatch.setattr(
        provenance.socket,
        "getaddrinfo",
        lambda *args, **kwargs: [(0, 0, 0, "", ("1.1.1.1", 0))],
    )


def _response(payload=None, status_code=200):
    class FakeResponse:
        def __init__(self):
            self.status_code = status_code

        def json(self):
            return payload if payload is not None else {}

        def raise_for_status(self):
            if self.status_code >= 400:
                raise requests.HTTPError(f"HTTP {self.status_code}")

    return FakeResponse()


def test_open_bounded_image_checks_dimensions_pixels_and_bombs(monkeypatch):
    data = _png()
    image = provenance.open_bounded_image(io.BytesIO(data))
    assert image.size == (4, 4)
    image.close()

    with pytest.raises(ValueError, match="dimension"):
        provenance.open_bounded_image(io.BytesIO(data), max_dimension=2)
    with pytest.raises(ValueError, match="pixel"):
        provenance.open_bounded_image(io.BytesIO(data), max_pixels=4)

    class DecompressionBombError(Exception):
        pass

    def bomb(_source):
        raise DecompressionBombError("too large")

    monkeypatch.setattr("PIL.Image.open", bomb)
    with pytest.raises(ValueError, match="pixel limit"):
        provenance.open_bounded_image(io.BytesIO(data))


def test_open_bounded_image_reraises_unexpected_errors(monkeypatch):
    def broken(_source):
        raise RuntimeError("decoder blew up")

    monkeypatch.setattr("PIL.Image.open", broken)
    with pytest.raises(RuntimeError, match="decoder blew up"):
        provenance.open_bounded_image(io.BytesIO(b"x"))


def test_sha256_file_matches_bytes(tmp_path):
    path = tmp_path / "payload.bin"
    path.write_bytes(b"hello provenance" * 1000)
    assert provenance.sha256_file(str(path)) == hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def test_perceptual_hash_valid_distinct_and_oversized(tmp_path):
    left_dark = _pattern_png(0, 255)
    left_light = _pattern_png(255, 0)
    first = provenance.perceptual_hash(left_dark)
    second = provenance.perceptual_hash(left_light)
    assert first is not None and second is not None
    assert len(first) == 16
    assert int(first, 16) >= 0
    assert first != second
    assert provenance.perceptual_hash(path=tmp_path / "none.png") is None

    path = tmp_path / "pattern.png"
    path.write_bytes(left_dark)
    assert provenance.perceptual_hash(path=path) == first
    assert provenance.perceptual_hash(left_dark, max_pixels=4) is None
    assert provenance.perceptual_hash(b"not-an-image") is None


def test_safe_value_bounds_bytes_lists_dicts_and_objects():
    assert provenance._safe_value("ok") == "ok"
    assert provenance._safe_value(None) is None
    assert provenance._safe_value(3) == 3
    assert provenance._safe_value(True) is True
    assert provenance._safe_value(b"hi") == "hi"
    assert provenance._safe_value(b"\xff") == "\ufffd"
    assert provenance._safe_value(b"x" * 300) == "<300 bytes>"
    assert provenance._safe_value(list(range(30))) == list(range(20))
    assert provenance._safe_value((1, 2)) == [1, 2]
    assert len(provenance._safe_value({str(i): i for i in range(50)})) == 40

    class Custom:
        def __str__(self):
            return "custom"

    assert provenance._safe_value(Custom()) == "custom"


def test_extract_metadata_reads_png_fields_and_limits(monkeypatch):
    data = _png_with_metadata()
    meta = provenance.extract_metadata(data, "pic.png", "image/png")
    assert meta["filename"] == "pic.png"
    assert meta["size_bytes"] == len(data)
    assert meta["extension"] == ".png"
    image = meta["image"]
    assert image["format"] == "PNG"
    assert image["width"] == 4
    assert image["height"] == 4
    assert image["mode"] == "RGB"
    assert image["info"]["Author"] == "Test"
    assert image["exif"]["Make"] == "TestMake"

    limited = provenance.extract_metadata(data, "pic.png", max_dimension=2)
    assert "pixel limit or dimension limit" in limited["image"]["error"]

    monkeypatch.setattr(provenance.shutil, "which", lambda _name: None)
    plain = provenance.extract_metadata(b"not-an-image", "pic.png")
    assert "image" not in plain
    assert "av" not in plain


def test_extract_metadata_falls_back_to_ffprobe(monkeypatch):
    calls = []

    def fake_ffprobe(data, filename=""):
        calls.append((data, filename))
        return {"format_name": "mp3", "streams": []}

    monkeypatch.setattr(provenance.shutil, "which", lambda _name: "/usr/bin/ffprobe")
    monkeypatch.setattr(provenance, "_ffprobe_metadata", fake_ffprobe)
    meta = provenance.extract_metadata(b"audio-bytes", "voice.mp3")
    assert meta["av"] == {"format_name": "mp3", "streams": []}
    assert calls == [(b"audio-bytes", "voice.mp3")]


def test_ffprobe_metadata_parses_json_and_handles_failures(monkeypatch):
    payload = {
        "streams": [
            {
                "codec_type": "audio",
                "codec_name": "mp3",
                "sample_rate": "44100",
                "channels": 2,
            }
        ],
        "format": {
            "format_name": "mp3",
            "duration": "12.5",
            "bit_rate": "128000",
            "tags": {"artist": "Someone", "long": "x" * 300},
        },
    }
    seen = []

    class Completed:
        returncode = 0
        stdout = json.dumps(payload)
        stderr = ""

    def fake_run(command, **kwargs):
        seen.append((command, kwargs))
        return Completed()

    monkeypatch.setattr(provenance.subprocess, "run", fake_run)
    result = provenance._ffprobe_metadata(b"media")
    assert result["format_name"] == "mp3"
    assert result["duration"] == "12.5"
    assert result["tags"]["artist"] == "Someone"
    assert result["tags"]["long"] == "x" * 300
    assert result["streams"][0]["codec_name"] == "mp3"
    assert seen[0][0][0] == "ffprobe"
    assert seen[0][1]["timeout"] == 8

    class Failed:
        returncode = 1
        stdout = ""
        stderr = ""

    monkeypatch.setattr(provenance.subprocess, "run", lambda *a, **k: Failed())
    assert provenance._ffprobe_metadata(b"media") == {}

    def explode(*args, **kwargs):
        raise OSError("no ffprobe")

    monkeypatch.setattr(provenance.subprocess, "run", explode)
    assert provenance._ffprobe_metadata(b"media") == {}


def test_parse_c2pa_manifest_extracts_actions_and_metadata():
    store = {
        "active_manifest": "urn:x",
        "manifests": {
            "urn:x": {
                "claim_generator": "gen/1",
                "assertions": [
                    "not-a-dict",
                    {
                        "label": "c2pa.actions.v2",
                        "data": {
                            "actions": [
                                {
                                    "action": "c2pa.created",
                                    "digitalSourceType": "trainedAlgorithmicMedia",
                                    "softwareAgent": {"name": "tool"},
                                    "when": "2026-01-01",
                                },
                                {"action": "c2pa.edited"},
                            ]
                        },
                    },
                    {
                        "label": "c2pa.training-mining",
                        "data": {"entries": [{"use": "train"}]},
                    },
                ],
                "signature_info": {"issuer": "Example CA", "common_name": "signer"},
                "validation_status": [{"code": "ok"}],
            }
        },
    }
    parsed = provenance._parse_c2pa_manifest(json.dumps(store).encode())
    assert parsed["found"] is True
    assert parsed["active_manifest"] == "urn:x"
    assert parsed["claim_generator"] == "gen/1"
    assert parsed["signer"] == "Example CA"
    assert parsed["signature_info"] == {
        "issuer": "Example CA",
        "common_name": "signer",
    }
    assert parsed["validation_status"] == [{"code": "ok"}]
    assert parsed["actions"][0]["action"] == "c2pa.created"
    assert parsed["actions"][0]["softwareAgent"] == {"name": "tool"}
    assert parsed["actions"][1]["action"] == "c2pa.edited"
    assert parsed["digital_source_type"] == "trainedAlgorithmicMedia"
    assert parsed["training_mining"] == {"entries": [{"use": "train"}]}


def test_parse_c2pa_manifest_fallbacks_and_errors():
    store = {
        "manifests": {
            "m": {
                "assertions": {
                    "a": {
                        "label": "c2pa.actions",
                        "value": {"action": {"action": "c2pa.created"}},
                    }
                },
                "signatureInfo": {"common_name": "Single"},
            }
        }
    }
    parsed = provenance._parse_c2pa_manifest(store)
    assert parsed["found"] is True
    assert parsed["active_manifest"] == "m"
    assert parsed["signer"] == "Single"
    assert parsed["actions"][0]["action"] == "c2pa.created"
    assert parsed["digital_source_type"] is None

    assert provenance._parse_c2pa_manifest("{not json") == {
        "found": False,
        "error": "manifest store was not JSON",
    }
    assert provenance._parse_c2pa_manifest(123) == {
        "found": False,
        "error": "unexpected manifest store type",
    }
    assert provenance._parse_c2pa_manifest({}) == {"found": False}
    assert provenance._parse_c2pa_manifest({"manifests": {"m": "bad"}}) == {
        "found": False
    }


def _install_c2pa(monkeypatch, module):
    monkeypatch.setitem(sys.modules, "c2pa", module)


def test_inspect_c2pa_without_module(monkeypatch):
    monkeypatch.setitem(sys.modules, "c2pa", None)
    result = provenance.inspect_c2pa(b"data")
    assert result == {
        "available": False,
        "checked": False,
        "found": False,
        "reason": "c2pa-python not installed",
    }


def test_inspect_c2pa_reader_store_and_temp_cleanup(monkeypatch):
    store = {
        "active_manifest": "m",
        "manifests": {"m": {"claim_generator": "gen"}},
    }
    targets = []
    module = types.ModuleType("c2pa")

    class Reader:
        def __init__(self, target):
            targets.append(target)
            self.target = target

        def json(self):
            return json.dumps(store)

    module.Reader = Reader
    _install_c2pa(monkeypatch, module)
    result = provenance.inspect_c2pa(b"credential-bytes")
    assert result["available"] is True
    assert result["checked"] is True
    assert result["found"] is True
    assert result["claim_generator"] == "gen"
    assert result["manifest_store"] == store
    assert result["reason"] == ""
    assert targets and not __import__("pathlib").Path(targets[0]).exists()

    target = "/tmp/existing.c2pa"
    result = provenance.inspect_c2pa(path=target)
    assert targets[-1] == target


def test_inspect_c2pa_falls_back_to_module_helpers(monkeypatch):
    store = {"manifests": {"m": {"claim_generator": "fallback"}}}

    for helper_name in ("read_file", "read"):
        module = types.ModuleType("c2pa")

        class Broken:
            def __init__(self, target):
                raise RuntimeError("reader failed")

        def helper(_target, _store=store):
            return _store

        module.Reader = Broken
        setattr(module, helper_name, helper)
        _install_c2pa(monkeypatch, module)
        result = provenance.inspect_c2pa(b"data", path="/tmp/x")
        assert result["found"] is True
        assert result["claim_generator"] == "fallback"

    module = types.ModuleType("c2pa")

    class StillBroken:
        def __init__(self, target):
            raise RuntimeError("reader failed")

    module.Reader = StillBroken

    def read_fails(_target):
        raise RuntimeError("helper failed")

    module.read_file = read_fails
    _install_c2pa(monkeypatch, module)
    result = provenance.inspect_c2pa(b"data", path="/tmp/x")
    assert result["checked"] is True
    assert result["reason"] == "C2PA read failed"


def test_inspect_c2pa_none_bad_store_and_outer_failure(monkeypatch):
    module = types.ModuleType("c2pa")
    module.manifest_store = None
    module.get_manifest_store = None
    _install_c2pa(monkeypatch, module)
    result = provenance.inspect_c2pa(path="/tmp/none")
    assert result["checked"] is True
    assert result["reason"] == "No C2PA manifest store returned"

    module = types.ModuleType("c2pa")
    module.read_file = lambda _target: "{bad json"
    _install_c2pa(monkeypatch, module)
    result = provenance.inspect_c2pa(path="/tmp/bad")
    assert result["found"] is False
    assert result["reason"] == "No C2PA manifest found"
    assert result["error"] == "manifest store was not JSON"

    module = types.ModuleType("c2pa")
    module.manifest_store = {"manifests": {"m": {"claim_generator": "ok"}}}
    _install_c2pa(monkeypatch, module)

    def fail_temp(*args, **kwargs):
        raise RuntimeError("no temp files")

    monkeypatch.setattr(provenance.tempfile, "NamedTemporaryFile", fail_temp)
    result = provenance.inspect_c2pa(b"data")
    assert result["available"] is True
    assert result["reason"] == "C2PA inspection failed"


def test_inspect_c2pa_suppresses_cleanup_errors(monkeypatch):
    import os

    module = types.ModuleType("c2pa")

    class Reader:
        def __init__(self, _target):
            self.manifest_store = {"manifests": {"m": {"claim_generator": "ok"}}}

    module.Reader = Reader
    _install_c2pa(monkeypatch, module)

    fd, temp_path = __import__("tempfile").mkstemp()
    os.close(fd)

    class FakeNamedTemporaryFile:
        def __init__(self, delete=False, suffix=".bin"):
            self.name = temp_path

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def write(self, _data):
            return 0

    real_unlink = os.unlink

    def fail_unlink(path):
        if path == temp_path:
            raise OSError("busy")
        return real_unlink(path)

    monkeypatch.setattr(provenance.tempfile, "NamedTemporaryFile", FakeNamedTemporaryFile)
    monkeypatch.setattr(provenance.os, "unlink", fail_unlink)
    try:
        result = provenance.inspect_c2pa(b"data")
        assert result["found"] is True
        assert result["claim_generator"] == "ok"
    finally:
        real_unlink(temp_path)


def test_whois_lookup_success_error_and_timeout(monkeypatch):
    module = types.ModuleType("whois")
    module.whois = lambda host: {"host": host, "registrar": "Reg"}
    monkeypatch.setitem(sys.modules, "whois", module)
    assert provenance._whois_lookup("example.org", timeout=1.0) == (
        {"host": "example.org", "registrar": "Reg"},
        "",
    )

    def fail(_host):
        raise RuntimeError("rate limited")

    module.whois = fail
    assert provenance._whois_lookup("example.org", timeout=1.0) == (None, "")

    release = threading.Event()

    def slow(_host):
        release.wait(5)
        return {"registrar": "late"}

    module.whois = slow
    try:
        assert provenance._whois_lookup("example.org", timeout=0.01) == (
            None,
            "WHOIS lookup timed out",
        )
    finally:
        release.set()


def test_domain_info_no_host_and_dns_paths(monkeypatch):
    assert provenance.domain_info("") == {
        "url": "",
        "host": "",
        "scheme": "",
        "error": "no host",
    }

    entries = [(0, 0, 0, "", ("1.1.1.1", 0)), (0, 0, 0, "", ("1.1.1.1", 0))]
    entries += [(0, 0, 0, "", (f"10.0.0.{i}", 0)) for i in range(12)]
    monkeypatch.setattr(provenance.socket, "getaddrinfo", lambda *a, **k: entries)
    info = provenance.domain_info("http://example.org/story", include_registration=False)
    assert info["addresses"][0] == "1.1.1.1"
    assert len(info["addresses"]) == 8

    def dns_fails(*args, **kwargs):
        raise OSError("offline dns")

    monkeypatch.setattr(provenance.socket, "getaddrinfo", dns_fails)
    info = provenance.domain_info("https://example.org", include_registration=False)
    assert info["dns_error"] == "DNS lookup failed"
    assert "tls_error" in info


def test_domain_info_tls_certificate_details(monkeypatch):
    _quiet_dns(monkeypatch)
    contexts = []

    class SocketContext:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    class Tls:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def getpeercert(self):
            return {
                "notBefore": "Jan  1 00:00:00 2026 GMT",
                "notAfter": "Jan  1 00:00:00 2099 GMT",
                "issuer": (
                    ("commonName", "Example CA"),
                    ("organizationName", "Example Org"),
                ),
                "subject": (("commonName", "example.org"),),
            }

    class Context:
        minimum_version = None

        def wrap_socket(self, sock, server_hostname=None):
            self.server_hostname = server_hostname
            return Tls()

    def make_context():
        context = Context()
        contexts.append(context)
        return context

    monkeypatch.setattr(
        provenance.socket, "create_connection", lambda *a, **k: SocketContext()
    )
    monkeypatch.setattr(provenance.ssl, "create_default_context", make_context)
    info = provenance.domain_info("https://example.org", include_registration=False)
    assert info["tls"]["issuer"] == "Example CA"
    assert info["tls"]["subject"] == "example.org"
    assert info["tls"]["not_before"] == "Jan  1 00:00:00 2026 GMT"
    assert info["tls"]["days_remaining"] > 0
    assert contexts[0].minimum_version == provenance.ssl.TLSVersion.TLSv1_2
    assert contexts[0].server_hostname == "example.org"

    def bad_time(_value):
        raise ValueError("bad cert time")

    monkeypatch.setattr(provenance.ssl, "cert_time_to_seconds", bad_time)
    info = provenance.domain_info("https://example.org", include_registration=False)
    assert "days_remaining" not in info["tls"]


def test_domain_info_rdap_variants(monkeypatch):
    _quiet_dns(monkeypatch)
    monkeypatch.setattr(provenance, "_whois_lookup", lambda host, timeout: (None, ""))

    monkeypatch.setattr("requests.get", lambda *a, **k: _response({}, status_code=404))
    info = provenance.domain_info("http://example.org")
    assert info["rdap"] == {"error": "HTTP 404"}
    assert info["whois"] is None

    payload = {
        "events": [{"eventAction": "registration", "eventDate": "2020-01-02T03:04:05"}],
        "entities": [
            "junk",
            {"roles": ["other"], "vcardArray": ["vcard", [["fn", {}, "text", "Nope"]]]},
            {
                "roles": ["registrar"],
                "vcardArray": ["vcard", [["bad"], ["fn", {}, "text", "Reg"]]],
            },
        ],
    }
    monkeypatch.setattr("requests.get", lambda *a, **k: _response(payload))
    info = provenance.domain_info("http://example.org")
    assert info["rdap"]["creation_date"] == "2020-01-02T03:04:05"
    assert info["rdap"]["registrar"] == "Reg"
    assert info["rdap"]["age_days"] > 1000

    payload["events"] = [{"eventAction": "registration", "eventDate": "not-a-date"}]
    monkeypatch.setattr("requests.get", lambda *a, **k: _response(payload))
    info = provenance.domain_info("http://example.org")
    assert info["rdap"]["creation_date"] == "not-a-date"
    assert "age_days" not in info["rdap"]

    def rdap_fails(*args, **kwargs):
        raise RuntimeError("rdap down")

    monkeypatch.setattr("requests.get", rdap_fails)
    info = provenance.domain_info("http://example.org")
    assert info["rdap"] == {"error": "RDAP lookup failed"}


def test_domain_info_whois_record_shapes(monkeypatch):
    _quiet_dns(monkeypatch)
    monkeypatch.setattr("requests.get", lambda *a, **k: _response({}, status_code=404))

    class WeirdRecord:
        pass

    monkeypatch.setattr(
        provenance, "_whois_lookup", lambda host, timeout: (WeirdRecord(), "")
    )
    info = provenance.domain_info("http://example.org")
    assert info["whois"] == {"creation_date": "", "registrar": ""}

    record = {
        "creation_date": [datetime(2020, 1, 2)],
        "registrar": "Example Registrar",
    }
    monkeypatch.setattr(
        provenance, "_whois_lookup", lambda host, timeout: (record, "")
    )
    info = provenance.domain_info("http://example.org")
    assert info["whois"]["creation_date"].startswith("2020-01-02")
    assert info["whois"]["registrar"] == "Example Registrar"
    assert info["whois"]["age_days"] > 1000

    monkeypatch.setattr(
        provenance,
        "_whois_lookup",
        lambda host, timeout: ({"creation_date": [], "registrar": None}, ""),
    )
    info = provenance.domain_info("http://example.org")
    assert info["whois"] == {"creation_date": "", "registrar": ""}

    monkeypatch.setattr(
        provenance,
        "_whois_lookup",
        lambda host, timeout: ({"creation_date": "not-a-date", "registrar": "R"}, ""),
    )
    info = provenance.domain_info("http://example.org")
    assert info["whois"]["creation_date"] == "not-a-date"
    assert "age_days" not in info["whois"]

    monkeypatch.setattr(
        provenance,
        "_whois_lookup",
        lambda host, timeout: (None, "WHOIS lookup timed out"),
    )
    info = provenance.domain_info("http://example.org")
    assert info["whois"] is None
    assert info["whois_error"] == "WHOIS lookup timed out"


def test_host_and_domain_matching():
    assert provenance._host("not-a-url") == ""
    assert provenance._host("https://www.Example.com:8443/story") == "example.com"
    assert provenance._matches_domain("snopes.com", ("snopes.com",)) is True
    assert provenance._matches_domain("sub.snopes.com", ("snopes.com",)) is True
    assert provenance._matches_domain("notsnopes.com", ("snopes.com",)) is False


def test_fact_check_osint_handles_missing_package_errors_and_ratings(monkeypatch):
    monkeypatch.setitem(sys.modules, "ddgs", None)
    result = provenance._fact_check_osint("claim")
    assert result["note"] == "ddgs is not installed"
    assert result["results"] == []

    module = types.ModuleType("ddgs")

    class BrokenDDGS:
        def text(self, *_args, **_kwargs):
            raise RuntimeError("search down")

    module.DDGS = BrokenDDGS
    monkeypatch.setitem(sys.modules, "ddgs", module)
    result = provenance._fact_check_osint("claim")
    assert result["error"] == "Keyless fact-check search failed"

    items = [
        {"href": "", "title": "False", "body": "missing URL"},
        {"url": "https://example.com/blog", "title": "Nothing", "body": "false"},
        {
            "href": "https://www.politifact.com/p/false-claim",
            "title": "PolitiFact",
            "body": "Mostly   false rating",
        },
        {
            "href": "https://www.snopes.com/check",
            "title": "Snopes",
            "body": "No clear rating here",
        },
    ]

    seen = []

    class DDGS:
        def text(self, query, max_results=8):
            seen.append((query, max_results))
            return items

    module.DDGS = DDGS
    result = provenance._fact_check_osint("claim", limit=1)
    assert seen == [("claim fact check", 8)]
    assert len(result["results"]) == 1
    first = result["results"][0]
    assert first["publisher"] == "politifact.com"
    assert first["rating"].lower() == "mostly false"
    assert first["review_url"].startswith("https://www.politifact.com/")
    assert first["text"] == "claim"

    result = provenance._fact_check_osint(
        "claim", ("snopes.com", "politifact.com"), limit=5
    )
    assert [item["publisher"] for item in result["results"]] == [
        "politifact.com",
        "snopes.com",
    ]
    assert result["results"][1]["rating"] == ""
    assert seen == [("claim fact check", 8), ("claim fact check", 10)]

    class EmptyDDGS:
        def text(self, *_args, **_kwargs):
            return None

    module.DDGS = EmptyDDGS
    assert provenance._fact_check_osint("claim")["results"] == []


def test_fact_check_osint_retries_one_transient_search_failure(monkeypatch):
    module = types.ModuleType("ddgs")
    attempts = {"n": 0}

    class FlakyDDGS:
        def text(self, _query, max_results=8):
            attempts["n"] += 1
            if attempts["n"] == 1:
                raise RuntimeError("temporary search error")
            return [
                {
                    "href": "https://www.snopes.com/fact-check/claim",
                    "title": "Snopes",
                    "body": "This claim is false.",
                }
            ]

    module.DDGS = FlakyDDGS
    monkeypatch.setitem(sys.modules, "ddgs", module)
    monkeypatch.setattr(provenance.time, "sleep", lambda _s: None)
    result = provenance._fact_check_osint("claim")
    assert attempts["n"] == 2
    assert result["results"] and result["results"][0]["rating"].lower() == "false"


def test_fact_check_lookup_empty_local_index_and_api_key(monkeypatch):
    assert provenance.fact_check_lookup("   ") == {
        "enabled": True,
        "results": [],
        "note": "empty query",
    }

    calls = []

    def fake_search(query, path, limit=5):
        calls.append((query, path, limit))
        return [{"text": "local", "rating": "False"}]

    monkeypatch.setattr(factcheck_index, "search", fake_search)
    result = provenance.fact_check_lookup(
        "  local claim ", index_path="/tmp/fc.db", limit=3
    )
    assert result["source"] == "claimreview_local_index"
    assert result["results"] == [{"text": "local", "rating": "False"}]
    assert calls == [("local claim", "/tmp/fc.db", 3)]

    payload = {
        "claims": [
            {
                "text": "Claim one",
                "claimant": "Someone",
                "claimReview": [
                    {
                        "textualRating": "False",
                        "publisher": {"name": "Snopes"},
                        "url": "https://snopes.com/check",
                        "reviewDate": "2026-01-01",
                        "languageCode": "en",
                    }
                ],
            }
        ]
    }
    seen = []

    def fake_get(url, params=None, timeout=None):
        seen.append((url, params, timeout))
        return _response(payload)

    monkeypatch.setattr("requests.get", fake_get)
    result = provenance.fact_check_lookup(
        "claim one", "api-key", timeout=1.5, limit=2
    )
    assert result == {
        "enabled": True,
        "source": "google_fact_check_api",
        "results": [
            {
                "text": "Claim one",
                "claimant": "Someone",
                "rating": "False",
                "publisher": "Snopes",
                "review_url": "https://snopes.com/check",
                "review_date": "2026-01-01",
                "language": "en",
            }
        ],
    }
    assert seen == [
        (
            "https://factchecktools.googleapis.com/v1alpha1/claims:search",
            {"query": "claim one", "key": "api-key", "pageSize": 2},
            1.5,
        )
    ]

    def api_fails(*args, **kwargs):
        raise RuntimeError("api down")

    monkeypatch.setattr("requests.get", api_fails)
    result = provenance.fact_check_lookup("claim one", "api-key")
    assert result["source"] == "google_fact_check_api"
    assert result["results"] == []
    assert result["error"] == "Fact Check Tools API request failed"


def test_fact_check_lookup_does_not_cache_errors(monkeypatch):
    class Cache:
        def __init__(self):
            self.data = {}
            self.sets = []

        def get(self, key):
            return self.data.get(key)

        def set(self, key, value):
            self.sets.append(key)
            self.data[key] = value

    calls = []

    def failing_osint(query, domains, *, limit=5):
        calls.append(query)
        return {"enabled": True, "results": [], "error": "boom"}

    monkeypatch.setattr(provenance, "_fact_check_osint", failing_osint)
    cache = Cache()
    first = provenance.fact_check_lookup("claim", cache=cache)
    second = provenance.fact_check_lookup("claim", cache=cache)
    assert first["error"] == second["error"] == "boom"
    assert len(calls) == 2
    assert cache.sets == []

    def good_osint(query, domains, *, limit=5):
        calls.append(query)
        return {"enabled": True, "results": [{"text": "ok"}]}

    monkeypatch.setattr(provenance, "_fact_check_osint", good_osint)
    third = provenance.fact_check_lookup("claim", cache=cache)
    fourth = provenance.fact_check_lookup("claim", cache=cache)
    assert third == fourth
    assert len(calls) == 3
    assert len(cache.sets) == 1


def test_wayback_lookup_empty_success_and_failure(monkeypatch):
    assert provenance.wayback_lookup("  ") == {"available": False, "note": "no URL"}

    payload = {
        "archived_snapshots": {
            "closest": {
                "available": True,
                "url": "https://web.archive.org/web/20260101000000/https://example.org",
                "timestamp": "20260101000000",
                "status": "200",
            }
        }
    }
    seen = []

    def fake_get(url, params=None, timeout=None):
        seen.append((url, params, timeout))
        return _response(payload)

    monkeypatch.setattr("requests.get", fake_get)
    result = provenance.wayback_lookup("https://example.org", timeout=2.0)
    assert result == {
        "available": True,
        "url": payload["archived_snapshots"]["closest"]["url"],
        "timestamp": "20260101000000",
        "status": "200",
        "source": "Internet Archive Wayback Machine",
    }
    assert seen == [
        (
            "https://archive.org/wayback/available",
            {"url": "https://example.org"},
            2.0,
        )
    ]

    monkeypatch.setattr("requests.get", lambda *a, **k: _response({}))
    missing = provenance.wayback_lookup("https://example.org")
    assert missing["available"] is False
    assert missing["url"] == ""

    def wayback_fails(*args, **kwargs):
        raise RuntimeError("archive down")

    monkeypatch.setattr("requests.get", wayback_fails)
    assert provenance.wayback_lookup("https://example.org") == {
        "available": False,
        "error": "Wayback lookup failed",
    }


def test_reference_lookup_helpers_parse_payloads(monkeypatch):
    openalex_payload = {
        "results": [
            {
                "display_name": "Paper One",
                "doi": "https://doi.org/10.1/one",
                "publication_year": 2024,
            },
            {"display_name": "Paper Two", "id": "https://openalex.org/W1"},
        ]
    }
    seen = []

    def fake_get(url, params=None, timeout=None):
        seen.append((url, params, timeout))
        return _response(openalex_payload)

    monkeypatch.setattr("requests.get", fake_get)
    results = provenance._openalex_lookup("rain clouds", timeout=1.25)
    assert results == [
        {
            "title": "Paper One",
            "url": "https://doi.org/10.1/one",
            "year": 2024,
            "source": "OpenAlex",
        },
        {
            "title": "Paper Two",
            "url": "https://openalex.org/W1",
            "year": None,
            "source": "OpenAlex",
        },
    ]
    assert seen == [
        (
            "https://api.openalex.org/works",
            {"search": "rain clouds", "per-page": 3},
            1.25,
        )
    ]

    crossref_payload = {
        "message": {
            "items": [
                {
                    "title": ["Paper A"],
                    "URL": "https://doi.org/a",
                    "issued": {"date-parts": [[2025]]},
                },
                {"title": "Paper B", "URL": "https://doi.org/b"},
                {"title": [], "URL": "https://doi.org/c"},
                {"title": ["Paper D"], "URL": "https://doi.org/d"},
            ]
        }
    }
    monkeypatch.setattr(
        "requests.get", lambda *a, **k: _response(crossref_payload)
    )
    results = provenance._crossref_lookup("rain")
    assert len(results) == 3
    assert results[0] == {
        "title": "Paper A",
        "url": "https://doi.org/a",
        "year": 2025,
        "source": "Crossref",
    }
    assert results[1]["title"] == "Paper B"
    assert results[1]["year"] is None
    assert results[2]["title"] == ""

    wiki_payload = {
        "query": {
            "search": [
                {
                    "title": "Cloud",
                    "snippet": "  A   cloud\n is  water ",
                }
            ]
        }
    }
    monkeypatch.setattr("requests.get", lambda *a, **k: _response(wiki_payload))
    results = provenance._wikipedia_lookup("cloud")
    assert results == [
        {
            "title": "Cloud",
            "description": "A cloud is water",
            "url": "https://en.wikipedia.org/wiki/Cloud",
            "source": "Wikipedia",
        }
    ]

    gdelt_payload = {
        "articles": [
            {
                "title": "Story",
                "url": "https://news.example/story",
                "domain": "news.example",
                "seendate": "20260101T000000Z",
            },
            {"title": "No Domain", "url": "https://other.example"},
        ]
    }
    monkeypatch.setattr("requests.get", lambda *a, **k: _response(gdelt_payload))
    results = provenance._gdelt_lookup("rain")
    assert results[0]["source"] == "news.example"
    assert results[1]["source"] == "GDELT"
    assert results[1]["date"] == ""

    class BadJson:
        def raise_for_status(self):
            return None

        def json(self):
            raise ValueError("not json")

    monkeypatch.setattr("requests.get", lambda *a, **k: BadJson())
    assert provenance._gdelt_lookup("rain") == []

    wikidata_payload = {
        "search": [
            {
                "label": "Rain",
                "description": "liquid water droplets",
                "concepturi": "https://www.wikidata.org/entity/Q7924",
            },
            {"id": "Q1", "description": "fallback"},
        ]
    }
    monkeypatch.setattr("requests.get", lambda *a, **k: _response(wikidata_payload))
    results = provenance._wikidata_lookup("rain")
    assert results == [
        {
            "title": "Rain",
            "description": "liquid water droplets",
            "url": "https://www.wikidata.org/entity/Q7924",
            "source": "Wikidata",
        },
        {
            "title": "Q1",
            "description": "fallback",
            "url": "",
            "source": "Wikidata",
        },
    ]


def test_fact_checks_from_web_evidence_filters_and_maps_stances():
    evidence = [
        "not-a-dict",
        {"source_kind": "news", "url": "https://news.example", "stance": "supports"},
        {"source_kind": "fact_checker", "url": "", "stance": "supports"},
        {
            "source_kind": "fact_checker",
            "url": "https://snopes.com/a",
            "stance": "contradicts",
            "claim": "claim one",
            "source": "Snopes",
            "snippet": "s" * 400,
        },
        {
            "source_kind": "fact_checker",
            "url": "https://snopes.com/a",
            "stance": "supports",
        },
        {
            "source_kind": "fact_checker",
            "url": "https://politifact.com/b",
            "stance": "supports",
            "source": "PolitiFact",
        },
        {
            "source_kind": "fact_checker",
            "url": "https://factcheck.org/c",
            "stance": "mixed",
        },
        {
            "source_kind": "fact_checker",
            "url": "https://example.com/d",
        },
    ]
    result = provenance._fact_checks_from_web_evidence(evidence, "fallback query")
    assert result["source"] == "web_stage"
    assert result["reused"] is True
    assert result["query"] == "fallback query"
    results = result["results"]
    assert len(results) == 4
    assert results[0]["rating"] == "Refuted"
    assert results[0]["text"] == "claim one"
    assert results[0]["snippet"] == "s" * 300
    assert results[0]["reused_from"] == "web_stage"
    assert results[1]["rating"] == "Supported"
    assert results[1]["text"] == "fallback query"
    assert results[2]["rating"] == ""
    assert results[2]["publisher"] == ""
    assert results[3]["rating"] == ""
    assert results[3]["stance"] == ""


def test_provenance_report_data_metadata_and_c2pa_flags(monkeypatch):
    meta_calls = []
    c2pa_calls = []

    def fake_metadata(data, filename="", *args, **kwargs):
        meta_calls.append((data, filename))
        return {"image": {"width": 1}}

    def fake_c2pa(data=None, *, path=None):
        c2pa_calls.append((data, path))
        return {"found": True}

    monkeypatch.setattr(provenance, "extract_metadata", fake_metadata)
    monkeypatch.setattr(provenance, "inspect_c2pa", fake_c2pa)
    monkeypatch.setattr(
        provenance,
        "domain_info",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("offline should skip")),
    )
    settings = Settings(
        enable_c2pa=False,
        enable_fact_check_api=False,
        enable_domain_reputation=False,
        enable_external_osint=False,
        offline=True,
    )
    report = provenance.provenance_report(
        data=b"abc",
        filename="clip.bin",
        text="A claim",
        url="https://example.org/story",
        settings=settings,
    )
    assert report["sha256"] == provenance.sha256_bytes(b"abc")
    assert report["size_bytes"] == 3
    assert report["metadata"] == {"image": {"width": 1}}
    assert "c2pa" not in report
    assert report["text_chars"] == len("A claim")
    assert report["domain"] == {
        "url": "https://example.org/story",
        "host": "example.org",
        "offline": True,
    }
    assert "fact_checks" not in report
    assert meta_calls == [(b"abc", "clip.bin")]
    assert c2pa_calls == []

    report = provenance.provenance_report(data=b"abc", settings=None)
    assert report["c2pa"] == {"found": True}
    assert c2pa_calls[-1] == (b"abc", None)


def test_provenance_report_online_domain_reputation_and_osint(monkeypatch):
    registrations = []
    lookups = []

    def fake_domain_info(url, *, timeout=5.0, include_registration=True):
        registrations.append((url, timeout, include_registration))
        return {"url": url, "host": "example.org"}

    def fake_lookup(host, *, url="", path="", timeout=5.0):
        lookups.append((host, url, path, timeout))
        return {"grade": "ok"}

    monkeypatch.setattr(provenance, "domain_info", fake_domain_info)
    monkeypatch.setattr(reputation, "lookup", fake_lookup)
    monkeypatch.setattr(provenance, "reference_lookup", lambda *a, **k: {"ok": 1})
    monkeypatch.setattr(provenance, "wayback_lookup", lambda *a, **k: {"ok": 2})
    monkeypatch.setattr(
        provenance,
        "fact_check_lookup",
        lambda *a, **k: {"enabled": True, "source": "test", "results": []},
    )

    settings = Settings(
        enable_fact_check_api=True,
        enable_domain_reputation=True,
        enable_external_osint=True,
        offline=False,
        osint_timeout=3.0,
    )
    report = provenance.provenance_report(
        text="The ministry announced a new policy on Monday.",
        url="https://example.org/story",
        settings=settings,
    )
    assert registrations == [("https://example.org/story", 3.0, True)]
    assert report["domain"]["reputation"] == {"grade": "ok"}
    assert lookups
    assert lookups[0][0] == "example.org"
    assert lookups[0][3] == 3.0
    assert report["fact_checks"]["source"] == "test"
    assert report["fact_checks"]["query"]
    assert report["references"] == {"ok": 1}
    assert report["wayback"] == {"ok": 2}
