"""Tests for provenance lookup reuse, external-OSINT gating and WHOIS timeouts."""

from __future__ import annotations

import sys
import threading
import time
import types
from datetime import UTC, datetime

from helpers import FakeModel

from fnd import provenance
from fnd.app import create_app
from fnd.cache import TTLCache
from fnd.config import Settings
from fnd.detector import Detector
from fnd.web_check import Evidence, WebResult

ARTICLE = (
    "The ministry of health confirmed that the vaccination campaign will start in "
    "April and that two million doses have been ordered."
)


def _quiet_dns(monkeypatch):
    monkeypatch.setattr(provenance.socket, "getaddrinfo", lambda *args, **kwargs: [])


def test_domain_info_skips_rdap_and_whois_when_registration_disabled(monkeypatch):
    _quiet_dns(monkeypatch)

    def fail(*_args, **_kwargs):
        raise AssertionError("RDAP/WHOIS must not run")

    monkeypatch.setattr("requests.get", fail)
    module = types.ModuleType("whois")
    module.whois = fail
    monkeypatch.setitem(sys.modules, "whois", module)

    info = provenance.domain_info(
        "http://example.org/story", include_registration=False
    )
    assert info["host"] == "example.org"
    assert "rdap" not in info
    assert "whois" not in info


def test_domain_info_reads_rdap_and_whois_when_registration_enabled(monkeypatch):
    _quiet_dns(monkeypatch)
    calls = []

    class FakeResponse:
        status_code = 200

        def json(self):
            return {
                "events": [
                    {"eventAction": "registration", "eventDate": "2020-01-02T03:04:05Z"}
                ],
                "entities": [
                    {
                        "roles": ["registrar"],
                        "vcardArray": ["vcard", [["fn", {}, "text", "Example Registrar"]]],
                    }
                ],
            }

    def fake_get(url, headers=None, timeout=None):
        calls.append((url, headers, timeout))
        return FakeResponse()

    monkeypatch.setattr("requests.get", fake_get)
    module = types.ModuleType("whois")
    module.whois = lambda host: {
        "creation_date": datetime(2020, 1, 2, tzinfo=UTC),
        "registrar": "Example Registrar",
    }
    monkeypatch.setitem(sys.modules, "whois", module)

    info = provenance.domain_info("http://example.org/story", timeout=2.0)
    assert info["rdap"]["registrar"] == "Example Registrar"
    assert info["rdap"]["creation_date"].startswith("2020-01-02")
    assert info["rdap"]["age_days"] > 1000
    assert info["whois"]["registrar"] == "Example Registrar"
    assert info["whois"]["age_days"] > 1000
    assert calls == [
        (
            "https://rdap.org/domain/example.org",
            {"Accept": "application/rdap+json"},
            2.0,
        )
    ]


def test_whois_lookup_respects_timeout(monkeypatch):
    _quiet_dns(monkeypatch)

    def offline_get(*_args, **_kwargs):
        raise OSError("offline")

    monkeypatch.setattr("requests.get", offline_get)
    release = threading.Event()

    def slow_whois(_host):
        release.wait(5)
        return {"creation_date": None, "registrar": ""}

    module = types.ModuleType("whois")
    module.whois = slow_whois
    monkeypatch.setitem(sys.modules, "whois", module)

    started = time.monotonic()
    info = provenance.domain_info("http://example.org", timeout=0.05)
    elapsed = time.monotonic() - started
    release.set()

    assert elapsed < 1.0
    assert info["rdap"] == {"error": "RDAP lookup failed"}
    assert info["whois"] is None
    assert info["whois_error"] == "WHOIS lookup timed out"


def test_provenance_report_gates_domain_registration_behind_external_osint(monkeypatch):
    registrations = []

    def fake_domain_info(url, *, timeout=5.0, include_registration=True):
        registrations.append(include_registration)
        return {"url": url, "host": "example.org"}

    monkeypatch.setattr(provenance, "domain_info", fake_domain_info)
    monkeypatch.setattr(provenance, "reference_lookup", lambda *_a, **_k: {})
    monkeypatch.setattr(provenance, "wayback_lookup", lambda *_a, **_k: {})

    quiet = Settings(
        enable_fact_check_api=False,
        enable_external_osint=False,
        offline=False,
    )
    provenance.provenance_report(
        text=ARTICLE, url="https://example.org/story", settings=quiet
    )
    assert registrations == [False]

    loud = Settings(
        enable_fact_check_api=False,
        enable_external_osint=True,
        offline=False,
    )
    report = provenance.provenance_report(
        text=ARTICLE, url="https://example.org/story", settings=loud
    )
    assert registrations == [False, True]
    assert report["references"] == {}
    assert report["wayback"] == {}


def test_predict_reuses_web_fact_check_evidence_without_second_search(monkeypatch):
    def fail_lookup(*_args, **_kwargs):
        raise AssertionError("the provenance fact-check search must be skipped")

    monkeypatch.setattr(provenance, "fact_check_lookup", fail_lookup)
    settings = Settings(
        enable_web_check=True,
        enable_fact_check_api=True,
        enable_external_osint=False,
        enable_evidence_snapshots=False,
        audit_secret="secret",
        offline=False,
    )
    web_result = WebResult(
        label="Fake",
        confidence=83.0,
        reason="Fact-checkers report a correction.",
        evidence=[
            Evidence(
                "factcheck.org",
                "https://factcheck.org/review",
                "contradicts",
                "Review title",
                "claim",
                "The claim is false.",
                "fact_checker",
                "claim query",
            )
        ],
    )
    detector = Detector(
        settings,
        transformer=FakeModel("Real", 55.0),
        web_checker=lambda _text: web_result,
    )
    app = create_app(settings, detector=detector)
    app.config.update(TESTING=True)

    response = app.test_client().post("/api/predict", json={"text": ARTICLE})
    assert response.status_code == 200
    payload = response.get_json()
    facts = payload["provenance"]["fact_checks"]
    assert facts["source"] == "web_stage"
    assert facts["reused"] is True
    assert facts["results"] == [
        {
            "text": "claim",
            "claimant": "",
            "rating": "Refuted",
            "publisher": "factcheck.org",
            "review_url": "https://factcheck.org/review",
            "review_date": "",
            "language": "",
            "snippet": "The claim is false.",
            "stance": "contradicts",
            "reused_from": "web_stage",
        }
    ]


def test_predict_skips_provenance_search_after_web_stage_miss(monkeypatch):
    def fail_lookup(*_args, **_kwargs):
        raise AssertionError("the provenance fact-check search must be skipped")

    monkeypatch.setattr(provenance, "fact_check_lookup", fail_lookup)
    settings = Settings(
        enable_web_check=True,
        enable_fact_check_api=True,
        enable_external_osint=False,
        enable_evidence_snapshots=False,
        audit_secret="secret",
        offline=False,
    )
    detector = Detector(
        settings,
        transformer=FakeModel("Real", 70.0),
        web_checker=lambda _text: None,
    )
    app = create_app(settings, detector=detector)
    app.config.update(TESTING=True)

    response = app.test_client().post("/api/predict", json={"text": ARTICLE})
    assert response.status_code == 200
    facts = response.get_json()["provenance"]["fact_checks"]
    assert facts["source"] == "web_stage"
    assert facts["results"] == []


def test_predict_without_web_stage_still_runs_one_cached_provenance_lookup(monkeypatch):
    calls = []

    def fake_lookup(query, api_key="", **kwargs):
        calls.append((query, api_key, kwargs))
        return {"enabled": True, "source": "ddgs", "results": []}

    monkeypatch.setattr(provenance, "fact_check_lookup", fake_lookup)
    settings = Settings(
        enable_web_check=False,
        enable_fact_check_api=True,
        enable_external_osint=False,
        enable_evidence_snapshots=False,
        audit_secret="secret",
        offline=False,
        cache_ttl_seconds=60,
    )
    detector = Detector(settings, transformer=FakeModel("Real", 70.0))
    app = create_app(settings, detector=detector)
    app.config.update(TESTING=True)

    response = app.test_client().post("/api/predict", json={"text": ARTICLE})
    assert response.status_code == 200
    assert len(calls) == 1
    query, api_key, kwargs = calls[0]
    assert query
    assert api_key == ""
    assert isinstance(kwargs["cache"], TTLCache)


def test_fact_check_lookup_cache_avoids_repeated_search(monkeypatch):
    calls = []

    def fake_osint(cleaned, domains=(), limit=5):
        calls.append((cleaned, tuple(domains), limit))
        return {
            "enabled": True,
            "source": "ddgs",
            "results": [{"rating": "False"}],
        }

    monkeypatch.setattr(provenance, "_fact_check_osint", fake_osint)
    cache = TTLCache(60)
    first = provenance.fact_check_lookup(
        "claim one", domains=("snopes.com",), cache=cache
    )
    second = provenance.fact_check_lookup(
        "claim one", domains=("snopes.com",), cache=cache
    )
    assert first == second
    assert len(calls) == 1

    provenance.fact_check_lookup("claim two", domains=("snopes.com",), cache=cache)
    assert len(calls) == 2
