from __future__ import annotations

import json
from unittest.mock import Mock, call

import pytest
import requests

from fnd import provenance
from fnd.brain.tools import build_default_tools
from fnd.config import Settings

QUERY = "x" * 200 + " beyond the limit"
OPENALEX = "https://api.openalex.org/works"
CROSSREF = "https://api.crossref.org/works"
WIKIPEDIA = "https://en.wikipedia.org/w/api.php"


def response(data=None, *, status=200, raw=None):
    value = requests.Response()
    value.status_code = status
    value.encoding = "utf-8"
    value._content = json.dumps(data).encode("utf-8") if raw is None else raw
    return value


def test_openalex_returns_three_works_and_prefers_doi(monkeypatch):
    get = Mock(return_value=response({"results": [
        {
            "display_name": "A study of rain",
            "doi": "https://doi.example/rain",
            "id": "https://example.test/work/1",
            "publication_year": 2024,
        },
        {"display_name": "Wind", "doi": None, "id": "https://example.test/work/2"},
        {},
        {"display_name": "Fourth result"},
    ]}))
    monkeypatch.setattr("requests.get", get)

    assert provenance._openalex_lookup(QUERY, timeout=1.5) == [
        {"title": "A study of rain", "url": "https://doi.example/rain", "year": 2024, "source": "OpenAlex"},
        {"title": "Wind", "url": "https://example.test/work/2", "year": None, "source": "OpenAlex"},
        {"title": "", "url": "", "year": None, "source": "OpenAlex"},
    ]
    get.assert_called_once_with(OPENALEX, params={"search": QUERY[:200], "per-page": 3}, timeout=1.5)


def test_crossref_returns_three_works_with_title_and_date_fallbacks(monkeypatch):
    get = Mock(return_value=response({"message": {"items": [
        {
            "title": ["A test paper", "Alternative title"],
            "URL": "https://example.test/paper/1",
            "issued": {"date-parts": [[2023, 5, 6]]},
        },
        {"title": "Plain title", "issued": {"date-parts": []}},
        {},
        {"title": ["Fourth result"]},
    ]}}))
    monkeypatch.setattr("requests.get", get)

    assert provenance._crossref_lookup(QUERY, timeout=2.0) == [
        {"title": "A test paper", "url": "https://example.test/paper/1", "year": 2023, "source": "Crossref"},
        {"title": "Plain title", "url": "", "year": None, "source": "Crossref"},
        {"title": "", "url": "", "year": None, "source": "Crossref"},
    ]
    get.assert_called_once_with(CROSSREF, params={"query": QUERY[:200], "rows": 3}, timeout=2.0)


def test_wikipedia_returns_three_results_with_bounded_normalized_snippet(monkeypatch):
    get = Mock(return_value=response({"query": {"search": [
        {"title": "Blue sky", "snippet": "  A\t short \n snippet  " + "x" * 250},
        {"title": "Wind power"},
        {},
        {"title": "Fourth result"},
    ]}}))
    monkeypatch.setattr("requests.get", get)

    assert provenance._wikipedia_lookup(QUERY, timeout=2.5) == [
        {
            "title": "Blue sky",
            "description": ("A short snippet " + "x" * 250)[:200],
            "url": "https://en.wikipedia.org/wiki/Blue_sky",
            "source": "Wikipedia",
        },
        {
            "title": "Wind power",
            "description": "",
            "url": "https://en.wikipedia.org/wiki/Wind_power",
            "source": "Wikipedia",
        },
        {"title": "", "description": "", "url": "https://en.wikipedia.org/wiki/", "source": "Wikipedia"},
    ]
    get.assert_called_once_with(
        WIKIPEDIA,
        params={
            "action": "query",
            "list": "search",
            "srsearch": QUERY[:200],
            "format": "json",
            "srlimit": 3,
        },
        timeout=2.5,
    )


@pytest.mark.parametrize(
    ("lookup", "payload"),
    [
        (provenance._openalex_lookup, {"results": []}),
        (provenance._crossref_lookup, {"message": {"items": []}}),
        (provenance._wikipedia_lookup, {"query": {"search": []}}),
    ],
)
def test_empty_reference_responses(monkeypatch, lookup, payload):
    get = Mock(side_effect=[response(payload), response({})])
    monkeypatch.setattr("requests.get", get)

    assert lookup("rain") == []
    assert lookup("rain") == []


@pytest.mark.parametrize(
    "lookup",
    [provenance._openalex_lookup, provenance._crossref_lookup, provenance._wikipedia_lookup],
)
def test_reference_helper_http_error_precedes_json_error(monkeypatch, lookup):
    get = Mock(side_effect=[response(status=503, raw=b"not json"), response(raw=b"not json")])
    monkeypatch.setattr("requests.get", get)

    with pytest.raises(requests.HTTPError):
        lookup("rain")
    with pytest.raises(ValueError):
        lookup("rain")


def test_reference_tool_keeps_success_after_http_and_json_errors(monkeypatch):
    get = Mock(side_effect=[
        response(status=503, raw=b"not json"),
        response(raw=b"not json"),
        response({"query": {"search": [{"title": "Rain"}]}}),
    ])
    monkeypatch.setattr("requests.get", get)
    wikidata = Mock(return_value=[])
    gdelt = Mock(return_value=[])
    monkeypatch.setattr(provenance, "_wikidata_lookup", wikidata)
    monkeypatch.setattr(provenance, "_gdelt_lookup", gdelt)

    registry = build_default_tools(Settings(osint_timeout=1.25))
    result = json.loads(registry.execute("reference_lookup", {"query": " \t rain   clouds \n "}))
    assert result == {
        "openalex": {"error": "openalex lookup failed"},
        "crossref": {"error": "crossref lookup failed"},
        "wikidata": [],
        "wikipedia": [
            {
                "title": "Rain",
                "description": "",
                "url": "https://en.wikipedia.org/wiki/Rain",
                "source": "Wikipedia",
            },
        ],
        "gdelt": [],
    }
    assert get.call_args_list == [
        call(OPENALEX, params={"search": "rain clouds", "per-page": 3}, timeout=1.25),
        call(CROSSREF, params={"query": "rain clouds", "rows": 3}, timeout=1.25),
        call(
            WIKIPEDIA,
            params={"action": "query", "list": "search", "srsearch": "rain clouds", "format": "json", "srlimit": 3},
            timeout=1.25,
        ),
    ]
    wikidata.assert_called_once_with("rain clouds", timeout=1.25)
    gdelt.assert_called_once_with("rain clouds", timeout=1.25)


def test_blank_reference_query_never_requests(monkeypatch):
    get = Mock(side_effect=AssertionError("unexpected network request"))
    monkeypatch.setattr("requests.get", get)

    assert provenance.reference_lookup(" \t\n ") == {}
    get.assert_not_called()
