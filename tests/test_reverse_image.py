from __future__ import annotations

import pytest

from fnd import reverse_image

PHASH = "0123456789abcdef"
ENDPOINT = "http://127.0.0.1:8030/lookup"


class FakeResponse:
    def __init__(self, payload, *, content: bytes = b"", status_error: Exception | None = None):
        self.payload = payload
        self.content = content
        self.status_error = status_error

    def raise_for_status(self):
        if self.status_error is not None:
            raise self.status_error

    def json(self):
        if isinstance(self.payload, Exception):
            raise self.payload
        return self.payload


class FakeClient:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def post(self, url, **kwargs):
        self.calls.append({"url": url, **kwargs})
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response


def test_lookup_requires_configured_valid_endpoint_and_hash():
    assert reverse_image.lookup(PHASH) == {
        "checked": False,
        "available": False,
        "matches": [],
        "reason": "not configured",
    }
    assert reverse_image.lookup(PHASH, "ftp://example.org/lookup")["reason"] == "invalid endpoint"
    assert (
        reverse_image.lookup(PHASH, "https://user:pass@example.org/lookup")["reason"]
        == "invalid endpoint"
    )
    assert reverse_image.lookup("not-a-hash", ENDPOINT)["reason"] == "invalid perceptual hash"
    assert (
        reverse_image.lookup("abc", ENDPOINT, client=FakeClient([]))["reason"]
        == "invalid perceptual hash"
    )


def test_lookup_posts_hash_only_and_normalizes_matches():
    client = FakeClient(
        [
            FakeResponse(
                {
                    "matches": [
                        {
                            "source": "Example archive",
                            "url": "https://example.org/lower.jpg",
                            "score": 0.91,
                            "title": "Lower score",
                        },
                        {
                            "source": "Example archive",
                            "url": "https://example.org/best.jpg",
                            "score": "0.97",
                            "title": "Best match",
                        },
                        {
                            "url": "https://example.org/best.jpg",
                            "score": 0.93,
                        },
                        {"url": "https://example.org/low.jpg", "score": 0.5},
                        {"url": "https://example.org/high.jpg", "score": 1.2},
                        {"url": "ftp://example.org/file.jpg", "score": 0.99},
                        {"url": "https://user@example.org/file.jpg", "score": 0.99},
                        {"url": "x" * 3000, "score": 0.99},
                        {"url": "https://example.org/bad.jpg", "score": "high"},
                        "not-an-object",
                    ]
                },
                content=b'{"matches": []}',
            )
        ]
    )
    result = reverse_image.lookup(PHASH, ENDPOINT, client=client)
    assert result == {
        "checked": True,
        "available": True,
        "matches": [
            {
                "source": "Example archive",
                "url": "https://example.org/best.jpg",
                "score": 0.97,
                "title": "Best match",
            },
            {
                "source": "Example archive",
                "url": "https://example.org/lower.jpg",
                "score": 0.91,
                "title": "Lower score",
            },
        ],
        "reason": "ok",
    }
    call = client.calls[0]
    assert call["url"] == ENDPOINT
    assert call["json"] == {"phash": PHASH, "algorithm": "dhash64", "min_score": 0.9}
    assert call["headers"] == {"Accept": "application/json"}
    assert call["timeout"] == 3.0


def test_lookup_supports_pdq_hash_auth_and_threshold():
    client = FakeClient(
        [
            FakeResponse(
                {
                    "matches": [
                        {
                            "url": "https://example.org/repost.jpg",
                            "score": 0.82,
                        }
                    ]
                }
            )
        ]
    )
    long_hash = "a" * 64
    result = reverse_image.lookup(
        long_hash.upper(),
        ENDPOINT,
        api_key="secret",
        timeout=1.5,
        min_score=0.8,
        client=client,
    )
    assert result["matches"] == [
        {
            "source": "example.org",
            "url": "https://example.org/repost.jpg",
            "score": 0.82,
            "title": "",
        }
    ]
    call = client.calls[0]
    assert call["json"]["algorithm"] == "pdq256"
    assert call["json"]["phash"] == long_hash
    assert call["json"]["min_score"] == 0.8
    assert call["headers"]["Authorization"] == "Bearer secret"
    assert call["timeout"] == 1.5


def test_lookup_returns_no_matches_when_none_meet_threshold():
    client = FakeClient(
        [FakeResponse({"matches": [{"url": "https://example.org/a.jpg", "score": 0.4}]})]
    )
    result = reverse_image.lookup(PHASH, ENDPOINT, client=client)
    assert result == {
        "checked": True,
        "available": True,
        "matches": [],
        "reason": "no matches",
    }


def test_lookup_clamps_invalid_threshold_and_timeout():
    client = FakeClient([FakeResponse({"matches": []})])
    reverse_image.lookup(PHASH, ENDPOINT, min_score="bad", timeout=-1, client=client)
    assert client.calls[0]["json"]["min_score"] == 0.9
    assert client.calls[0]["timeout"] == 0.1

    client = FakeClient([FakeResponse({"matches": []})])
    reverse_image.lookup(PHASH, ENDPOINT, min_score=5, client=client)
    assert client.calls[0]["json"]["min_score"] == 1.0


def test_lookup_failures_are_non_fatal(monkeypatch, caplog):
    caplog.set_level("INFO")
    client = FakeClient([RuntimeError("connection refused")])
    assert reverse_image.lookup(PHASH, ENDPOINT, client=client) == {
        "checked": True,
        "available": False,
        "matches": [],
        "reason": "index unavailable",
    }
    assert "connection refused" in caplog.text

    client = FakeClient([FakeResponse({}, status_error=RuntimeError("HTTP 500"))])
    assert reverse_image.lookup(PHASH, ENDPOINT, client=client)["reason"] == "index unavailable"

    client = FakeClient([FakeResponse(RuntimeError("invalid json"))])
    assert reverse_image.lookup(PHASH, ENDPOINT, client=client)["reason"] == "index unavailable"

    for payload in (["not", "an", "object"], {"matches": "nope"}, {}):
        client = FakeClient([FakeResponse(payload)])
        result = reverse_image.lookup(PHASH, ENDPOINT, client=client)
        assert result == {
            "checked": True,
            "available": False,
            "matches": [],
            "reason": "invalid index response",
        }

    client = FakeClient(
        [
            FakeResponse(
                {"matches": []},
                content=b"x" * (reverse_image.MAX_RESPONSE_BYTES + 1),
            )
        ]
    )
    assert reverse_image.lookup(PHASH, ENDPOINT, client=client)["reason"] == (
        "index response too large"
    )


def test_lookup_limits_number_of_matches():
    payload = {
        "matches": [
            {"url": f"https://example.org/image-{index}.jpg", "score": 0.95}
            for index in range(20)
        ]
    }
    client = FakeClient([FakeResponse(payload)])
    result = reverse_image.lookup(PHASH, ENDPOINT, client=client)
    assert len(result["matches"]) == reverse_image.MAX_MATCHES
    assert result["matches"][0]["url"] == "https://example.org/image-0.jpg"


def test_lookup_uses_requests_by_default(monkeypatch):
    calls = []

    def fake_post(url, **kwargs):
        calls.append((url, kwargs))
        return FakeResponse({"matches": []})

    monkeypatch.setattr("requests.post", fake_post)
    result = reverse_image.lookup(PHASH, ENDPOINT)
    assert result["available"] is True
    assert calls and calls[0][0] == ENDPOINT


@pytest.mark.parametrize("value", ["", None, "0123456789abcde", "g" * 16])
def test_lookup_rejects_malformed_hashes(value):
    client = FakeClient([])
    assert (
        reverse_image.lookup(value, ENDPOINT, client=client)["reason"]
        == "invalid perceptual hash"
    )
    assert client.calls == []
