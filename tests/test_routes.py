from __future__ import annotations

import pytest
from helpers import FakeModel

from fnd.app import create_app
from fnd.config import Settings
from fnd.detector import Detector

ARTICLE = (
    "The ministry of health confirmed that the vaccination campaign will start in "
    "April and that two million doses have been ordered."
)


@pytest.fixture
def client():
    settings = Settings(enable_web_check=False)
    detector = Detector(
        settings, transformer=FakeModel("Fake", 91.5), legacy=FakeModel("Real", 60.0)
    )
    app = create_app(settings, detector=detector)
    app.config.update(TESTING=True)
    return app.test_client()


def test_home_page_renders(client):
    response = client.get("/")
    assert response.status_code == 200
    assert b"Check a story" in response.data
    assert b"fonts.googleapis.com" not in response.data
    assert b"cdnjs.cloudflare.com" not in response.data
    assert b"data-sample" in response.data


def test_security_headers_probes_and_request_id(client):
    live = client.get("/livez", headers={"X-Request-ID": "req-123"})
    assert live.status_code == 200
    assert live.get_json()["status"] == "alive"
    assert live.headers["X-Request-ID"] == "req-123"
    assert live.headers["X-Content-Type-Options"] == "nosniff"
    assert live.headers["X-Frame-Options"] == "DENY"
    assert "default-src 'self'" in live.headers["Content-Security-Policy"]
    assert live.headers["Referrer-Policy"] == "strict-origin-when-cross-origin"
    ready = client.get("/readyz")
    assert ready.status_code == 200
    assert ready.get_json()["status"] == "ready"
    generated = client.get("/livez")
    assert generated.headers["X-Request-ID"]


def test_health_reports_engines(client):
    response = client.get("/health")
    assert response.status_code == 200
    payload = response.get_json()
    assert payload["status"] == "ok"
    assert payload["engines"]["transformer"] == "ready"


def test_health_is_degraded_without_backends():
    settings = Settings(offline=True, enable_transformer=False)
    app = create_app(settings, detector=Detector(settings))
    with app.test_client() as empty_client:
        response = empty_client.get("/health")
        ready = empty_client.get("/readyz")
    assert response.status_code == 503
    assert response.get_json()["status"] == "degraded"
    assert ready.status_code == 503
    assert ready.get_json()["status"] == "not_ready"


@pytest.mark.parametrize("suffix", ["", "/export"])
def test_missing_audit_record_returns_json_404(client, suffix):
    response = client.get(f"/api/audit/missing{suffix}")
    assert response.status_code == 404
    assert response.get_json() == {"error": "audit record not found"}


@pytest.mark.parametrize("path", ["/api/analyze-media", "/analyze-media"])
def test_disabled_media_check_returns_service_unavailable(path):
    settings = Settings(offline=True, enable_media_check=False)
    app = create_app(settings, detector=Detector(settings, transformer=FakeModel()))
    response = app.test_client().post(path)
    assert response.status_code == 503
    if path.startswith("/api/"):
        assert response.get_json() == {"error": "Media analysis is disabled."}
    else:
        assert response.mimetype == "text/html"
        assert b"Media analysis is disabled." in response.data


def test_predict_with_text_shows_verdict(client):
    response = client.post("/predict", data={"news_text": ARTICLE})
    assert response.status_code == 200
    assert b"Likely fake" in response.data
    assert b"RoBERTa deep learning" in response.data
    assert b"Clickbait wording" in response.data
    assert b"cdnjs.cloudflare.com" not in response.data


def test_predict_with_short_text_returns_422(client):
    response = client.post("/predict", data={"news_text": "short"})
    assert response.status_code == 422
    assert b"few sentences" in response.data


def test_predict_with_unsafe_url_returns_422(client):
    response = client.post("/predict", data={"news_url": "http://127.0.0.1:8080/secret"})
    assert response.status_code == 422
    assert b"public" in response.data


def test_predict_offline_rejects_url_without_scraping(monkeypatch):
    import fnd.app as app_module

    def fail_scrape(*_args, **_kwargs):
        raise AssertionError("scrape_url must not be called in offline mode")

    monkeypatch.setattr(app_module, "scrape_url", fail_scrape)
    settings = Settings(offline=True, enable_web_check=False)
    app = create_app(settings, detector=Detector(settings, transformer=FakeModel()))
    response = app.test_client().post("/api/predict", json={"url": "https://example.com/story"})
    assert response.status_code == 422
    assert "offline" in response.get_json()["error"].lower()


def test_json_api_returns_a_verdict(client):
    response = client.post("/api/predict", json={"text": ARTICLE})
    assert response.status_code == 200
    payload = response.get_json()
    assert payload["label"] == "Fake"
    assert payload["confidence"] == 91.5
    assert payload["method"] == "RoBERTa deep learning"


def test_json_api_rejects_empty_body(client):
    response = client.post("/api/predict", json={})
    assert response.status_code == 422
    assert "error" in response.get_json()


@pytest.mark.parametrize("body", [[1, 2], "hello", 3])
def test_json_api_rejects_non_object_body(client, body):
    response = client.post("/api/predict", json=body)
    assert response.status_code == 422
    assert "error" in response.get_json()


@pytest.mark.parametrize("body", [[1, 2], "hello", 3])
def test_analyze_media_rejects_non_object_body(client, body):
    response = client.post("/api/analyze-media", json=body)
    assert response.status_code == 422
    assert "error" in response.get_json()


@pytest.mark.parametrize("path", ["/api/predict", "/api/analyze-media"])
@pytest.mark.parametrize(
    ("body", "content_type"),
    [
        ("null", "application/json"),
        ("{not json", "application/json"),
        ('{"text": "unterminated', "application/json"),
        ("null", "text/plain"),
        ("[1, 2]", None),
    ],
)
def test_api_rejects_null_and_malformed_bodies(client, path, body, content_type):
    response = client.post(path, data=body, content_type=content_type)
    assert response.status_code == 422
    assert response.get_json()["error"] == "JSON body must be an object."


@pytest.mark.parametrize("body", ["", "   \n"])
def test_api_treats_a_blank_body_as_absent(client, body):
    response = client.post("/api/predict", data=body, content_type="application/json")
    assert response.status_code == 422
    assert response.get_json()["error"] != "JSON body must be an object."

    response = client.post("/api/analyze-media", data=body, content_type="application/json")
    assert response.status_code != 200
    assert response.get_json()["error"] != "JSON body must be an object."


def test_analyze_media_form_post_without_a_file_keeps_its_message(client):
    response = client.post("/api/analyze-media", data={"note": "no file"})
    assert response.get_json()["error"] != "JSON body must be an object."


def test_unknown_api_route_returns_json_404(client):
    response = client.get("/api/does-not-exist")
    assert response.status_code == 404
    assert response.get_json()["error"] == "not found"


def test_unknown_page_returns_html_404(client):
    response = client.get("/nope")
    assert response.status_code == 404
    assert b"does not exist" in response.data


def test_oversized_upload_is_rejected():
    settings = Settings(enable_web_check=False, max_upload_bytes=1_000)
    app = create_app(settings, detector=Detector(settings, transformer=FakeModel()))
    app.config.update(TESTING=True)
    with app.test_client() as big_client:
        response = big_client.post("/predict", data={"news_text": "a" * 5_000})
    assert response.status_code == 413


def test_rejected_api_key_keeps_request_id(caplog):
    settings = Settings(api_keys=("secret",))
    app = create_app(settings, detector=Detector(settings))
    with caplog.at_level("INFO"):
        response = app.test_client().post(
            "/api/predict", json={"text": "hello"}, headers={"X-Request-ID": "abc-123"}
        )
    assert response.status_code == 401
    assert response.headers["X-Request-ID"] == "abc-123"
    assert "request id=abc-123 method=POST path=/api/predict status=401" in caplog.text


def test_oversized_api_request_replaces_invalid_request_id(client):
    client.application.config["MAX_CONTENT_LENGTH"] = 100
    response = client.post(
        "/api/predict", json={"text": "x" * 200}, headers={"X-Request-ID": "invalid id"}
    )
    assert response.status_code == 413
    assert "too large" in response.get_json()["error"]
    request_id = response.headers["X-Request-ID"]
    assert len(request_id) == 16
    assert request_id.isalnum()


def test_rate_limited_request_gets_request_id(caplog):
    settings = Settings(rate_limit_per_minute=1)
    app = create_app(settings, detector=Detector(settings))
    client = app.test_client()
    client.post("/api/predict", json={})
    with caplog.at_level("INFO"):
        response = client.post("/api/predict", json={})
    request_id = response.headers["X-Request-ID"]
    assert response.status_code == 429
    assert len(request_id) == 16
    assert f"request id={request_id} method=POST path=/api/predict status=429" in caplog.text
