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
    assert response.status_code == 503
    assert response.get_json()["status"] == "degraded"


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
