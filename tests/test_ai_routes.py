from __future__ import annotations

import pytest
from helpers import FakeModel

from fnd.ai_detect import AIDetector, AITextClassifier
from fnd.app import create_app
from fnd.config import Settings
from fnd.detector import Detector

AI_TEXT = (
    "Artificial intelligence has transformed the modern landscape of journalism. "
    "Furthermore, it is important to note that automated systems can process vast "
    "amounts of information quickly. Moreover, these technologies enable organizations "
    "to identify patterns in large datasets. In conclusion, the integration of AI into "
    "media workflows represents a pivotal development that underscores the need for "
    "comprehensive ethical guidelines."
)


@pytest.fixture
def client():
    settings = Settings(enable_web_check=False)
    detector = Detector(settings, transformer=FakeModel("Fake", 91.5))
    app = create_app(settings, detector=detector)
    app.config.update(TESTING=True)
    return app.test_client()


def test_json_api_returns_ai_check_as_a_separate_field(client):
    response = client.post("/api/predict", json={"text": AI_TEXT})
    assert response.status_code == 200
    payload = response.get_json()
    assert payload["label"] == "Fake"
    assert payload["ai_generated"]["label"] == "AI-generated"
    assert 0 <= payload["ai_generated"]["ai_probability"] <= 100
    assert payload["ai_generated"]["method"]
    assert isinstance(payload["ai_generated"]["signals"], list)


def test_result_page_shows_ai_check_panel(client):
    response = client.post("/predict", data={"news_text": AI_TEXT})
    assert response.status_code == 200
    assert b"AI-generated text check" in response.data
    assert b"AI likelihood" in response.data


def test_result_page_marks_heuristic_spans_when_classifier_disagrees():
    class FakeClassifierPipeline:
        def __call__(self, _text):
            return [{"label": "ChatGPT", "score": 0.99}]

    classifier = AITextClassifier(
        "demo/model", pipeline_factory=lambda *a, **k: FakeClassifierPipeline()
    )
    settings = Settings(enable_web_check=False)
    detector = Detector(
        settings,
        transformer=FakeModel("Real", 80.0),
        ai_detector=AIDetector(transformer=classifier),
    )
    app = create_app(settings, detector=detector)
    app.config.update(TESTING=True)
    response = app.test_client().post("/predict", data={"news_text": AI_TEXT})
    assert response.status_code == 200
    assert b"Sentence flags (Stylometric heuristic (offline))" in response.data
    assert b"may disagree with the classifier label" in response.data


def test_health_lists_ai_engine(client):
    payload = client.get("/health").get_json()
    assert payload["engines"]["ai"] == "ready"


def test_home_page_mentions_ai_text_check(client):
    response = client.get("/")
    assert b"AI-text check" in response.data


@pytest.mark.parametrize("body", [[1, 2], "x", 3])
def test_api_routes_reject_non_object_json_body(client, body):
    for path in ("/api/predict", "/api/analyze-media"):
        response = client.post(path, json=body)
        assert response.status_code == 422
        assert "error" in response.get_json()
