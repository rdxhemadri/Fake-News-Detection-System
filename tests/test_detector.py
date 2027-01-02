from __future__ import annotations

from pathlib import Path

from helpers import FakeModel

from fnd.config import Settings
from fnd.detector import Detector
from fnd.legacy import LegacyClassifier
from fnd.transformer import TransformerClassifier
from fnd.web_check import Evidence, WebResult

ARTICLE = (
    "The city council approved the new budget on Monday after a long debate. "
    "The plan includes funding for two new schools and a bus route."
)


def test_web_hit_stops_the_pipeline():
    model = FakeModel("Fake", 99.0)
    detector = Detector(
        Settings(),
        transformer=model,
        web_checker=lambda _text: WebResult(
            label="Real",
            confidence=84.0,
            reason="Reuters reports the same story.",
            evidence=[Evidence("reuters.com", "https://reuters.com/a", "supports")],
        ),
    )
    verdict = detector.analyze(ARTICLE)
    assert verdict.label == "Real"
    assert verdict.method == "Live web verification"
    assert verdict.evidence[0]["source"] == "reuters.com"
    assert model.calls == []


def test_web_miss_falls_back_to_the_model():
    detector = Detector(
        Settings(),
        transformer=FakeModel("Fake", 91.0),
        web_checker=lambda _text: None,
    )
    verdict = detector.analyze(ARTICLE)
    assert verdict.label == "Fake"
    assert verdict.method == "RoBERTa deep learning"


def test_transformer_error_falls_back_to_legacy():
    detector = Detector(
        Settings(),
        transformer=FakeModel(error="model not cached"),
        legacy=FakeModel("Real", 66.0),
    )
    verdict = detector.analyze(ARTICLE)
    assert verdict.label == "Real"
    assert verdict.method == "TF-IDF fallback"
    stages = {step["stage"]: step["status"] for step in verdict.trail}
    assert stages["transformer"] == "error"
    assert stages["legacy"] == "hit"


def test_no_backend_returns_unknown_verdict():
    detector = Detector(Settings())
    verdict = detector.analyze(ARTICLE)
    assert verdict.label == "Unknown"
    assert verdict.is_error is True
    assert verdict.confidence == 0


def test_short_text_is_rejected():
    verdict = Detector(Settings(), transformer=FakeModel()).analyze("Too short.")
    assert verdict.label == "Error"
    assert verdict.method == "Input check"


def test_long_text_marks_the_verdict_as_truncated():
    settings = Settings(max_content_chars=300)
    detector = Detector(settings, transformer=FakeModel())
    verdict = detector.analyze(ARTICLE * 20)
    assert verdict.truncated is True
    assert verdict.label in {"Fake", "Real"}


def test_trail_records_skipped_stages():
    detector = Detector(Settings(), transformer=FakeModel("Real", 80.0))
    verdict = detector.analyze(ARTICLE)
    stages = {step["stage"]: step["status"] for step in verdict.trail}
    assert stages["web"] == "skipped"
    assert stages["transformer"] == "hit"


def test_to_dict_is_json_ready():
    detector = Detector(Settings(), transformer=FakeModel("Real", 80.0))
    payload = detector.analyze(ARTICLE).to_dict()
    assert payload["label"] == "Real"
    assert isinstance(payload["trail"], list)
    assert isinstance(payload["evidence"], list)


def test_engine_status_reports_disabled_backends():
    status = Detector(Settings(offline=True, enable_transformer=False)).engine_status()
    assert status["web"] == "disabled"
    assert status["transformer"] == "off"


def test_unloaded_transformer_is_reported_as_lazy():
    classifier = TransformerClassifier()
    status = Detector(Settings(), transformer=classifier).engine_status()
    assert status["transformer"] == "lazy"


def test_missing_legacy_artifacts_are_reported():
    classifier = LegacyClassifier(Path("missing-model.pkl"), Path("missing-vector.pkl"))
    status = Detector(Settings(), legacy=classifier).engine_status()
    assert status["legacy"] == "missing"


def test_loaded_backend_is_reported_as_ready():
    status = Detector(Settings(), transformer=FakeModel()).engine_status()
    assert status["transformer"] == "ready"


def test_model_only_verdict_escalates_to_agent_and_accepts_satire_or_unknown():
    class FakeAgent:
        def analyze(self, text, verdict, evidence=None, claims=None):
            return {
                "label": "Unknown",
                "confidence": 70.0,
                "reason": "The text is an opinion column, not a checkable claim.",
                "citations": ["https://example.org/opinion"],
                "method": "System 2 agent (test)",
            }

    detector = Detector(
        Settings(enable_agent=True),
        transformer=FakeModel("Fake", 99.9),
        web_checker=lambda _text: None,
        agent=FakeAgent(),
    )
    verdict = detector.analyze(ARTICLE)
    assert verdict.label == "Unknown"
    assert verdict.method == "System 2 agent (test)"
    assert verdict.reason.startswith("The text is an opinion column")
    assert any(item["url"] == "https://example.org/opinion" for item in verdict.evidence)
    stages = {step["stage"]: step for step in verdict.trail}
    assert stages["agent"]["status"] == "hit"
    assert "Unknown at 70.0%" in stages["agent"]["detail"]


def test_enable_claims_false_skips_claim_extraction_with_gatekeeper():
    settings = Settings(enable_claims=False, enable_decision=True)
    verdict = Detector(settings, transformer=FakeModel("Real", 80.0)).analyze(ARTICLE)
    assert verdict.claims == ()
    assert verdict.decision is not None
    assert verdict.decision["claims"] == []
