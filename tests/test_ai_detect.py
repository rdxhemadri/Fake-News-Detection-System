from __future__ import annotations

from helpers import FakeModel

from fnd.ai_detect import (
    AI_LABEL,
    AI_THRESHOLD,
    HUMAN_LABEL,
    HUMAN_THRESHOLD,
    UNCERTAIN_LABEL,
    AIDetector,
    AIResult,
    AITextClassifier,
    AIUnavailable,
    HeuristicAIDetector,
)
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

HUMAN_TEXT = (
    "ok so this is crazy!! my uncle forwarded this on whatsapp and i can't believe "
    "people are sharing it. he says the govt is giving free laptops to everyone who "
    "shares the msg with 10 friends lol. don't do this pls, it's fake, i checked on "
    "google and there's nothing about it anywhere. why do people fall for this stuff??"
)

NEWS_TEXT = (
    "The city council approved the new budget on Monday after a long debate. "
    "The plan includes funding for two new schools and a bus route. "
    "Officials said the works will start in April and finish before the next school year. "
    "Residents can read the full proposal on the council website."
)


def test_heuristic_flags_formulaic_ai_text():
    result = HeuristicAIDetector().analyze(AI_TEXT)
    assert result.label == AI_LABEL
    assert result.ai_probability >= AI_THRESHOLD
    assert result.signals
    assert "heuristic" in result.method.lower()


def test_heuristic_flags_informal_human_text():
    result = HeuristicAIDetector().analyze(HUMAN_TEXT)
    assert result.label == HUMAN_LABEL
    assert result.ai_probability <= HUMAN_THRESHOLD


def test_heuristic_does_not_call_normal_news_ai_generated():
    result = HeuristicAIDetector().analyze(NEWS_TEXT)
    assert result.label != AI_LABEL
    assert result.ai_probability < AI_THRESHOLD


def test_heuristic_returns_uncertain_for_short_text():
    result = HeuristicAIDetector().analyze("Too short.")
    assert result.label == UNCERTAIN_LABEL
    assert result.ai_probability == 50.0


def test_ai_result_to_dict_is_json_ready():
    payload = AIResult(AI_LABEL, 82.5, "method", "reason", ("signal",)).to_dict()
    assert payload == {
        "label": AI_LABEL,
        "ai_probability": 82.5,
        "method": "method",
        "reason": "reason",
        "signals": ["signal"],
        "ai_span_ratio": 0.0,
        "flagged_spans": [],
        "span_method": "",
    }


class _FakePipeline:
    def __init__(self, label: str, score: float) -> None:
        self.label = label
        self.score = score

    def __call__(self, _text: str):
        return [{"label": self.label, "score": self.score}]


def test_classifier_maps_chatgpt_label_to_ai_probability():
    classifier = AITextClassifier(pipeline_factory=lambda *a, **k: _FakePipeline("ChatGPT", 0.91))
    label, probability = classifier.classify(AI_TEXT)
    assert label == AI_LABEL
    assert probability == 91.0


def test_classifier_maps_human_label_to_ai_probability():
    classifier = AITextClassifier(pipeline_factory=lambda *a, **k: _FakePipeline("Human", 0.8))
    label, probability = classifier.classify(AI_TEXT)
    assert label == HUMAN_LABEL
    assert probability == 20.0


def test_classifier_rejects_short_text_to_avoid_false_positives():
    called = []

    def factory(*_args, **_kwargs):
        called.append(True)
        return _FakePipeline("ChatGPT", 0.95)

    classifier = AITextClassifier(pipeline_factory=factory)
    short_news = "Analysis: officials meet on Tuesday. The president launched military action."
    try:
        classifier.classify(short_news)
    except AIUnavailable as exc:
        assert "too short" in str(exc)
    else:  # pragma: no cover - the guard must raise
        raise AssertionError("short text reached the classifier")
    # The model is not even loaded for text that is too short to score.
    assert called == []


def test_ai_detector_uses_heuristic_for_short_text():
    transformer = AITextClassifier(pipeline_factory=lambda *a, **k: _FakePipeline("ChatGPT", 0.95))
    detector = AIDetector(transformer=transformer)
    result = detector.analyze(
        "Analysis: Trump reignites Iran war and readies for fight with Congress. "
        "The president has launched major military actions in Cuba and Iran."
    )
    assert "heuristic" in result.method.lower()
    assert result.label != AI_LABEL


def test_classifier_rejects_unknown_label():
    classifier = AITextClassifier(pipeline_factory=lambda *a, **k: _FakePipeline("WEIRD", 0.9))
    try:
        classifier.classify(AI_TEXT)
    except AIUnavailable:
        pass
    else:  # pragma: no cover - the call must raise
        raise AssertionError("unknown label was accepted")


def test_ai_detector_uses_transformer_when_available():
    transformer = AITextClassifier(pipeline_factory=lambda *a, **k: _FakePipeline("ChatGPT", 0.95))
    detector = AIDetector(transformer=transformer)
    result = detector.analyze(AI_TEXT)
    assert result.label == AI_LABEL
    assert result.ai_probability == 95.0
    assert "classifier" in result.method.lower()
    assert "heuristic" in result.span_method.lower()
    assert result.span_method != result.method


def test_ai_span_method_is_labelled_when_classifier_and_spans_disagree():
    transformer = AITextClassifier(pipeline_factory=lambda *a, **k: _FakePipeline("Human", 0.95))
    detector = Detector(
        Settings(enable_web_check=False),
        transformer=FakeModel("Real", 80.0),
        ai_detector=AIDetector(transformer=transformer),
    )
    verdict = detector.analyze(AI_TEXT)
    assert verdict.label == "Real"
    assert verdict.ai_generated is not None
    assert verdict.ai_generated["label"] == HUMAN_LABEL
    assert verdict.ai_generated["ai_probability"] == 5.0
    assert "classifier" in verdict.ai_generated["method"].lower()
    assert "heuristic" in verdict.ai_generated["span_method"].lower()
    ai_step = next(step for step in verdict.trail if step["stage"] == "ai")
    assert "sentence flags from" in ai_step["detail"]
    assert "AI likelihood 5.0%" in ai_step["detail"]
    assert verdict.ai_generated["method"] in ai_step["detail"]


class _FailingClassifier:
    model_name = "broken-model"

    def classify(self, _text: str):
        raise AIUnavailable("no model")


def test_ai_detector_falls_back_to_heuristic():
    detector = AIDetector(transformer=_FailingClassifier())  # type: ignore[arg-type]
    result = detector.analyze(HUMAN_TEXT)
    assert result.label == HUMAN_LABEL
    assert "heuristic" in result.method.lower()


def test_ai_stage_does_not_change_fake_verdict():
    detector = Detector(
        Settings(),
        transformer=FakeModel("Fake", 90.0),
        web_checker=None,
    )
    verdict = detector.analyze(AI_TEXT)
    assert verdict.label == "Fake"
    assert verdict.method == "RoBERTa deep learning"
    assert verdict.ai_generated is not None
    assert verdict.ai_generated["label"] == AI_LABEL
    stages = {step["stage"]: step["status"] for step in verdict.trail}
    assert stages["ai"] == "info"


def test_ai_stage_does_not_change_real_verdict():
    detector = Detector(Settings(), transformer=FakeModel("Real", 80.0))
    verdict = detector.analyze(HUMAN_TEXT)
    assert verdict.label == "Real"
    assert verdict.ai_generated is not None
    assert verdict.ai_generated["label"] == HUMAN_LABEL


def test_disabled_ai_stage_is_skipped():
    settings = Settings(enable_ai_check=False)
    detector = Detector(settings, transformer=FakeModel("Real", 80.0))
    verdict = detector.analyze(NEWS_TEXT)
    assert verdict.ai_generated is None
    stages = {step["stage"]: step["status"] for step in verdict.trail}
    assert stages["ai"] == "skipped"


def test_ai_stage_records_error_without_breaking_the_verdict():
    class BrokenAI:
        def analyze(self, _text: str):
            raise RuntimeError("boom")

    detector = Detector(
        Settings(),
        transformer=FakeModel("Real", 80.0),
        ai_detector=BrokenAI(),  # type: ignore[arg-type]
    )
    verdict = detector.analyze(NEWS_TEXT)
    assert verdict.label == "Real"
    assert verdict.ai_generated is None
    stages = {step["stage"]: step["status"] for step in verdict.trail}
    assert stages["ai"] == "error"


def test_engine_status_includes_ai_check():
    detector = Detector(Settings(), transformer=FakeModel())
    assert detector.engine_status()["ai"] == "ready"
    off_detector = Detector(Settings(enable_ai_check=False), transformer=FakeModel())
    assert off_detector.engine_status()["ai"] == "off"
