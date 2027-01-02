import os

import pytest

from fnd.clickbait import (
    ClickbaitDetector,
    HeuristicClickbaitDetector,
    TransformerClickbaitDetector,
)
from fnd.config import Settings


@pytest.fixture()
def detector():
    return HeuristicClickbaitDetector()


@pytest.mark.parametrize("text", ["", "   ", "\n\t"])
def test_empty_and_whitespace_text_is_uncertain(detector, text):
    result = detector.analyze(text)

    assert result["label"] == "uncertain"
    assert result["score"] == 0.0
    assert result["signals"] == []
    assert result["method"] == "Clickbait heuristic (offline)"


@pytest.mark.parametrize("text", ["Hi.", "Wow!", "Okay", "Yes?"])
def test_very_short_text_is_uncertain(detector, text):
    result = detector.analyze(text)

    assert result["label"] == "uncertain"
    assert result["score"] == 0.0
    assert result["signals"] == []


def test_emoji_only_text_is_uncertain(detector):
    result = detector.analyze("🔥🔥🔥")

    assert result["label"] == "uncertain"
    assert result["score"] == 0.0
    assert result["signals"] == []


def test_emoji_with_a_shouting_clickbait_headline_is_flagged(detector):
    result = detector.analyze("🔥 YOU WON'T BELIEVE THIS SHOCKING SECRET!!!")

    assert result["label"] == "clickbait"
    assert result["score"] == 1.0
    assert "many exclamation marks" in result["signals"]
    assert "all-caps words" in result["signals"]


def test_all_caps_plain_headline_is_noticed_but_not_clickbait(detector):
    result = detector.analyze(
        "THE CITY COUNCIL MET ON TUESDAY TO DISCUSS THE NEW BUDGET"
    )

    assert result["label"] == "uncertain"
    assert result["score"] == 0.25
    assert result["signals"] == ["all-caps words"]


def test_long_plain_prose_is_not_clickbait(detector):
    text = (
        "The library will stay open later on weekday evenings from next "
        "month. Staff said the change follows a survey of local residents, "
        "and the reading room will keep its usual opening hours at weekends."
    )

    result = detector.analyze(text)

    assert result["label"] == "not_clickbait"
    assert result["score"] == 0.0
    assert result["signals"] == []


def test_a_number_on_its_own_is_only_a_small_signal(detector):
    result = detector.analyze("Council approves 12 new buses for the city centre")

    assert result["label"] == "not_clickbait"
    assert result["score"] == 0.15
    assert result["signals"] == ["number in headline"]


def test_sensational_article_body_does_not_affect_neutral_headline(detector):
    headline = (
        "The central bank left interest rates unchanged on Thursday "
        "and said inflation remained within its target range."
    )
    article = "What happened next will blow your mind! You won't believe it!"

    result = detector.analyze(f"{headline} {article}")

    assert result == detector.analyze(f"{headline}\n{article}")
    assert result["label"] == "not_clickbait"


def test_a_question_headline_is_only_a_small_signal(detector):
    result = detector.analyze("Is this really the final decision???")

    assert result["label"] == "not_clickbait"
    assert result["score"] == 0.2
    assert result["signals"] == ["question headline"]


def test_offline_clickbait_from_settings_configures_hf_offline(monkeypatch):
    keys = ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE")
    for key in keys:
        monkeypatch.delenv(key, raising=False)
    try:
        detector = ClickbaitDetector.from_settings(
            Settings(offline=True, clickbait_model="org/clickbait-demo")
        )
        assert isinstance(detector.transformer, TransformerClickbaitDetector)
        assert detector.transformer.model_name == "org/clickbait-demo"
        assert os.environ["HF_HUB_OFFLINE"] == "1"
        assert os.environ["TRANSFORMERS_OFFLINE"] == "1"
    finally:
        for key in keys:
            os.environ.pop(key, None)
