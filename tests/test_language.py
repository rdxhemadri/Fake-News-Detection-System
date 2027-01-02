from __future__ import annotations

import pytest
from helpers import FakeModel

from fnd import language
from fnd.config import Settings
from fnd.detector import Detector

ENGLISH = (
    "The city council approved the new budget on Monday after a long debate. "
    "The plan includes funding for two new schools and a bus route."
)
HINDI = (
    "भारत सरकार ने आज नई योजना की घोषणा की है। इस योजना से किसानों को "
    "सीधा लाभ मिलेगा और ग्रामीण क्षेत्रों में निवेश बढ़ेगा।"
)
TAMIL = (
    "தமிழ்நாடு அரசு இன்று புதிய திட்டத்தை அறிவித்தது. இந்த திட்டம் "
    "மாணவர்களுக்கு கல்வி உதவி வழங்கும் என்று அமைச்சர் தெரிவித்தார்."
)
BENGALI = (
    "পশ্চিমবঙ্গ সরকার আজ নতুন প্রকল্প ঘোষণা করেছে। এই প্রকল্পে গ্রামের "
    "মানুষের জন্য আরও সুযোগ সুবিধা তৈরি হবে বলে জানানো হয়েছে।"
)


@pytest.mark.parametrize(
    ("text", "script", "code", "name"),
    [
        (ENGLISH, "Latin", "en", "Latin script"),
        (HINDI, "Devanagari", "hi", "Hindi/Marathi"),
        (TAMIL, "Tamil", "ta", "Tamil"),
        (BENGALI, "Bengali", "bn", "Bengali"),
        ("ગુજરાત સરકારે આજે નવી યોજના જાહેર કરી છે.", "Gujarati", "gu", "Gujarati"),
        ("తెలంగాణ ప్రభుత్వం ఈరోజు కొత్త పథకాన్ని ప్రకటించింది.", "Telugu", "te", "Telugu"),
        ("ಕರ್ನಾಟಕ ಸರ್ಕಾರ ಇಂದು ಹೊಸ ಯೋಜನೆ ಘೋಷಿಸಿದೆ.", "Kannada", "kn", "Kannada"),
        ("കേരള സർക്കാർ ഇന്ന് പുതിയ പദ്ധതി പ്രഖ്യാപിച്ചു.", "Malayalam", "ml", "Malayalam"),
        ("ਪੰਜਾਬ ਸਰਕਾਰ ਨੇ ਅੱਜ ਨਵੀਂ ਯੋਜਨਾ ਦਾ ਐਲਾਨ ਕੀਤਾ।", "Gurmukhi", "pa", "Punjabi"),
        ("ଓଡ଼ିଶା ସରକାର ଆଜି ନୂଆ ଯୋଜନା ଘୋଷଣା କଲେ।", "Odia", "or", "Odia"),
        ("الحكومة أعلنت اليوم عن خطة جديدة للتعليم.", "Arabic", "ar", "Arabic"),
        ("Правительство объявило сегодня о новой программе.", "Cyrillic", "ru", "Russian/Cyrillic"),
        ("Η κυβέρνηση ανακοίνωσε σήμερα ένα νέο πρόγραμμα.", "Greek", "el", "Greek"),
        ("รัฐบาลประกาศแผนใหม่ในวันนี้", "Thai", "th", "Thai"),
        ("정부가 오늘 새로운 계획을 발표했습니다.", "Hangul", "ko", "Korean"),
        ("政府は本日、新しい計画を発表しました。", "Japanese", "ja", "Japanese"),
        ("政府今天宣布了一项新计划。", "Han", "zh", "Chinese"),
    ],
)
def test_detect_language_reports_script_and_probable_language(text, script, code, name):
    report = language.detect_language(text)
    assert report["checked"] is True
    assert report["detected"] is True
    assert report["script"] == script
    assert report["language"] == code
    assert name in report["language_name"]
    assert report["english"] is (script == "Latin")
    if script == "Latin":
        assert 0.5 < report["confidence"] <= 0.95
        assert report["route"] == "english"
    else:
        assert report["confidence"] == 1.0
        assert report["route"] == "multilingual"
    assert report["method"] == language.METHOD


def test_detect_language_handles_empty_and_unknown_scripts():
    for text in ("", "12345 !!! 67890", "😀😀"):
        report = language.detect_language(text)
        assert report["checked"] is True
        assert report["detected"] is False
        assert report["script"] == "Unknown"
        assert report["language"] == "und"
        assert report["english"] is True
        assert report["confidence"] == 0.0
        assert "No letters detected" in language.language_summary(report)

    khmer = language.detect_language("រដ្ឋាភិបាលបានប្រកាសគម្រោងថ្មីនៅថ្ងៃនេះ។")
    assert khmer["detected"] is True
    assert khmer["english"] is False
    assert khmer["script"] == "Khmer"
    assert khmer["language"] == "und"
    assert khmer["language_name"] == "Khmer"


def test_detect_language_mixed_scripts_and_summary():
    mixed_english = ENGLISH + " भारत"
    report = language.detect_language(mixed_english)
    assert report["script"] == "Latin"
    assert report["english"] is True
    assert report["mixed"] is True
    assert "mixed scripts" in language.language_summary(report)
    assert "default English path" in language.language_summary(report)

    mixed_hindi = HINDI + " abc"
    report = language.detect_language(mixed_hindi)
    assert report["script"] == "Devanagari"
    assert report["english"] is False
    assert report["confidence"] < 1.0
    assert "non-English script" in language.language_summary(report)
    assert "English-only stages" not in language.language_summary(report)


def test_is_english_defaults_to_true_for_missing_report():
    assert language.is_english(None) is True
    assert language.is_english({}) is True
    assert language.is_english({"english": False}) is False
    assert language.is_english({"english": True}) is True


def test_english_path_records_language_and_keeps_pipeline_unchanged():
    model = FakeModel("Real", 82.0)
    verdict = Detector(Settings(), transformer=model).analyze(ENGLISH)
    assert verdict.label == "Real"
    assert model.calls
    stages = {step["stage"]: step for step in verdict.trail}
    assert stages["language"]["status"] == "info"
    assert "Latin script" in stages["language"]["detail"]
    assert verdict.decision["language"]["script"] == "Latin"
    assert verdict.decision["language"]["english"] is True


def test_non_english_input_skips_english_only_stages():
    class ExplodingDetector:
        def analyze(self, _text):
            raise AssertionError("English-only auxiliary detector must not run")

    class ExplodingGatekeeper:
        def classify_content(self, _text):
            raise AssertionError("English-only gatekeeper must not run")

        def checkworthy(self, _text, max_claims=5):
            raise AssertionError("English-only gatekeeper must not run")

    web_calls = []

    def web_checker(text):
        web_calls.append(text)
        raise AssertionError("English-only web stage must not run")

    model = FakeModel("Fake", 90.0)
    legacy = FakeModel("Real", 70.0)
    detector = Detector(
        Settings(
            enable_decision=True,
            enable_clickbait=True,
            enable_ai_check=True,
            enable_multilingual=False,
        ),
        transformer=model,
        legacy=legacy,
        web_checker=web_checker,
        ai_detector=ExplodingDetector(),
        clickbait_detector=ExplodingDetector(),
        gatekeeper=ExplodingGatekeeper(),
    )
    verdict = detector.analyze(HINDI)
    assert verdict.label == "Unknown"
    assert verdict.confidence == 0.0
    assert verdict.is_error is True
    assert "Devanagari" in verdict.reason
    assert "English-only" in verdict.reason
    assert "skipped" in verdict.reason.lower()
    assert model.calls == []
    assert legacy.calls == []
    assert web_calls == []
    assert verdict.claims == ()
    assert verdict.ai_generated is None
    assert verdict.clickbait is None
    assert verdict.decision["skipped"] == "english-only"
    assert verdict.decision["language"]["script"] == "Devanagari"
    stages = {step["stage"]: step for step in verdict.trail}
    assert stages["language"]["status"] == "info"
    assert "Hindi/Marathi" in stages["language"]["detail"]
    for stage in ("decision", "ai", "clickbait", "web", "transformer", "legacy"):
        assert stages[stage]["status"] == "skipped"
        assert "English-only" in stages[stage]["detail"]


def test_latin_mixed_input_still_uses_english_path():
    model = FakeModel("Fake", 77.0)
    detector = Detector(Settings(), transformer=model)
    verdict = detector.analyze(ENGLISH + " भारत")
    assert verdict.label == "Fake"
    assert model.calls


def test_tamil_and_bengali_abstain_without_calling_models():
    for text in (TAMIL, BENGALI):
        model = FakeModel("Fake", 90.0)
        verdict = Detector(Settings(), transformer=model).analyze(text)
        assert verdict.label == "Unknown"
        assert model.calls == []
        language_step = next(step for step in verdict.trail if step["stage"] == "language")
        assert language_step["status"] == "info"
        assert "non-English" in language_step["detail"]


@pytest.mark.parametrize(
    ("text", "code", "name"),
    [
        (
            "El gobierno anunció hoy una nueva medida para los ciudadanos. "
            "La medida incluye más fondos para la salud y la educación.",
            "es",
            "Spanish",
        ),
        (
            "Le gouvernement a annoncé aujourd'hui une nouvelle mesure pour les "
            "citoyens. Cette mesure comprend plus de fonds pour la santé.",
            "fr",
            "French",
        ),
        (
            "Die Regierung hat heute eine neue Maßnahme für die Bürger angekündigt. "
            "Die Maßnahme umfasst mehr Mittel für die Gesundheit.",
            "de",
            "German",
        ),
        (
            "O governo anunciou hoje uma nova medida para os cidadãos. "
            "A medida inclui mais fundos para a saúde e a educação.",
            "pt",
            "Portuguese",
        ),
        (
            "Pemerintah mengumumkan hari ini langkah baru untuk melindungi warga. "
            "Langkah ini mencakup lebih banyak dana untuk kesehatan.",
            "id",
            "Indonesian",
        ),
        (
            "Chính phủ hôm nay đã công bố biện pháp mới để bảo vệ người dân. "
            "Biện pháp này bao gồm nhiều kinh phí hơn cho y tế.",
            "vi",
            "Vietnamese",
        ),
    ],
)
def test_latin_script_non_english_routes_to_multilingual(text, code, name):
    report = language.detect_language(text)
    assert report["script"] == "Latin"
    assert report["detected"] is True
    assert report["english"] is False
    assert report["route"] == "multilingual"
    assert report["language"] == code
    assert name in report["language_name"]
    assert "Latin script" in report["language_name"]
    assert 0.4 <= report["confidence"] <= 0.9
    summary = language.language_summary(report)
    assert "multilingual route" in summary
    assert "default English path" not in summary


def test_short_or_ambiguous_latin_text_keeps_default_english_path():
    for text in ("Breaking: Council approves budget", "Omega XR-7 launch today"):
        report = language.detect_language(text)
        assert report["script"] == "Latin"
        assert report["english"] is True
        assert report["route"] == "english"
        assert report["language"] == "und"
        assert "default English path" in report["language_name"]
        assert report["confidence"] <= 0.55


def test_multilingual_route_uses_configured_verdict_model_and_skips_english_only():
    class ExplodingDetector:
        def analyze(self, _text):
            raise AssertionError("English-only auxiliary detector must not run")

    class ExplodingGatekeeper:
        def classify_content(self, _text):
            raise AssertionError("English-only gatekeeper must not run")

        def checkworthy(self, _text, max_claims=5):
            raise AssertionError("English-only gatekeeper must not run")

    web_calls = []

    def web_checker(text):
        web_calls.append(text)
        return None

    model = FakeModel("Fake", 90.0)
    multilingual = FakeModel("Real", 81.0)
    detector = Detector(
        Settings(enable_decision=True, enable_clickbait=True, enable_ai_check=True),
        transformer=model,
        legacy=FakeModel("Fake", 60.0),
        web_checker=web_checker,
        ai_detector=ExplodingDetector(),
        clickbait_detector=ExplodingDetector(),
        gatekeeper=ExplodingGatekeeper(),
        multilingual_transformer=multilingual,
    )
    verdict = detector.analyze(
        "El gobierno anunció hoy una nueva medida para los ciudadanos. "
        "La medida incluye más fondos para la salud y la educación."
    )
    assert verdict.label == "Real"
    assert verdict.method == "Multilingual transformer"
    assert multilingual.calls
    assert model.calls == []
    assert web_calls
    stages = {step["stage"]: step for step in verdict.trail}
    assert stages["language"]["status"] == "info"
    assert "multilingual route" in stages["language"]["detail"]
    assert stages["transformer"]["status"] == "skipped"
    assert stages["legacy"]["status"] == "skipped"
    assert stages["decision"]["status"] == "skipped"
    assert stages["ai"]["status"] == "skipped"
    assert stages["clickbait"]["status"] == "skipped"
    assert stages["multilingual_model"]["status"] == "hit"
    assert verdict.decision["skipped"] == "english-only"
    assert verdict.decision["route"] == "multilingual"


def test_multilingual_route_can_return_web_verdict():
    from fnd.web_check import Evidence, WebResult

    def web_checker(_text):
        return WebResult(
            label="Fake",
            confidence=84.0,
            reason="Fact-checkers report a correction about this claim.",
            evidence=[
                Evidence(
                    "snopes.com",
                    "https://www.snopes.com/fact-check/x",
                    "contradicts",
                    "Debunk",
                    "claim",
                    "false",
                    "fact_checker",
                )
            ],
        )

    detector = Detector(
        Settings(), transformer=FakeModel("Real", 90.0), web_checker=web_checker
    )
    verdict = detector.analyze(
        "Le gouvernement a annoncé aujourd'hui une nouvelle mesure pour les "
        "citoyens. Cette mesure comprend plus de fonds pour la santé."
    )
    assert verdict.label == "Fake"
    assert verdict.confidence == 84.0
    assert verdict.evidence[0]["source"] == "snopes.com"


def test_multilingual_route_without_model_or_evidence_abstains_honestly():
    model = FakeModel("Fake", 90.0)
    detector = Detector(Settings(), transformer=model)
    verdict = detector.analyze(
        "Le gouvernement a annoncé aujourd'hui une nouvelle mesure pour les "
        "citoyens. Cette mesure comprend plus de fonds pour la santé."
    )
    assert verdict.label == "Unknown"
    assert verdict.is_error is True
    assert "English-only stages were skipped" in verdict.reason
    assert "FND_MULTILINGUAL_TRANSFORMER_MODEL" in verdict.reason
    assert model.calls == []
    stages = {step["stage"]: step for step in verdict.trail}
    assert stages["multilingual_model"]["status"] == "skipped"
    assert "multilingual" in stages["language"]["detail"]


def test_multilingual_can_be_disabled_to_keep_phase_one_abstention():
    web_calls = []

    def web_checker(text):
        web_calls.append(text)
        return None

    detector = Detector(
        Settings(enable_multilingual=False),
        transformer=FakeModel("Fake", 90.0),
        web_checker=web_checker,
    )
    verdict = detector.analyze(HINDI)
    assert verdict.label == "Unknown"
    assert web_calls == []
    assert "English-only" in verdict.reason
    assert "multilingual" not in verdict.reason
    stages = {step["stage"]: step for step in verdict.trail}
    assert stages["web"]["status"] == "skipped"
    assert verdict.decision["route"] == "abstain"


def test_offline_multilingual_abstention_explains_offline_limits(monkeypatch):
    import os

    keys = ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE")
    old = {key: os.environ.get(key) for key in keys}
    for key in keys:
        monkeypatch.delenv(key, raising=False)
    try:
        detector = Detector(
            Settings(
                offline=True,
                enable_web_check=False,
                enable_agent=False,
                enable_satire_classifier=False,
            ),
            transformer=FakeModel("Fake", 90.0),
        )
        verdict = detector.analyze(HINDI)
    finally:
        for key, value in old.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
    assert verdict.label == "Unknown"
    assert verdict.is_error is True
    assert "live search is disabled offline" in verdict.reason
    assert "FND_MULTILINGUAL_TRANSFORMER_MODEL" in verdict.reason
    assert "English-only stages were skipped" in verdict.reason
    assert "enable live search" not in verdict.reason
