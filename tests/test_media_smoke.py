from __future__ import annotations

import importlib.util
from pathlib import Path

from fnd.media import _probability_label

ROOT = Path(__file__).resolve().parents[1]


def _load_smoke():
    spec = importlib.util.spec_from_file_location(
        "media_smoke_under_test", ROOT / "scripts" / "media_smoke.py"
    )
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


media_smoke = _load_smoke()


def _result(media_type, score, label, *, timestamps=0):
    return {
        "media_type": media_type,
        "ai_probability": score,
        "label": label,
        "manipulation": {"timestamps": [{"start": 0.0, "end": 1.0}] * timestamps},
    }


def _results(ai_image, real_image, ai_video, real_video):
    return {
        "ai_image": ai_image,
        "real_image": real_image,
        "ai_video": ai_video,
        "real_video": real_video,
    }


def test_display_thresholds_match_media_module():
    for score in (0.0, 35.0, 35.1, 69.9, 70.0, 100.0):
        assert media_smoke.expected_label(score) == _probability_label(score)
    assert media_smoke.expected_label(70.0) == "AI-generated"
    assert media_smoke.expected_label(69.9) == "Uncertain"
    assert media_smoke.expected_label(35.0) == "Human-created"
    assert media_smoke.expected_label(35.1) == "Uncertain"


def test_strict_organika_smoke_results_pass():
    results = _results(
        _result("image", 100.0, "AI-generated"),
        _result("image", 0.1, "Human-created"),
        _result("video", 100.0, "AI-generated", timestamps=6),
        _result("video", 22.0, "Human-created"),
    )
    assert media_smoke.evaluate_results(results, "Organika/sdxl-detector") == []


def test_permissive_conservative_model_passes_with_uncertain_ai_samples():
    results = _results(
        _result("image", 44.5, "Uncertain"),
        _result("image", 1.3, "Human-created"),
        _result("video", 42.3, "Uncertain"),
        _result("video", 2.5, "Human-created"),
    )
    assert media_smoke.evaluate_results(results, "umm-maybe/AI-image-detector") == []


def test_strict_model_requires_ai_video_timestamps():
    results = _results(
        _result("image", 100.0, "AI-generated"),
        _result("image", 0.1, "Human-created"),
        _result("video", 100.0, "AI-generated"),
        _result("video", 22.0, "Human-created"),
    )
    failures = media_smoke.evaluate_results(results, "Organika/sdxl-detector")
    assert any("ai_video: expected flagged timestamp intervals" in item for item in failures)


def test_label_score_mismatch_and_reversed_scores_fail():
    results = _results(
        _result("image", 44.5, "AI-generated"),
        _result("image", 60.0, "AI-generated"),
        _result("video", 20.0, "Human-created"),
        _result("video", 30.0, "Human-created"),
    )
    failures = media_smoke.evaluate_results(results, "umm-maybe/AI-image-detector")
    assert any("ai_image: label 'AI-generated' disagrees with score 44.5%" in item for item in failures)
    assert any("real_image: label 'AI-generated' disagrees with score 60.0%" in item for item in failures)
    assert any("real_image: real sample was classified AI-generated" in item for item in failures)
    assert any("ai_video: AI sample was classified Human-created" in item for item in failures)
    assert any("ai_video: AI score 20.0% is not above real_video 30.0%" in item for item in failures)


def test_invalid_or_missing_results_fail():
    results = {
        "ai_image": _result("image", 44.5, "Uncertain"),
        "real_image": _result("video", 1.3, "Human-created", timestamps=1),
        "ai_video": _result("video", "bad", "Uncertain"),
    }
    failures = media_smoke.evaluate_results(results, "umm-maybe/AI-image-detector")
    assert any("real_image: media_type 'video' != 'image'" in item for item in failures)
    assert any("real_image: unexpected flagged timestamp intervals" in item for item in failures)
    assert any("ai_video: missing or invalid ai_probability 'bad'" in item for item in failures)
    assert any("real_video: no result" in item for item in failures)
