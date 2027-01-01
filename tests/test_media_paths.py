from __future__ import annotations

import base64
import sys
import types
from pathlib import Path

import pytest

from fnd import media
from fnd.config import Settings
from fnd.media import (
    MediaFormatError,
    MediaTooLarge,
    analyze_media,
    analyze_media_base64,
)

PNG = b"\x89PNG\r\n\x1a\n" + b"body"


def _install_fake_pil(monkeypatch) -> types.ModuleType:
    fake_pil = types.ModuleType("PIL")
    fake_image = types.ModuleType("PIL.Image")
    fake_pil.Image = fake_image
    monkeypatch.setitem(sys.modules, "PIL", fake_pil)
    monkeypatch.setitem(sys.modules, "PIL.Image", fake_image)
    return fake_image


class _FakeImage:
    def __init__(self) -> None:
        self.closed = False

    def convert(self, _mode: str):
        return self

    def close(self) -> None:
        self.closed = True


def test_classify_media_type_content_type_takes_precedence():
    assert media.classify_media_type("x.bin", b"raw", "IMAGE/JPEG") == "image"
    assert media.classify_media_type("x.bin", b"raw", "video/mp4") == "video"
    assert media.classify_media_type("x.bin", b"raw", "audio/mpeg") == "audio"


def test_classify_media_type_magic_bytes():
    assert media.classify_media_type("", b"\xff\xd8\xff\xe0body") == "image"
    assert media.classify_media_type("", PNG) == "image"
    assert media.classify_media_type("", b"GIF87a-body") == "image"
    assert media.classify_media_type("", b"GIF89a-body") == "image"
    assert media.classify_media_type("", b"RIFF\x00\x00\x00\x00WEBPVP8 ") == "image"
    assert media.classify_media_type("", b"\x1a\x45\xdf\xa3body") == "video"
    assert media.classify_media_type("", b"RIFF\x00\x00\x00\x00WAVEfmt ") == "audio"
    assert media.classify_media_type("", b"ID3\x04body") == "audio"
    assert media.classify_media_type("", b"\xff\xfb\x90\x00") == "audio"
    assert media.classify_media_type("", b"OggS-body") == "audio"
    assert media.classify_media_type("", b"fLaC-body") == "audio"


def test_classify_media_type_falls_back_to_filename_and_unknown(monkeypatch):
    assert media.classify_media_type("photo.jpg", b"") == "image"
    assert media.classify_media_type("clip.mov", b"") == "video"
    assert media.classify_media_type("sound.mp3", b"") == "audio"
    # Host mimetypes tables map some suffixes differently (for example .3gp is
    # audio/3gpp on some Linux images), so pin the guessed-type branches.
    guessed = {
        "icon.ico": "image/vnd.microsoft.icon",
        "clip.3gp": "video/3gpp",
        "sound.weba": "audio/webm",
    }
    monkeypatch.setattr(
        media.mimetypes,
        "guess_type",
        lambda name: (guessed.get(name), None),
    )
    assert media.classify_media_type("icon.ico", b"") == "image"
    assert media.classify_media_type("clip.3gp", b"") == "video"
    assert media.classify_media_type("sound.weba", b"") == "audio"
    assert media.classify_media_type("notes.txt", b"content") == "unknown"
    assert media.classify_media_type("", b"") == "unknown"
    assert media.classify_media_type("mystery", b"\x00\x01\x02") == "unknown"


def test_label_helpers_and_probability_labels():
    assert media._label_tokens("") == set()
    assert media._label_tokens(None) == set()
    assert media._label_tokens("Portrait / 100% Real") == {"portrait", "100", "real"}
    assert media._label_is_ai("portrait") is False
    assert media._label_is_ai("AI generated portrait") is True
    assert media._label_is_ai("artificial-intelligence art") is True
    assert media._label_is_real("Authentic") is True
    assert media._label_is_real("natural scene") is True
    assert media._label_is_real("synthetic") is False
    assert media._probability_label(70) == "AI-generated"
    assert media._probability_label(100) == "AI-generated"
    assert media._probability_label(35) == "Human-created"
    assert media._probability_label(0) == "Human-created"
    assert media._probability_label(35.1) == "Uncertain"
    assert media._probability_label(69.9) == "Uncertain"


def test_frame_timestamps_short_long_missing_and_tiny():
    assert media._frame_timestamps(None, 3) == [0.0, 5.0, 10.0]
    assert media._frame_timestamps(0, 2) == [0.0, 5.0]
    assert media._frame_timestamps(-4, 2) == [0.0, 5.0]
    assert media._frame_timestamps(2.0, 4) == [0.25, 0.75, 1.25, 1.75]
    assert media._frame_timestamps(3600.0, 2) == [900.0, 2700.0]
    tiny = media._frame_timestamps(0.01, 3)
    assert len(tiny) == 3 and all(0.0 <= stamp <= 0.01 for stamp in tiny)
    assert media._format_timestamp(-5) == "00:00"
    assert media._format_timestamp(65) == "01:05"


def test_analyze_media_validation_errors():
    with pytest.raises(ValueError, match="empty"):
        analyze_media("a.png", None)
    with pytest.raises(ValueError, match="empty"):
        analyze_media("a.png", b"")
    with pytest.raises(MediaTooLarge):
        analyze_media("a.png", b"12345", settings=Settings(max_media_bytes=4))


def test_analyze_media_base64_round_trip_and_invalid():
    report = analyze_media_base64("a.png", base64.b64encode(PNG).decode())
    assert report["media_type"] == "image"
    with pytest.raises(MediaFormatError):
        analyze_media_base64("a.png", "not base64!!")
    with pytest.raises(ValueError, match="empty"):
        analyze_media_base64("a.png", "")


def test_analyze_media_disables_c2pa_and_adds_audio_note():
    report = analyze_media(
        "voice.mp3", b"ID3audio", settings=Settings(enable_c2pa=False)
    )
    assert report["media_type"] == "audio"
    assert report["c2pa"]["reason"] == "disabled"
    assert any("Audio results" in note for note in report["notes"])


def test_analyze_media_normalizes_detector_contract(monkeypatch):
    payload = {
        "ai_probability": 85.0,
        "regions": [{"x": 1}],
        "timestamps": [{"start": "00:00"}],
        "segments": ["intro"],
    }
    monkeypatch.setattr(media, "_remote_detector", lambda *_args: payload)
    settings = Settings(media_detector_endpoint="http://127.0.0.1:9999/detect")
    report = analyze_media("clip.mp4", b"video", settings=settings)
    assert report["ai_probability"] == 85.0
    assert report["label"] == "AI-generated"
    assert report["method"] == "External detector"
    assert report["manipulation"] == {
        "regions": [{"x": 1}],
        "timestamps": [{"start": "00:00"}],
        "segments": ["intro"],
    }

    for probability, label in ((20.0, "Human-created"), (50.0, "Uncertain")):
        monkeypatch.setattr(
            media, "_remote_detector", lambda *_args, p=probability: {"ai_probability": p}
        )
        assert analyze_media("a.png", PNG, settings=settings)["label"] == label

    monkeypatch.setattr(media, "_remote_detector", lambda *_args: {"ai_probability": "high"})
    report = analyze_media("a.png", PNG, settings=settings)
    assert report["ai_probability"] is None
    assert report["label"] == "Uncertain"

    monkeypatch.setattr(
        media, "_remote_detector", lambda *_args: {"error": "Remote media detector request failed."}
    )
    report = analyze_media("a.png", PNG, settings=settings)
    assert any("Detector error" in finding for finding in report["findings"])


def test_findings_covers_c2pa_metadata_and_detector_branches():
    c2pa = {
        "found": True,
        "claim_generator": "Tool 1",
        "digital_source_type": "trainedAlgorithmicMedia",
        "training_mining": True,
        "validation_status": "valid",
        "actions": [
            {"action": "c2pa.created"},
            {"action": "c2pa.created"},
            {"action": "c2pa.edited"},
            {"action": None},
        ],
        "available": False,
    }
    metadata = {"image": {"error": "too big", "exif": {"Software": "GIMP"}}}
    findings = media._findings(
        "image", c2pa, metadata, {"ai_probability": 55.0, "label": "Uncertain"}
    )
    assert any("created with Tool 1" in finding for finding in findings)
    assert "C2PA digital source type: trainedAlgorithmicMedia" in findings
    assert "C2PA training and mining assertion present" in findings
    assert "C2PA validation status: valid" in findings
    assert "C2PA edit history: c2pa.created, c2pa.edited" in findings
    assert "Install c2pa-python to verify Content Credentials signatures." in findings
    assert "Image rejected: too big" in findings
    assert "EXIF camera or software metadata is present." in findings
    assert any("Detector AI likelihood: 55.0%" in finding for finding in findings)

    findings = media._findings(
        "video",
        {"found": True, "actions": [{"action": None}]},
        {"image": {"exif": {"DateTime": "2026-01-01"}}},
        None,
    )
    assert "C2PA Content Credentials manifest found" in findings
    assert "EXIF camera or software metadata is present." in findings

    findings = media._findings(
        "image", {"found": False}, {"image": {}}, {"error": "boom"}
    )
    assert "No C2PA manifest: not checked" in findings
    assert "No EXIF camera or software metadata was found." in findings
    assert "Detector error: boom" in findings


def test_extract_video_frames_failure_paths(monkeypatch):
    monkeypatch.setattr(media.shutil, "which", lambda _name: "/usr/bin/ffmpeg")
    monkeypatch.setattr(
        media.subprocess,
        "run",
        lambda *_args, **_kwargs: types.SimpleNamespace(returncode=1),
    )
    assert (
        media._extract_video_frames(
            b"video", "clip.mp4", {"av": {"duration": "not-a-number"}}, max_frames=1
        )
        == []
    )

    def empty_frame(command, **_kwargs):
        Path(command[-1]).write_bytes(b"")
        return types.SimpleNamespace(returncode=0)

    monkeypatch.setattr(media.subprocess, "run", empty_frame)
    assert media._extract_video_frames(b"video", "clip.mp4", {}, max_frames=1) == []

    def boom(*_args, **_kwargs):
        raise RuntimeError("ffmpeg failed")

    monkeypatch.setattr(media.subprocess, "run", boom)
    assert (
        media._extract_video_frames(
            b"video", "clip.mp4", {"av": {"duration": "2"}}, max_frames=1
        )
        == []
    )


def test_local_video_detector_skips_failed_frames(monkeypatch):
    monkeypatch.setattr(
        media, "_extract_video_frames", lambda *_args, **_kwargs: [(1.0, b"a"), (2.0, b"b")]
    )
    monkeypatch.setattr(media, "_classify_image", lambda _data, _model: {"error": "bad"})
    assert "could not score" in media._local_video_detector(b"video", "clip.mp4", "m")["error"]

    def fake_classify(data, _model):
        if data == b"a":
            return {"score": 0.5}
        return {"error": "bad"}

    monkeypatch.setattr(media, "_classify_image", fake_classify)
    result = media._local_video_detector(b"video", "clip.mp4", "m")
    assert result["frames_analyzed"] == 1
    assert result["ai_probability"] == 50.0
    assert result["timestamps"] == []


def test_local_image_detector_propagates_errors(monkeypatch):
    monkeypatch.setattr(media, "_classify_image", lambda _data, _model: {"error": "model failed"})
    assert media._local_image_detector(b"image", "m") == {"error": "model failed"}


def test_remote_detector_handles_responses_and_errors(monkeypatch):
    calls = []
    responses = []

    class FakeResponse:
        def __init__(self, payload):
            self.payload = payload

        def raise_for_status(self):
            if isinstance(self.payload, Exception):
                raise self.payload

        def json(self):
            if isinstance(self.payload, Exception):
                raise self.payload
            return self.payload

    def fake_post(url, **kwargs):
        calls.append({"url": url, **kwargs})
        return FakeResponse(responses[-1])

    fake_requests = types.ModuleType("requests")
    fake_requests.post = fake_post
    monkeypatch.setitem(sys.modules, "requests", fake_requests)
    settings = Settings(
        media_detector_endpoint="http://example.test/detect",
        media_detector_api_key="test-key",
        decision_timeout=1.0,
    )

    responses.append({"ai_probability": 0.4})
    assert media._remote_detector("a.png", b"data", "image", settings) == {
        "ai_probability": 0.4
    }
    assert calls[-1]["headers"]["Authorization"] == "Bearer test-key"
    assert calls[-1]["files"]["file"][0] == "a.png"
    assert calls[-1]["data"] == {"media_type": "image"}

    responses.append(["not", "an", "object"])
    assert media._remote_detector("", b"data", "audio", settings) == {
        "error": "detector returned a non-object response"
    }
    assert calls[-1]["files"]["file"][0] == "upload.bin"

    responses.append(RuntimeError("connection refused"))
    assert media._remote_detector("a.png", b"data", "image", settings) == {
        "error": "Remote media detector request failed."
    }

    settings = Settings(media_detector_endpoint="http://example.test/detect")
    responses.append({"ok": True})
    media._remote_detector("a.png", b"data", "image", settings)
    assert "Authorization" not in calls[-1]["headers"]


def test_load_image_pipeline_caches_and_reports_missing(monkeypatch):
    monkeypatch.setattr(media, "_IMAGE_MODELS", {})
    monkeypatch.setitem(sys.modules, "transformers", None)
    with pytest.raises(RuntimeError, match="transformers is not installed"):
        media._load_image_pipeline("model-x")

    fake_transformers = types.ModuleType("transformers")
    calls = []

    def factory(task, model):
        calls.append((task, model))
        return object()

    fake_transformers.pipeline = factory
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)
    first = media._load_image_pipeline("model-x")
    second = media._load_image_pipeline("model-x")
    assert first is second
    assert calls == [("image-classification", "model-x")]


def test_classify_image_error_and_output_paths(monkeypatch):
    _install_fake_pil(monkeypatch)
    monkeypatch.setitem(sys.modules, "PIL", None)
    assert media._classify_image(b"image", "m") == {"error": "Pillow is not installed."}

    _install_fake_pil(monkeypatch)

    def fail_open(_stream):
        raise RuntimeError("unreadable")

    monkeypatch.setattr(media.provenance, "open_bounded_image", fail_open)
    assert media._classify_image(b"image", "m") == {"error": "Image could not be read."}

    image = _FakeImage()
    monkeypatch.setattr(media.provenance, "open_bounded_image", lambda _stream: image)

    def fail_pipeline(_model):
        raise RuntimeError("no model")

    monkeypatch.setattr(media, "_load_image_pipeline", fail_pipeline)
    assert media._classify_image(b"image", "m") == {
        "error": "Local image classifier failed."
    }
    assert image.closed is True

    class FakePipeline:
        def __init__(self, output):
            self.output = output

        def __call__(self, _image, top_k=5):
            return self.output

    monkeypatch.setattr(media, "_load_image_pipeline", lambda _model: FakePipeline(
        {"label": "ai", "score": 0.7}
    ))
    assert media._classify_image(b"image", "m")["score"] == 0.7

    monkeypatch.setattr(
        media,
        "_load_image_pipeline",
        lambda _model: FakePipeline([None, {"label": "portrait", "score": 0.8}]),
    )
    assert media._classify_image(b"image", "m")["score"] == 0.8

    monkeypatch.setattr(media, "_load_image_pipeline", lambda _model: FakePipeline([]))
    assert media._classify_image(b"image", "m") == {
        "error": "model returned no usable label"
    }
