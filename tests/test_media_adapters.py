from __future__ import annotations

import io
import sys
import types
from pathlib import Path

import pytest

from fnd import media
from fnd.config import Settings
from fnd.media import analyze_media


def test_audio_window_bounds_cover_short_clips_tails_and_limits():
    assert media._audio_window_bounds(0) == []
    assert media._audio_window_bounds(-1) == []
    assert media._audio_window_bounds("not-a-number") == []
    assert media._audio_window_bounds(2.5) == [(0.0, 2.5)]
    assert media._audio_window_bounds(10.0, window=4.0, hop=2.0) == [
        (0.0, 4.0),
        (2.0, 6.0),
        (4.0, 8.0),
        (6.0, 10.0),
    ]
    assert media._audio_window_bounds(9.0, window=4.0, hop=2.0) == [
        (0.0, 4.0),
        (2.0, 6.0),
        (4.0, 8.0),
        (5.0, 9.0),
    ]
    assert media._audio_window_bounds(10.0, window=4.0, hop=2.0, max_windows=2) == [
        (0.0, 4.0),
        (6.0, 10.0),
    ]
    assert media._audio_window_bounds(10.0, window=4.0, hop=2.0, max_windows=1) == [
        (0.0, 4.0)
    ]


def test_decode_audio_pcm_requires_ffmpeg(monkeypatch):
    monkeypatch.setattr(media.shutil, "which", lambda _name: None)
    assert media._decode_audio_pcm(b"audio") == b""


def test_decode_audio_pcm_builds_bounded_ffmpeg_command(monkeypatch):
    monkeypatch.setattr(media.shutil, "which", lambda _name: "/usr/bin/ffmpeg")
    commands = []

    def fake_run(command, **kwargs):
        commands.append((command, kwargs))
        temp_path = Path(command[command.index("-i") + 1])
        assert temp_path.read_bytes() == b"audio-bytes"
        return types.SimpleNamespace(returncode=0, stdout=b"\x01\x00" * 800)

    monkeypatch.setattr(media.subprocess, "run", fake_run)
    assert media._decode_audio_pcm(b"audio-bytes") == b"\x01\x00" * 800
    command, kwargs = commands[0]
    assert command[0] == "ffmpeg"
    assert "-nostdin" in command
    assert command[command.index("-t") + 1] == str(int(media._LOCAL_AUDIO_MAX_SECONDS))
    assert command[command.index("-ac") + 1] == "1"
    assert command[command.index("-ar") + 1] == "16000"
    assert command[command.index("-f") + 1] == "s16le"
    assert "-vn" in command and command[-1] == "pipe:1"
    assert kwargs["timeout"] == media._LOCAL_AUDIO_DECODE_TIMEOUT
    assert kwargs["check"] is False
    assert kwargs["capture_output"] is True
    assert not Path(command[command.index("-i") + 1]).exists()


def test_decode_audio_pcm_handles_failures(monkeypatch):
    monkeypatch.setattr(media.shutil, "which", lambda _name: "/usr/bin/ffmpeg")
    monkeypatch.setattr(
        media.subprocess,
        "run",
        lambda *_args, **_kwargs: types.SimpleNamespace(returncode=1, stdout=b"partial"),
    )
    assert media._decode_audio_pcm(b"audio") == b""

    def timeout(*_args, **_kwargs):
        raise media.subprocess.TimeoutExpired("ffmpeg", 20.0)

    monkeypatch.setattr(media.subprocess, "run", timeout)
    assert media._decode_audio_pcm(b"audio") == b""

    def boom(*_args, **_kwargs):
        raise RuntimeError("ffmpeg failed")

    monkeypatch.setattr(media.subprocess, "run", boom)
    assert media._decode_audio_pcm(b"audio") == b""


def test_load_audio_pipeline_caches_and_reports_missing(monkeypatch):
    monkeypatch.setattr(media, "_AUDIO_MODELS", {})
    monkeypatch.setitem(sys.modules, "transformers", None)
    with pytest.raises(RuntimeError, match="transformers is not installed"):
        media._load_audio_pipeline("audio-model-x")

    fake_transformers = types.ModuleType("transformers")
    calls = []

    def factory(task, model):
        calls.append((task, model))
        return object()

    fake_transformers.pipeline = factory
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)
    first = media._load_audio_pipeline("audio-model-x")
    second = media._load_audio_pipeline("audio-model-x")
    assert first is second
    assert calls == [("audio-classification", "audio-model-x")]


def test_local_audio_detector_scores_windows_and_flags_timestamps(monkeypatch):
    class FakeWaveform:
        def __init__(self, length):
            self.length = length

        def __getitem__(self, key):
            start, stop, step = key.indices(self.length)
            return [0.0] * max(0, len(range(start, stop, step)))

    class FakePipeline:
        def __init__(self):
            self.calls = []

        def __call__(self, inputs, top_k=5):
            self.calls.append((inputs, top_k))
            scores = (0.95, 0.10, 0.80)
            score = scores[min(len(self.calls) - 1, len(scores) - 1)]
            return [
                {"label": "fake", "score": score},
                {"label": "real", "score": round(1.0 - score, 2)},
            ]

    monkeypatch.setattr(media, "_decode_audio_pcm", lambda _data: b"\x00\x00" * (16000 * 8))
    monkeypatch.setattr(media, "_pcm_to_waveform", lambda _pcm: FakeWaveform(16000 * 8))
    pipeline = FakePipeline()
    monkeypatch.setattr(media, "_load_audio_pipeline", lambda _model: pipeline)

    result = media._local_audio_detector(
        b"audio-bytes", "voice.wav", "fake-audio-model", {"av": {"duration": "8"}}
    )
    assert result["ai_probability"] == 95.0
    assert result["label"] == "AI-generated"
    assert "fake-audio-model" in result["method"]
    assert "3 segments" in result["method"]
    assert result["segments_analyzed"] == 3
    assert [segment["start_seconds"] for segment in result["segments"]] == [0.0, 2.0, 4.0]
    assert [segment["end_seconds"] for segment in result["segments"]] == [4.0, 6.0, 8.0]
    assert [round(segment["score"], 2) for segment in result["segments"]] == [0.95, 0.1, 0.8]
    assert result["segments"][0]["start"] == "00:00"
    assert result["segments"][0]["end"] == "00:04"
    assert [item["start_seconds"] for item in result["timestamps"]] == [0.0, 4.0]
    assert result["raw"] == result["segments"]
    assert len(pipeline.calls) == 3
    for inputs, top_k in pipeline.calls:
        assert top_k == 5
        assert inputs["sampling_rate"] == 16000
        assert len(inputs["raw"]) == 64000


def test_local_audio_detector_handles_decode_waveform_and_model_failures(monkeypatch):
    monkeypatch.setattr(media, "_decode_audio_pcm", lambda _data: b"")
    result = media._local_audio_detector(b"audio", "voice.wav", "m")
    assert "could not decode audio" in result["error"]
    assert "FFmpeg" in result["error"]

    monkeypatch.setattr(media, "_decode_audio_pcm", lambda _data: b"\x00\x00" * 2)

    def no_numpy(_pcm):
        raise RuntimeError("numpy is not installed.")

    monkeypatch.setattr(media, "_pcm_to_waveform", no_numpy)
    assert media._local_audio_detector(b"audio", "voice.wav", "m") == {
        "error": "Local audio classifier failed."
    }

    monkeypatch.setattr(media, "_pcm_to_waveform", lambda _pcm: [0.0, 0.0])

    def no_model(_model):
        raise RuntimeError("no model")

    monkeypatch.setattr(media, "_load_audio_pipeline", no_model)
    assert media._local_audio_detector(b"audio", "voice.wav", "m") == {
        "error": "Local audio classifier failed."
    }


def test_local_audio_detector_skips_failed_windows(monkeypatch):
    class FakeWaveform:
        def __len__(self):
            return 16000 * 8

        def __getitem__(self, key):
            start, stop, step = key.indices(len(self))
            return [0.0] * max(0, len(range(start, stop, step)))

    class FakePipeline:
        def __init__(self):
            self.calls = 0

        def __call__(self, _inputs, top_k=5):
            self.calls += 1
            if self.calls == 1:
                raise RuntimeError("bad window")
            if self.calls == 2:
                return []
            return [{"label": "spoof", "score": 0.8}, {"label": "bonafide", "score": 0.2}]

    monkeypatch.setattr(media, "_decode_audio_pcm", lambda _data: b"\x00\x00" * (16000 * 8))
    monkeypatch.setattr(media, "_pcm_to_waveform", lambda _pcm: FakeWaveform())
    monkeypatch.setattr(media, "_load_audio_pipeline", lambda _model: FakePipeline())
    result = media._local_audio_detector(b"audio", "voice.wav", "m")
    assert result["segments_analyzed"] == 1
    assert result["ai_probability"] == 80.0
    assert result["label"] == "AI-generated"
    assert len(result["timestamps"]) == 1

    class AllBad:
        def __call__(self, _inputs, top_k=5):
            raise RuntimeError("bad window")

    monkeypatch.setattr(media, "_load_audio_pipeline", lambda _model: AllBad())
    assert "could not score" in media._local_audio_detector(b"audio", "voice.wav", "m")["error"]


def test_analyze_media_uses_local_audio_model(monkeypatch):
    calls = []

    def fake_audio(data, filename, model, metadata=None):
        calls.append((filename, model, metadata))
        return {
            "method": "Local audio classifier (fake-audio, 2 segments)",
            "ai_probability": 93.0,
            "label": "AI-generated",
            "segments": [
                {
                    "start": "00:00",
                    "end": "00:04",
                    "start_seconds": 0.0,
                    "end_seconds": 4.0,
                    "score": 0.93,
                }
            ],
            "timestamps": [
                {
                    "start": "00:00",
                    "end": "00:04",
                    "start_seconds": 0.0,
                    "end_seconds": 4.0,
                    "score": 0.93,
                }
            ],
            "segments_analyzed": 2,
        }

    monkeypatch.setattr(media, "_local_audio_detector", fake_audio)
    settings = Settings(media_audio_model="fake-audio", offline=False)
    result = analyze_media("voice.mp3", b"ID3audio", settings=settings)
    assert result["media_type"] == "audio"
    assert calls and calls[0][0:2] == ("voice.mp3", "fake-audio")
    assert isinstance(calls[0][2], dict)
    assert result["ai_probability"] == 93.0
    assert result["label"] == "AI-generated"
    assert result["method"].startswith("Local audio classifier")
    assert result["manipulation"]["segments"][0]["start_seconds"] == 0.0
    assert result["manipulation"]["timestamps"][0]["score"] == 0.93
    assert any("Detector AI likelihood" in finding for finding in result["findings"])
    assert any("120 seconds" in note for note in result["notes"])


def test_local_audio_percentage_is_not_scaled_again(monkeypatch):
    monkeypatch.setattr(
        media,
        "_local_audio_detector",
        lambda *_args: {
            "method": "Local audio classifier (fake-audio)",
            "ai_probability": 0.4,
            "label": "Human-created",
        },
    )
    settings = Settings(media_audio_model="fake-audio", offline=False)
    result = analyze_media("voice.wav", b"RIFF....WAVE", settings=settings)
    assert result["ai_probability"] == 0.4
    assert result["label"] == "Human-created"


def test_analyze_media_audio_detector_selection(monkeypatch):
    def fail(*_args, **_kwargs):
        raise AssertionError("detector must not run")

    monkeypatch.setattr(media, "_local_audio_detector", fail)
    offline = analyze_media(
        "voice.mp3",
        b"ID3audio",
        settings=Settings(media_audio_model="fake-audio", offline=True),
    )
    assert offline["ai_probability"] is None
    assert offline["label"] == "Unknown"

    # The image model setting alone must not score audio files.
    image_only = analyze_media(
        "voice.mp3",
        b"ID3audio",
        settings=Settings(media_image_model="fake-image", offline=False),
    )
    assert image_only["ai_probability"] is None

    calls = []

    def fake_remote(*_args):
        calls.append("remote")
        return {"ai_probability": 0.5}

    monkeypatch.setattr(media, "_remote_detector", fake_remote)
    remote = analyze_media(
        "voice.mp3",
        b"ID3audio",
        settings=Settings(
            media_detector_endpoint="http://127.0.0.1:9999/detect",
            media_audio_model="fake-audio",
            offline=False,
        ),
    )
    assert calls == ["remote"]
    assert remote["ai_probability"] == 50.0
    assert remote["label"] == "Uncertain"


def test_analyze_media_local_audio_model_ignored_for_images(monkeypatch):
    def fail(*_args, **_kwargs):
        raise AssertionError("audio detector must not run on images")

    monkeypatch.setattr(media, "_local_audio_detector", fail)
    result = analyze_media(
        "sample.png",
        b"\x89PNG\r\n\x1a\nbody",
        content_type="image/png",
        settings=Settings(media_audio_model="fake-audio", offline=False),
    )
    assert result["media_type"] == "image"
    assert result["ai_probability"] is None


def test_analyze_media_reverse_lookup_for_images(monkeypatch):
    calls = {}
    matches = [
        {
            "source": "Example archive",
            "url": "https://example.org/original.jpg",
            "score": 0.97,
            "title": "Original photo",
        }
    ]

    def fake_lookup(phash, endpoint, *, api_key="", timeout=3.0):
        calls.update(phash=phash, endpoint=endpoint, api_key=api_key, timeout=timeout)
        return {"checked": True, "available": True, "matches": matches, "reason": "ok"}

    monkeypatch.setattr(media.provenance, "perceptual_hash", lambda _data: "0123456789abcdef")
    monkeypatch.setattr(media.reverse_image, "lookup", fake_lookup)
    settings = Settings(
        offline=False,
        media_reverse_lookup_endpoint="http://127.0.0.1:8030/lookup",
        media_reverse_lookup_api_key="lookup-key",
        media_reverse_lookup_timeout=2.5,
    )
    result = analyze_media(
        "photo.png",
        b"\x89PNG\r\n\x1a\nbody",
        content_type="image/png",
        settings=settings,
    )
    assert calls == {
        "phash": "0123456789abcdef",
        "endpoint": "http://127.0.0.1:8030/lookup",
        "api_key": "lookup-key",
        "timeout": 2.5,
    }
    assert result["reverse_lookup"]["matches"] == matches
    assert any(
        "Reverse-image lookup found 1 similar image(s)" in item for item in result["findings"]
    )
    assert any("does not prove" in note for note in result["notes"])


def test_reverse_lookup_is_opt_in_offline_and_images_only(monkeypatch):
    def fail(*_args, **_kwargs):
        raise AssertionError("reverse lookup must not run")

    monkeypatch.setattr(media.provenance, "perceptual_hash", lambda _data: "0123456789abcdef")
    monkeypatch.setattr(media.reverse_image, "lookup", fail)

    default_result = analyze_media(
        "photo.png", b"\x89PNG\r\n\x1a\nbody", content_type="image/png", settings=Settings()
    )
    assert default_result["reverse_lookup"] is None

    offline = analyze_media(
        "photo.png",
        b"\x89PNG\r\n\x1a\nbody",
        content_type="image/png",
        settings=Settings(
            offline=True, media_reverse_lookup_endpoint="http://127.0.0.1:8030/lookup"
        ),
    )
    assert offline["reverse_lookup"] is None

    video = analyze_media(
        "clip.mp4",
        b"not-a-video",
        settings=Settings(
            offline=False, media_reverse_lookup_endpoint="http://127.0.0.1:8030/lookup"
        ),
    )
    assert video["media_type"] == "video"
    assert video["reverse_lookup"] is None


def test_reverse_lookup_findings_cover_no_match_and_unavailable():
    base = {"found": False}
    no_match = media._findings(
        "image",
        base,
        {},
        None,
        {"checked": True, "available": True, "matches": [], "reason": "no matches"},
    )
    assert "Reverse-image lookup found no matching image in the configured index." in no_match

    unavailable = media._findings(
        "image",
        base,
        {},
        None,
        {"checked": True, "available": False, "matches": [], "reason": "index unavailable"},
    )
    assert "Reverse-image lookup unavailable: index unavailable." in unavailable

    no_reason = media._findings(
        "image",
        base,
        {},
        None,
        {"checked": True, "available": False, "matches": [], "reason": ""},
    )
    assert "Reverse-image lookup unavailable: index unavailable." in no_reason


def _build_test_app(settings: Settings):
    from helpers import FakeModel

    from fnd.app import create_app
    from fnd.detector import Detector

    app = create_app(settings, detector=Detector(settings, transformer=FakeModel()))
    app.config.update(TESTING=True)
    return app


def test_media_api_and_page_render_reverse_lookup(monkeypatch):
    match = {
        "source": "Example archive",
        "url": "https://example.org/original.jpg",
        "score": 0.97,
        "title": "Original photo",
    }
    monkeypatch.setattr(media.provenance, "perceptual_hash", lambda _data: "0123456789abcdef")
    monkeypatch.setattr(
        media.reverse_image,
        "lookup",
        lambda *_args, **_kwargs: {
            "checked": True,
            "available": True,
            "matches": [match],
            "reason": "ok",
        },
    )
    settings = Settings(
        enable_web_check=False,
        enable_ai_check=False,
        media_reverse_lookup_endpoint="http://127.0.0.1:8030/lookup",
    )
    app = _build_test_app(settings)
    client = app.test_client()
    png = b"\x89PNG\r\n\x1a\nbody"

    api = client.post(
        "/api/analyze-media",
        data={"file": (io.BytesIO(png), "photo.png")},
        content_type="multipart/form-data",
    )
    assert api.status_code == 200
    payload = api.get_json()
    assert payload["reverse_lookup"]["matches"][0]["url"] == "https://example.org/original.jpg"
    assert payload["audit"]["provenance"]["reverse_lookup"]["matches"][0]["score"] == 0.97

    page = client.post(
        "/analyze-media",
        data={"file": (io.BytesIO(png), "photo.png")},
        content_type="multipart/form-data",
    )
    assert page.status_code == 200
    html = page.get_data(as_text=True)
    assert "Reverse-image lookup" in html
    assert "https://example.org/original.jpg" in html
    assert "Original photo" in html
    assert "similarity 0.97" in html


def test_media_page_renders_reverse_lookup_unavailable(monkeypatch):
    monkeypatch.setattr(media.provenance, "perceptual_hash", lambda _data: "0123456789abcdef")
    monkeypatch.setattr(
        media.reverse_image,
        "lookup",
        lambda *_args, **_kwargs: {
            "checked": True,
            "available": False,
            "matches": [],
            "reason": "index unavailable",
        },
    )
    settings = Settings(
        enable_web_check=False,
        enable_ai_check=False,
        media_reverse_lookup_endpoint="http://127.0.0.1:8030/lookup",
    )
    app = _build_test_app(settings)
    client = app.test_client()
    page = client.post(
        "/analyze-media",
        data={"file": (io.BytesIO(b"\x89PNG\r\n\x1a\nbody"), "photo.png")},
        content_type="multipart/form-data",
    )
    assert page.status_code == 200
    assert "Lookup unavailable: index unavailable." in page.get_data(as_text=True)


def test_settings_from_env_reads_media_adapter_settings(monkeypatch):
    monkeypatch.setenv("FND_MEDIA_AUDIO_MODEL", "audio-model")
    monkeypatch.setenv("FND_MEDIA_REVERSE_LOOKUP_ENDPOINT", "http://127.0.0.1:8030/lookup")
    monkeypatch.setenv("FND_MEDIA_REVERSE_LOOKUP_API_KEY", "lookup-key")
    monkeypatch.setenv("FND_MEDIA_REVERSE_LOOKUP_TIMEOUT", "1.5")
    settings = Settings.from_env()
    assert settings.media_audio_model == "audio-model"
    assert settings.media_reverse_lookup_endpoint == "http://127.0.0.1:8030/lookup"
    assert settings.media_reverse_lookup_api_key == "lookup-key"
    assert settings.media_reverse_lookup_timeout == 1.5
    assert settings.media_image_model == ""
    assert settings.media_detector_endpoint == ""
