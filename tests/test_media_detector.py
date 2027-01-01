from __future__ import annotations

from fnd import media
from fnd.config import Settings
from fnd.media import analyze_media


def _mp4_header(brand: bytes) -> bytes:
    return b"\x00\x00\x00\x18ftyp" + brand + b"\x00\x00\x00\x00"


def test_classify_mp4_audio_brands_without_content_type():
    assert media.classify_media_type("voice.m4a", _mp4_header(b"M4A ")) == "audio"
    assert media.classify_media_type("book.m4b", _mp4_header(b"M4B ")) == "audio"
    assert media.classify_media_type("recording", _mp4_header(b"M4A ")) == "audio"


def test_classify_audio_suffix_in_generic_mp4_container():
    assert media.classify_media_type("voice.M4A", _mp4_header(b"mp42")) == "audio"
    assert media.classify_media_type("voice.aac", _mp4_header(b"isom")) == "audio"
    assert media.classify_media_type("voice.m4a", _mp4_header(b"M4A "), "audio/mp4") == "audio"


def test_classify_mp4_video_and_other_media():
    assert media.classify_media_type("clip.mp4", _mp4_header(b"isom")) == "video"
    assert media.classify_media_type("clip.mp4", _mp4_header(b"mp42")) == "video"
    assert media.classify_media_type("unknown", _mp4_header(b"isom")) == "video"
    assert media.classify_media_type("picture.m4a", b"GIF89a") == "image"
    assert media.classify_media_type("clip.m4a", _mp4_header(b"isom"), "video/mp4") == "video"


def test_label_matching_is_token_aware():
    assert media._label_is_ai("AI-generated") is True
    assert media._label_is_ai("fake") is True
    assert media._label_is_ai("synthetic image") is True
    assert media._label_is_ai("portrait") is False
    assert media._label_is_ai("photograph") is False
    assert media._label_is_ai("spoofed") is True
    assert media._label_is_real("Real") is True
    assert media._label_is_real("human photo") is True
    assert media._label_is_real("bonafide") is True
    assert media._label_is_real("genuine speech") is True


def test_local_image_detector_maps_score_and_labels(monkeypatch):
    monkeypatch.setattr(
        media,
        "_classify_image",
        lambda _data, _model: {"score": 0.92, "raw": [{"label": "ai", "score": 0.92}]},
    )
    result = media._local_image_detector(b"image-bytes", "fake-image-model")
    assert result["ai_probability"] == 92.0
    assert result["label"] == "AI-generated"
    assert "fake-image-model" in result["method"]

    monkeypatch.setattr(media, "_classify_image", lambda _data, _model: {"score": 0.1})
    assert media._local_image_detector(b"image-bytes", "fake-image-model")["label"] == "Human-created"


def test_classify_image_inverts_real_class(monkeypatch):
    class FakePipeline:
        def __call__(self, _image, top_k=5):
            return [{"label": "real", "score": 0.8}, {"label": "ai", "score": 0.2}]

    import sys
    import types

    fake_pil = types.ModuleType("PIL")
    fake_image_module = types.ModuleType("PIL.Image")

    class FakeImage:
        @staticmethod
        def open(_stream):
            return FakeImage()

        def convert(self, _mode):
            return self

    fake_image_module.open = FakeImage.open
    fake_image_module.Image = FakeImage
    fake_pil.Image = fake_image_module
    monkeypatch.setitem(sys.modules, "PIL", fake_pil)
    monkeypatch.setitem(sys.modules, "PIL.Image", fake_image_module)
    monkeypatch.setattr(media, "_load_image_pipeline", lambda _model: FakePipeline())

    result = media._classify_image(b"image-bytes", "binary-model")
    assert result["score"] == 0.2
    assert result["raw"]


def test_analyze_media_uses_local_image_model(monkeypatch):
    calls = []

    def fake_local(data, model):
        calls.append((data, model))
        return {
            "method": "Local image classifier (fake-model)",
            "ai_probability": 88.0,
            "label": "AI-generated",
        }

    monkeypatch.setattr(media, "_local_image_detector", fake_local)
    settings = Settings(media_image_model="fake-model", offline=False)
    result = analyze_media(
        "sample.png",
        b"\x89PNG\r\n\x1a\n" + b"image-body",
        content_type="image/png",
        settings=settings,
    )
    assert calls and calls[0][1] == "fake-model"
    assert result["ai_probability"] == 88.0
    assert result["label"] == "AI-generated"
    assert any("Detector AI likelihood" in finding for finding in result["findings"])


def test_local_detector_percentage_is_not_scaled_again(monkeypatch):
    monkeypatch.setattr(
        media,
        "_local_image_detector",
        lambda _data, _model: {
            "method": "Local image classifier (fake-model)",
            "ai_probability": 0.1,
            "label": "Human-created",
        },
    )
    settings = Settings(media_image_model="fake-model", offline=False)
    result = analyze_media("sample.png", b"\x89PNG\r\n\x1a\nbody", settings=settings)
    assert result["ai_probability"] == 0.1
    assert result["label"] == "Human-created"


def test_remote_detector_fraction_is_scaled_to_percent(monkeypatch):
    monkeypatch.setattr(media, "_remote_detector", lambda *_args: {"ai_probability": 0.42})
    settings = Settings(media_detector_endpoint="http://127.0.0.1:9999/detect", offline=False)
    result = analyze_media("sample.png", b"\x89PNG\r\n\x1a\nbody", settings=settings)
    assert result["ai_probability"] == 42.0
    assert result["label"] == "Uncertain"


def test_analyze_media_skips_local_model_when_offline(monkeypatch):
    def fail(*_args, **_kwargs):
        raise AssertionError("detector must not run offline")

    monkeypatch.setattr(media, "_local_image_detector", fail)
    settings = Settings(media_image_model="fake-model", offline=True)
    result = analyze_media("sample.png", b"\x89PNG\r\n\x1a\nbody", settings=settings)
    assert result["ai_probability"] is None
    assert result["label"] == "Unknown"


def test_analyze_media_uses_local_video_model(monkeypatch):
    calls = []

    def fake_video(data, filename, model, metadata=None):
        calls.append((filename, model))
        return {
            "method": "Local video keyframe classifier (fake-model, 2 frames)",
            "ai_probability": 81.0,
            "label": "AI-generated",
            "timestamps": [{"start": "00:05", "end": "00:10", "score": 0.91}],
            "frames_analyzed": 2,
        }

    monkeypatch.setattr(media, "_local_video_detector", fake_video)
    settings = Settings(media_image_model="fake-model", offline=False)
    result = analyze_media("clip.mp4", b"not-a-real-video", settings=settings)
    assert result["media_type"] == "video"
    assert calls == [("clip.mp4", "fake-model")]
    assert result["ai_probability"] == 81.0
    assert result["manipulation"]["timestamps"][0]["start"] == "00:05"


def test_extract_video_frames_uses_lossless_png(monkeypatch):
    import types

    monkeypatch.setattr(media.shutil, "which", lambda _name: "/usr/bin/ffmpeg")
    commands = []

    def fake_run(command, **_kwargs):
        commands.append(command)
        # FFmpeg writes the frame to the last argument.
        from pathlib import Path

        Path(command[-1]).write_bytes(b"png-frame")
        return types.SimpleNamespace(returncode=0)

    monkeypatch.setattr(media.subprocess, "run", fake_run)
    frames = media._extract_video_frames(
        b"video-bytes", "clip.mp4", {"av": {"duration": "2"}}, max_frames=1
    )
    assert frames == [(1.0, b"png-frame")]
    assert commands and commands[0][-1].endswith(".png")
    assert "-q:v" not in commands[0]
    assert "-nostdin" in commands[0]
    assert "scale='min(1280,iw)':-2" in commands[0]


def test_extract_video_frames_total_budget_stops_sampling(monkeypatch):
    import types
    from pathlib import Path

    monkeypatch.setattr(media.shutil, "which", lambda _name: "/usr/bin/ffmpeg")
    # First call sets the deadline, second is frame 0's check, then the budget is gone.
    clock = iter([0.0, 0.0, 6.0])
    monkeypatch.setattr(media.time, "monotonic", lambda: next(clock, 6.0))
    commands = []
    timeouts = []

    def fake_run(command, **kwargs):
        commands.append(command)
        timeouts.append(kwargs["timeout"])
        Path(command[-1]).write_bytes(b"png")
        return types.SimpleNamespace(returncode=0)

    monkeypatch.setattr(media.subprocess, "run", fake_run)
    frames = media._extract_video_frames(
        b"video-bytes",
        "clip.mp4",
        {"av": {"duration": "12"}},
        max_frames=3,
        timeout=10.0,
        total_timeout=5.0,
    )
    assert frames == [(2.0, b"png")]
    assert len(commands) == 1
    assert timeouts == [5.0]
    assert "-nostdin" in commands[0]


def test_extract_video_frames_handles_timeout_and_partial_failure(monkeypatch, caplog):
    import subprocess
    import types
    from pathlib import Path

    caplog.set_level("INFO")
    monkeypatch.setattr(media.shutil, "which", lambda _name: "/usr/bin/ffmpeg")
    commands = []

    def fake_run(command, **kwargs):
        commands.append(command)
        if len(commands) == 1:
            raise subprocess.TimeoutExpired(command, kwargs["timeout"])
        if len(commands) == 3:
            return types.SimpleNamespace(returncode=1)
        Path(command[-1]).write_bytes(b"ok-frame")
        return types.SimpleNamespace(returncode=0)

    monkeypatch.setattr(media.subprocess, "run", fake_run)
    frames = media._extract_video_frames(
        b"video-bytes",
        "clip.mp4",
        {"av": {"duration": "9"}},
        max_frames=3,
        timeout=10.0,
        total_timeout=20.0,
    )
    assert frames == [(4.5, b"ok-frame")]
    assert len(commands) == 3
    assert all("-nostdin" in command for command in commands)
    temp_path = Path(commands[0][commands[0].index("-i") + 1])
    assert not temp_path.exists()
    assert "timed out at 1.50s" in caplog.text


def test_local_video_detector_handles_missing_ffmpeg(monkeypatch):
    monkeypatch.setattr(media.shutil, "which", lambda _name: None)
    result = media._local_video_detector(b"video", "clip.mp4", "fake-model")
    assert "FFmpeg" in result["error"]


def test_local_video_detector_aggregates_frames(monkeypatch):
    monkeypatch.setattr(
        media,
        "_extract_video_frames",
        lambda *_args, **_kwargs: [(5.0, b"frame-1"), (10.0, b"frame-2")],
    )

    def fake_classify(data, _model):
        return {"score": 0.9 if data == b"frame-2" else 0.2}

    monkeypatch.setattr(media, "_classify_image", fake_classify)
    result = media._local_video_detector(b"video", "clip.mp4", "fake-model")
    assert result["label"] == "AI-generated"
    assert result["ai_probability"] == 90.0
    assert result["frames_analyzed"] == 2
    assert len(result["timestamps"]) == 1
    assert result["timestamps"][0]["frame_time"] == 10.0


def test_oversized_image_rejected_without_decoding(monkeypatch):
    import sys
    import types

    from fnd import provenance

    fake_pil = types.ModuleType("PIL")
    fake_image_module = types.ModuleType("PIL.Image")
    fake_exif_module = types.ModuleType("PIL.ExifTags")
    fake_exif_module.TAGS = {}
    fake_image_module.MAX_IMAGE_PIXELS = 89_478_485

    class OversizedFakeImage:
        width = 200
        height = 200
        format = "PNG"
        mode = "RGB"
        info = {}
        closed = False

        def convert(self, _mode):
            raise AssertionError("oversized image must not be decoded")

        def getexif(self):
            return {}

        def close(self):
            self.closed = True

    opened = []

    def fake_open(_source):
        img = OversizedFakeImage()
        opened.append(img)
        return img

    fake_image_module.open = fake_open
    fake_pil.Image = fake_image_module
    fake_pil.ExifTags = fake_exif_module
    monkeypatch.setitem(sys.modules, "PIL", fake_pil)
    monkeypatch.setitem(sys.modules, "PIL.Image", fake_image_module)
    monkeypatch.setitem(sys.modules, "PIL.ExifTags", fake_exif_module)
    monkeypatch.setattr(provenance, "MAX_IMAGE_PIXELS", 10_000)
    monkeypatch.setattr(provenance, "MAX_IMAGE_DIMENSION", 1_000)

    classify = media._classify_image(b"fake-bytes", "fake-model")
    assert "error" in classify and "pixel limit" in classify["error"]
    assert fake_image_module.MAX_IMAGE_PIXELS == 89_478_485

    meta = provenance.extract_metadata(b"fake-bytes", "big.png")
    assert "pixel limit" in meta["image"]["error"]

    assert provenance.perceptual_hash(b"fake-bytes") is None
    assert all(img.closed for img in opened)

