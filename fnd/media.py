"""Multimodal media analysis for images, video and audio.

The default path is deterministic: file hashes, perceptual hash, metadata and
C2PA Content Credentials. Optional detectors can be connected with
``FND_MEDIA_DETECTOR_ENDPOINT`` (any HTTP service), a Hugging Face
image-classification model in ``FND_MEDIA_IMAGE_MODEL`` (the local image model
also scores sampled video keyframes when FFmpeg is installed), or a Hugging
Face audio-classification model in ``FND_MEDIA_AUDIO_MODEL`` (FFmpeg decodes up
to 120 seconds of 16 kHz mono PCM). Optional reverse-image lookup for images
uses ``FND_MEDIA_REVERSE_LOOKUP_ENDPOINT`` and sends only the perceptual hash.

The result reports where and how much media may be edited through optional
``regions``, ``timestamps`` and ``segments`` fields. Detectors that cannot
localize manipulation leave those fields empty instead of guessing.
"""

from __future__ import annotations

import base64
import contextlib
import logging
import mimetypes
import os
import re
import shutil
import subprocess
import tempfile
import threading
import time
from pathlib import Path

from . import provenance, reverse_image
from .model_assets import configure_hf_offline, is_model_cached

logger = logging.getLogger(__name__)

_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".gif", ".webp", ".bmp", ".tiff", ".tif", ".avif"}
_VIDEO_EXTENSIONS = {".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v", ".mpeg", ".mpg"}
_AUDIO_EXTENSIONS = {".mp3", ".wav", ".ogg", ".flac", ".m4a", ".aac", ".opus", ".wma"}

_IMAGE_MODELS: dict[str, object] = {}
_IMAGE_LOCK = threading.Lock()
_AUDIO_MODELS: dict[str, object] = {}
_AUDIO_LOCK = threading.Lock()


class MediaFormatError(ValueError):
    """Raised when a base64 media payload cannot be decoded."""


class MediaTooLarge(ValueError):
    """Raised when an uploaded media file exceeds the configured limit."""


def classify_media_type(filename: str, data: bytes, content_type: str = "") -> str:
    """Return ``image``, ``video``, ``audio`` or ``unknown`` from bytes and name."""
    declared = (content_type or "").lower()
    if declared.startswith("image/"):
        return "image"
    if declared.startswith("video/"):
        return "video"
    if declared.startswith("audio/"):
        return "audio"

    prefix = data[:16]
    if prefix.startswith(b"\xff\xd8\xff") or prefix.startswith(b"\x89PNG"):
        return "image"
    if prefix[:6] in {b"GIF87a", b"GIF89a"}:
        return "image"
    if prefix[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image"
    if b"ftyp" in prefix[4:12]:
        # An MP4 container does not necessarily contain video. Recognise its
        # audio-specific major brands and use the filename for generic brands.
        suffix = Path(filename or "").suffix.lower()
        if prefix[4:8] == b"ftyp" and prefix[8:12] in {b"M4A ", b"M4B "}:
            return "audio"
        if suffix in {".m4a", ".m4b", ".aac"}:
            return "audio"
        return "video"
    if prefix[:4] == b"\x1a\x45\xdf\xa3":
        return "video"
    if prefix[:4] == b"RIFF" and data[8:12] == b"WAVE":
        return "audio"
    if prefix[:3] == b"ID3" or prefix[:2] in {b"\xff\xfb", b"\xff\xf3", b"\xff\xf2"}:
        return "audio"
    if prefix[:4] == b"OggS":
        return "audio"
    if prefix[:4] == b"fLaC":
        return "audio"

    suffix = Path(filename or "").suffix.lower()
    if suffix in _IMAGE_EXTENSIONS:
        return "image"
    if suffix in _VIDEO_EXTENSIONS:
        return "video"
    if suffix in _AUDIO_EXTENSIONS:
        return "audio"
    guessed = mimetypes.guess_type(filename or "")[0] or ""
    if guessed.startswith("image/"):
        return "image"
    if guessed.startswith("video/"):
        return "video"
    if guessed.startswith("audio/"):
        return "audio"
    return "unknown"


def _load_image_pipeline(model_name: str):
    with _IMAGE_LOCK:
        pipeline = _IMAGE_MODELS.get(model_name)
        if pipeline is not None:
            return pipeline
        try:
            from transformers import pipeline as factory  # noqa: PLC0415
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(f"transformers is not installed: {exc}") from exc
        pipeline = factory("image-classification", model=model_name)
        _IMAGE_MODELS[model_name] = pipeline
        return pipeline


_AI_LABEL_TOKENS = {
    "ai",
    "aigc",
    "artificial",
    "deepfake",
    "diffusion",
    "fake",
    "generated",
    "spoof",
    "spoofed",
    "synthetic",
}
_REAL_LABEL_TOKENS = {
    "authentic",
    "bonafide",
    "genuine",
    "human",
    "natural",
    "photo",
    "real",
}
_LOCAL_VIDEO_FRAMES = 6
_LOCAL_VIDEO_FRAME_TIMEOUT = 10.0
_LOCAL_VIDEO_TOTAL_TIMEOUT = 20.0
_LOCAL_AUDIO_MAX_SECONDS = 120.0
_LOCAL_AUDIO_DECODE_TIMEOUT = 20.0
_LOCAL_AUDIO_WINDOW_SECONDS = 4.0
_LOCAL_AUDIO_HOP_SECONDS = 2.0
_LOCAL_AUDIO_MAX_WINDOWS = 30
_LOCAL_AUDIO_THRESHOLD = 0.7


def _label_tokens(label: str) -> set[str]:
    return set(re.sub(r"[^a-z0-9]+", " ", (label or "").lower()).split())


def _label_is_ai(label: str) -> bool:
    """True when a classifier label names an AI or synthetic class."""
    if _label_tokens(label) & _AI_LABEL_TOKENS:
        return True
    lowered = (label or "").lower()
    return any(
        phrase in lowered
        for phrase in (
            "ai-generated",
            "ai_generated",
            "ai generated",
            "artificial intelligence",
        )
    )


def _label_is_real(label: str) -> bool:
    return bool(_label_tokens(label) & _REAL_LABEL_TOKENS)


def _classify_image(data: bytes, model_name: str) -> dict:
    """Run a Hugging Face image classifier and return a 0..1 AI score."""
    try:
        import PIL.Image  # noqa: F401, PLC0415
    except Exception:  # noqa: BLE001
        return {"error": "Pillow is not installed."}
    import io  # noqa: PLC0415

    try:
        raw_image = provenance.open_bounded_image(io.BytesIO(data))
    except ValueError as exc:  # noqa: BLE001 - pixel/dimension limits
        logger.info("Image rejected by size limits: %s", exc)
        return {"error": "Image exceeds the pixel limit or dimension limit."}
    except Exception as exc:  # noqa: BLE001 - unreadable or unsupported image
        logger.info("Image could not be opened: %s", exc)
        return {"error": "Image could not be read."}
    try:
        try:
            image = raw_image.convert("RGB")
        finally:
            close = getattr(raw_image, "close", None)
            if callable(close):
                close()
        pipeline = _load_image_pipeline(model_name)
        output = pipeline(image, top_k=5)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Local image classifier failed: %s", exc)
        return {"error": "Local image classifier failed."}

    return _score_from_classification(output)


def _score_from_classification(output) -> dict:
    """Map a classifier label list to a 0..1 AI score and raw top labels."""
    if not isinstance(output, list):
        output = [output]
    ai_score = None
    best = None
    for item in output:
        if not isinstance(item, dict):
            continue
        label = str(item.get("label", ""))
        score = float(item.get("score", 0.0))
        if best is None or score > best["score"]:
            best = {"label": label.lower(), "score": score}
        if _label_is_ai(label):
            ai_score = max(ai_score or 0.0, score)
    if ai_score is None and best is not None:
        # Binary-like models often return two classes. Invert a "real" class.
        ai_score = 1.0 - best["score"] if _label_is_real(best["label"]) else best["score"]
    if ai_score is None:
        return {"error": "model returned no usable label"}
    return {
        "score": round(max(0.0, min(1.0, float(ai_score))), 4),
        "raw": output[:5],
    }


def _probability_label(probability: float) -> str:
    if probability >= 70:
        return "AI-generated"
    if probability <= 35:
        return "Human-created"
    return "Uncertain"


def _local_image_detector(data: bytes, model_name: str) -> dict:
    """Analyse one image and map the model score to a 0..100 AI likelihood."""
    result = _classify_image(data, model_name)
    if result.get("error"):
        return result
    probability = round(result["score"] * 100.0, 1)
    return {
        "method": f"Local image classifier ({model_name})",
        "ai_probability": probability,
        "label": _probability_label(probability),
        "raw": result.get("raw", []),
    }


def _format_timestamp(seconds: float) -> str:
    whole = max(0, int(round(seconds)))
    return f"{whole // 60:02d}:{whole % 60:02d}"


def _frame_timestamps(duration: float | None, count: int) -> list[float]:
    if duration and duration > 0:
        step = duration / count
        return [round(min(duration, (index + 0.5) * step), 2) for index in range(count)]
    return [round(index * 5.0, 2) for index in range(count)]


def _extract_video_frames(
    data: bytes,
    filename: str,
    metadata: dict | None = None,
    *,
    max_frames: int = _LOCAL_VIDEO_FRAMES,
    timeout: float = _LOCAL_VIDEO_FRAME_TIMEOUT,
    total_timeout: float | None = _LOCAL_VIDEO_TOTAL_TIMEOUT,
) -> list[tuple[float, bytes]]:
    """Sample lossless PNG keyframes from a video with FFmpeg. Returns ``[]`` on failure.

    JPEG recompression can push some image classifiers to high false AI scores,
    so frames stay lossless and are only downscaled when wider than 1280 px.
    The whole sampling loop shares a total time budget (20 seconds by default),
    so a slow or malformed video cannot hold the request for timeout * max_frames.
    """
    if not shutil.which("ffmpeg"):
        return []
    duration = None
    av = (metadata or {}).get("av") or {}
    try:
        duration = float(av.get("duration"))
    except (TypeError, ValueError):
        duration = None
    timestamps = _frame_timestamps(duration, max_frames)
    # A fixed suffix keeps user-supplied file names out of temp-file paths.
    suffix = ".mp4"
    frames: list[tuple[float, bytes]] = []
    temp_name = ""
    deadline = (
        None
        if total_timeout is None
        else time.monotonic() + max(0.0, float(total_timeout))
    )
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as handle:
            handle.write(data)
            temp_name = handle.name
        with tempfile.TemporaryDirectory() as temp_dir:
            for index, timestamp in enumerate(timestamps):
                frame_timeout = max(0.0, float(timeout))
                if deadline is not None:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        logger.info(
                            "Video frame sampling budget exhausted after %d/%d frames",
                            index,
                            len(timestamps),
                        )
                        break
                    frame_timeout = min(frame_timeout, remaining)
                frame_path = Path(temp_dir) / f"frame-{index}.png"
                try:
                    completed = subprocess.run(
                        [
                            "ffmpeg",
                            "-nostdin",
                            "-v",
                            "error",
                            "-ss",
                            f"{timestamp:.2f}",
                            "-i",
                            temp_name,
                            "-frames:v",
                            "1",
                            "-vf",
                            "scale='min(1280,iw)':-2",
                            "-y",
                            str(frame_path),
                        ],
                        capture_output=True,
                        timeout=max(0.1, frame_timeout),
                        check=False,
                    )
                except subprocess.TimeoutExpired:
                    logger.info(
                        "Video frame extraction timed out at %.2fs", timestamp
                    )
                    continue
                if completed.returncode != 0 or not frame_path.is_file():
                    continue
                frame = frame_path.read_bytes()
                if frame:
                    frames.append((timestamp, frame))
    except Exception as exc:  # noqa: BLE001 - frame sampling must not raise
        logger.info("Video frame sampling failed: %s", exc)
    finally:
        if temp_name:
            with contextlib.suppress(OSError):
                os.unlink(temp_name)
    return frames


def _local_video_detector(
    data: bytes, filename: str, model_name: str, metadata: dict | None = None
) -> dict:
    """Sample keyframes from a video and score each with a local image model."""
    frames = _extract_video_frames(data, filename, metadata)
    if not frames:
        return {
            "error": "could not extract video frames; install FFmpeg for local video detection"
        }
    scored: list[tuple[float, float]] = []
    raw: list[dict] = []
    for timestamp, frame in frames:
        result = _classify_image(frame, model_name)
        if result.get("error"):
            continue
        score = float(result["score"])
        scored.append((timestamp, score))
        raw.append({"timestamp": timestamp, "score": score})
    if not scored:
        return {"error": "model could not score the sampled video frames"}
    span = 0.0
    if len(frames) > 1:
        span = max(0.0, frames[1][0] - frames[0][0])
    timestamps = [
        {
            "start": _format_timestamp(max(0.0, timestamp - span / 2)),
            "end": _format_timestamp(timestamp + span / 2),
            "score": round(score, 3),
            "frame_time": timestamp,
        }
        for timestamp, score in scored
        if score >= 0.7
    ]
    probability = round(max(0.0, min(1.0, max(score for _, score in scored))) * 100.0, 1)
    return {
        "method": f"Local video keyframe classifier ({model_name}, {len(scored)} frames)",
        "ai_probability": probability,
        "label": _probability_label(probability),
        "timestamps": timestamps,
        "frames_analyzed": len(scored),
        "raw": raw,
    }


def _load_audio_pipeline(model_name: str):
    with _AUDIO_LOCK:
        pipeline = _AUDIO_MODELS.get(model_name)
        if pipeline is not None:
            return pipeline
        try:
            from transformers import pipeline as factory  # noqa: PLC0415
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(f"transformers is not installed: {exc}") from exc
        pipeline = factory("audio-classification", model=model_name)
        _AUDIO_MODELS[model_name] = pipeline
        return pipeline


def _audio_window_bounds(
    duration: float,
    *,
    window: float = _LOCAL_AUDIO_WINDOW_SECONDS,
    hop: float = _LOCAL_AUDIO_HOP_SECONDS,
    max_windows: int = _LOCAL_AUDIO_MAX_WINDOWS,
) -> list[tuple[float, float]]:
    """Return evenly bounded ``(start, end)`` seconds for audio segments."""
    try:
        duration = float(duration)
    except (TypeError, ValueError):
        return []
    if not (duration > 0):
        return []
    window = max(0.1, float(window))
    hop = max(0.05, float(hop))
    if duration <= window:
        return [(0.0, round(duration, 3))]
    starts: list[float] = []
    start = 0.0
    while start + window <= duration + 1e-9:
        starts.append(round(start, 3))
        start += hop
    tail = round(max(0.0, duration - window), 3)
    if not starts or tail > starts[-1] + 1e-6:
        starts.append(tail)
    starts = list(dict.fromkeys(starts))
    if len(starts) > max(1, int(max_windows)):
        last = len(starts) - 1
        count = max(1, int(max_windows))
        if count == 1:
            starts = [starts[0]]
        else:
            indexes = [round(index * last / (count - 1)) for index in range(count)]
            starts = [starts[index] for index in indexes]
    return [
        (value, round(min(duration, value + window), 3))
        for value in starts
    ]


def _decode_audio_pcm(data: bytes) -> bytes:
    """Decode audio to 16 kHz mono signed 16-bit PCM with FFmpeg."""
    if not shutil.which("ffmpeg"):
        return b""
    temp_name = ""
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".bin") as handle:
            handle.write(data)
            temp_name = handle.name
        completed = subprocess.run(
            [
                "ffmpeg",
                "-nostdin",
                "-v",
                "error",
                "-i",
                temp_name,
                "-t",
                str(int(_LOCAL_AUDIO_MAX_SECONDS)),
                "-vn",
                "-ac",
                "1",
                "-ar",
                "16000",
                "-f",
                "s16le",
                "pipe:1",
            ],
            capture_output=True,
            timeout=_LOCAL_AUDIO_DECODE_TIMEOUT,
            check=False,
        )
        if completed.returncode != 0 or not completed.stdout:
            return b""
        return completed.stdout
    except Exception as exc:  # noqa: BLE001 - decoding must not raise
        logger.info("Audio decoding failed: %s", exc)
        return b""
    finally:
        if temp_name:
            with contextlib.suppress(OSError):
                os.unlink(temp_name)


def _pcm_to_waveform(pcm: bytes):
    """Convert signed 16-bit little-endian PCM to a float32 waveform."""
    try:
        import numpy as np  # noqa: PLC0415 - installed with the ML extras
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError("numpy is not installed.") from exc
    return np.frombuffer(pcm, dtype="<i2").astype("float32") / 32768.0


def _local_audio_detector(
    data: bytes, filename: str, model_name: str, metadata: dict | None = None
) -> dict:
    """Decode audio with FFmpeg and score up to 30 segments with a local model."""
    del filename, metadata  # the contract keeps both for symmetry with video
    pcm = _decode_audio_pcm(data)
    if not pcm:
        return {
            "error": "could not decode audio; install FFmpeg for local audio detection"
        }
    if len(pcm) % 2:
        pcm = pcm[:-1]
    sample_rate = 16000
    duration = (len(pcm) / 2) / sample_rate
    try:
        waveform = _pcm_to_waveform(pcm)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Audio waveform preparation failed: %s", exc)
        return {"error": "Local audio classifier failed."}
    try:
        pipeline = _load_audio_pipeline(model_name)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Local audio classifier failed: %s", exc)
        return {"error": "Local audio classifier failed."}

    segments: list[dict] = []
    scores: list[float] = []
    for start, end in _audio_window_bounds(duration):
        first = int(round(start * sample_rate))
        last = int(round(end * sample_rate))
        chunk = waveform[first:last]
        if len(chunk) == 0:
            continue
        try:
            output = pipeline(
                {"raw": chunk, "sampling_rate": sample_rate},
                top_k=5,
            )
        except Exception as exc:  # noqa: BLE001 - skip a failed segment
            logger.info("Audio segment at %.2fs failed: %s", start, exc)
            continue
        result = _score_from_classification(output)
        if result.get("error"):
            continue
        score = float(result["score"])
        scores.append(score)
        segments.append(
            {
                "start": _format_timestamp(start),
                "end": _format_timestamp(end),
                "start_seconds": round(start, 2),
                "end_seconds": round(end, 2),
                "score": round(score, 4),
            }
        )
    if not scores:
        return {"error": "model could not score the sampled audio segments"}
    probability = round(max(scores) * 100.0, 1)
    return {
        "method": f"Local audio classifier ({model_name}, {len(scores)} segments)",
        "ai_probability": probability,
        "label": _probability_label(probability),
        "segments": segments,
        "timestamps": [
            dict(segment)
            for segment in segments
            if segment["score"] >= _LOCAL_AUDIO_THRESHOLD
        ],
        "segments_analyzed": len(scores),
        "raw": segments[:30],
    }


def _remote_detector(
    filename: str,
    data: bytes,
    media_type: str,
    settings,
) -> dict:
    import requests  # noqa: PLC0415

    headers = {}
    if settings.media_detector_api_key:
        headers["Authorization"] = f"Bearer {settings.media_detector_api_key}"
    try:
        response = requests.post(
            settings.media_detector_endpoint,
            files={"file": (filename or "upload.bin", data, "application/octet-stream")},
            data={"media_type": media_type},
            headers=headers,
            timeout=settings.decision_timeout,
        )
        response.raise_for_status()
        payload = response.json()
    except Exception as exc:  # noqa: BLE001
        logger.warning("Remote media detector request failed: %s", exc)
        return {"error": "Remote media detector request failed."}
    if not isinstance(payload, dict):
        return {"error": "detector returned a non-object response"}
    return payload


def _findings(
    media_type: str,
    c2pa: dict,
    metadata: dict,
    detector: dict | None,
    reverse_lookup: dict | None = None,
) -> list[str]:
    findings: list[str] = []
    if c2pa.get("found"):
        generator = c2pa.get("claim_generator")
        findings.append(
            "C2PA Content Credentials manifest found"
            + (f" (created with {generator})" if generator else "")
        )
        if c2pa.get("digital_source_type"):
            findings.append(f"C2PA digital source type: {c2pa['digital_source_type']}")
        if c2pa.get("training_mining"):
            findings.append("C2PA training and mining assertion present")
        if c2pa.get("validation_status"):
            findings.append(f"C2PA validation status: {c2pa['validation_status']}")
        actions = c2pa.get("actions") or []
        if actions:
            names = []
            for action in actions[:8]:
                name = action.get("action")
                if name and name not in names:
                    names.append(name)
            if names:
                findings.append("C2PA edit history: " + ", ".join(names))
    else:
        reason = c2pa.get("reason") or "not checked"
        findings.append(f"No C2PA manifest: {reason}")
    if c2pa.get("available") is False:
        findings.append("Install c2pa-python to verify Content Credentials signatures.")
    image_meta = metadata.get("image") or {}
    if image_meta.get("error"):
        findings.append(f"Image rejected: {image_meta['error']}")
    exif = image_meta.get("exif") or {}
    if any(key in exif for key in ("Software", "Make", "Model", "DateTime")):
        findings.append("EXIF camera or software metadata is present.")
    elif media_type == "image":
        findings.append("No EXIF camera or software metadata was found.")
    if detector:
        if detector.get("error"):
            findings.append(f"Detector error: {detector['error']}")
        elif detector.get("ai_probability") is not None:
            findings.append(
                f"Detector AI likelihood: {detector['ai_probability']}% "
                f"({detector.get('label', 'Uncertain')})"
            )
    if reverse_lookup:
        matches = reverse_lookup.get("matches") or []
        if matches:
            best = matches[0].get("score")
            findings.append(
                f"Reverse-image lookup found {len(matches)} similar image(s) "
                f"(best score {best}); a match means the image was reposted, "
                "not that it is true or false."
            )
        elif reverse_lookup.get("available"):
            findings.append(
                "Reverse-image lookup found no matching image in the configured index."
            )
        else:
            reason = reverse_lookup.get("reason") or "index unavailable"
            findings.append(f"Reverse-image lookup unavailable: {reason}.")
    return findings


def analyze_media(
    filename: str,
    data: bytes,
    *,
    content_type: str = "",
    settings=None,
) -> dict:
    """Analyse one image, video or audio file and return a JSON-ready report."""
    if data is None:
        data = b""
    limit = getattr(settings, "max_media_bytes", 50_000_000) if settings else 50_000_000
    if len(data) > limit:
        raise MediaTooLarge(f"Media file is larger than the {limit} byte limit.")
    if not data:
        raise ValueError("Media file is empty.")

    media_type = classify_media_type(filename, data, content_type)
    offline = bool(getattr(settings, "offline", False)) if settings else False
    configure_hf_offline(offline)
    c2pa_enabled = bool(getattr(settings, "enable_c2pa", True)) if settings else True

    metadata = provenance.extract_metadata(data, filename, content_type)
    c2pa = (
        provenance.inspect_c2pa(data)
        if c2pa_enabled
        else {"available": True, "checked": False, "found": False, "reason": "disabled"}
    )
    phash = provenance.perceptual_hash(data) if media_type == "image" else None

    detector: dict | None = None
    local_probability = False
    reverse_lookup: dict | None = None
    skipped_offline_model = False
    if settings is not None:
        endpoint = getattr(settings, "media_detector_endpoint", "")
        image_model = getattr(settings, "media_image_model", "")
        audio_model = getattr(settings, "media_audio_model", "")
        reverse_endpoint = getattr(settings, "media_reverse_lookup_endpoint", "")
        # Local model pipelines can run offline when the weights are already
        # cached (``fnd models prefetch --set all``). Remote endpoints and
        # reverse-image lookup always need the network.
        image_ready = bool(image_model) and (
            not offline or is_model_cached(image_model)
        )
        audio_ready = bool(audio_model) and (
            not offline or is_model_cached(audio_model)
        )
        if offline and ((image_model and not image_ready) or (audio_model and not audio_ready)):
            skipped_offline_model = True
        if endpoint and not offline:
            detector = _remote_detector(filename, data, media_type, settings)
        elif media_type == "image" and image_ready:
            detector = _local_image_detector(data, image_model)
            local_probability = True
        elif media_type == "video" and image_ready:
            detector = _local_video_detector(data, filename, image_model, metadata)
            local_probability = True
        elif media_type == "audio" and audio_ready:
            detector = _local_audio_detector(data, filename, audio_model, metadata)
            local_probability = True
        if media_type == "image" and phash and reverse_endpoint and not offline:
            reverse_lookup = reverse_image.lookup(
                phash,
                reverse_endpoint,
                api_key=getattr(settings, "media_reverse_lookup_api_key", ""),
                timeout=getattr(settings, "media_reverse_lookup_timeout", 3.0),
            )

    ai_probability = None
    label = "Unknown"
    method = "Deterministic provenance only"
    manipulation = {"regions": [], "timestamps": [], "segments": []}
    if detector:
        method = detector.get("method") or "External detector"
        raw_probability = detector.get("ai_probability")
        if isinstance(raw_probability, (int, float)):
            value = float(raw_probability)
            # Local detectors already return 0..100. Only a remote detector
            # may send a 0..1 fraction (legacy contract).
            if not local_probability and 0.0 <= value <= 1.0:
                value *= 100.0
            ai_probability = round(max(0.0, min(100.0, value)), 1)
        label = detector.get("label") or (
            "AI-generated"
            if ai_probability is not None and ai_probability >= 70
            else ("Human-created" if ai_probability is not None and ai_probability <= 35 else "Uncertain")
        )
        for key in ("regions", "timestamps", "segments"):
            value = detector.get(key)
            if isinstance(value, list):
                manipulation[key] = value

    findings = _findings(media_type, c2pa, metadata, detector, reverse_lookup)
    notes = [
        "Hashes and metadata are deterministic. A missing C2PA manifest is common and is not proof of manipulation.",
        "Detectors are optional. Set FND_MEDIA_IMAGE_MODEL for local image and video keyframe checks, "
        "FND_MEDIA_AUDIO_MODEL for local audio checks, or configure a detector endpoint for any media type.",
    ]
    if media_type == "video":
        notes.append("Video results can include timestamp intervals when the detector returns them.")
    if media_type == "audio":
        notes.append(
            "Audio results can include timestamp intervals when the detector returns them; "
            "the local audio adapter scans at most the first 120 seconds."
        )
    if reverse_lookup is not None:
        notes.append(
            "A reverse-image match means the image (or a very similar one) exists elsewhere; "
            "it does not prove the image or its claim is true or false."
        )
    if skipped_offline_model:
        notes.append(
            "A configured local media model is not in the local cache and was skipped in "
            "offline mode. Run `fnd models prefetch --set all` while online first."
        )

    return {
        "media_type": media_type,
        "filename": filename or "",
        "content_type": content_type or "",
        "size_bytes": len(data),
        "sha256": provenance.sha256_bytes(data),
        "phash": phash,
        "metadata": metadata,
        "c2pa": c2pa,
        "ai_probability": ai_probability,
        "label": label,
        "method": method,
        "manipulation": manipulation,
        "reverse_lookup": reverse_lookup,
        "findings": findings,
        "notes": notes,
    }


def analyze_media_base64(
    filename: str,
    encoded: str,
    *,
    content_type: str = "",
    settings=None,
) -> dict:
    """Decode a base64 JSON payload and run :func:`analyze_media`."""
    try:
        data = base64.b64decode(encoded or "", validate=True)
    except Exception as exc:  # noqa: BLE001
        raise MediaFormatError("Invalid base64 media data.") from exc
    return analyze_media(filename, data, content_type=content_type, settings=settings)
