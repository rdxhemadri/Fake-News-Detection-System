#!/usr/bin/env python3
"""Reproducible real-file smoke test for local image and video scoring.

It downloads one real photo and one AI-generated image, builds a short video
from each with FFmpeg, then runs ``python -m fnd media --json`` on all four
files with a local Hugging Face image-classification model.

Usage::

    python scripts/media_smoke.py
    python scripts/media_smoke.py --model umm-maybe/AI-image-detector
    python scripts/media_smoke.py --model Organika/sdxl-detector
    python scripts/media_smoke.py --ffmpeg /path/to/ffmpeg --keep /tmp/fnd-smoke

Needs FFmpeg and FFprobe (the ``ffmpeg`` package includes both) and
``requirements-ml.txt`` in the active Python environment. The first run
downloads the image model (about 330 MB for the default model).

The default ``Organika/sdxl-detector`` is CC BY-NC 3.0: it is kept as the
evaluation-only default so the published smoke numbers are reproducible. For
commercial or permissive use pick ``umm-maybe/AI-image-detector`` (CC BY 4.0);
it is more conservative and returns ``Uncertain`` rather than ``AI-generated``
for the two AI smoke files, so the script accepts that as long as real files
are not flagged AI, the AI scores stay above the real scores, and the labels
match the 70/35 thresholds. See ``MODEL_LICENSES.md`` and
``models/manifest.json``.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL = "Organika/sdxl-detector"
REAL_IMAGE_URL = (
    "https://upload.wikimedia.org/wikipedia/commons/thumb/3/3f/"
    "Fronalpstock_big.jpg/1280px-Fronalpstock_big.jpg"
)
AI_IMAGE_URL = (
    "https://thumb.wikimedia.org/wikipedia/commons/thumb/e/eb/"
    "AI_generated_image_Chun_Doo-hwan_holding_a_Starbucks_Tank_series_"
    "tumbler_and_drink.jpg/1280px-AI_generated_image_Chun_Doo-hwan_holding_"
    "a_Starbucks_Tank_series_tumbler_and_drink.jpg"
)
VIDEO_SECONDS = 6

# name, source image key, expected media type
CASES = (
    ("ai_image", "ai", "image"),
    ("real_image", "real", "image"),
    ("ai_video", "ai_video", "video"),
    ("real_video", "real_video", "video"),
)
# The evaluation-only default has published smoke numbers to reproduce.
STRICT_MODELS = {
    "Organika/sdxl-detector": {
        "labels": {
            "ai_image": "AI-generated",
            "real_image": "Human-created",
            "ai_video": "AI-generated",
            "real_video": "Human-created",
        },
        "require_ai_video_timestamps": True,
    },
}
AI_THRESHOLD = 70.0
HUMAN_THRESHOLD = 35.0
VALID_LABELS = ("AI-generated", "Human-created", "Uncertain")
MEDIA_PAIRS = (("ai_image", "real_image"), ("ai_video", "real_video"))


def expected_label(score: float) -> str:
    """Mirror the display thresholds in ``fnd/media.py``."""
    if score >= AI_THRESHOLD:
        return "AI-generated"
    if score <= HUMAN_THRESHOLD:
        return "Human-created"
    return "Uncertain"


def evaluate_results(results: dict[str, dict], model: str) -> list[str]:
    """Check smoke results for the selected model without needing the network."""
    failures: list[str] = []
    strict = STRICT_MODELS.get(model)
    for name, _key, media_type in CASES:
        result = results.get(name)
        if not result:
            failures.append(f"{name}: no result")
            continue
        score = result.get("ai_probability")
        score_ok = (
            isinstance(score, (int, float))
            and not isinstance(score, bool)
            and 0.0 <= float(score) <= 100.0
        )
        if result.get("media_type") != media_type:
            failures.append(
                f"{name}: media_type {result.get('media_type')!r} != {media_type!r}"
            )
        if not score_ok:
            failures.append(f"{name}: missing or invalid ai_probability {score!r}")
        label = result.get("label")
        timestamps = (result.get("manipulation") or {}).get("timestamps", [])
        if label not in VALID_LABELS:
            failures.append(f"{name}: unexpected label {label!r}")
        elif score_ok and label != expected_label(float(score)):
            failures.append(
                f"{name}: label {label!r} disagrees with score {score}% "
                f"(thresholds {AI_THRESHOLD:g}/{HUMAN_THRESHOLD:g})"
            )
        if strict is not None:
            expected = strict["labels"][name]
            if label != expected:
                failures.append(f"{name}: label {label!r} != {expected!r}")
        elif name.startswith("ai_") and label == "Human-created":
            failures.append(f"{name}: AI sample was classified Human-created")
        elif name.startswith("real_") and label == "AI-generated":
            failures.append(f"{name}: real sample was classified AI-generated")

        if media_type == "image" and timestamps:
            failures.append(f"{name}: unexpected flagged timestamp intervals")
        if name == "real_video" and timestamps:
            failures.append(f"{name}: unexpected flagged timestamp intervals")
        if name == "ai_video":
            if strict is not None and strict["require_ai_video_timestamps"]:
                if not timestamps:
                    failures.append(f"{name}: expected flagged timestamp intervals")
            elif label == "AI-generated" and not timestamps:
                failures.append(f"{name}: expected flagged timestamp intervals")

    for ai_name, real_name in MEDIA_PAIRS:
        ai_result = results.get(ai_name) or {}
        real_result = results.get(real_name) or {}
        ai_score = ai_result.get("ai_probability")
        real_score = real_result.get("ai_probability")
        valid = (
            isinstance(ai_score, (int, float))
            and not isinstance(ai_score, bool)
            and isinstance(real_score, (int, float))
            and not isinstance(real_score, bool)
        )
        if valid and float(ai_score) <= float(real_score):
            failures.append(
                f"{ai_name}: AI score {ai_score}% is not above "
                f"{real_name} {real_score}%"
            )
    return failures


def _download(url: str, destination: Path) -> None:
    request = urllib.request.Request(
        url, headers={"User-Agent": "fnd-media-smoke/1.0 (local reproducibility test)"}
    )
    with urllib.request.urlopen(request, timeout=120) as response, destination.open(
        "wb"
    ) as handle:
        shutil.copyfileobj(response, handle)
    if destination.stat().st_size < 10_000:
        raise RuntimeError(f"Downloaded file is too small: {url}")


def _find_tool(name: str, explicit: str = "") -> str:
    if explicit:
        candidate = Path(explicit).expanduser()
        if candidate.is_file():
            return str(candidate.resolve())
        raise RuntimeError(f"--ffmpeg path not found: {explicit}")
    found = shutil.which(name)
    if not found:
        raise RuntimeError(
            f"{name} is not installed. Install FFmpeg (apt install ffmpeg or "
            "brew install ffmpeg), or pass --ffmpeg /path/to/ffmpeg."
        )
    return found


def _make_video(ffmpeg: str, image: Path, video: Path) -> None:
    base = [
        ffmpeg,
        "-y",
        "-v",
        "error",
        "-loop",
        "1",
        "-i",
        str(image),
        "-t",
        str(VIDEO_SECONDS),
        "-r",
        "24",
        "-vf",
        "scale=640:-2",
    ]
    codecs = (
        ["-c:v", "libx264", "-pix_fmt", "yuv420p"],
        ["-c:v", "mpeg4", "-q:v", "3"],
    )
    last_error = ""
    for codec in codecs:
        completed = subprocess.run(
            [*base, *codec, str(video)],
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        if completed.returncode == 0 and video.is_file() and video.stat().st_size > 0:
            return
        last_error = completed.stderr.strip() or f"exit code {completed.returncode}"
    raise RuntimeError(f"FFmpeg could not create {video.name}: {last_error}")


def _analyze(
    path: Path,
    *,
    model: str,
    ffmpeg: str,
    timeout: int,
) -> dict:
    environment = os.environ.copy()
    environment.update(
        {
            "FND_MEDIA_IMAGE_MODEL": model,
            "FND_MEDIA_DETECTOR_ENDPOINT": "",
            "FND_OFFLINE": "false",
            "FND_DISABLE_DOTENV": "1",
            "PYTHONPATH": str(ROOT)
            + (os.pathsep + environment["PYTHONPATH"] if environment.get("PYTHONPATH") else ""),
        }
    )
    tool_dir = str(Path(ffmpeg).resolve().parent)
    environment["PATH"] = tool_dir + os.pathsep + environment.get("PATH", "")
    completed = subprocess.run(
        [sys.executable, "-m", "fnd", "media", str(path), "--json"],
        cwd=str(ROOT),
        env=environment,
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )
    if completed.returncode != 0:
        detail = completed.stderr.strip() or completed.stdout.strip()
        raise RuntimeError(f"fnd media failed for {path.name}: {detail[-500:]}")
    try:
        return json.loads(completed.stdout)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"fnd media returned invalid JSON for {path.name}: {exc}") from exc


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Download real and AI media, then check local image and video scoring. "
            "The default model is Organika/sdxl-detector (CC BY-NC 3.0, evaluation only); "
            "use --model umm-maybe/AI-image-detector for the CC BY 4.0 option."
        )
    )
    parser.add_argument(
        "--model",
        default=os.environ.get("FND_MEDIA_IMAGE_MODEL", DEFAULT_MODEL),
        help=(
            "Hugging Face image-classification model (default: Organika/sdxl-detector, "
            "CC BY-NC 3.0 evaluation only; use umm-maybe/AI-image-detector for CC BY 4.0; "
            "the permissive model is conservative and may return Uncertain)"
        ),
    )
    parser.add_argument("--ffmpeg", default="", help="Path to the ffmpeg binary")
    parser.add_argument("--timeout", type=int, default=600, help="Seconds per media check")
    parser.add_argument("--keep", default="", help="Folder to keep the test media in")
    args = parser.parse_args(argv)

    try:
        ffmpeg = _find_tool("ffmpeg", args.ffmpeg)
        ffprobe = Path(ffmpeg).resolve().parent / "ffprobe"
        if not ffprobe.is_file():
            ffprobe = shutil.which("ffprobe")
            if not ffprobe:
                raise RuntimeError(
                    "ffprobe is not installed. The ffmpeg package normally includes it."
                )
    except RuntimeError as exc:
        print(f"Setup error: {exc}", file=sys.stderr)
        return 2

    print(f"Model:  {args.model}")
    if args.model == DEFAULT_MODEL:
        print(
            "License: Organika/sdxl-detector is CC BY-NC 3.0 (non-commercial, "
            "evaluation-only default)."
        )
        print(
            "         For commercial use choose a permissive model, e.g. "
            "umm-maybe/AI-image-detector (CC BY 4.0)."
        )
    print(f"FFmpeg: {ffmpeg}")
    print("Preparing media ...")

    with tempfile.TemporaryDirectory(prefix="fnd-smoke-") as temp_dir:
        work = Path(args.keep).expanduser() if args.keep else Path(temp_dir)
        work.mkdir(parents=True, exist_ok=True)

        ai_image = work / "ai.jpg"
        real_image = work / "real.jpg"
        ai_video = work / "ai.mp4"
        real_video = work / "real.mp4"
        try:
            _download(AI_IMAGE_URL, ai_image)
            _download(REAL_IMAGE_URL, real_image)
            _make_video(ffmpeg, ai_image, ai_video)
            _make_video(ffmpeg, real_image, real_video)
        except Exception as exc:  # noqa: BLE001 - keep the failure readable
            print(f"Media setup failed: {exc}", file=sys.stderr)
            return 2

        files = {
            "ai": ai_image,
            "real": real_image,
            "ai_video": ai_video,
            "real_video": real_video,
        }
        results: dict[str, dict] = {}
        failures: list[str] = []
        for name, key, _media_type in CASES:
            print(f"Checking {name} ({files[key].name}) ...")
            try:
                result = _analyze(files[key], model=args.model, ffmpeg=ffmpeg, timeout=args.timeout)
            except Exception as exc:  # noqa: BLE001 - report every failed case
                failures.append(f"{name}: {exc}")
                continue
            results[name] = result
            score = result.get("ai_probability")
            label = result.get("label")
            timestamps = (result.get("manipulation") or {}).get("timestamps", [])
            method = result.get("method", "")
            print(
                f"  type={result.get('media_type')} label={label} "
                f"ai={score} timestamps={len(timestamps)} method={method}"
            )
        failures.extend(evaluate_results(results, args.model))

        print("\nSummary")
        for name in ("ai_image", "real_image", "ai_video", "real_video"):
            result = results.get(name)
            if not result:
                print(f"  {name}: no result")
                continue
            print(
                f"  {name}: {result.get('label')} "
                f"({result.get('ai_probability')}% AI) {result.get('method')}"
            )
        if failures:
            print("\nMedia smoke FAILED:")
            for failure in failures:
                print("  -", failure)
            return 1
        if args.keep:
            print(f"\nKept media in {work}")
        print("\nMedia smoke passed.")
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
