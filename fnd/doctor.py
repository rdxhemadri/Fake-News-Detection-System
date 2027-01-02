"""Environment diagnostics for ``fnd doctor``.

Checks the things that most often stop a first run: Python version, optional
ML extras, cached models (and whether the default pipeline is offline-ready),
the configured brain/model provider, FFmpeg and free disk space. Every check
returns a plain dict so the CLI can print text or JSON and tests can assert on
it without parsing prose.
"""

from __future__ import annotations

import importlib.util
import shutil
import sys
from pathlib import Path

from .model_assets import (
    ASSETS_BY_KEY,
    PRESETS,
    all_asset_status,
    hub_cache_dir,
    preset_size_mb,
)

OK = "ok"
WARN = "warn"
FAIL = "fail"


def _check(name: str, status: str, detail: str, hint: str = "") -> dict:
    return {"name": name, "status": status, "detail": detail, "hint": hint}


def _module_status(module: str) -> str:
    return "installed" if importlib.util.find_spec(module) is not None else "missing"


def _disk_parent(path: Path) -> Path:
    current = path
    while not current.exists() and current != current.parent:
        current = current.parent
    return current


def _free_gb(path: Path) -> float:
    try:
        usage = shutil.disk_usage(_disk_parent(path))
        return round(usage.free / (1024**3), 1)
    except OSError:
        return 0.0


def _brain_check(settings) -> dict:
    if bool(getattr(settings, "enable_agent", False)) is False:
        return _check(
            "brain",
            WARN,
            "System 2 agent is off (FND_ENABLE_AGENT=false)",
            "Set FND_ENABLE_AGENT=true and configure a provider to use the agent.",
        )
    if getattr(settings, "offline", False):
        return _check(
            "brain",
            WARN,
            "offline mode disables the model brain",
            "Unset FND_OFFLINE to use the System 2 agent.",
        )
    try:
        from .brain.runtime import resolve_runtime  # noqa: PLC0415

        runtime = resolve_runtime(settings, probe=True)
    except Exception as exc:  # noqa: BLE001 - diagnostics must not crash
        return _check("brain", FAIL, f"could not resolve a provider: {exc}")
    target = runtime.target
    where = f"{target.provider}/{target.model or '(no model)'} at {target.base_url}"
    if not target.model:
        return _check(
            "brain",
            WARN,
            f"{target.provider}: no model configured",
            "Set FND_BRAIN_MODEL (and FND_BRAIN_PROVIDER / FND_BRAIN_BASE_URL).",
        )
    if not target.base_url:
        return _check(
            "brain",
            WARN,
            f"{target.provider}: no base URL configured",
            "Set FND_BRAIN_BASE_URL or pick a provider with a built-in URL.",
        )
    if target.local:
        return _check("brain", OK, f"local provider resolved: {where}")
    if target.has_key:
        return _check("brain", OK, f"hosted/custom provider configured: {where}")
    # A custom endpoint may legitimately need no key.
    if target.provider == "custom":
        return _check("brain", OK, f"custom provider configured (no key): {where}")
    return _check(
        "brain",
        WARN,
        f"{target.provider}: no API key found",
        "Set the provider's API key env var or FND_BRAIN_API_KEY, or use a local server.",
    )


def run_checks(settings=None, *, cache_dir=None) -> list[dict]:
    """Run every doctor check and return an ordered list of results."""
    checks: list[dict] = []
    version = sys.version_info
    py_detail = f"Python {version.major}.{version.minor}.{version.micro}"
    if (version.major, version.minor) >= (3, 11):
        checks.append(_check("python", OK, py_detail))
    else:
        checks.append(
            _check("python", FAIL, f"{py_detail} (3.11+ required)", "Install Python 3.11 or newer.")
        )

    modules = {
        "torch": _module_status("torch"),
        "transformers": _module_status("transformers"),
        "sklearn": _module_status("sklearn"),
        "pandas": _module_status("pandas"),
        "huggingface_hub": _module_status("huggingface_hub"),
        "flask": _module_status("flask"),
    }
    missing_ml = [
        name for name in ("torch", "transformers", "sklearn", "pandas") if modules[name] == "missing"
    ]
    detail = ", ".join(f"{name}: {status}" for name, status in modules.items())
    if not missing_ml:
        checks.append(_check("python libraries", OK, detail))
    else:
        checks.append(
            _check(
                "python libraries",
                WARN,
                f"{detail}; missing ML extras: {', '.join(missing_ml)}",
                "pip install -r requirements-ml.txt  (or pip install 'fake-news-detection-system[ml]')",
            )
        )

    statuses = {row["key"]: row for row in all_asset_status(settings, cache_dir)}
    for key in ("verdict", "ai_text", "nli", "multilingual_nli"):
        row = statuses[key]
        if row["cached"]:
            checks.append(_check(f"model {key}", OK, f"{row['model_id']} cached"))
        else:
            checks.append(
                _check(
                    f"model {key}",
                    WARN,
                    f"{row['model_id']} not cached",
                    "Run `fnd models prefetch` while online (or `fnd models prefetch --set all`).",
                )
            )

    for key in ("multilingual_verdict", "satire_transformer"):
        row = statuses[key]
        asset = ASSETS_BY_KEY[key]
        if row["cached"]:
            checks.append(_check(f"model {key}", OK, f"local checkpoint ready: {row['model_id']}"))
        elif row["model_id"]:
            checks.append(
                _check(
                    f"model {key}",
                    FAIL,
                    f"local checkpoint path is missing or incomplete: {row['model_id']}",
                    f"Point {asset.env_var} at a trained checkpoint directory (or unset it).",
                )
            )
        else:
            checks.append(
                _check(
                    f"model {key}",
                    OK,
                    "optional; not configured",
                    f"Set {asset.env_var} to enable it (see docs/REPLICATION.md for the model bundle).",
                )
            )

    for key in ("media_image", "media_audio", "clickbait"):
        row = statuses[key]
        if row["cached"]:
            checks.append(_check(f"model {key}", OK, f"{row['model_id']} cached"))
        elif row["configured"]:
            checks.append(
                _check(
                    f"model {key}",
                    WARN,
                    f"{row['model_id']} is configured but not cached",
                    "Run `fnd models prefetch --set all` while online.",
                )
            )
        else:
            checks.append(_check(f"model {key}", OK, "optional; not configured"))

    # Offline readiness: the core pipeline needs the default models cached.
    if getattr(settings, "offline", False):
        missing_core = [key for key in PRESETS["core"] if not statuses[key]["cached"]]
        if missing_core:
            checks.append(
                _check(
                    "offline readiness",
                    FAIL,
                    f"offline mode is on but these core models are not cached: {', '.join(missing_core)}",
                    f"Run `fnd models prefetch` while online (~{preset_size_mb(PRESETS['core'])} MB).",
                )
            )
        else:
            checks.append(
                _check("offline readiness", OK, "all core models are cached; --offline needs no network")
            )
    else:
        cached_core = sum(1 for key in PRESETS["core"] if statuses[key]["cached"])
        checks.append(
            _check(
                "offline readiness",
                OK,
                f"{cached_core}/{len(PRESETS['core'])} core models cached",
                "Run `fnd models prefetch` to make the default pipeline work with FND_OFFLINE=true.",
            )
        )

    free_gb = _free_gb(Path(cache_dir) if cache_dir else hub_cache_dir())
    missing_mb = sum(
        row["approx_mb"] for key, row in statuses.items() if key in PRESETS["core"] and not row["cached"]
    )
    if missing_mb and free_gb * 1024 < missing_mb + 512:
        checks.append(
            _check(
                "disk space",
                WARN,
                f"{free_gb} GB free; prefetching the missing core models needs about {missing_mb} MB",
                "Free disk space or prefetch only the models you need (--keys verdict,ai_text).",
            )
        )
    else:
        checks.append(_check("disk space", OK, f"{free_gb} GB free"))

    checks.append(_brain_check(settings))

    ffmpeg = shutil.which("ffmpeg")
    checks.append(
        _check(
            "ffmpeg",
            OK if ffmpeg else WARN,
            f"installed ({ffmpeg})" if ffmpeg else "not installed (optional: video keyframes and audio need it)",
            "" if ffmpeg else "Install FFmpeg to analyse video keyframes and audio deepfakes.",
        )
    )
    return checks


def has_failures(checks: list[dict]) -> bool:
    return any(item.get("status") == FAIL for item in checks)


def format_checks(checks: list[dict]) -> str:
    marks = {OK: "[ok]  ", WARN: "[warn]", FAIL: "[fail]"}
    lines: list[str] = []
    for item in checks:
        lines.append(f"{marks.get(item['status'], '[?]   ')} {item['name']}: {item['detail']}")
        if item.get("hint") and item["status"] in {WARN, FAIL}:
            lines.append(f"       -> {item['hint']}")
    return "\n".join(lines)
