"""Catalogue, cache status, prefetch and offline mode for local models.

The default pipeline downloads its Hugging Face models on first use. That is
fine online, but air-gapped installs, reproducible Docker builds and offline
checks need a way to fetch everything up front. This module is the single
source of truth for:

- which models the pipeline can use (id, purpose, license, approximate size);
- whether a model is already present in the Hugging Face cache or as a local
  directory;
- downloading a chosen preset (``core``, ``english`` or ``all``) before going
  offline;
- switching Hugging Face libraries into strict offline mode so ``--offline``
  never reaches the network while loading a model.

``huggingface_hub`` is imported lazily so the light install (and the CLI) keeps
working without the ML extras.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from pathlib import Path

# Model weight formats that are never needed at runtime. ``pytorch_model.bin``
# is handled separately: it is skipped only when a safetensors file exists.
_ALWAYS_IGNORED = (
    "*.h5",
    "*.msgpack",
    "*.onnx",
    "*.ot",
    "training_args.bin",
    "optimizer.pt",
    "scheduler.pt",
    "rng_state.pth",
    "*.gguf",
)
_WEIGHT_SUFFIXES = (".safetensors", ".bin", ".pt", ".pth")
_CONFIG_FILES = ("config.json", "adapter_config.json")
_OFFLINE_ENV = ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE")


@dataclass(frozen=True)
class ModelAsset:
    """One model the pipeline may load.

    ``default_id`` is used when the matching setting is empty. Entries with
    ``default_id=""`` are local-only checkpoints (trained weights) that are not
    on the Hugging Face Hub; they are reported but never downloaded.
    ``remote`` is False for those local-only rows.
    """

    key: str
    title: str
    default_id: str
    env_var: str
    purpose: str
    license: str
    approx_mb: int
    presets: tuple[str, ...] = ()
    remote: bool = True
    optional: bool = True

    def public(self) -> dict:
        return {
            "key": self.key,
            "title": self.title,
            "default_id": self.default_id,
            "env_var": self.env_var,
            "purpose": self.purpose,
            "license": self.license,
            "approx_mb": self.approx_mb,
            "presets": list(self.presets),
            "remote": self.remote,
            "optional": self.optional,
        }


# Order is the order shown by ``fnd models list``.
MODEL_ASSETS: tuple[ModelAsset, ...] = (
    ModelAsset(
        key="verdict",
        title="Real/Fake wording model",
        default_id="hamzab/roberta-fake-news-classification",
        env_var="FND_TRANSFORMER_MODEL",
        purpose="Default English Real/Fake verdict (RoBERTa)",
        license="MIT",
        approx_mb=499,
        presets=("core", "english", "all"),
        optional=False,
    ),
    ModelAsset(
        key="ai_text",
        title="AI-generated text model",
        default_id="Hello-SimpleAI/chatgpt-detector-roberta",
        env_var="FND_AI_MODEL",
        purpose="Separate AI-text signal (never changes the verdict)",
        license="Unverified (see MODEL_LICENSES.md)",
        approx_mb=499,
        presets=("core", "english", "all"),
        optional=False,
    ),
    ModelAsset(
        key="nli",
        title="English NLI stance model",
        default_id="cross-encoder/nli-deberta-v3-xsmall",
        env_var="FND_NLI_MODEL",
        purpose="Claim/evidence stance support vs contradiction",
        license="Apache-2.0",
        approx_mb=284,
        presets=("core", "english", "all"),
        optional=False,
    ),
    ModelAsset(
        key="multilingual_nli",
        title="Multilingual NLI stance model",
        default_id="MoritzLaurer/mDeBERTa-v3-base-mnli-xnli",
        env_var="FND_MULTILINGUAL_NLI_MODEL",
        purpose="Stance for non-English claims on the multilingual route",
        license="MIT",
        approx_mb=558,
        presets=("core", "all"),
        optional=False,
    ),
    ModelAsset(
        key="multilingual_verdict",
        title="Multilingual verdict encoder v0.1",
        default_id="",
        env_var="FND_MULTILINGUAL_TRANSFORMER_MODEL",
        purpose="Optional trained non-English Real/Fake encoder (local checkpoint)",
        license="Apache-2.0 (project-trained weights)",
        approx_mb=711,
        presets=(),
        remote=False,
    ),
    ModelAsset(
        key="satire_transformer",
        title="Claim-safe satire transformer v0.1",
        default_id="",
        env_var="FND_SATIRE_TRANSFORMER_MODEL",
        purpose="Optional trained satire classifier (local checkpoint)",
        license="Apache-2.0 (project-trained weights)",
        approx_mb=268,
        presets=(),
        remote=False,
    ),
    ModelAsset(
        key="media_image",
        title="Local image/video AI detector",
        default_id="umm-maybe/AI-image-detector",
        env_var="FND_MEDIA_IMAGE_MODEL",
        purpose="Optional local image and video-keyframe AI classifier",
        license="CC BY 4.0",
        approx_mb=348,
        presets=("all",),
    ),
    ModelAsset(
        key="media_audio",
        title="Local audio deepfake detector",
        default_id="MelodyMachine/Deepfake-audio-detection-V2",
        env_var="FND_MEDIA_AUDIO_MODEL",
        purpose="Optional local audio deepfake classifier (needs FFmpeg)",
        license="Apache-2.0",
        approx_mb=378,
        presets=("all",),
    ),
    ModelAsset(
        key="permissive_ai_text",
        title="Permissive AI-text model",
        default_id="fakespot-ai/roberta-base-ai-text-detection-v1",
        env_var="",
        purpose="Alternative verified-permissive AI-text model (set FND_AI_MODEL)",
        license="Apache-2.0",
        approx_mb=500,
        presets=("all",),
    ),
    ModelAsset(
        key="clickbait",
        title="Clickbait classifier",
        default_id="ENTUM-AI/distilbert-clickbait-classifier",
        env_var="FND_CLICKBAIT_MODEL",
        purpose="Optional clickbait classifier (heuristic is the default)",
        license="Apache-2.0",
        approx_mb=268,
        presets=("all",),
    ),
)

ASSETS_BY_KEY: dict[str, ModelAsset] = {asset.key: asset for asset in MODEL_ASSETS}
PRESETS: dict[str, tuple[str, ...]] = {
    "core": tuple(a.key for a in MODEL_ASSETS if "core" in a.presets),
    "english": tuple(a.key for a in MODEL_ASSETS if "english" in a.presets),
    "all": tuple(a.key for a in MODEL_ASSETS if a.remote),
}

# Rough disk requirement when nothing is cached yet, for the doctor check.
def preset_size_mb(keys) -> int:
    return sum(ASSETS_BY_KEY[key].approx_mb for key in keys if key in ASSETS_BY_KEY)


def hub_cache_dir() -> Path:
    """Return the Hugging Face hub cache directory, honouring the same env vars."""
    explicit = os.environ.get("HF_HUB_CACHE", "").strip()
    if explicit:
        return Path(explicit).expanduser()
    home = os.environ.get("HF_HOME", "").strip()
    if home:
        return Path(home).expanduser() / "hub"
    xdg = os.environ.get("XDG_CACHE_HOME", "").strip()
    base = Path(xdg).expanduser() if xdg else Path.home() / ".cache"
    return base / "huggingface" / "hub"


def is_local_path(model_id: str) -> bool:
    """Whether a model reference points at a filesystem directory.

    ``org/name`` is a Hub id unless a directory with that relative path exists;
    any absolute path, ``~`` path or explicit ``./``/``../`` path is local.
    """
    text = str(model_id or "").strip()
    if not text:
        return False
    if text.startswith(("/", "./", "../", "~")) or os.path.isabs(text):
        return True
    return Path(text).expanduser().is_dir()


def _looks_like_hf_id(text: str) -> bool:
    """``org/name`` with no filesystem prefix is a Hub id; an existing dir wins."""
    if is_local_path(text):
        return False
    return "/" in text and not text.startswith(".")


def cache_folder_for(model_id: str, cache_dir: str | Path | None = None) -> Path:
    root = Path(cache_dir).expanduser() if cache_dir else hub_cache_dir()
    return root / ("models--" + str(model_id).replace("/", "--"))


def _has_runtime_files(folder: Path) -> bool:
    snapshots = folder / "snapshots"
    if not snapshots.is_dir():
        return False
    for snapshot in snapshots.iterdir():
        if not snapshot.is_dir():
            continue
        has_config = any((snapshot / name).exists() for name in _CONFIG_FILES)
        if not has_config:
            continue
        for entry in snapshot.rglob("*"):
            try:
                if entry.suffix in _WEIGHT_SUFFIXES and entry.stat().st_size > 0:
                    return True
            except OSError:
                continue
    return False


def local_checkpoint_ready(path: str) -> bool:
    """Whether a local model directory looks loadable (config + weights)."""
    folder = Path(str(path)).expanduser()
    if not folder.is_dir():
        return False
    if not any((folder / name).exists() for name in _CONFIG_FILES):
        return False
    return any(
        entry.suffix in _WEIGHT_SUFFIXES and entry.stat().st_size > 0
        for entry in folder.iterdir()
        if entry.is_file()
    )


def is_model_cached(model_id: str, cache_dir: str | Path | None = None) -> bool:
    """Whether ``model_id`` is available without a network call."""
    text = str(model_id or "").strip()
    if not text:
        return False
    if is_local_path(text):
        return local_checkpoint_ready(text)
    if not _looks_like_hf_id(text):
        return local_checkpoint_ready(text)
    return _has_runtime_files(cache_folder_for(text, cache_dir))


def configured_model_id(asset: ModelAsset, settings=None) -> tuple[str, bool]:
    """Return ``(model_id, was_configured)`` for an asset under ``settings``.

    ``was_configured`` is False when the value is only the documented default
    (for example a media model the user has not enabled yet).
    """
    if asset.env_var and settings is not None:
        field_name = {
            "FND_TRANSFORMER_MODEL": "transformer_model",
            "FND_AI_MODEL": "ai_model",
            "FND_NLI_MODEL": "nli_model",
            "FND_MULTILINGUAL_NLI_MODEL": "multilingual_nli_model",
            "FND_MULTILINGUAL_TRANSFORMER_MODEL": "multilingual_transformer_model",
            "FND_SATIRE_TRANSFORMER_MODEL": "satire_transformer_model",
            "FND_MEDIA_IMAGE_MODEL": "media_image_model",
            "FND_MEDIA_AUDIO_MODEL": "media_audio_model",
            "FND_CLICKBAIT_MODEL": "clickbait_model",
        }.get(asset.env_var, "")
        if field_name:
            value = str(getattr(settings, field_name, "") or "").strip()
            if value:
                # An explicit setting or a Settings default wins.
                return value, True
    if not asset.remote:
        return "", False
    return asset.default_id, asset.key in PRESETS["core"]


def asset_status(asset: ModelAsset, settings=None, cache_dir=None) -> dict:
    model_id, configured = configured_model_id(asset, settings)
    payload = asset.public()
    payload.update(
        {
            "model_id": model_id,
            "configured": configured,
            "cached": is_model_cached(model_id, cache_dir) if model_id else False,
            "local": bool(model_id and is_local_path(model_id)),
        }
    )
    if not model_id:
        payload["status"] = "not-configured"
    elif payload["cached"]:
        payload["status"] = "ready"
    elif payload["local"]:
        payload["status"] = "missing-local"
    elif not configured and not asset.optional:
        payload["status"] = "missing"
    elif not configured:
        payload["status"] = "optional"
    else:
        payload["status"] = "missing"
    return payload


def all_asset_status(settings=None, cache_dir=None) -> list[dict]:
    return [asset_status(asset, settings, cache_dir) for asset in MODEL_ASSETS]


def _ignore_patterns_for(model_id: str) -> list[str]:
    """Skip duplicate formats and training artifacts to keep downloads small."""
    patterns = list(_ALWAYS_IGNORED)
    has_safetensors = False
    try:
        from huggingface_hub import HfApi  # noqa: PLC0415 - optional dependency

        info = HfApi().model_info(model_id)
        siblings = getattr(info, "siblings", None) or []
        names = [getattr(item, "rfilename", "") for item in siblings]
        has_safetensors = any(name.endswith(".safetensors") for name in names)
    except Exception:  # noqa: BLE001 - network/API failure: use safe defaults
        has_safetensors = False
    if has_safetensors:
        patterns.append("*.bin")
    return patterns


def prefetch_model(
    model_id: str,
    *,
    cache_dir: str | Path | None = None,
    force: bool = False,
    downloader=None,
) -> dict:
    """Download one model so it is available offline.

    Returns a status dict with ``status`` one of ``cached``, ``downloaded``,
    ``local``, ``missing-local`` or ``error``. Never raises for a single
    failed model; callers report each row and continue.
    """
    text = str(model_id or "").strip()
    if not text:
        return {"model_id": text, "status": "missing", "detail": "no model id configured"}
    if is_local_path(text) or not _looks_like_hf_id(text):
        ok = local_checkpoint_ready(text)
        return {
            "model_id": text,
            "status": "local" if ok else "missing-local",
            "detail": "local checkpoint directory" if ok else f"local path not found or incomplete: {text}",
        }
    if not force and is_model_cached(text, cache_dir):
        return {"model_id": text, "status": "cached", "detail": "already in the local cache"}
    if downloader is None:
        try:
            from huggingface_hub import snapshot_download  # noqa: PLC0415
        except Exception as exc:  # noqa: BLE001 - light install without ML extras
            return {
                "model_id": text,
                "status": "error",
                "detail": f"huggingface_hub is not installed (pip install 'fake-news-detection-system[ml]'): {exc}",
            }
        downloader = snapshot_download
    started = time.monotonic()
    kwargs: dict = {"repo_id": text, "ignore_patterns": _ignore_patterns_for(text)}
    if cache_dir:
        kwargs["cache_dir"] = str(Path(cache_dir).expanduser())
    try:
        path = downloader(**kwargs)
    except Exception as exc:  # noqa: BLE001 - report and keep going
        return {"model_id": text, "status": "error", "detail": str(exc)[:300]}
    seconds = round(time.monotonic() - started, 1)
    return {
        "model_id": text,
        "status": "downloaded",
        "detail": f"downloaded in {seconds}s",
        "path": str(path) if path else "",
    }


def resolve_prefetch_keys(
    preset: str = "", keys: str | list[str] = ""
) -> list[str]:
    """Expand a preset name and/or comma-separated keys into asset keys.

    Raises ``ValueError`` for unknown names so the CLI can exit with code 2.
    """
    selected: list[str] = []
    raw_keys: list[str] = []
    if isinstance(keys, str):
        raw_keys = [part.strip() for part in keys.split(",") if part.strip()]
    else:
        raw_keys = [str(part).strip() for part in keys or [] if str(part).strip()]
    if preset:
        name = preset.strip().lower()
        if name not in PRESETS:
            raise ValueError(
                f"unknown preset {preset!r}; choose one of: {', '.join(PRESETS)}"
            )
        selected.extend(PRESETS[name])
    for key in raw_keys:
        if key not in ASSETS_BY_KEY:
            raise ValueError(
                f"unknown model key {key!r}; choose from: {', '.join(ASSETS_BY_KEY)}"
            )
        if ASSETS_BY_KEY[key].remote and key not in selected:
            selected.append(key)
        elif not ASSETS_BY_KEY[key].remote:
            raise ValueError(
                f"{key!r} is a local checkpoint, not a Hub model; point {ASSETS_BY_KEY[key].env_var} at a directory"
            )
    if not selected:
        selected = list(PRESETS["core"])
    return selected


def prefetch_assets(
    settings=None,
    *,
    preset: str = "",
    keys: str | list[str] = "",
    cache_dir: str | Path | None = None,
    force: bool = False,
    downloader=None,
) -> list[dict]:
    """Prefetch a preset (default ``core``) and return one result per model."""
    selected = resolve_prefetch_keys(preset, keys)
    results: list[dict] = []
    for key in selected:
        asset = ASSETS_BY_KEY[key]
        model_id, _configured = configured_model_id(asset, settings)
        result = prefetch_model(
            model_id, cache_dir=cache_dir, force=force, downloader=downloader
        )
        result.update(
            {
                "key": key,
                "title": asset.title,
                "env_var": asset.env_var,
                "approx_mb": asset.approx_mb,
                "license": asset.license,
            }
        )
        results.append(result)
    return results


def configure_hf_offline(offline: bool = True) -> None:
    """Force Hugging Face libraries into offline mode for this process.

    ``transformers`` and ``huggingface_hub`` read these environment variables
    (and the hub's module constant) when deciding whether to make network
    calls. Setting both makes ``FND_OFFLINE=true`` / ``fnd check --offline``
    truly offline for model loading, not only for the detector's own stages.
    Call this before loading models. It never raises.
    """
    if not offline:
        return
    for name in _OFFLINE_ENV:
        os.environ[name] = "1"
    try:
        import huggingface_hub.constants as constants  # noqa: PLC0415

        if hasattr(constants, "HF_HUB_OFFLINE"):
            constants.HF_HUB_OFFLINE = True
    except Exception:  # noqa: BLE001 - optional dependency
        pass

