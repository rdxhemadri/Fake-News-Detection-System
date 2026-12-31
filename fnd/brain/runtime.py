"""Provider runtime resolution.

Resolution order (same idea as Hermes Agent):

1. explicit settings (``FND_BRAIN_PROVIDER`` / ``FND_BRAIN_MODEL`` /
   ``FND_BRAIN_BASE_URL`` / ``FND_BRAIN_API_KEY``)
2. legacy ``FND_AGENT_ENDPOINT`` / ``FND_AGENT_MODEL`` / ``FND_AGENT_API_KEY``
3. auto-detection: a reachable local server first, then a hosted provider
   whose own environment variable holds a key
4. last resort: the free local Ollama default

An API key is scoped to its provider. A key is only sent to the base URL of
the provider that owns the env var, so ``OPENROUTER_API_KEY`` never leaks to a
custom endpoint.

A fallback chain can be set with ``FND_BRAIN_FALLBACK`` as a comma-separated
list of ``provider:model`` entries, for example
``ollama:qwen3,openrouter:meta-llama/llama-3.3-70b-instruct:free``.
"""

from __future__ import annotations

import logging
import os
import re
from dataclasses import dataclass
from urllib.parse import urlparse

from .client import ModelTarget
from .providers import (
    API_ANTHROPIC,
    API_CHAT,
    HOSTED_ORDER,
    LOCAL_ORDER,
    ProviderProfile,
    get_provider,
    normalise_provider_id,
)

logger = logging.getLogger(__name__)

# A local endpoint can change model at any time, so these are the defaults to
# try for providers with no fixed default model.
_GENERIC_MODEL = "qwen3"


@dataclass(frozen=True)
class ResolvedRuntime:
    """The primary target plus the fallback chain, in try order."""

    target: ModelTarget
    fallback: tuple[ModelTarget, ...] = ()

    def chain(self) -> tuple[ModelTarget, ...]:
        return (self.target, *self.fallback)

    def public(self) -> dict:
        return {
            "primary": self.target.public(),
            "fallback": [item.public() for item in self.fallback],
        }


def _split_keys(raw: str) -> tuple[str, ...]:
    return tuple(item.strip() for item in (raw or "").split(",") if item.strip())


# A base URL that already carries an API version, such as ``/v1``,
# ``/v1beta/openai`` (Gemini) or ``/v2``. Do not append another version.
_VERSIONED_PATH = re.compile(r"/v\d+(?:\.\d+)?(?:(?:alpha|beta)\d*)?(?:/openai)?$")


def normalize_base_url(url: str) -> str:
    """Return an OpenAI-compatible base URL with one API version path."""
    cleaned = (url or "").strip().rstrip("/")
    if not cleaned:
        return ""
    if "://" not in cleaned:
        cleaned = "http://" + cleaned
    if cleaned.endswith("/chat/completions"):
        cleaned = cleaned.removesuffix("/chat/completions")
    if _VERSIONED_PATH.search(cleaned):
        return cleaned
    return cleaned + "/v1"


def _url_host(url: str) -> str:
    """Return the lower-case host name of an http(s) URL, or an empty string."""
    cleaned = (url or "").strip()
    if not cleaned:
        return ""
    if "://" not in cleaned:
        cleaned = "https://" + cleaned
    try:
        parsed = urlparse(cleaned)
    except ValueError:
        return ""
    if parsed.scheme not in {"http", "https"}:
        return ""
    return (parsed.hostname or "").lower()


def is_anthropic_url(url: str) -> bool:
    """True only for the real Anthropic API host, never a look-alike URL."""
    return _url_host(url) == "api.anthropic.com"


def is_local_url(url: str) -> bool:
    """True for loopback HTTP(S) endpoints using an exact loopback host."""
    cleaned = (url or "").strip()
    if "://" not in cleaned:
        cleaned = "http://" + cleaned
    try:
        parsed = urlparse(cleaned)
    except ValueError:
        return False
    return parsed.scheme in {"http", "https"} and (parsed.hostname or "").lower() in {
        "127.0.0.1",
        "localhost",
        "::1",
    }


def _api_mode_for(profile: ProviderProfile, base_url: str) -> str:
    if profile.api_mode == API_ANTHROPIC:
        return API_ANTHROPIC
    if is_anthropic_url(base_url):
        return API_ANTHROPIC
    return API_CHAT


def _keys_for(
    profile: ProviderProfile,
    settings,
    *,
    primary: bool = False,
) -> tuple[str, ...]:
    """Keys for one provider only. Never read another provider's key."""
    keys: list[str] = []
    if primary:
        brain_key = getattr(settings, "brain_api_key", "") or ""
        keys.extend(_split_keys(brain_key))
    for env_var in profile.env_vars:
        keys.extend(_split_keys(os.environ.get(env_var, "")))
    if profile.local and not keys:
        # Local servers usually need no key. Some vLLM/LM Studio setups use one.
        for env_var in profile.env_vars:
            keys.extend(_split_keys(os.environ.get(env_var, "")))
    # Remove duplicates while keeping order.
    unique: list[str] = []
    for key in keys:
        if key not in unique:
            unique.append(key)
    return tuple(unique)


def _base_url_for(
    profile: ProviderProfile,
    settings,
    *,
    primary: bool = False,
) -> str:
    raw = ""
    if primary:
        raw = (getattr(settings, "brain_base_url", "") or "").strip()
    if not raw:
        for env_var in profile.base_url_env:
            value = (os.environ.get(env_var, "") or "").strip()
            if value:
                raw = value
                break
    if not raw:
        raw = profile.base_url
    if not raw:
        return ""
    if profile.api_mode == API_ANTHROPIC and is_anthropic_url(raw):
        return raw.rstrip("/")
    if profile.api_mode == API_ANTHROPIC and primary:
        return raw.rstrip("/")
    return normalize_base_url(raw)


def _make_target(
    profile: ProviderProfile,
    model: str,
    settings,
    *,
    primary: bool,
    source: str,
    api_key_override: str = "",
) -> ModelTarget:
    base_url = _base_url_for(profile, settings, primary=primary)
    keys = _keys_for(profile, settings, primary=primary)
    if api_key_override:
        keys = (api_key_override, *keys) if api_key_override not in keys else keys
    first_key = keys[0] if keys else ""
    api_mode = _api_mode_for(profile, base_url)
    chosen_model = model or profile.default_model
    if not chosen_model and profile.local:
        chosen_model = _GENERIC_MODEL
    return ModelTarget(
        provider=profile.id,
        model=chosen_model,
        api_mode=api_mode,
        base_url=base_url,
        api_key=first_key,
        key_pool=keys,
        local=profile.local,
        source=source,
    )


def probe_local_models(base_url: str, *, timeout: float = 0.4) -> list[str]:
    """Ask a local OpenAI-compatible server for its model list.

    Returns an empty list when the server is not reachable. Never raises.
    """
    if not base_url:
        return []
    try:
        import requests  # noqa: PLC0415 - optional network call
    except Exception:  # noqa: BLE001
        return []
    try:
        response = requests.get(base_url.rstrip("/") + "/models", timeout=timeout)
        if response.status_code != 200:
            return []
        data = response.json()
    except Exception:  # noqa: BLE001 - probe must not break resolution
        return []
    items = data.get("data") if isinstance(data, dict) else data
    models: list[str] = []
    if isinstance(items, list):
        for item in items:
            if isinstance(item, dict):
                model_id = item.get("id") or item.get("name")
                if model_id:
                    models.append(str(model_id))
    return models


def parse_fallback_chain(raw: str) -> list[tuple[str, str]]:
    """Parse ``provider:model,provider:model`` entries.

    Only the first colon splits the entry, so OpenRouter models such as
    ``openrouter:meta-llama/llama-3.3-70b-instruct:free`` stay intact.
    """
    entries: list[tuple[str, str]] = []
    for chunk in (raw or "").split(","):
        item = chunk.strip()
        if not item:
            continue
        if ":" in item:
            provider, model = item.split(":", 1)
        else:
            provider, model = item, ""
        provider_id = normalise_provider_id(provider)
        if provider_id:
            entries.append((provider_id, model.strip()))
    return entries


def _fallback_targets(settings, primary: ModelTarget) -> tuple[ModelTarget, ...]:
    targets: list[ModelTarget] = []
    seen = {(primary.provider, primary.base_url, primary.model)}
    for provider_id, model in parse_fallback_chain(getattr(settings, "brain_fallback", "")):
        profile = get_provider(provider_id)
        if profile is None:
            continue
        same_as_primary = profile.id == primary.provider
        target = _make_target(
            profile,
            model,
            settings,
            primary=same_as_primary,
            source="fallback",
        )
        if not target.base_url:
            continue
        if profile.requires_key and not target.has_key:
            continue
        if not target.model:
            continue
        key = (target.provider, target.base_url, target.model)
        if key in seen:
            continue
        seen.add(key)
        targets.append(target)
    return tuple(targets)


def resolve_runtime(
    settings,
    *,
    probe: bool = True,
    probe_fn=probe_local_models,
) -> ResolvedRuntime:
    """Resolve the primary model target and its fallback chain."""
    if getattr(settings, "offline", False):
        raise ValueError("Model calls are disabled in offline mode.")
    explicit = normalise_provider_id(getattr(settings, "brain_provider", ""))
    model = (getattr(settings, "brain_model", "") or "").strip()

    target: ModelTarget | None = None

    if explicit:
        profile = get_provider(explicit)
        if profile is None:
            logger.warning("Unknown brain provider %s; falling back to auto", explicit)
        else:
            chosen = model
            if not chosen and profile.local and probe:
                found = probe_fn(_base_url_for(profile, settings, primary=True))
                chosen = _pick_local_model(profile, found)
            target = _make_target(
                profile,
                chosen,
                settings,
                primary=True,
                source="config",
            )

    if target is None and not explicit:
        legacy_endpoint = (getattr(settings, "agent_endpoint", "") or "").strip()
        if legacy_endpoint:
            base_url = (
                legacy_endpoint.rstrip("/")
                if is_anthropic_url(legacy_endpoint)
                else normalize_base_url(legacy_endpoint)
            )
            api_mode = (
                API_ANTHROPIC if is_anthropic_url(base_url) else API_CHAT
            )
            key = (
                (getattr(settings, "brain_api_key", "") or "")
                or (getattr(settings, "agent_api_key", "") or "")
            )
            chosen = model or (getattr(settings, "agent_model", "") or "") or _GENERIC_MODEL
            target = ModelTarget(
                provider="custom",
                model=chosen,
                api_mode=api_mode,
                base_url=base_url,
                api_key=key,
                key_pool=(key,) if key else (),
                local=is_local_url(base_url),
                source="legacy_agent_endpoint",
            )

    if target is None:
        target = _auto_resolve(settings, model, probe=probe, probe_fn=probe_fn)

    fallback = _fallback_targets(settings, target)
    return ResolvedRuntime(target=target, fallback=fallback)


def _pick_local_model(profile: ProviderProfile, found: list[str]) -> str:
    if profile.default_model and (not found or profile.default_model in found):
        return profile.default_model
    if found:
        return found[0]
    return profile.default_model or _GENERIC_MODEL


def _auto_resolve(settings, model: str, *, probe: bool, probe_fn) -> ModelTarget:
    # 0. An explicit base URL with no provider: use it as a custom endpoint.
    raw_base = (
        getattr(settings, "brain_base_url", "")
        or os.environ.get("FND_BRAIN_BASE_URL", "")
    ).strip()
    if raw_base:
        api_mode = (
            API_ANTHROPIC if is_anthropic_url(raw_base) else API_CHAT
        )
        base_url = (
            raw_base.rstrip("/")
            if api_mode == API_ANTHROPIC
            else normalize_base_url(raw_base)
        )
        raw_key = (
            getattr(settings, "brain_api_key", "")
            or os.environ.get("FND_BRAIN_API_KEY", "")
        )
        keys = _split_keys(raw_key)
        return ModelTarget(
            provider="custom",
            model=model or _GENERIC_MODEL,
            api_mode=api_mode,
            base_url=base_url,
            api_key=keys[0] if keys else "",
            key_pool=keys,
            local=is_local_url(base_url),
            source="auto-base-url",
        )

    # 1. Reachable local server. Free and offline.
    if probe:
        for provider_id in LOCAL_ORDER:
            profile = get_provider(provider_id)
            if profile is None:
                continue
            base_url = _base_url_for(profile, settings)
            found = probe_fn(base_url)
            if found:
                chosen = model or _pick_local_model(profile, found)
                return _make_target(profile, chosen, settings, primary=False, source="auto-local")

    # 2. Hosted provider whose own environment variable holds a key.
    for provider_id in HOSTED_ORDER:
        profile = get_provider(provider_id)
        if profile is None:
            continue
        keys = _keys_for(profile, settings)
        if keys:
            chosen = model or profile.default_model
            if chosen:
                return _make_target(
                    profile, chosen, settings, primary=False, source="auto-env"
                )

    # 3. Default free local target. The client reports a clear error if Ollama
    # is not running.
    profile = get_provider("ollama")
    assert profile is not None  # registry always has ollama
    return _make_target(
        profile,
        model or profile.default_model or _GENERIC_MODEL,
        settings,
        primary=False,
        source="default-local",
    )


def resolve_target(
    provider: str,
    model: str,
    settings,
    *,
    source: str = "config",
) -> ModelTarget:
    """Resolve one explicit provider:model pair (used by auxiliary tasks)."""
    profile = get_provider(provider)
    if profile is None:
        raise ValueError(f"Unknown provider: {provider}")
    brain_provider = normalise_provider_id(getattr(settings, "brain_provider", ""))
    same_as_primary = bool(brain_provider) and profile.id == brain_provider
    return _make_target(profile, model, settings, primary=same_as_primary, source=source)
