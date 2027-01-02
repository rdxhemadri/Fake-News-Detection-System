"""Auxiliary model routing.

Side tasks (claim rewrite, short summaries, title generation) can use their own
provider/model instead of the main chat model. Set ``FND_AUX_PROVIDER`` and
``FND_AUX_MODEL`` to point them elsewhere. By default they reuse the main
resolved runtime and its fallback chain.
"""

from __future__ import annotations

import logging
from typing import Any

from .client import BrainClient, ProviderError
from .runtime import resolve_target

logger = logging.getLogger(__name__)


def resolve_auxiliary_runtime(settings):
    """Return a runtime for side tasks: own provider if set, else main."""
    if getattr(settings, "offline", False):
        return None
    provider = (getattr(settings, "aux_provider", "") or "").strip()
    if not provider:
        from .runtime import resolve_runtime  # noqa: PLC0415

        return resolve_runtime(settings, probe=False)
    from .runtime import ResolvedRuntime  # noqa: PLC0415

    model = (getattr(settings, "aux_model", "") or "").strip()
    target = resolve_target(provider, model, settings, source="aux")
    return ResolvedRuntime(target=target)


class AuxiliaryClient:
    """Small text completion helper for side tasks. Never raises."""

    def __init__(self, settings, *, client: BrainClient | None = None) -> None:
        self.settings = settings
        if client is not None:
            self.client = client
        else:
            try:
                runtime = resolve_auxiliary_runtime(settings)
            except ValueError as exc:
                logger.info("Auxiliary runtime unavailable: %s", exc)
                runtime = None
            self.client = (
                BrainClient(
                    runtime,
                    max_retries=int(getattr(settings, "brain_max_retries", 2)),
                    timeout=float(getattr(settings, "brain_timeout", 60.0)),
                    user_agent=str(getattr(settings, "brain_user_agent", "") or ""),
                )
                if runtime is not None
                else None
            )

    @property
    def available(self) -> bool:
        return self.client is not None

    def complete(
        self,
        prompt: str,
        *,
        system: str = "You are a careful fact-checking assistant. Answer briefly.",
        temperature: float = 0.0,
        max_tokens: int = 512,
    ) -> str | None:
        if self.client is None:
            return None
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": system},
            {"role": "user", "content": prompt},
        ]
        try:
            response = self.client.chat(
                messages, temperature=temperature, max_tokens=max_tokens
            )
        except ProviderError as exc:
            logger.info("Auxiliary call failed: %s", exc)
            return None
        return response.text.strip() or None
