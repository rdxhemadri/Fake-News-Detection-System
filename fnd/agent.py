"""Optional System 2 agent escalation.

The agent runs only when the fast pipeline is uncertain or sources conflict.
It uses the model brain in ``fnd/brain``, so it works with any local
open-weight model (free default: Ollama at ``http://127.0.0.1:11434/v1`` with
``qwen3``) and with any hosted provider through an API key.

Resolution order of the brain: ``FND_BRAIN_PROVIDER``, legacy
``FND_AGENT_ENDPOINT``, a reachable local server, then a hosted provider whose
env var holds a key. With the feature disabled the agent stays off, so the app
remains offline-safe.
"""

from __future__ import annotations

import logging
import time

from .brain.client import BrainClient, ProviderError
from .brain.loop import BrainAgent, parse_json_object
from .brain.prompts import build_system_prompt
from .brain.providers import get_provider
from .brain.runtime import (
    ModelTarget,
    ResolvedRuntime,
    is_anthropic_url,
    is_local_url,
    probe_local_models,
    resolve_runtime,
)
from .brain.tools import ToolRegistry, build_default_tools

logger = logging.getLogger(__name__)

# How long a local probe answer is reused, so /health does not probe on every call.
STATUS_PROBE_TTL_SECONDS = 30.0


class System2Agent:
    """Ask a tool-using LLM for a cited second opinion."""

    def __init__(
        self,
        endpoint: str = "",
        *,
        model: str = "",
        api_key: str = "",
        timeout: float = 30.0,
        settings=None,
        runtime=None,
        client: BrainClient | None = None,
        tools: ToolRegistry | None = None,
    ) -> None:
        self._settings = None if getattr(settings, "offline", False) else settings
        self._runtime = runtime
        self._client = client
        self._tools = tools
        self.timeout = timeout
        self._endpoint = (endpoint or "").strip()
        self._fallback_model = model or "qwen3"
        self._fallback_api_key = api_key
        self._probe_cache: tuple[float, str, str] | None = None

    @classmethod
    def from_settings(cls, settings) -> System2Agent:
        """Create an agent that resolves its model lazily on first use."""
        return cls(
            timeout=float(getattr(settings, "brain_timeout", 60.0) or 60.0),
            settings=settings,
        )

    @property
    def endpoint(self) -> str:
        runtime = self._runtime
        return runtime.target.base_url if runtime is not None else self._endpoint

    @property
    def model(self) -> str:
        runtime = self._runtime
        return runtime.target.model if runtime is not None else self._fallback_model

    @property
    def available(self) -> bool:
        if self._client is not None:
            return True
        if self._settings is not None:
            return True
        return bool(self._endpoint)

    def status(self, *, probe_fn=probe_local_models, clock=time.monotonic) -> str:
        """Describe the agent for ``/health`` without calling a model.

        ``"ready"``: a client was given, or the local server answered its model list.
        ``"offline"``: the local server did not answer.
        ``"unverified"``: a hosted target has a key, or a custom endpoint needs none.
        It is not called, so ``/health`` stays fast and costs nothing.
        ``"off"``: a hosted provider has no key, so escalation cannot work.
        """
        if self._client is not None:
            return "ready"
        runtime = self._runtime
        if runtime is None and self._settings is not None:
            runtime = resolve_runtime(self._settings, probe=False)
        if runtime is None:
            runtime = self._resolve()
        if runtime is None:
            return "off"
        target = runtime.target
        if target.local:
            return self._probe_status(target.base_url, probe_fn, clock)
        if target.has_key:
            return "unverified"
        profile = get_provider(target.provider)
        if profile is not None and not profile.requires_key:
            return "unverified"
        return "off"

    def _probe_status(self, base_url: str, probe_fn, clock) -> str:
        now = clock()
        cached = self._probe_cache
        if (
            cached is not None
            and cached[1] == base_url
            and now - cached[0] < STATUS_PROBE_TTL_SECONDS
        ):
            return cached[2]
        result = "ready" if probe_fn(base_url) else "offline"
        self._probe_cache = (now, base_url, result)
        return result

    def _resolve(self) -> ResolvedRuntime | None:
        if self._runtime is not None:
            return self._runtime
        if self._settings is not None:
            self._runtime = resolve_runtime(self._settings, probe=True)
            return self._runtime
        if not self._endpoint:
            return None
        url = self._endpoint.rstrip("/")
        api_mode = "anthropic_messages" if is_anthropic_url(url) else "chat_completions"
        if api_mode == "chat_completions":
            if url.endswith("/chat/completions"):
                url = url.removesuffix("/chat/completions")
            if not url.endswith("/v1"):
                url = url + "/v1"
        key = self._fallback_api_key
        target = ModelTarget(
            provider="custom",
            model=self._fallback_model,
            api_mode=api_mode,
            base_url=url,
            api_key=key,
            key_pool=(key,) if key else (),
            local=is_local_url(url),
            source="legacy_agent_endpoint",
        )
        self._runtime = ResolvedRuntime(target=target)
        return self._runtime

    def _prompt(self, text: str, verdict: dict, evidence: list[dict], claims: list[dict]) -> str:
        evidence_lines = []
        for item in evidence[:8]:
            evidence_lines.append(
                f"- {item.get('source', '')}: {item.get('title', '')} "
                f"[{item.get('stance', '')}] {item.get('url', '')}"
            )
        claim_lines = [f"- {item.get('text', '')}" for item in claims[:8]]
        return (
            "Decide whether the text is Fake, Real, Satire or Unknown. "
            "Fake means the core factual claim is fabricated or contradicted by reliable "
            "evidence. Do not label text Fake just because it is opinion, analysis or a "
            "feature, or because its viewpoint is controversial. Satire means parody or "
            "ironic mock-news. Real means legitimate reporting, analysis or opinion with no "
            "evidence of fabrication. Unknown means you cannot verify it. "
            "A first-pass label without evidence is only a hint, not a fact: verify with "
            "the tools before agreeing with it. "
            "Use only the given text, evidence and tool results. Do not invent sources. "
            "Return one JSON object with keys: label, confidence (0-100), reason, citations "
            "(list of URLs from the evidence or tools).\n\n"
            f"First-pass label: {verdict.get('label')} ({verdict.get('confidence')}%)\n"
            f"First-pass reason: {verdict.get('reason')}\n\n"
            "Claims:\n" + ("\n".join(claim_lines) or "- (none)") + "\n\n"
            "Evidence:\n" + ("\n".join(evidence_lines) or "- (none)") + "\n\n"
            f"Text:\n{text[:8_000]}"
        )

    def _get_agent(self, evidence: list[dict], claims: list[dict]) -> tuple[BrainAgent, str] | None:
        runtime = self._resolve()
        if runtime is None:
            return None
        if self._client is None:
            settings = self._settings
            self._client = BrainClient(
                runtime,
                max_retries=int(getattr(settings, "brain_max_retries", 2)) if settings else 2,
                timeout=self.timeout,
                user_agent=str(getattr(settings, "brain_user_agent", "") or "") if settings else "",
            )
        if self._tools is None:
            self._tools = build_default_tools(self._settings) if self._settings else ToolRegistry()
        if self._settings is not None:
            max_turns = int(getattr(self._settings, "brain_max_turns", 4))
        else:
            max_turns = 4
        context_lines = [
            f"Evidence count: {len(evidence)}",
            f"Claim count: {len(claims)}",
        ]
        context = "\n".join(context_lines)
        system = build_system_prompt(tools=self._tools.names(), context=context)
        agent = BrainAgent(
            self._client,
            self._tools,
            max_turns=max_turns,
            system_prompt=system,
        )
        return agent, runtime.target.provider

    def analyze(
        self,
        text: str,
        verdict: dict,
        *,
        evidence: list[dict] | None = None,
        claims: list[dict] | None = None,
    ) -> dict | None:
        evidence = evidence or []
        claims = claims or []
        built = self._get_agent(evidence, claims)
        if built is None:
            return None
        agent, _provider = built
        prompt = self._prompt(text, verdict, evidence, claims)
        try:
            result = agent.run(prompt)
        except ProviderError as exc:
            logger.info("System 2 agent failed: %s", exc)
            return None
        except Exception as exc:  # noqa: BLE001 - optional stage
            logger.info("System 2 agent failed: %s", exc)
            return None
        if result.stopped == "error" or not result.final_response:
            logger.info("System 2 agent failed: %s", result.error)
            return None

        parsed = parse_json_object(result.final_response)
        if not parsed:
            return None
        label = str(parsed.get("label", "")).strip()
        if label not in {"Fake", "Real", "Unknown", "Satire"}:
            return None
        try:
            confidence = float(parsed.get("confidence", 0.0))
        except (TypeError, ValueError):
            confidence = 0.0
        citations = parsed.get("citations") if isinstance(parsed.get("citations"), list) else []
        return {
            "label": label,
            "confidence": round(max(0.0, min(100.0, confidence)), 1),
            "reason": str(parsed.get("reason", ""))[:500],
            "citations": [str(item) for item in citations[:8]],
            "method": f"System 2 agent ({result.model or self.model})",
            "provider": result.provider,
            "iterations": result.iterations,
            "trail": result.trail,
        }


def needs_escalation(verdict: dict, settings, *, conflict: bool = False) -> bool:
    """True when the first-pass result needs a cited second opinion.

    Besides the configured uncertain-confidence band, a model-only verdict
    (empty evidence) is escalated when ``agent_escalate_without_evidence`` is
    on. Raw model confidence is overconfident out of domain, so a confident
    Fake/Real with no supporting or contradicting source is exactly the case a
    tool-using agent should verify.
    """
    if not getattr(settings, "enable_agent", False):
        return False
    if conflict:
        return True
    label = str(verdict.get("label", ""))
    if label in {"Error", "Satire"}:
        return False
    if (
        getattr(settings, "agent_escalate_without_evidence", True)
        and "evidence" in verdict
        and not verdict.get("evidence")
    ):
        return True
    try:
        confidence = float(verdict.get("confidence", 0.0)) / 100.0
    except (TypeError, ValueError):
        confidence = 0.0
    if label == "Unknown" or confidence <= 0:
        return True
    low = float(getattr(settings, "agent_uncertain_low", 0.35))
    high = float(getattr(settings, "agent_uncertain_high", 0.75))
    return low <= confidence <= high
