"""The decision pipeline.

Stage order:

0. System 1 gatekeeper - content type, check-worthiness and claims. Satire is
   routed away from Real/Fake instead of being forced into a truth label.
1. Live claim-level web check - evidence from fact-checkers and trusted outlets.
2. RoBERTa - language-model judgement of the text itself.
3. Legacy TF-IDF model - last resort when the transformer is unavailable.
4. Optional System 2 agent - when confidence is in the uncertain band,
   sources conflict, or a model-only verdict has no evidence.

A separate AI-generated text check runs on every input. It reports its own
``ai_generated`` field with partial span coverage and never changes the
Real/Fake verdict.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol
from urllib.parse import urlparse

from .agent import System2Agent, needs_escalation
from .ai_detect import AIDetector, HeuristicAIDetector
from .claims import Claim, extract_claims
from .clickbait import ClickbaitDetector
from .config import Settings
from .decision import ContentDecision, SystemOneGatekeeper
from .language import detect_language, is_english, language_summary
from .legacy import LegacyClassifier
from .model_assets import configure_hf_offline
from .text_utils import normalize_whitespace
from .transformer import TransformerClassifier
from .web_check import WebChecker, WebResult

SCORE_DISCLAIMER = (
    "Model scores are uncalibrated and are not probabilities that the claim is true."
)

logger = logging.getLogger(__name__)

WEB_REASON = "Live web verification"


class SupportsPredict(Protocol):
    def predict(self, text: str) -> tuple[str, float]:  # pragma: no cover - protocol
        ...


@dataclass(frozen=True)
class TrailStep:
    """One stage attempt, for the "how did we get here" panel."""

    stage: str
    status: str  # "hit" | "miss" | "skipped" | "error" | "info"
    detail: str = ""

    def to_dict(self) -> dict[str, str]:
        return {"stage": self.stage, "status": self.status, "detail": self.detail}


@dataclass(frozen=True)
class Verdict:
    """The result of one analysis."""

    label: str  # "Fake" | "Real" | "Satire" | "Unknown"
    confidence: float  # 0..100
    reason: str
    method: str
    evidence: tuple[dict[str, str], ...] = ()
    trail: tuple[dict[str, str], ...] = ()
    truncated: bool = False
    ai_generated: dict | None = None
    content_type: str = "news_report"
    content_confidence: float = 0.0
    claims: tuple[dict, ...] = ()
    decision: dict | None = None
    conflict: bool = False
    clickbait: dict | None = None

    @property
    def is_error(self) -> bool:
        return self.label not in {"Fake", "Real", "Satire"}

    def to_dict(self) -> dict:
        return {
            "label": self.label,
            "confidence": self.confidence,
            "confidence_note": SCORE_DISCLAIMER,
            "abstained": self.is_error,
            "reason": self.reason,
            "method": self.method,
            "evidence": list(self.evidence),
            "trail": list(self.trail),
            "truncated": self.truncated,
            "ai_generated": self.ai_generated,
            "content_type": self.content_type,
            "content_confidence": self.content_confidence,
            "claims": list(self.claims),
            "decision": self.decision,
            "conflict": self.conflict,
            "clickbait": self.clickbait,
        }


class Detector:
    """Run the stages in order and return the first clear verdict."""

    def __init__(
        self,
        settings: Settings,
        *,
        transformer: SupportsPredict | None = None,
        legacy: SupportsPredict | None = None,
        web_checker: Callable[[str], WebResult | None] | None = None,
        ai_detector: AIDetector | None = None,
        gatekeeper: SystemOneGatekeeper | None = None,
        agent: System2Agent | None = None,
        clickbait_detector: ClickbaitDetector | None = None,
        multilingual_transformer: SupportsPredict | None = None,
    ) -> None:
        self.settings = settings
        # Offline mode must also stop transformers/huggingface_hub from checking
        # the Hub when a model is loaded.
        configure_hf_offline(settings.offline)
        self.transformer = transformer
        self.legacy = legacy
        if multilingual_transformer is not None:
            self.multilingual_transformer = multilingual_transformer
        elif getattr(settings, "multilingual_transformer_model", ""):
            temperature = (
                getattr(settings, "multilingual_transformer_temperature", 0.0) or None
            )
            self.multilingual_transformer = TransformerClassifier(
                settings.multilingual_transformer_model,
                max_chars=settings.max_model_chars,
                temperature=temperature,
            )
        else:
            self.multilingual_transformer = None
        self.web_checker = web_checker
        if ai_detector is not None:
            self.ai_detector = ai_detector
        elif settings.enable_ai_check:
            self.ai_detector = HeuristicAIDetector()
        else:
            self.ai_detector = None

        if gatekeeper is not None:
            self.gatekeeper = gatekeeper
        elif settings.enable_decision:
            self.gatekeeper = SystemOneGatekeeper(settings)
        else:
            self.gatekeeper = None

        if clickbait_detector is not None:
            self.clickbait_detector = clickbait_detector
        elif settings.enable_clickbait:
            self.clickbait_detector = ClickbaitDetector.from_settings(settings)
        else:
            self.clickbait_detector = None

        if settings.offline:
            self.agent = None
        elif agent is not None:
            self.agent = agent
        elif settings.enable_agent:
            # Resolve any local open-weight model or hosted BYOK provider via
            # the brain runtime. Default: Ollama at 127.0.0.1:11434 with qwen3.
            self.agent = System2Agent.from_settings(settings)
        else:
            self.agent = None

    @classmethod
    def from_settings(cls, settings: Settings, base_dir=None) -> Detector:
        """Build a detector with the real backends wired up."""
        from pathlib import Path

        from .resources import resource_root

        configure_hf_offline(settings.offline)

        if base_dir:
            root = Path(base_dir)
        else:
            cwd = Path.cwd()
            local_artifacts = (cwd / "model.pkl").is_file() or (cwd / "vector.pkl").is_file()
            root = cwd if local_artifacts else resource_root()

        transformer = None
        if settings.enable_transformer:
            transformer = TransformerClassifier(
                settings.transformer_model, max_chars=settings.max_model_chars
            )

        legacy = None
        if settings.enable_legacy:
            legacy = LegacyClassifier(
                root / "model.pkl", root / "vector.pkl", allow_download=not settings.offline
            )

        web_checker = None
        if settings.web_enabled:
            web_checker = WebChecker(settings)

        ai_detector = None
        if settings.enable_ai_check:
            ai_detector = AIDetector.from_settings(settings)

        return cls(
            settings,
            transformer=transformer,
            legacy=legacy,
            web_checker=web_checker,
            ai_detector=ai_detector,
        )

    def engine_status(self) -> dict[str, str]:
        """Describe each backend for ``/health`` and the UI badge."""
        status: dict[str, str] = {}

        if self.web_checker is None:
            status["web"] = "disabled" if self.settings.offline else "off"
        elif isinstance(self.web_checker, WebChecker):
            status["web"] = self.web_checker.status()
        else:
            # A bare callable has no readiness probe.
            status["web"] = "enabled"

        status["transformer"] = self._backend_status(self.transformer)
        status["legacy"] = self._backend_status(self.legacy)

        if self.ai_detector is None:
            status["ai"] = "off"
        elif (
            getattr(self.ai_detector, "transformer", None) is not None
            and not self.ai_detector.transformer.is_loaded
        ):
            status["ai"] = "lazy"
        else:
            status["ai"] = "ready"
        status["decision"] = self.gatekeeper.status() if self.gatekeeper else "off"
        if self.agent is None:
            status["agent"] = "off"
        else:
            # A stand-in agent without status() (as in tests) counts as ready.
            agent_status = getattr(self.agent, "status", None)
            status["agent"] = agent_status() if callable(agent_status) else "ready"
        return status

    @staticmethod
    def _backend_status(backend) -> str:
        if backend is None:
            return "off"

        loaded = Detector._read_flag(backend, "is_loaded", default=None)
        if loaded is True:
            return "ready"

        available = Detector._read_flag(backend, "available", default=None)
        if available is False:
            return "missing"
        return "lazy"

    @staticmethod
    def _read_flag(backend, name: str, default: bool | None) -> bool | None:
        """Read a flag that may be a plain attribute, a property or a method."""
        value = getattr(backend, name, None)
        if value is None:
            return default
        if callable(value):
            try:
                return bool(value())
            except Exception:  # noqa: BLE001 - a status probe must not raise
                return default
        return bool(value)

    def analyze(self, text: str) -> Verdict:
        """Analyse raw text and never raise for a normal failure."""
        trail: list[TrailStep] = []
        cleaned = normalize_whitespace(text)
        if len(cleaned) < 40:
            return Verdict(
                label="Error",
                confidence=0.0,
                reason="The text is too short to analyse. Add at least a few sentences.",
                method="Input check",
                trail=(TrailStep("input", "error", "text shorter than 40 characters").to_dict(),),
            )

        truncated = len(cleaned) > self.settings.max_content_chars
        content = cleaned[: self.settings.max_content_chars]

        language = detect_language(content)
        trail.append(TrailStep("language", "info", language_summary(language)))
        english = is_english(language)
        multilingual_route = (not english) and bool(
            getattr(self.settings, "enable_multilingual", True)
        )
        # Optional opt-in: use the multilingual verdict encoder for English
        # too (the encoder is trained on claim-style text; English keeps its
        # gatekeeper, web check, AI and clickbait stages either way).
        english_multilingual = (
            english
            and bool(getattr(self.settings, "enable_multilingual", True))
            and bool(
                getattr(self.settings, "multilingual_transformer_english", False)
            )
            and getattr(self, "multilingual_transformer", None) is not None
        )

        content_decision, decision_info, claims = self._run_decision(
            content, trail, language=language
        )

        # Runs on every input and stays separate from the Fake/Real verdict.
        ai = self._run_ai(content, trail, language=language)
        clickbait = self._run_clickbait(content, trail, language=language)

        meta = {
            "content_type": content_decision.content_type if content_decision else "news_report",
            "content_confidence": content_decision.confidence if content_decision else 0.0,
            "claims": tuple(claim.to_dict() for claim in claims),
            "decision": decision_info,
            "clickbait": clickbait,
        }

        if content_decision is not None and content_decision.content_type == "satire_parody":
            trail.append(TrailStep("web", "skipped", "satire guard: no truth search"))
            return Verdict(
                label="Satire",
                confidence=round(min(0.95, max(0.5, content_decision.confidence)) * 100.0, 1),
                reason=(
                    "The text looks like satire or parody. Satire is not a factual claim, "
                    "so the app does not label it Real or Fake."
                ),
                method="System 1 gatekeeper (satire check)",
                trail=tuple(step.to_dict() for step in trail),
                truncated=truncated,
                ai_generated=ai,
                **meta,
            )

        web = self._run_web(
            content, trail, language=language, multilingual=multilingual_route
        )
        if web is not None:
            verdict = self._make_verdict(web, trail, truncated, ai, meta)
            return self._maybe_escalate(verdict, content, trail, meta)

        model = self._run_model(
            content,
            trail,
            language=language,
            multilingual=multilingual_route,
            english_multilingual=english_multilingual,
        )
        if model is not None:
            verdict = self._make_verdict(model, trail, truncated, ai, meta)
            return self._maybe_escalate(verdict, content, trail, meta)

        if not english:
            if multilingual_route:
                language_name = language["language_name"]
                multilingual_nli = getattr(
                    getattr(self, "gatekeeper", None), "multilingual_nli", None
                )
                nli_ready = bool(
                    multilingual_nli is not None
                    and getattr(multilingual_nli, "available", True)
                )
                if getattr(self.settings, "offline", False):
                    nli_note = (
                        "multilingual NLI is ready but had no evidence to judge "
                        "because live search is disabled offline"
                        if nli_ready
                        else "multilingual NLI is unavailable (install the ML extras "
                        "or check the local model cache), and live search is disabled "
                        "offline"
                    )
                    reason = (
                        f"The input appears to use {language_name}. English-only stages "
                        f"were skipped. The multilingual route found no verdict model, and "
                        f"{nli_note}. Set FND_MULTILINGUAL_TRANSFORMER_MODEL to a local "
                        "multilingual verdict model to score this language offline."
                    )
                else:
                    suggestions = []
                    if not nli_ready:
                        suggestions.append("install the ML extras for multilingual NLI")
                    if self.web_checker is None:
                        suggestions.append("enable live search")
                    suggestions.append(
                        "set FND_MULTILINGUAL_TRANSFORMER_MODEL to a local multilingual model"
                    )
                    reason = (
                        f"The input appears to use {language_name}. English-only stages "
                        "were skipped and the multilingual route found no confirming "
                        "evidence or configured verdict model. Try: "
                        + "; ".join(suggestions)
                        + "."
                    )
            else:
                reason = (
                    f"The input appears to use {language['language_name']}. The configured "
                    "stages are English-only, so analysis was skipped instead of passing "
                    "degenerate text to them; see the trail for the skipped stages."
                )
        else:
            reason = (
                "No engine could produce a result. Start the app with the transformer "
                "model available, or allow the live web check."
            )
        base = Verdict(
            label="Unknown",
            confidence=0.0,
            reason=reason,
            method="No verdict",
            trail=tuple(step.to_dict() for step in trail),
            truncated=truncated,
            ai_generated=ai,
            **meta,
        )
        return self._maybe_escalate(base, content, trail, meta)

    # -- stages ---------------------------------------------------------

    @staticmethod
    def _language_label(language: dict | None) -> str:
        if not isinstance(language, dict):
            return "non-English"
        return str(language.get("language_name") or language.get("script") or "non-English")

    def _run_decision(
        self,
        text: str,
        trail: list[TrailStep],
        *,
        language: dict | None = None,
    ) -> tuple[ContentDecision | None, dict, list[Claim]]:
        language = language or detect_language(text)
        if not is_english(language):
            label = self._language_label(language)
            trail.append(
                TrailStep(
                    "decision",
                    "skipped",
                    f"English-only gatekeeper and claims skipped for {label} input",
                )
            )
            route = (
                "multilingual"
                if getattr(self.settings, "enable_multilingual", True)
                else "abstain"
            )
            return (
                None,
                {
                    "enabled": self.gatekeeper is not None,
                    "language": language,
                    "skipped": "english-only",
                    "route": route,
                },
                [],
            )
        if self.gatekeeper is None:
            trail.append(TrailStep("decision", "skipped", "System 1 gatekeeper disabled"))
            claims = (
                extract_claims(text, max_claims=self.settings.max_claims)
                if self.settings.enable_claims
                else []
            )
            return None, {"enabled": False, "language": language}, claims

        content = self.gatekeeper.classify_content(text)
        if self.settings.enable_claims:
            try:
                checkworthy, worth_score, claims = self.gatekeeper.checkworthy(
                    text, max_claims=self.settings.max_claims
                )
            except Exception as exc:  # noqa: BLE001 - gatekeeper must not stop the run
                logger.info("Check-worthiness failed: %s", exc)
                checkworthy, worth_score, claims = True, 0.0, []
        else:
            checkworthy, worth_score, claims = True, 0.0, ()
        trail.append(
            TrailStep(
                "decision",
                "info",
                f"{content.content_type} ({round(content.confidence * 100)}%); "
                f"check-worthy={checkworthy} ({round(worth_score, 2)}); "
                f"claims={len(claims)}",
            )
        )
        info = {
            "enabled": True,
            "language": language,
            "method": content.method,
            "content_type": content.content_type,
            "content_confidence": round(content.confidence, 3),
            "signals": list(content.signals),
            "checkworthy": checkworthy,
            "check_worthiness": round(worth_score, 3),
            "claims": [claim.to_dict() for claim in claims],
        }
        return content, info, list(claims)

    def _run_ai(
        self,
        text: str,
        trail: list[TrailStep],
        *,
        language: dict | None = None,
    ) -> dict | None:
        if language is not None and not is_english(language):
            trail.append(
                TrailStep(
                    "ai",
                    "skipped",
                    f"English-only AI-text check skipped for {self._language_label(language)} input",
                )
            )
            return None
        if self.ai_detector is None:
            trail.append(TrailStep("ai", "skipped", "AI-text check disabled"))
            return None

        try:
            result = self.ai_detector.analyze(text)
        except Exception as exc:  # noqa: BLE001 - an auxiliary stage must not break the run
            logger.warning("AI-text check failed: %s", exc)
            trail.append(TrailStep("ai", "error", "AI-text check failed"))
            return None

        span_pct = round(getattr(result, "ai_span_ratio", 0.0) * 100.0)
        span_method = getattr(result, "span_method", "") or ""
        if span_method and span_method != result.method:
            span_note = f"sentence flags from {span_method}: {span_pct}%"
        else:
            span_note = f"{span_pct}% of sentences flagged"
        trail.append(
            TrailStep(
                "ai",
                "info",
                f"{result.label} (AI likelihood {result.ai_probability}%, "
                f"{span_note}, {result.method})",
            )
        )
        return result.to_dict()

    def _run_clickbait(
        self,
        text: str,
        trail: list[TrailStep],
        *,
        language: dict | None = None,
    ) -> dict | None:
        if language is not None and not is_english(language):
            trail.append(
                TrailStep(
                    "clickbait",
                    "skipped",
                    f"English-only clickbait check skipped for {self._language_label(language)} input",
                )
            )
            return None
        if self.clickbait_detector is None:
            trail.append(TrailStep("clickbait", "skipped", "clickbait check disabled"))
            return None
        try:
            result = self.clickbait_detector.analyze(text)
        except Exception as exc:  # noqa: BLE001 - auxiliary stage must not break a run
            logger.warning("Clickbait check failed: %s", exc)
            trail.append(TrailStep("clickbait", "error", "clickbait check failed"))
            return None
        trail.append(
            TrailStep(
                "clickbait",
                "info",
                f"{result.get('label')} (score {result.get('score')}, {result.get('method')})",
            )
        )
        return result

    def _run_web(
        self,
        text: str,
        trail: list[TrailStep],
        *,
        language: dict | None = None,
        multilingual: bool = False,
    ) -> Verdict | None:
        if language is not None and not is_english(language) and not multilingual:
            trail.append(
                TrailStep(
                    "web",
                    "skipped",
                    f"English-only claim matching skipped for {self._language_label(language)} input",
                )
            )
            return None
        if self.web_checker is None:
            trail.append(TrailStep("web", "skipped", "live check disabled"))
            return None

        try:
            result = self.web_checker(text)
        except Exception as exc:  # noqa: BLE001 - a stage must never break the run
            logger.warning("Web check stage failed: %s", exc)
            trail.append(TrailStep("web", "error", "live web check failed"))
            return None

        if result is None:
            trail.append(TrailStep("web", "miss", "no matching coverage found"))
            return None

        conflict = " (sources conflict)" if getattr(result, "conflict", False) else ""
        trail.append(
            TrailStep(
                "web",
                "hit",
                f"{len(result.evidence)} evidence pages{conflict}",
            )
        )
        return Verdict(
            label=result.label,
            confidence=result.confidence,
            reason=result.reason,
            method=WEB_REASON,
            evidence=tuple(item.to_dict() for item in result.evidence),
            conflict=getattr(result, "conflict", False),
        )

    def _run_multilingual_model(
        self, text: str, trail: list[TrailStep]
    ) -> Verdict | None:
        """Run the optional multilingual verdict encoder, if configured."""
        backend = getattr(self, "multilingual_transformer", None)
        if backend is None:
            trail.append(
                TrailStep(
                    "multilingual_model",
                    "skipped",
                    "no multilingual verdict model configured "
                    "(FND_MULTILINGUAL_TRANSFORMER_MODEL)",
                )
            )
            return None
        try:
            predicted, confidence = backend.predict(text)
        except Exception as exc:  # noqa: BLE001 - try the next stage
            logger.info("multilingual transformer stage unavailable: %s", exc)
            trail.append(
                TrailStep("multilingual_model", "error", "multilingual model stage failed")
            )
            return None
        trail.append(
            TrailStep(
                "multilingual_model",
                "hit",
                f"{predicted} at {confidence}%",
            )
        )
        reason = (
            "The multilingual language model found wording and structure that are "
            "typical of misinformation."
            if predicted == "Fake"
            else "The multilingual language model found wording and structure that "
            "are typical of factual reporting."
        )
        return Verdict(
            label=predicted,
            confidence=confidence,
            reason=reason,
            method="Multilingual transformer",
        )

    def _run_model(
        self,
        text: str,
        trail: list[TrailStep],
        *,
        language: dict | None = None,
        multilingual: bool = False,
        english_multilingual: bool = False,
    ) -> Verdict | None:
        if language is not None and not is_english(language):
            language_label = self._language_label(language)
            for name in ("transformer", "legacy"):
                trail.append(
                    TrailStep(
                        name,
                        "skipped",
                        f"English-only model skipped for {language_label} input",
                    )
                )
            if not multilingual:
                return None
            return self._run_multilingual_model(text, trail)
        if english_multilingual:
            verdict = self._run_multilingual_model(text, trail)
            if verdict is not None:
                return verdict
        for name, backend in (
            ("transformer", self.transformer),
            ("legacy", self.legacy),
        ):
            if backend is None:
                trail.append(TrailStep(name, "skipped", "backend disabled"))
                continue
            try:
                label, confidence = backend.predict(text)
            except Exception as exc:  # noqa: BLE001 - try the next backend
                logger.info("%s stage unavailable: %s", name, exc)
                trail.append(TrailStep(name, "error", f"{name} stage failed"))
                continue

            trail.append(TrailStep(name, "hit", f"{label} at {confidence}%"))
            reason = (
                "The language model found wording and structure that are typical of "
                "misinformation."
                if label == "Fake"
                else "The language model found wording and structure that are typical of "
                "factual reporting."
            )
            method = (
                "RoBERTa deep learning" if name == "transformer" else "TF-IDF fallback"
            )
            return Verdict(
                label=label,
                confidence=confidence,
                reason=reason,
                method=method,
            )

        return None

    def _make_verdict(
        self,
        result: Verdict,
        trail: list[TrailStep],
        truncated: bool,
        ai: dict | None,
        meta: dict,
    ) -> Verdict:
        return Verdict(
            label=result.label,
            confidence=result.confidence,
            reason=result.reason,
            method=result.method,
            evidence=result.evidence,
            trail=tuple(step.to_dict() for step in trail),
            truncated=truncated,
            ai_generated=ai,
            conflict=result.conflict,
            **meta,
        )

    def _maybe_escalate(
        self,
        verdict: Verdict,
        text: str,
        trail: list[TrailStep],
        meta: dict,
    ) -> Verdict:
        if self.agent is None:
            return self._refresh_trail(verdict, trail)
        payload = verdict.to_dict()
        conflict = verdict.conflict or bool(
            verdict.evidence
            and any(item.get("stance") == "contradicts" for item in verdict.evidence)
            and any(item.get("stance") == "supports" for item in verdict.evidence)
        )
        if not needs_escalation(payload, self.settings, conflict=conflict):
            return self._refresh_trail(verdict, trail)
        result = self.agent.analyze(
            text,
            payload,
            evidence=list(verdict.evidence),
            claims=list(verdict.claims),
        )
        if not result:
            trail.append(TrailStep("agent", "miss", "no usable answer"))
            return self._refresh_trail(verdict, trail)
        label = result.get("label")
        if label in {"Fake", "Real", "Satire", "Unknown"}:
            trail.append(
                TrailStep(
                    "agent",
                    "hit",
                    f"{label} at {result['confidence']}%",
                )
            )
            # Keep any first-pass evidence and add the agent's citations as
            # linkable evidence rows so the verdict stays auditable.
            evidence = list(verdict.evidence)
            known_urls = {str(item.get("url") or "") for item in evidence}
            for url in result.get("citations") or []:
                url = str(url or "").strip()
                if not url.startswith(("http://", "https://")) or url in known_urls:
                    continue
                known_urls.add(url)
                evidence.append(
                    {
                        "source": urlparse(url).netloc or url,
                        "url": url,
                        "stance": "agent_citation",
                        "title": "System 2 citation",
                        "claim": "",
                        "snippet": "",
                        "source_kind": "agent",
                        "query": "",
                    }
                )
            return Verdict(
                label=label,
                confidence=result["confidence"],
                reason=result.get("reason") or verdict.reason,
                method=result.get("method") or "System 2 agent",
                evidence=tuple(evidence),
                trail=tuple(step.to_dict() for step in trail),
                truncated=verdict.truncated,
                ai_generated=verdict.ai_generated,
                conflict=verdict.conflict,
                **meta,
            )
        trail.append(
            TrailStep("agent", "info", f"{result['label']} at {result['confidence']}%")
        )
        return self._refresh_trail(verdict, trail)

    @staticmethod
    def _refresh_trail(verdict: Verdict, trail: list[TrailStep]) -> Verdict:
        """Return the verdict with the latest trail, including agent steps."""
        return Verdict(
            label=verdict.label,
            confidence=verdict.confidence,
            reason=verdict.reason,
            method=verdict.method,
            evidence=verdict.evidence,
            trail=tuple(step.to_dict() for step in trail),
            truncated=verdict.truncated,
            ai_generated=verdict.ai_generated,
            content_type=verdict.content_type,
            content_confidence=verdict.content_confidence,
            claims=verdict.claims,
            decision=verdict.decision,
            conflict=verdict.conflict,
            clickbait=verdict.clickbait,
        )
