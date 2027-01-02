"""System 1 decision gatekeeper.

The gatekeeper answers small schema-constrained questions, such as content
type, check-worthiness and evidence stance, instead of writing free text.
The default provider is a fast dependency-free heuristic. You can switch to a
local or hosted System 1 engine (Laya, Kev, Jev or any compatible HTTP server)
with ``FND_DECISION_PROVIDER`` and ``FND_DECISION_ENDPOINT``.

The provider is optional. Any error falls back to the heuristic so the
pipeline still works offline.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from typing import Protocol

from .claims import Claim, best_claim, claim_overlap, extract_claims
from .language import detect_language, is_english
from .model_assets import configure_hf_offline
from .nli import LocalNLI
from .text_utils import normalize_whitespace

logger = logging.getLogger(__name__)

CONTENT_TYPES: tuple[str, ...] = (
    "news_report",
    "satire_parody",
    "opinion",
    "rumor_forward",
    "press_release",
)
EVIDENCE_STANCES: tuple[str, ...] = (
    "supports",
    "refutes_debunks",
    "mentions_only",
    "unrelated",
)

_SATIRE_PATTERNS: tuple[tuple[re.Pattern[str], float], ...] = (
    (
        re.compile(
            # A report can discuss satire or debunk a story without being satire itself.
            r"^\[(?:satire|parody|spoof|humou?r)\]|"
            r"^(?:satire|parody|spoof|humou?r)(?=:|$)|"
            r"^this(?: article| story| post| piece)? is (?:satire|satirical|a parody|a spoof)\b|"
            r"\b(faking news|beaverton|babylon bee|reductress|the onion (?:reports|reported|satire))\b",
            re.IGNORECASE,
        ),
        0.65,
    ),
    (
        re.compile(
            r"\b(area man|local man|area woman|local woman|man who|woman who)\b",
            re.IGNORECASE,
        ),
        0.45,
    ),
    (
        re.compile(
            r"\b(moon|sun|planet|earth)\b.{0,50}\b(cheese|plastic|hollow|flat)\b",
            re.IGNORECASE | re.DOTALL,
        ),
        0.8,
    ),
    (
        re.compile(
            r"\b(emotional support|support peacocks?|support (?:animals?|llamas?|penguins?))\b",
            re.IGNORECASE,
        ),
        0.55,
    ),
    (
        re.compile(
            r"\b(minister|ministry|government|parliament|council|police)\b.{0,70}"
            r"\b(whatsapp|emoji|meme|selfie|peacock|unicorn|cheese|moon)\b",
            re.IGNORECASE,
        ),
        0.6,
    ),
    (
        re.compile(
            r"\b(aliens?|time travel|unicorn|zombie|wizard|magic wand|teleport)\b",
            re.IGNORECASE,
        ),
        0.4,
    ),
    (
        re.compile(
            r"\b(reportedly|presumably|allegedly)\b.{0,70}"
            r"\b(cheese|peacock|emoji|moon|unicorn)\b",
            re.IGNORECASE,
        ),
        0.4,
    ),
)

_PRESS_RELEASE_RE = re.compile(
    r"\b(for immediate release|media contact|press release|is pleased to announce|"
    r"announces today|press contact|about the company)\b",
    re.IGNORECASE,
)
_RUMOR_RE = re.compile(
    r"\b(forward this|forward to|forwarded many|share with \d+|share this with|"
    r"fwd:|must share|circulate|breaking!!!|urgent!!!|miracle cure|"
    r"doctors are shocked|government is giving free|free recharge|free laptops?|"
    r"send this (?:on|via|to)|share this (?:on|via|to)|"
    r"(?:forward|share|send)\s+(?:it|this)\s+(?:on|via)\s+whatsapp)\b",
    re.IGNORECASE,
)
_OPINION_RE = re.compile(
    r"\b(i think|i believe|in my opinion|in our view|we should|they should|"
    r"editorial|opinion piece|column:|the writer argues|commentary)\b",
    re.IGNORECASE,
)
_DEBUNK_RE = re.compile(
    r"\b(debunk(?:ed|s|ing)?|fact[- ]check(?:ed|s)?|false claim|claim is false|"
    r"is false|falsehood|falsely|not true|untrue|no evidence|hoax|misleading|"
    r"misinformation|disinformation|baseless|fabricated|refut(?:e|ed|es)|"
    r"busted|myth)\b",
    re.IGNORECASE,
)
# Fact-checker pages often use a single rating word such as "False" or "Hoax".
# Trusted news pages need the stricter pattern above so normal reporting about
# a false claim is not treated as a correction.
_FACT_CHECK_RATING_RE = re.compile(
    r"\b(false|fake|hoax|debunked|misleading|misinformation|satire|no evidence)\b",
    re.IGNORECASE,
)
_SUPPORT_RE = re.compile(
    r"\b(confirmed|confirms|reported|reports|reporting|announced|announces|"
    r"said|says|according to|official|approved|passed|launched|published|"
    r"verified|shows|found)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class ContentDecision:
    content_type: str
    confidence: float  # 0..1
    signals: tuple[str, ...] = ()
    method: str = "System 1 heuristic"

    def to_dict(self) -> dict:
        return {
            "content_type": self.content_type,
            "confidence": round(self.confidence, 3),
            "signals": list(self.signals),
            "method": self.method,
        }


@dataclass(frozen=True)
class StanceDecision:
    stance: str  # supports | refutes_debunks | mentions_only | unrelated
    confidence: float  # 0..1
    method: str = "System 1 heuristic"

    def to_dict(self) -> dict:
        return {
            "stance": self.stance,
            "confidence": round(self.confidence, 3),
            "method": self.method,
        }


class SystemOneProvider(Protocol):
    name: str

    def decide(self, question: str, choices: list[str], context: str) -> dict:
        ...  # pragma: no cover - protocol


class HeuristicSystemOne:
    """Fast local rules plus an optional trained satire classifier."""

    name = "System 1 heuristic"

    def __init__(self, classifier=None) -> None:
        # classifier is a SatireClassifier-like object with probability(),
        # threshold() and method. It is optional so tests and offline installs
        # without the model still work.
        self.classifier = classifier

    def _classifier_score(self, text: str) -> tuple[float | None, float, str]:
        if self.classifier is None:
            return None, 0.5, ""
        try:
            probability = self.classifier.probability(text)
            threshold = float(self.classifier.threshold())
        except Exception:  # noqa: BLE001 - optional model must not break the run
            return None, 0.5, ""
        if probability is None:
            return None, threshold, ""
        return float(probability), threshold, str(
            getattr(self.classifier, "method", "Trained satire classifier")
        )

    def classify_content(self, text: str) -> ContentDecision:
        cleaned = normalize_whitespace(text)
        if not cleaned:
            return ContentDecision("news_report", 0.3, (), self.name)

        # Satire takes priority over viral-forward wording. A spoof can use
        # the words "WhatsApp" or "forward" without being a real rumour.
        satire_score = 0.0
        satire_signal = ""
        for index, (pattern, weight) in enumerate(_SATIRE_PATTERNS):
            match = pattern.search(cleaned)
            if match and weight > satire_score:
                satire_score = weight
                satire_signal = f"generic satire cue {index + 1}: {match.group(0)[:40]}"

        probability, threshold, model_method = self._classifier_score(cleaned)
        if probability is not None and probability >= threshold:
            # A strong viral-forward or health-hoax marker is a rumour, not
            # satire, unless a generic satire cue or explicit parody word is
            # present. This keeps forward-style hoaxes out of the Satire label.
            has_satire_cue = satire_score >= 0.5
            if has_satire_cue or not _RUMOR_RE.search(cleaned):
                signals = [
                    f"trained satire classifier: p={probability:.3f} "
                    f"(threshold {threshold:.2f})"
                ]
                if has_satire_cue:
                    signals.append(satire_signal)
                return ContentDecision(
                    "satire_parody",
                    min(0.98, max(probability, satire_score)),
                    tuple(signals),
                    model_method or "Trained satire classifier",
                )
        if satire_score >= 0.5:
            return ContentDecision(
                "satire_parody", min(0.95, satire_score), (satire_signal,), self.name
            )

        best_score = 0.0
        best_name = ""
        best_signals: list[str] = []

        for name, pattern in (
            ("press_release", _PRESS_RELEASE_RE),
            ("rumor_forward", _RUMOR_RE),
            ("opinion", _OPINION_RE),
        ):
            matches = pattern.findall(cleaned)
            if matches:
                weight = min(0.9, 0.5 + 0.15 * len(matches))
                if weight > best_score:
                    best_score, best_name = weight, name
                    best_signals = [f"{name} cue: {str(matches[0])[:40]}"]

        if best_name == "rumor_forward" and best_score >= 0.5:
            return ContentDecision(
                "rumor_forward", min(0.95, best_score), tuple(best_signals), self.name
            )
        if best_name == "press_release" and best_score >= 0.5:
            return ContentDecision(
                "press_release", min(0.95, best_score), tuple(best_signals), self.name
            )
        if best_name == "opinion" and best_score >= 0.5:
            return ContentDecision("opinion", min(0.9, best_score), tuple(best_signals), self.name)
        return ContentDecision("news_report", 0.55, (), self.name)

    def checkworthy(self, text: str, *, max_claims: int = 5) -> tuple[bool, float, tuple[Claim, ...]]:
        claims = tuple(extract_claims(text, max_claims=max_claims))
        if not claims:
            return False, 0.1, ()
        top = max(claim.score for claim in claims)
        return top >= 0.25, top, claims

    def evidence_stance(
        self,
        claim: str,
        passage: str,
        *,
        source_kind: str = "unknown",
    ) -> StanceDecision:
        snippet = normalize_whitespace(passage)
        if not snippet:
            return StanceDecision("unrelated", 0.4, self.name)

        debunk = _DEBUNK_RE.search(snippet)
        if debunk is None and source_kind == "fact_checker":
            debunk = _FACT_CHECK_RATING_RE.search(snippet)
        if debunk:
            confidence = 0.85 if source_kind in {"fact_checker", "trusted"} else 0.7
            return StanceDecision("refutes_debunks", confidence, self.name)

        overlap = claim_overlap(claim, snippet) if claim else 0.0
        support = _SUPPORT_RE.search(snippet)
        if overlap >= 0.25 and support:
            confidence = min(0.9, 0.55 + overlap * 0.35)
            return StanceDecision("supports", confidence, self.name)
        if overlap >= 0.25:
            return StanceDecision("mentions_only", 0.55, self.name)
        return StanceDecision("unrelated", 0.45, self.name)


class HttpSystemOne:
    """Generic HTTP client for Kev, Jev, Laya servers or compatible APIs.

    Kev exposes ``POST /v1/systemone``. Other providers are expected to accept
    the same JSON body: ``model``, ``question``, ``choices`` and ``context``.
    Set the exact endpoint with ``FND_DECISION_ENDPOINT``.
    """

    def __init__(
        self,
        name: str,
        endpoint: str,
        *,
        model: str = "",
        api_key: str = "",
        timeout: float = 10.0,
    ) -> None:
        self.name = f"System 1 HTTP ({name})"
        url = endpoint.rstrip("/")
        if name == "kev" and not url.endswith("/v1/systemone"):
            url = url + "/v1/systemone"
        self.endpoint = url
        self.model = model or name
        self.api_key = api_key
        self.timeout = timeout

    def decide(self, question: str, choices: list[str], context: str) -> dict:
        import requests  # noqa: PLC0415 - optional network call

        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        payload = {
            "model": self.model,
            "question": question,
            "choices": choices,
            "options": choices,
            "context": context,
            "input": context,
        }
        response = requests.post(
            self.endpoint,
            json=payload,
            headers=headers,
            timeout=self.timeout,
        )
        response.raise_for_status()
        data = response.json()
        return _extract_decision(data)


def _extract_decision(data) -> dict:
    """Pull choice/score/noul from common response shapes."""
    if isinstance(data, str):
        try:
            data = json.loads(data)
        except json.JSONDecodeError:
            return {"choice": data.strip(), "score": None, "noul": None}
    if isinstance(data, list):
        data = data[0] if data else {}
    if not isinstance(data, dict):
        return {"choice": "", "score": None, "noul": None}

    nested = data
    for key in ("result", "output", "data", "response", "decision"):
        value = data.get(key)
        if isinstance(value, dict):
            nested = value
            break
        if isinstance(value, str):
            parsed = _extract_decision(value)
            if parsed.get("choice"):
                return parsed

    output = nested.get("output")
    if isinstance(output, str) and "choice" in output:
        parsed = _extract_decision(output)
        if parsed.get("choice"):
            return parsed

    choice = nested.get("choice")
    if choice is None:
        choice = nested.get("label", nested.get("answer", ""))
    score = nested.get("score")
    noul = nested.get("noul", nested.get("probability", nested.get("p_yes")))
    if choice is None:
        choice = ""
    return {
        "choice": str(choice),
        "score": float(score) if isinstance(score, (int, float)) else None,
        "noul": float(noul) if isinstance(noul, (int, float)) else None,
    }


def build_provider(settings) -> SystemOneProvider | None:
    name = (settings.decision_provider or "heuristic").lower()
    if settings.offline or name == "heuristic" or not settings.enable_decision:
        return None
    endpoint = settings.decision_endpoint.strip()
    if not endpoint:
        logger.warning("Decision provider %s has no endpoint; using heuristic", name)
        return None
    return HttpSystemOne(
        name,
        endpoint,
        model=settings.decision_model or name,
        api_key=settings.decision_api_key,
        timeout=settings.decision_timeout,
    )


class SystemOneGatekeeper:
    """Run content type, check-worthiness and stance questions."""

    def __init__(
        self,
        settings,
        *,
        provider: SystemOneProvider | None = None,
        nli: LocalNLI | None = None,
        multilingual_nli: LocalNLI | None = None,
        satire_classifier=None,
    ) -> None:
        self.settings = settings
        # Prefetched local models (NLI, optional transformers) must never ask
        # the Hub for updates or missing files while offline.
        configure_hf_offline(bool(getattr(settings, "offline", False)))
        if satire_classifier is not None:
            self.satire_classifier = satire_classifier
        elif getattr(settings, "enable_satire_classifier", True):
            transformer_model = getattr(settings, "satire_transformer_model", "")
            if transformer_model:
                from .satire import (  # noqa: PLC0415 - optional model
                    TransformerSatireClassifier,
                )

                self.satire_classifier = TransformerSatireClassifier(transformer_model)
            else:
                from .satire import SatireClassifier  # noqa: PLC0415 - optional model

                self.satire_classifier = SatireClassifier(
                    getattr(settings, "satire_model_path", "") or None
                )
        else:
            self.satire_classifier = None
        self.heuristic = HeuristicSystemOne(classifier=self.satire_classifier)
        self.provider = provider if provider is not None else build_provider(settings)
        # Local NLI models stay enabled offline: prefetching the core preset
        # makes them available without network, and HF_HUB_OFFLINE (set above)
        # makes a missing cache fail cleanly instead of downloading.
        if nli is not None:
            self.nli = nli
        elif getattr(settings, "enable_nli", False) and getattr(settings, "nli_model", ""):
            self.nli = LocalNLI(settings.nli_model)
        else:
            self.nli = None
        if multilingual_nli is not None:
            self.multilingual_nli = multilingual_nli
        elif getattr(settings, "enable_multilingual", False):
            model_name = getattr(settings, "multilingual_nli_model", "")
            self.multilingual_nli = LocalNLI(model_name) if model_name else None
        else:
            self.multilingual_nli = None

    @staticmethod
    def _nli_ready(nli) -> bool:
        """True when an NLI scorer is injected or its optional runtime exists."""
        if nli is None:
            return False
        return bool(getattr(nli, "available", True))

    @property
    def method(self) -> str:
        if self.provider is not None:
            return self.provider.name
        if self._nli_ready(self.nli):
            return self.nli.name
        if self._nli_ready(self.multilingual_nli):
            return self.multilingual_nli.name
        return self.heuristic.name

    def _normalise_choice(self, choice: str, choices: tuple[str, ...]) -> str:
        cleaned = choice.strip().lower().replace("-", "_").replace(" ", "_")
        aliases = {
            "satire": "satire_parody",
            "parody": "satire_parody",
            "satirical": "satire_parody",
            "news": "news_report",
            "news_article": "news_report",
            "rumor": "rumor_forward",
            "forward": "rumor_forward",
            "press": "press_release",
            "refutes": "refutes_debunks",
            "refute": "refutes_debunks",
            "debunks": "refutes_debunks",
            "debunk": "refutes_debunks",
            "contradicts": "refutes_debunks",
            "mention_only": "mentions_only",
            "mentions": "mentions_only",
        }
        cleaned = aliases.get(cleaned, cleaned)
        return cleaned if cleaned in choices else ""

    def classify_content(self, text: str) -> ContentDecision:
        if self.provider is not None:
            try:
                result = self.provider.decide(
                    "What type of content is this text?",
                    list(CONTENT_TYPES),
                    text[:4_000],
                )
                choice = self._normalise_choice(str(result.get("choice", "")), CONTENT_TYPES)
                if choice:
                    score = result.get("score")
                    confidence = (
                        float(score)
                        if isinstance(score, (int, float)) and 0 <= score <= 1
                        else 0.75
                    )
                    return ContentDecision(
                        choice,
                        confidence,
                        (f"provider choice: {choice}",),
                        self.provider.name,
                    )
            except Exception as exc:  # noqa: BLE001 - fallback on any failure
                logger.info("System 1 provider failed for content type: %s", exc)
        return self.heuristic.classify_content(text)

    def checkworthy(self, text: str, *, max_claims: int = 5) -> tuple[bool, float, tuple[Claim, ...]]:
        claims = tuple(extract_claims(text, max_claims=max_claims))
        if not claims:
            return False, 0.1, ()
        if self.provider is not None:
            try:
                result = self.provider.decide(
                    "Does this text contain a check-worthy factual claim?",
                    ["yes", "no"],
                    text[:4_000],
                )
                noul = result.get("noul")
                choice = str(result.get("choice", "")).lower()
                if isinstance(noul, (int, float)):
                    probability = float(noul)
                    return probability >= 0.5, probability, claims
                if choice in {"yes", "no", "true", "false"}:
                    probability = 0.9 if choice in {"yes", "true"} else 0.1
                    return probability >= 0.5, probability, claims
            except Exception as exc:  # noqa: BLE001
                logger.info("System 1 provider failed for check-worthiness: %s", exc)
        ok, score, _ = self.heuristic.checkworthy(text, max_claims=max_claims)
        return ok, score, claims

    def evidence_stance(
        self,
        claim: str,
        passage: str,
        *,
        source_kind: str = "unknown",
    ) -> StanceDecision:
        if self.provider is not None:
            try:
                result = self.provider.decide(
                    "What is the stance of the evidence toward the claim?",
                    list(EVIDENCE_STANCES),
                    f"Claim: {claim}\nEvidence: {passage[:2_000]}",
                )
                choice = self._normalise_choice(str(result.get("choice", "")), EVIDENCE_STANCES)
                if choice:
                    score = result.get("score")
                    confidence = float(score) if isinstance(score, (int, float)) else 0.75
                    return StanceDecision(choice, confidence, self.provider.name)
            except Exception as exc:  # noqa: BLE001
                logger.info("System 1 provider failed for stance: %s", exc)
        report = detect_language(claim or passage)
        english = is_english(report)
        if english:
            nli = self.nli if self._nli_ready(self.nli) else None
        else:
            nli = (
                self.multilingual_nli
                if self._nli_ready(self.multilingual_nli)
                else None
            )
        heuristic_decision = (
            self.heuristic.evidence_stance(claim, passage, source_kind=source_kind)
            if english
            else None
        )
        if nli is not None:
            result = nli.stance(claim, passage)
            if result is not None:
                stance, confidence = result
                if heuristic_decision is not None:
                    # Explicit correction wording in a trusted/fact-checking
                    # snippet should not be lost when NLI predicts neutral.
                    if (
                        heuristic_decision.stance == "refutes_debunks"
                        and stance == "unrelated"
                    ):
                        return heuristic_decision
                    # A weak NLI contradiction should not override clear lexical
                    # support; this caused a false "Fake" on a supportive page.
                    if (
                        stance == "refutes_debunks"
                        and confidence < 0.70
                        and heuristic_decision.stance == "supports"
                    ):
                        return heuristic_decision
                    # Search snippets from trusted news outlets often cover the
                    # same event without correcting the claim. NLI frequently
                    # labels such related coverage a contradiction; only treat
                    # it as a debunk when the page also uses correction wording
                    # (or comes from a dedicated fact-checker).
                    if (
                        stance == "refutes_debunks"
                        and source_kind == "trusted"
                        and heuristic_decision.stance != "refutes_debunks"
                    ):
                        return heuristic_decision
                return StanceDecision(stance, confidence, nli.name)
        if heuristic_decision is not None:
            return heuristic_decision
        return self.heuristic.evidence_stance(claim, passage, source_kind=source_kind)

    def status(self) -> str:
        if self.provider is not None:
            return "ready"
        if self._nli_ready(self.nli) or self._nli_ready(self.multilingual_nli):
            return "nli"
        return "heuristic"

    def describe(self) -> dict:
        if self.provider is not None:
            provider = self.provider.name
        elif self._nli_ready(self.nli):
            provider = self.nli.name
        elif self._nli_ready(self.multilingual_nli):
            provider = self.multilingual_nli.name
        else:
            provider = "heuristic"
        return {
            "provider": provider,
            "status": self.status(),
            "content_types": list(CONTENT_TYPES),
            "stances": list(EVIDENCE_STANCES),
        }


def quick_stance(claim: str, passage: str, *, source_kind: str = "unknown") -> str:
    """Small helper for callers that only need the stance label."""
    target = claim
    if not target:
        extracted = best_claim(passage)
        target = extracted.text if extracted else ""
    return HeuristicSystemOne().evidence_stance(
        target, passage, source_kind=source_kind
    ).stance
