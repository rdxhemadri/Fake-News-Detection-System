"""Live claim-level cross-referencing against trusted outlets and fact-checkers.

The stage splits the input into check-worthy claims, searches each claim, and
classifies the stance of every result. A debunk from a fact-checker or a
trusted outlet counts as contradiction, not support. That stops a page about a
false claim from confirming the claim.

Ambiguous search results return ``None`` so the next stage gets the final say.
"""

from __future__ import annotations

import hashlib
import importlib
import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

from .cache import Cache, TTLCache, build_cache  # noqa: F401 - TTLCache re-exported for tests
from .claims import Claim, claim_overlap, extract_claims
from .config import Settings
from .decision import HeuristicSystemOne, SystemOneGatekeeper
from .text_utils import normalize_whitespace

logger = logging.getLogger(__name__)

FACT_CHECK_WORDS: tuple[str, ...] = (
    "false",
    "fake",
    "hoax",
    "debunked",
    "misleading",
    "misinformation",
    "satire",
    "no evidence",
)

SEARCH_CALLABLE = Callable[[str, int], Sequence[dict]]


@dataclass(frozen=True)
class Evidence:
    """One page that supports or contradicts the claim."""

    source: str
    url: str
    stance: str  # "supports" | "contradicts"
    title: str = ""
    claim: str = ""
    snippet: str = ""
    source_kind: str = "search"
    query: str = ""

    def to_dict(self) -> dict[str, str]:
        return {
            "source": self.source,
            "url": self.url,
            "stance": self.stance,
            "title": self.title,
            "claim": self.claim,
            "snippet": self.snippet,
            "source_kind": self.source_kind,
            "query": self.query,
        }


@dataclass
class WebResult:
    """Outcome of the live check."""

    label: str
    confidence: float
    reason: str
    evidence: list[Evidence] = field(default_factory=list)
    conflict: bool = False
    claims_checked: int = 0


def _domain(url: str) -> str:
    try:
        host = url.split("//", 1)[1].split("/", 1)[0]
    except IndexError:
        return ""
    return host.lower().removeprefix("www.").split(":")[0]


def _matches(domain: str, candidates: Sequence[str]) -> bool:
    return any(domain == item or domain.endswith("." + item) for item in candidates)


def _load_ddgs() -> type:
    return importlib.import_module("ddgs").DDGS


def default_search(query: str, max_results: int) -> list[dict]:
    """Run a web search with ``ddgs``. Returns [] when the package is missing."""
    try:
        DDGS = _load_ddgs()
    except Exception as exc:  # noqa: BLE001 - optional dependency
        logger.error("ddgs is not installed, live check disabled: %s", exc)
        return []

    try:
        return list(DDGS().text(query, max_results=max_results) or [])
    except Exception as exc:  # noqa: BLE001 - network failures are expected offline
        logger.info("Web search failed (probably offline): %s", exc)
        return []


class WebChecker:
    """Cross-reference an article against the open web, claim by claim."""

    def __init__(
        self,
        settings: Settings,
        *,
        search: SEARCH_CALLABLE | None = None,
        cache: Cache | None = None,
        gatekeeper: SystemOneGatekeeper | None = None,
    ) -> None:
        self.settings = settings
        self.search = search or default_search
        self.cache = cache if cache is not None else build_cache(settings)
        if gatekeeper is not None:
            self.gatekeeper = gatekeeper
        elif settings.enable_decision:
            self.gatekeeper = SystemOneGatekeeper(settings)
        else:
            self.gatekeeper = None
        self.fallback = HeuristicSystemOne()

    def status(self) -> str:
        """Check the local search dependency without contacting a search provider."""
        if self.search is not default_search:
            return "enabled"
        try:
            return "ready" if callable(_load_ddgs()) else "missing"
        except Exception as exc:
            logger.debug("Search backend unavailable: %s", exc)
            return "missing"

    def __call__(self, text: str) -> WebResult | None:
        return self.check(text)

    def check(self, text: str) -> WebResult | None:
        """Return a verdict backed by evidence, or ``None`` when unclear."""
        targets = self._targets(text)
        if not targets:
            return None

        collected: list[dict] = []
        seen_urls: set[str] = set()
        for _claim_text, query in targets:
            key = "search:" + hashlib.sha256(query.encode("utf-8")).hexdigest()
            cached = self.cache.get(key)
            if cached is not None:
                results = list(cached)
            else:
                try:
                    results = list(self.search(query, self.settings.web_result_count))
                except Exception as exc:  # noqa: BLE001 - never break the pipeline
                    logger.info("Web check error: %s", exc)
                    results = []
                if results:
                    self.cache.set(key, results)
            for result in results:
                url = str(result.get("href") or result.get("url") or "").strip()
                if not url or url in seen_urls:
                    continue
                seen_urls.add(url)
                collected.append(result)

        if not collected:
            return None
        return self._score(targets, collected)

    def _targets(self, text: str) -> list[tuple[str, str]]:
        """Return ``(claim_text, search_query)`` pairs."""
        cleaned = normalize_whitespace(text)
        if len(cleaned) < 20:
            return []
        if self.settings.enable_claims:
            claims: list[Claim] = extract_claims(
                cleaned,
                max_claims=min(2, max(1, self.settings.max_claims)),
            )
            targets = [(claim.text, claim.query) for claim in claims]
            if targets:
                return targets
        query = self._build_query(cleaned)
        return [(cleaned[:200], query)] if query else []

    def _build_query(self, text: str) -> str:
        cleaned = normalize_whitespace(text)
        if len(cleaned) < 20:
            return ""
        # The first sentences carry the claim; a long query hurts search quality.
        words = cleaned.split()
        return " ".join(words[:28])[:200]

    def _stance(self, claim: str, passage: str, source_kind: str):
        if self.gatekeeper is not None:
            return self.gatekeeper.evidence_stance(claim, passage, source_kind=source_kind)
        return self.fallback.evidence_stance(claim, passage, source_kind=source_kind)

    def _score(
        self,
        targets: Sequence[tuple[str, str]],
        results: Sequence[dict],
    ) -> WebResult | None:
        supporting_scored: list[tuple[float, Evidence]] = []
        contradicting_scored: list[tuple[float, Evidence]] = []

        for result in results:
            url = str(result.get("href") or result.get("url") or "").strip()
            title = normalize_whitespace(str(result.get("title") or ""))
            snippet = normalize_whitespace(str(result.get("body") or ""))
            if not url or not (title or snippet):
                continue
            domain = _domain(url)
            if not domain:
                continue

            if _matches(domain, self.settings.fact_checkers):
                stance_kind = "fact_checker"
            elif _matches(domain, self.settings.trusted_sources):
                stance_kind = "trusted"
            else:
                continue

            blob = f"{title} {snippet}".strip()
            claim_text, claim_query, overlap = self._best_claim(targets, blob)
            if not claim_text or overlap < self.settings.web_min_similarity:
                continue

            decision = self._stance(claim_text, blob, stance_kind)
            source_kind = "fact_checker" if stance_kind == "fact_checker" else "search"
            if decision.stance == "refutes_debunks":
                contradicting_scored.append(
                    (
                        float(decision.confidence),
                        Evidence(
                            domain,
                            url,
                            "contradicts",
                            title,
                            claim_text,
                            snippet[:500],
                            source_kind,
                            claim_query,
                        ),
                    )
                )
            elif decision.stance == "supports":
                supporting_scored.append(
                    (
                        float(decision.confidence),
                        Evidence(
                            domain,
                            url,
                            "supports",
                            title,
                            claim_text,
                            snippet[:500],
                            source_kind,
                            claim_query,
                        ),
                    )
                )

        # Rerank evidence by stance confidence so the strongest support or
        # contradiction is kept first (and survives the top-5 display cap).
        supporting = [
            item
            for _, item in sorted(
                supporting_scored, key=lambda pair: pair[0], reverse=True
            )
        ]
        contradicting = [
            item
            for _, item in sorted(
                contradicting_scored, key=lambda pair: pair[0], reverse=True
            )
        ]
        return self._decide(supporting, contradicting, len(targets))

    @staticmethod
    def _best_claim(
        targets: Sequence[tuple[str, str]],
        passage: str,
    ) -> tuple[str, str, float]:
        best_text = ""
        best_query = ""
        best_overlap = 0.0
        for claim_text, query in targets:
            overlap = claim_overlap(claim_text, passage)
            if overlap > best_overlap:
                best_text, best_query, best_overlap = claim_text, query, overlap
        return best_text, best_query, best_overlap

    def _decide(
        self,
        supporting: Sequence[Evidence],
        contradicting: Sequence[Evidence],
        claims_checked: int = 1,
    ) -> WebResult | None:
        support_score = len(supporting) * 2
        contradict_score = len(contradicting) * 4
        conflict = bool(supporting and contradicting)

        if contradict_score == 0 and support_score == 0:
            return None
        # When the web disagrees with itself, the next stage (the local verdict
        # model, and the agent if uncertain) gets the final say instead of a
        # confident Fake/Real built from conflicting search results.
        if conflict:
            return None

        if contradict_score > support_score:
            confidence = min(95.0, 78.0 + 5.0 * len(contradicting))
            names = ", ".join(sorted({item.source for item in contradicting})[:3])
            return WebResult(
                label="Fake",
                confidence=round(confidence, 1),
                reason=f"Fact-checkers or trusted outlets ({names}) report a correction about this claim.",
                evidence=list(contradicting)[:5],
                conflict=conflict,
                claims_checked=claims_checked,
            )

        if support_score > contradict_score:
            confidence = min(93.0, 70.0 + 4.0 * len(supporting))
            names = ", ".join(sorted({item.source for item in supporting})[:3])
            return WebResult(
                label="Real",
                confidence=round(confidence, 1),
                reason=f"Several trusted outlets ({names}) report the same claim.",
                evidence=list(supporting)[:5],
                conflict=conflict,
                claims_checked=claims_checked,
            )

        return None
