"""Tools the model brain can call.

Every tool is a plain Python function with a JSON schema. A tool never raises:
an error becomes ``{"error": "..."}`` so the model can read it and continue.
All default tools are free and keyless. They reuse the existing pipeline
modules (provenance, claims, decision, scraper).

Use the optional ``available`` callback for a cheap local dependency check.
For example, a tool that reads a local index can pass
``available=index_path.is_file``, where ``index_path`` is a ``Path``. The
registry checks availability on each schema export and again before running
the handler, so an index removed after export is handled gracefully.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

logger = logging.getLogger(__name__)

MAX_TOOL_OUTPUT = 4000


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    parameters: dict[str, Any]
    handler: Callable[..., Any]
    # Like Hermes Agent's check_fn: a tool that cannot run right now is not
    # advertised to the model, so the model cannot hallucinate a call to it.
    available: Callable[[], bool] | None = None

    def is_available(self) -> bool:
        if self.available is None:
            return True
        try:
            return bool(self.available())
        except Exception:  # noqa: BLE001 - a broken check means unavailable
            return False

    def openai_schema(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


class ToolRegistry:
    """Name to tool map with safe execution and schema export."""

    def __init__(self, tools: list[Tool] | None = None) -> None:
        self._tools: dict[str, Tool] = {}
        for tool in tools or []:
            self.register(tool)

    def register(self, tool: Tool) -> None:
        self._tools[tool.name] = tool

    def names(self) -> list[str]:
        return sorted(name for name, tool in self._tools.items() if tool.is_available())

    def all_names(self) -> list[str]:
        return sorted(self._tools)

    def get(self, name: str) -> Tool | None:
        return self._tools.get(name)

    def schemas(self) -> list[dict[str, Any]]:
        return [
            tool.openai_schema()
            for tool in self._tools.values()
            if tool.is_available()
        ]

    def execute(self, name: str, arguments: dict[str, Any] | None = None) -> str:
        """Run one tool and return a JSON string (never raises)."""
        tool = self._tools.get(name)
        if tool is None:
            return json.dumps({"error": f"unknown tool: {name}"})
        if not tool.is_available():
            return json.dumps({"error": f"tool unavailable: {name}"})
        args = arguments if isinstance(arguments, dict) else {}
        try:
            result = tool.handler(**args)
        except TypeError as exc:
            return json.dumps({"error": f"bad arguments for {name}: {exc}"})
        except Exception as exc:  # noqa: BLE001 - tool errors go to the model
            logger.info("Tool %s failed: %s", name, exc)
            return json.dumps({"error": str(exc)})
        try:
            text = json.dumps(result, ensure_ascii=False, default=str)
        except Exception:  # noqa: BLE001
            text = json.dumps({"result": str(result)})
        if len(text) > MAX_TOOL_OUTPUT:
            return text[:MAX_TOOL_OUTPUT] + "... [truncated]"
        return text


def build_default_tools(settings=None) -> ToolRegistry:
    """Free fact-check tools: search, reference lookup, URL, stance, domain."""
    from .. import provenance  # noqa: PLC0415 - late import keeps startup light
    from ..claims import extract_claims  # noqa: PLC0415
    from ..decision import SystemOneGatekeeper  # noqa: PLC0415
    from ..scraper import scrape_url  # noqa: PLC0415

    timeout = float(getattr(settings, "osint_timeout", 5.0) or 5.0)
    url_timeout = float(getattr(settings, "url_timeout", 10.0) or 10.0)
    allow_private = bool(getattr(settings, "allow_private_urls", False))

    index_path = getattr(settings, "factcheck_index_path", "") if settings else ""

    def web_search(query: str, max_results: int = 5) -> dict:
        """Search the local ClaimReview index, fact-checkers and trusted outlets."""
        from ..provenance import fact_check_lookup  # noqa: PLC0415

        return fact_check_lookup(
            str(query), limit=max_results, index_path=index_path
        )

    def reference_lookup(query: str) -> dict:
        """Look up background facts in free OSINT APIs (Wikipedia, Wikidata, etc.)."""
        return provenance.reference_lookup(str(query), timeout=timeout)

    def fetch_url(url: str) -> dict:
        """Read the title and text of a public news URL."""
        article = scrape_url(str(url), timeout=url_timeout, allow_private=allow_private)
        if article is None:
            return {"error": "could not read that URL"}
        return {
            "url": article.url,
            "title": article.title,
            "text": article.text[:3000],
        }

    def check_domain(url: str) -> dict:
        """Check who owns a domain (RDAP), its age and its CRED-1 reputation."""
        info = provenance.domain_info(str(url), timeout=timeout)
        try:
            from .. import reputation  # noqa: PLC0415

            info["reputation"] = reputation.lookup(
                info.get("host", "") or str(url),
                url=getattr(settings, "domain_reputation_url", "") if settings else "",
                path=getattr(settings, "domain_reputation_file", "") if settings else "",
                timeout=timeout,
            )
        except Exception as exc:  # noqa: BLE001 - optional lookup
            info["reputation"] = {"checked": False, "error": str(exc)}
        return info

    def extract_claim_terms(text: str) -> dict:
        """Split text into check-worthy claims."""
        claims = extract_claims(str(text), max_claims=5)
        return {"claims": [claim.to_dict() for claim in claims]}

    def evidence_stance(claim: str, passage: str) -> dict:
        """Classify a passage as supports, refutes_debunks, mentions_only or unrelated."""
        gatekeeper = SystemOneGatekeeper(settings) if settings is not None else None
        if gatekeeper is not None:
            return gatekeeper.evidence_stance(str(claim), str(passage)).to_dict()
        from ..decision import quick_stance  # noqa: PLC0415

        return {"stance": quick_stance(str(claim), str(passage))}

    tools = [
        Tool(
            name="web_search",
            description=(
                "Search fact-checkers and trusted news outlets for a claim. "
                "Free and keyless. Returns titles, URLs, snippets and ratings."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "The claim to search for."},
                    "max_results": {"type": "integer", "minimum": 1, "maximum": 10},
                },
                "required": ["query"],
            },
            handler=web_search,
        ),
        Tool(
            name="reference_lookup",
            description="Look up background facts in free reference APIs.",
            parameters={
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "required": ["query"],
            },
            handler=reference_lookup,
        ),
        Tool(
            name="fetch_url",
            description="Read the title and text of a public news article URL.",
            parameters={
                "type": "object",
                "properties": {"url": {"type": "string"}},
                "required": ["url"],
            },
            handler=fetch_url,
        ),
        Tool(
            name="check_domain",
            description="Check domain registration and age through RDAP.",
            parameters={
                "type": "object",
                "properties": {"url": {"type": "string"}},
                "required": ["url"],
            },
            handler=check_domain,
        ),
        Tool(
            name="extract_claim_terms",
            description="Split a long text into check-worthy factual claims.",
            parameters={
                "type": "object",
                "properties": {"text": {"type": "string"}},
                "required": ["text"],
            },
            handler=extract_claim_terms,
        ),
        Tool(
            name="evidence_stance",
            description="Classify whether a passage supports or refutes a claim.",
            parameters={
                "type": "object",
                "properties": {
                    "claim": {"type": "string"},
                    "passage": {"type": "string"},
                },
                "required": ["claim", "passage"],
            },
            handler=evidence_stance,
        ),
    ]
    if getattr(settings, "offline", False):
        tools = [tool for tool in tools if tool.name in {"extract_claim_terms", "evidence_stance"}]
    return ToolRegistry(tools)
