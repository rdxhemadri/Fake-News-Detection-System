"""Offline unit tests for routing and evidence branches in fnd/decision.py."""

from __future__ import annotations

import json
import sys
import types
from types import SimpleNamespace

import pytest

from fnd.decision import (
    HeuristicSystemOne,
    HttpSystemOne,
    SystemOneGatekeeper,
    _extract_decision,
    build_provider,
    quick_stance,
)


class _FakeClassifier:
    def __init__(self, prob: float | None, thresh: float = 0.5, *, boom: bool = False) -> None:
        self._prob = prob
        self._thresh = thresh
        self._boom = boom
        self.method = "Fake satire model"

    def probability(self, text: str) -> float | None:
        if self._boom:
            raise RuntimeError("classifier down")
        return self._prob

    def threshold(self) -> float:
        return self._thresh


class _FakeProvider:
    name = "Fake provider"

    def __init__(self, result: dict | None = None, *, boom: bool = False) -> None:
        self._result = result or {}
        self._boom = boom

    def decide(self, question: str, choices: list[str], context: str) -> dict:
        if self._boom:
            raise RuntimeError("provider unavailable")
        return self._result


class _FakeNLI:
    name = "Fake NLI"

    def __init__(self, result: tuple[str, float] | None) -> None:
        self._result = result

    def stance(self, claim: str, passage: str) -> tuple[str, float] | None:
        return self._result


def _settings(**overrides):
    defaults = {
        "offline": True,
        "enable_decision": True,
        "enable_satire_classifier": False,
        "enable_nli": False,
        "decision_provider": "heuristic",
        "decision_endpoint": "",
        "decision_model": "",
        "decision_api_key": "",
        "decision_timeout": 5.0,
        "satire_model_path": "",
        "nli_model": "",
    }
    defaults.update(overrides)
    return SimpleNamespace(**defaults)


def test_heuristic_classify_content_branches() -> None:
    h = HeuristicSystemOne()
    assert h.classify_content("   ").content_type == "news_report"
    assert h.classify_content("[Satire] Local man buys hollow moon.").content_type == "satire_parody"
    assert h.classify_content("For immediate release: media contact below.").content_type == "press_release"
    assert h.classify_content("Forward this urgent!!! free laptops message.").content_type == "rumor_forward"
    assert h.classify_content("In my opinion, we should revise this policy.").content_type == "opinion"
    assert h.classify_content("The mayor opened a new library branch on Tuesday.").content_type == "news_report"


def test_heuristic_classifier_integration_and_failure() -> None:
    satire_h = HeuristicSystemOne(classifier=_FakeClassifier(0.9, 0.5))
    assert satire_h.classify_content("Area council meets today.").content_type == "satire_parody"
    # Strong rumor cue without satire cue stays rumor_forward.
    rumor = satire_h.classify_content("Forward this on WhatsApp for free laptops.")
    assert rumor.content_type == "rumor_forward"
    # Broken or None-returning classifier falls back cleanly.
    assert HeuristicSystemOne(classifier=_FakeClassifier(None)).classify_content(
        "The budget passed."
    ).content_type == "news_report"
    assert HeuristicSystemOne(classifier=_FakeClassifier(0.9, boom=True)).classify_content(
        "The budget passed."
    ).content_type == "news_report"


def test_satire_classifier_ignores_incidental_whatsapp_share_links() -> None:
    h = HeuristicSystemOne(classifier=_FakeClassifier(0.88, 0.5))
    page = (
        "Share on Facebook Share on X Share on WhatsApp Email this page. "
        "NEW YORK—A sweating, crying anchor admitted Thursday evening that taking "
        "ayahuasca during a live broadcast was a bad idea."
    )
    assert h.classify_content(page).content_type == "satire_parody"
    assert h.classify_content("Send this on WhatsApp to ten friends.").content_type == (
        "rumor_forward"
    )


def test_gatekeeper_prefers_explicit_debunk_over_neutral_nli() -> None:
    gk = SystemOneGatekeeper(_settings(), nli=_FakeNLI(("unrelated", 0.96)))
    decision = gk.evidence_stance(
        "free laptops",
        "Officials say the offer is false and has been debunked.",
        source_kind="trusted",
    )
    assert decision.stance == "refutes_debunks"
    assert decision.method == "System 1 heuristic"


def test_gatekeeper_ignores_low_confidence_nli_contradiction_for_support() -> None:
    claim = (
        "US President Donald Trump said the United States struck a Havana naval yard "
        "in Cuba because Cuban drones and missiles posed a threat to the United States."
    )
    passage = (
        "Trump says US launched precision strike on Cuba, destroying Havana naval "
        "shipyard. Trump said American forces struck a Havana naval shipyard."
    )
    gk = SystemOneGatekeeper(_settings(), nli=_FakeNLI(("refutes_debunks", 0.61)))
    decision = gk.evidence_stance(claim, passage)
    assert decision.stance == "supports"
    assert decision.method == "System 1 heuristic"
    confident = SystemOneGatekeeper(
        _settings(), nli=_FakeNLI(("refutes_debunks", 0.85))
    )
    assert confident.evidence_stance(claim, passage).stance == "refutes_debunks"


def test_gatekeeper_trusted_nli_contradiction_needs_debunk_wording() -> None:
    claim = "Analysis: Trump reignites Iran war and readies for fight with Congress."
    related = (
        "The House and Senate fight over war powers and Congress' role in Iran is "
        "just the latest wrangling in a constitutional tug of war."
    )
    gk = SystemOneGatekeeper(_settings(), nli=_FakeNLI(("refutes_debunks", 0.97)))
    # A trusted outlet covering the same topic is not a debunk unless the
    # snippet itself uses correction wording.
    decision = gk.evidence_stance(claim, related, source_kind="trusted")
    assert decision.stance == "mentions_only"
    assert decision.method == "System 1 heuristic"

    explicit = "Fact check: the claim that Trump reignited the Iran war is false."
    assert gk.evidence_stance(claim, explicit, source_kind="trusted").stance == "refutes_debunks"
    # Dedicated fact-checkers still use NLI contradictions directly.
    assert gk.evidence_stance(claim, related, source_kind="fact_checker").stance == "refutes_debunks"


def test_heuristic_checkworthy_and_evidence_stance() -> None:
    h = HeuristicSystemOne()
    ok, score, claims = h.checkworthy("")
    assert (ok, score, claims) == (False, 0.1, ())
    ok2, score2, claims2 = h.checkworthy(
        "The parliament approved a 500 million infrastructure bill on Tuesday."
    )
    assert isinstance(ok2, bool) and score2 >= 0.0 and len(claims2) >= 1

    assert h.evidence_stance("tax cut", "").stance == "unrelated"
    assert h.evidence_stance(
        "free laptops", "Rating: False", source_kind="fact_checker"
    ).confidence == 0.85
    assert h.evidence_stance(
        "free laptops", "This claim is false.", source_kind="unknown"
    ).stance == "refutes_debunks"
    assert h.evidence_stance(
        "parliament approved budget",
        "Officials confirmed parliament approved the budget.",
    ).stance == "supports"
    assert h.evidence_stance(
        "solar panel subsidy",
        "A note about the solar panel subsidy proposal.",
    ).stance == "mentions_only"
    assert h.evidence_stance(
        "moon landing", "Weather remained sunny in Madrid all afternoon."
    ).stance == "unrelated"


def test_extract_decision_shapes() -> None:
    assert _extract_decision(json.dumps({"choice": "opinion", "score": 0.8, "noul": 0.2})) == {
        "choice": "opinion",
        "score": 0.8,
        "noul": 0.2,
    }
    assert _extract_decision("  satire  ") == {"choice": "satire", "score": None, "noul": None}
    assert _extract_decision([{"label": "news", "probability": 0.7}]) == {
        "choice": "news",
        "score": None,
        "noul": 0.7,
    }
    assert _extract_decision(123) == {"choice": "", "score": None, "noul": None}
    assert _extract_decision({"result": {"answer": "supports", "score": "bad", "p_yes": 0.9}}) == {
        "choice": "supports",
        "score": None,
        "noul": 0.9,
    }
    assert _extract_decision({"output": '{"choice": "parody", "score": 0.6}'})["choice"] == "parody"
    assert _extract_decision({"data": {"choice": None}})["choice"] == ""


def test_http_system_one_and_build_provider(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict = {}

    class _FakeResp:
        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict:
            return {"result": {"choice": "opinion", "score": 0.77}}

    def _fake_post(url, json=None, headers=None, timeout=None):
        captured["url"] = url
        captured["json"] = json
        captured["headers"] = headers
        captured["timeout"] = timeout
        return _FakeResp()

    fake_requests = types.SimpleNamespace(post=_fake_post)
    monkeypatch.setitem(sys.modules, "requests", fake_requests)

    client = HttpSystemOne("kev", "https://example.invalid", api_key="secret", timeout=3.0)
    out = client.decide("q?", ["opinion", "news_report"], "ctx")
    assert out == {"choice": "opinion", "score": 0.77, "noul": None}
    assert captured["url"] == "https://example.invalid/v1/systemone"
    assert captured["headers"]["Authorization"] == "Bearer secret"
    assert captured["timeout"] == 3.0

    assert build_provider(_settings(offline=True)) is None
    assert build_provider(_settings(offline=False, decision_provider="kev", decision_endpoint="")) is None
    built = build_provider(
        _settings(offline=False, decision_provider="kev", decision_endpoint="https://example.invalid")
    )
    assert isinstance(built, HttpSystemOne)


def test_gatekeeper_routing_and_fallbacks() -> None:
    gk = SystemOneGatekeeper(_settings(), provider=_FakeProvider({"choice": "parody", "score": 0.9}))
    assert gk.status() == "ready"
    assert gk.method == "Fake provider"
    assert gk.describe()["provider"] == "Fake provider"
    assert gk.classify_content("anything").content_type == "satire_parody"
    assert gk.evidence_stance("c", "p").stance == "unrelated"  # invalid stance choice falls back

    # Checkworthy via noul and via yes/no choice.
    gk_noul = SystemOneGatekeeper(_settings(), provider=_FakeProvider({"noul": 0.8}))
    ok, prob, _ = gk_noul.checkworthy("The senate passed a 2026 tax bill on Friday.")
    assert ok is True and prob == 0.8

    gk_choice = SystemOneGatekeeper(_settings(), provider=_FakeProvider({"choice": "no"}))
    ok2, prob2, _ = gk_choice.checkworthy("The senate passed a 2026 tax bill on Friday.")
    assert ok2 is False and prob2 == 0.1

    # Provider errors fall back to heuristic / NLI.
    gk_err = SystemOneGatekeeper(
        _settings(), provider=_FakeProvider(boom=True), nli=_FakeNLI(("supports", 0.72))
    )
    assert gk_err.classify_content("In my opinion we should act.").content_type == "opinion"
    assert gk_err.evidence_stance("c", "p").stance == "supports"
    assert gk_err.checkworthy("") == (False, 0.1, ())

    gk_nli = SystemOneGatekeeper(_settings(), nli=_FakeNLI(None))
    assert gk_nli.status() == "nli"
    assert gk_nli.method == "Fake NLI"
    assert gk_nli.describe()["status"] == "nli"
    assert gk_nli.evidence_stance("tax", "Claim is false.").stance == "refutes_debunks"

    gk_h = SystemOneGatekeeper(_settings())
    assert gk_h.status() == "heuristic"
    assert gk_h.method == "System 1 heuristic"
    assert gk_h.describe()["provider"] == "heuristic"


def test_quick_stance() -> None:
    assert quick_stance("", "Officials say the viral claim is false.") == "refutes_debunks"
    assert quick_stance("budget approved", "The council approved the budget.") == "supports"
    assert quick_stance("moon cheese", "Rain is expected tomorrow evening.") == "unrelated"


def test_offline_gatekeeper_builds_prefetched_local_nli_models(monkeypatch):
    import os

    from fnd.config import Settings

    keys = ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE")
    old = {key: os.environ.get(key) for key in keys}
    for key in keys:
        monkeypatch.delenv(key, raising=False)
    try:
        settings = Settings(
            offline=True,
            enable_satire_classifier=False,
            enable_agent=False,
        )
        gatekeeper = SystemOneGatekeeper(settings)
        assert gatekeeper.provider is None
        assert gatekeeper.nli is not None
        assert gatekeeper.nli.model_name == settings.nli_model
        assert gatekeeper.multilingual_nli is not None
        assert gatekeeper.multilingual_nli.model_name == settings.multilingual_nli_model
        assert os.environ["HF_HUB_OFFLINE"] == "1"
        assert os.environ["TRANSFORMERS_OFFLINE"] == "1"
    finally:
        for key, value in old.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
