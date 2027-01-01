from __future__ import annotations

import io

import fakeredis
from helpers import FakeModel

from fnd import audit, provenance, webhooks
from fnd.ai_detect import HeuristicAIDetector
from fnd.app import create_app
from fnd.claims import check_worthiness, extract_claims
from fnd.config import Settings
from fnd.decision import SystemOneGatekeeper
from fnd.detector import Detector
from fnd.media import analyze_media
from fnd.security import RateLimiter, extract_api_key, key_is_valid
from fnd.web_check import WebChecker

ARTICLE = (
    "The ministry announced on Tuesday that free laptops will be given to every "
    "student who shares the message with ten friends."
)
NEWS = (
    "The city council approved the new budget on Monday after a long debate. "
    "The plan includes funding for two new schools and a bus route."
)
SATIRE = (
    "Government announces new Ministry of WhatsApp Forwards with dedicated Naukri quota. "
    "The ministry will have 500 officials whose only job is to read forwarded messages."
)
AI_TEXT = (
    "Artificial intelligence has transformed the modern landscape of journalism. "
    "Furthermore, it is important to note that automated systems can process vast "
    "amounts of information quickly. Moreover, these technologies enable organizations "
    "to identify patterns in large datasets. In conclusion, the integration of AI into "
    "media workflows represents a pivotal development that underscores the need for "
    "comprehensive ethical guidelines."
)


def test_claims_are_extracted_and_scored():
    claims = extract_claims(ARTICLE)
    assert claims
    assert claims[0].query
    assert check_worthiness("Hi, please subscribe to our channel") < check_worthiness(ARTICLE)


def test_gatekeeper_uses_local_nli_when_enabled():
    class FakeNLI:
        name = "Local NLI (fake)"

        def stance(self, _claim, _passage):
            return "refutes_debunks", 0.91

    gatekeeper = SystemOneGatekeeper(Settings(enable_nli=True), nli=FakeNLI())
    decision = gatekeeper.evidence_stance("free laptops", "Officials say the offer is false")
    assert decision.stance == "refutes_debunks"
    assert decision.method == "Local NLI (fake)"
    assert gatekeeper.status() == "nli"


def test_local_nli_reports_unavailable_without_transformers(monkeypatch):
    from fnd.nli import LocalNLI

    nli = LocalNLI("missing-model")
    monkeypatch.setattr(nli, "_failed", True)
    assert nli.stance("claim", "passage") is None


def test_gatekeeper_detects_satire_and_keeps_real_news_normal():
    gatekeeper = SystemOneGatekeeper(Settings())
    satire = gatekeeper.classify_content(SATIRE)
    news = gatekeeper.classify_content(
        "The city council approved the new budget on Monday after a long debate."
    )
    assert satire.content_type == "satire_parody"
    assert news.content_type == "news_report"


def test_satire_classifier_model_and_injected_gate():
    from fnd.satire import SatireClassifier

    classifier = SatireClassifier()
    assert classifier.available is True
    probability = classifier.probability("The ministry announced a new policy on Monday.")
    assert probability is not None
    assert 0.0 <= probability <= 1.0
    assert 0.0 < classifier.threshold() < 1.0

    class FakeClassifier:
        method = "Fake trained classifier"

        def probability(self, text):
            return 0.93 if "parrot" in text else 0.05

        def threshold(self):
            return 0.5

    gatekeeper = SystemOneGatekeeper(
        Settings(enable_satire_classifier=False,
                 satire_model_path="missing-model.json.gz"),
        satire_classifier=FakeClassifier(),
    )
    satire = gatekeeper.classify_content("Officials appoint a parrot to review road repairs.")
    assert satire.content_type == "satire_parody"
    assert satire.method == "Fake trained classifier"
    news = gatekeeper.classify_content(
        "The city council approved the new budget on Monday after a long debate."
    )
    assert news.content_type == "news_report"


def test_strong_classifier_does_not_label_viral_hoax_as_satire():
    class FakeClassifier:
        method = "Fake trained classifier"

        def probability(self, text):
            return 0.97

        def threshold(self):
            return 0.5

    gatekeeper = SystemOneGatekeeper(
        Settings(enable_satire_classifier=False,
                 satire_model_path="missing-model.json.gz"),
        satire_classifier=FakeClassifier(),
    )
    decision = gatekeeper.classify_content(
        "Forward this message to 10 friends. Share this health tip with everyone."
    )
    assert decision.content_type == "rumor_forward"


def test_missing_satire_model_falls_back_to_generic_cues():
    from fnd.satire import SatireClassifier

    classifier = SatireClassifier("missing-model.json.gz")
    assert classifier.available is False
    assert classifier.probability("anything") is None
    gatekeeper = SystemOneGatekeeper(Settings(enable_satire_classifier=True,
                                             satire_model_path="missing-model.json.gz"))
    decision = gatekeeper.classify_content("The city council approved the new budget on Monday.")
    assert decision.content_type == "news_report"


def test_satire_is_not_forced_into_real_or_fake():
    settings = Settings(enable_web_check=False)
    detector = Detector(settings, transformer=FakeModel("Fake", 99.0))
    verdict = detector.analyze(SATIRE)
    assert verdict.label == "Satire"
    assert verdict.is_error is False
    assert verdict.content_type == "satire_parody"


def test_debunk_from_trusted_outlet_flips_to_fake():
    checker = WebChecker(
        Settings(cache_ttl_seconds=0),
        search=lambda _query, _limit: [
            {
                "href": "https://www.reuters.com/technology/free-laptop-offer-false",
                "title": ARTICLE,
                "body": "The offer is false and has been debunked by officials.",
            }
        ],
    )
    result = checker.check(ARTICLE)
    assert result is not None
    assert result.label == "Fake"
    assert result.evidence[0].stance == "contradicts"


def test_ai_result_reports_span_coverage():
    result = HeuristicAIDetector().analyze(AI_TEXT)
    payload = result.to_dict()
    assert 0.0 <= payload["ai_span_ratio"] <= 1.0
    assert payload["ai_span_ratio"] > 0
    assert payload["flagged_spans"]


def test_audit_record_hash_signature_and_store(tmp_path):
    settings = Settings(audit_secret="test-secret")
    record = audit.build_audit_record(
        verdict={"label": "Real", "confidence": 90.0, "reason": "ok"},
        input_info=audit.input_summary(text=ARTICLE),
        settings=settings,
    )
    assert audit.verify_audit(record, "test-secret")
    assert audit.verify_audit(record, "wrong-secret") is False
    tampered = dict(record)
    tampered["created_at"] = "2000-01-01T00:00:00Z"
    assert audit.verify_audit(tampered, "test-secret") is False

    store = audit.AuditStore(str(tmp_path / "audits.db"))
    store.save(record)
    assert store.get(record["id"])["record_hash"] == record["record_hash"]
    exported = audit.export_audit_file(record, str(tmp_path / "exports"))
    assert exported.endswith(".json")


def test_api_key_and_rate_limit_headers():
    assert extract_api_key({"Authorization": "Bearer abc"}) == "abc"
    assert extract_api_key({"X-API-Key": "xyz"}) == "xyz"
    assert key_is_valid("abc", ("abc", "def"))
    assert key_is_valid("bad", ("abc",)) is False
    # Non-ASCII input must not raise TypeError from hmac.compare_digest.
    assert key_is_valid("é", ("abc",)) is False
    assert key_is_valid("", ("abc",)) is False

    limiter = RateLimiter(2)
    assert limiter.check("client").allowed
    assert limiter.check("client").allowed
    third = limiter.check("client")
    assert third.allowed is False
    assert third.remaining == 0


class _FakeRedis:
    """Minimal Redis stand-in exposing only eval(), as the limiter now uses."""

    def __init__(self, fail=False):
        self.calls = []
        self.counts = {}
        self.fail = fail

    def eval(self, script, numkeys, key, window, cost):
        self.calls.append((script, numkeys, key, window, cost))
        if self.fail:
            raise RuntimeError("redis down")
        count = self.counts.get(key, 0) + cost
        self.counts[key] = count
        ttl = window if count == cost else window - 1
        return count, ttl


def test_rate_limiter_redis_uses_atomic_eval():
    redis = _FakeRedis()
    limiter = RateLimiter(2, window_seconds=60)
    limiter._client = redis

    first = limiter.check("client")
    assert first.allowed
    assert first.reset_seconds == 60
    assert len(redis.calls) == 1
    assert "EXPIRE" in redis.calls[0][0]


def test_rate_limiter_repairs_missing_expiry():
    redis = fakeredis.FakeRedis()
    limiter = RateLimiter(2, window_seconds=60)
    limiter._client = redis
    key = limiter.prefix + "client"
    redis.set(key, 2)

    assert not limiter.check("client").allowed
    assert 0 < redis.ttl(key) <= 60

    redis.expire(key, 10)
    limiter.check("client")
    assert 0 < redis.ttl(key) <= 10


def test_rate_limiter_redis_error_falls_back_to_memory():
    redis = _FakeRedis(fail=True)
    limiter = RateLimiter(2, window_seconds=60)
    limiter._client = redis

    result = limiter.check("client")

    assert result.allowed
    assert limiter._hits["client"][0] == 1


def test_api_protection_and_audit_endpoint():
    settings = Settings(
        enable_web_check=False,
        api_keys=("secret-key",),
        rate_limit_per_minute=3,
    )
    app = create_app(settings, detector=Detector(settings, transformer=FakeModel("Real", 90.0)))
    app.config.update(TESTING=True)
    client = app.test_client()

    assert client.post("/api/predict", json={"text": NEWS}).status_code == 401
    headers = {"X-API-Key": "secret-key"}
    first = client.post("/api/predict", json={"text": NEWS}, headers=headers)
    assert first.status_code == 200
    payload = first.get_json()
    assert payload["content_type"] == "news_report"
    assert payload["audit"]["record_hash"]
    assert "X-RateLimit-Remaining" in first.headers

    record_id = payload["audit"]["id"]
    audit_response = client.get(f"/api/audit/{record_id}", headers=headers)
    assert audit_response.status_code == 200
    assert audit_response.get_json()["valid"] is True

    second = client.post("/api/predict", json={"text": NEWS}, headers=headers)
    assert second.status_code == 200
    third = client.post("/api/predict", json={"text": NEWS}, headers=headers)
    assert third.status_code == 429


def test_media_analysis_reports_hashes_and_audit():
    png = b"\x89PNG\r\n\x1a\n" + b"not-a-real-image-but-valid-header"
    result = analyze_media("sample.png", png, content_type="image/png", settings=Settings())
    assert result["media_type"] == "image"
    assert len(result["sha256"]) == 64
    assert result["c2pa"]["checked"] in {True, False}
    assert result["findings"]

    settings = Settings(enable_web_check=False, enable_ai_check=False)
    app = create_app(settings, detector=Detector(settings, transformer=FakeModel()))
    app.config.update(TESTING=True)
    client = app.test_client()
    response = client.post(
        "/api/analyze-media",
        data={"file": (io.BytesIO(png), "sample.png")},
        content_type="multipart/form-data",
    )
    assert response.status_code == 200
    payload = response.get_json()
    assert payload["sha256"]
    assert payload["audit"]["id"]


def test_media_endpoint_rejects_empty_payload():
    settings = Settings(enable_web_check=False, enable_ai_check=False)
    app = create_app(settings, detector=Detector(settings, transformer=FakeModel()))
    app.config.update(TESTING=True)
    response = app.test_client().post("/api/analyze-media", json={})
    assert response.status_code == 422


def test_fact_check_lookup_is_keyless_by_default(monkeypatch):
    import sys
    import types

    class FakeDDGS:
        def text(self, _query, max_results=8):
            return [
                {
                    "href": "https://www.snopes.com/fact-check/free-laptops",
                    "title": "Free laptop offer is false",
                    "body": "Officials debunked the viral message.",
                },
                {
                    "href": "https://example.com/blog",
                    "title": "Unrelated blog",
                    "body": "No rating here.",
                },
            ]

    module = types.ModuleType("ddgs")
    module.DDGS = FakeDDGS
    monkeypatch.setitem(sys.modules, "ddgs", module)

    result = provenance.fact_check_lookup("free laptops for every student")
    assert result["source"] == "ddgs"
    assert result["results"]
    assert result["results"][0]["publisher"] == "snopes.com"
    assert result["results"][0]["rating"].lower() == "false"


def test_generic_webhook_works_without_slack(monkeypatch):
    sent = {}

    class FakeResponse:
        def raise_for_status(self):
            return None

    def fake_post(url, json=None, timeout=None):
        sent.update(url=url, json=json, timeout=timeout)
        return FakeResponse()

    monkeypatch.setattr("requests.post", fake_post)
    settings = Settings(webhook_url="http://127.0.0.1:8065/hooks/abc", slack_webhook_url="")
    assert webhooks.notify_verdict(settings, {"label": "Real", "confidence": 90.0}) is True
    assert sent["url"].startswith("http://127.0.0.1:8065")
    assert sent["json"]["text"] == sent["json"]["content"]


def test_nli_label_and_score_mapping_are_model_order_independent():
    from fnd.nli import LocalNLI, map_stance_label, stance_from_scores

    assert map_stance_label("ENTAILMENT") == "supports"
    assert map_stance_label("contradiction") == "refutes_debunks"
    assert map_stance_label("neutral") == "unrelated"
    assert map_stance_label("LABEL_0") is None
    # cross-encoder/nli-deberta-v3-xsmall order: contradiction, entailment, neutral.
    assert stance_from_scores(
        ["contradiction", "entailment", "neutral"], [0.1, 0.8, 0.1]
    ) == ("supports", 0.8)
    # mDeBERTa order: entailment, neutral, contradiction.
    assert stance_from_scores(
        ["entailment", "neutral", "contradiction"], [0.05, 0.05, 0.9]
    ) == ("refutes_debunks", 0.9)
    assert stance_from_scores(["LABEL_0", "LABEL_1"], [0.9, 0.1]) is None
    assert LocalNLI("missing").name == "Local NLI (missing)"


def test_local_nli_scores_claim_as_hypothesis_for_passage(monkeypatch):
    import math
    from types import SimpleNamespace

    from fnd.nli import LocalNLI

    class FakeTensor:
        def __init__(self, data):
            self.data = data

        def to(self, _device):
            return self

        def detach(self):
            return self

        def cpu(self):
            return self

        def tolist(self):
            return self.data

    class FakeTorch:
        @staticmethod
        def no_grad():
            class Context:
                def __enter__(self):
                    return None

                def __exit__(self, *_args):
                    return False

            return Context()

        @staticmethod
        def softmax(values, dim=-1):
            total = sum(math.exp(v) for v in values)
            return FakeTensor([math.exp(v) / total for v in values])

    captured = {}

    def tokenizer(passage, claim, **kwargs):
        captured["passage"] = passage
        captured["claim"] = claim
        captured["kwargs"] = kwargs
        return {"input_ids": FakeTensor([1, 2])}

    class FakeModel:
        config = SimpleNamespace(
            id2label={0: "contradiction", 1: "entailment", 2: "neutral"}
        )

        def to(self, _device):
            return self

        def eval(self):
            return self

        def __call__(self, **encoded):
            assert encoded["input_ids"].data == [1, 2]
            return SimpleNamespace(logits=[[0.1, 2.0, 0.2]])

    nli = LocalNLI("fake-nli")
    nli._pipeline = (tokenizer, FakeModel(), FakeTorch, "cpu")
    result = nli.stance("The vaccine is safe.", "Officials confirmed the vaccine is safe.")
    assert result is not None
    stance, confidence = result
    assert stance == "supports"
    assert confidence > 0.75
    assert captured["passage"] == "Officials confirmed the vaccine is safe."
    assert captured["claim"] == "The vaccine is safe."
    assert captured["kwargs"]["truncation"] is True


def test_gatekeeper_routes_non_english_stance_to_multilingual_nli():
    class RecordingNLI:
        def __init__(self, name, result):
            self.name = name
            self.result = result
            self.calls = []

        def stance(self, claim, passage):
            self.calls.append((claim, passage))
            return self.result

    english = RecordingNLI("English NLI", ("supports", 0.9))
    multilingual = RecordingNLI("Multilingual NLI", ("refutes_debunks", 0.88))
    gatekeeper = SystemOneGatekeeper(
        Settings(enable_nli=False, enable_multilingual=True),
        nli=english,
        multilingual_nli=multilingual,
    )
    spanish_claim = (
        "El gobierno anunció hoy una nueva medida para los ciudadanos. "
        "La medida incluye más fondos para la salud y la educación."
    )
    decision = gatekeeper.evidence_stance(
        spanish_claim, "La medida fue calificada como falsa por los verificadores."
    )
    assert decision.stance == "refutes_debunks"
    assert decision.method == "Multilingual NLI"
    assert multilingual.calls
    assert english.calls == []

    gatekeeper.evidence_stance("The council approved the budget.", "The council approved the budget today.")
    assert english.calls
    assert gatekeeper.status() == "nli"


def test_nli_and_multilingual_defaults_and_env_flags(monkeypatch):
    for key in (
        "FND_ENABLE_NLI",
        "FND_ENABLE_MULTILINGUAL",
        "FND_MULTILINGUAL_NLI_MODEL",
        "FND_MULTILINGUAL_TRANSFORMER_MODEL",
    ):
        monkeypatch.delenv(key, raising=False)
    defaults = Settings()
    assert defaults.enable_nli is True
    assert defaults.nli_model == "cross-encoder/nli-deberta-v3-xsmall"
    assert defaults.enable_multilingual is True
    assert defaults.multilingual_nli_model == "MoritzLaurer/mDeBERTa-v3-base-mnli-xnli"
    assert defaults.multilingual_transformer_model == ""

    monkeypatch.setenv("FND_ENABLE_NLI", "false")
    monkeypatch.setenv("FND_ENABLE_MULTILINGUAL", "0")
    monkeypatch.setenv("FND_MULTILINGUAL_NLI_MODEL", "local/model")
    monkeypatch.setenv("FND_MULTILINGUAL_TRANSFORMER_MODEL", "local/verdict")
    configured = Settings.from_env()
    assert configured.enable_nli is False
    assert configured.enable_multilingual is False
    assert configured.multilingual_nli_model == "local/model"
    assert configured.multilingual_transformer_model == "local/verdict"
