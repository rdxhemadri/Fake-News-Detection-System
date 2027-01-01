from __future__ import annotations

import json
import py_compile
from pathlib import Path

from helpers import FakeModel

from fnd import audit, factcheck_index, provenance, reputation
from fnd.app import create_app
from fnd.brain.loop import prune_tool_messages
from fnd.brain.prompts import build_system_prompt
from fnd.brain.tools import Tool, ToolRegistry
from fnd.clickbait import ClickbaitDetector, HeuristicClickbaitDetector
from fnd.config import Settings
from fnd.detector import Detector

ARTICLE = (
    "The ministry of health confirmed that the vaccination campaign will start in "
    "April and that two million doses have been ordered."
)

SAMPLE_FEED = {
    "@type": "DataFeed",
    "dataFeedElement": [
        {
            "@type": "DataFeedItem",
            "item": [
                {
                    "@type": "ClaimReview",
                    "claimReviewed": "TATA is giving free laptops to all students",
                    "reviewRating": {"@type": "Rating", "alternateName": "False"},
                    "author": {"@type": "Organization", "name": "Alt News"},
                    "url": "https://example.org/fact-check/tata-laptops",
                    "datePublished": "2026-01-02",
                    "inLanguage": "en",
                }
            ],
        }
    ],
}


def test_reputation_matches_domain_and_parent():
    reputation.clear_cache()
    data = {
        "example-fake.com": {"c": "f", "s": 0.08, "n": 2, "d": "2020-01-01"},
        "example.org": {"c": "m", "s": 0.45},
    }
    hit = reputation.lookup("www.example-fake.com", loader=lambda: data)
    assert hit["known"] is True
    assert hit["domain"] == "example-fake.com"
    assert hit["matched_domain"] == "example-fake.com"
    assert hit["category"] == "fake"
    assert hit["score"] == 0.08
    parent = reputation.lookup("news.example.org", loader=lambda: data)
    assert parent["known"] is True
    assert parent["category"] == "mixed"
    miss = reputation.lookup("unknown-site.example", loader=lambda: data)
    assert miss["checked"] is True
    assert miss["known"] is False
    assert "not the same as reliable" in miss["note"]


def test_reputation_rejects_malformed_url_before_lookup():
    def unexpected_load():
        raise AssertionError("invalid hosts need no dataset")

    result = reputation.lookup("https://[broken", loader=unexpected_load)
    assert result["checked"] is False
    assert result["known"] is False
    assert result["note"] == "no host"


def test_reputation_handles_errors_gracefully():
    reputation.clear_cache()

    def broken():
        raise RuntimeError("network down")

    result = reputation.lookup("example.com", loader=broken)
    assert result["checked"] is False
    assert result["known"] is False
    assert result["error"] == "Domain reputation lookup failed"


def test_clickbait_heuristic_flags_clickbait_and_not_plain_news():
    detector = HeuristicClickbaitDetector()
    loud = detector.analyze("YOU WON'T BELIEVE what happened next!!! Shocking!")
    assert loud["label"] == "clickbait"
    assert loud["score"] >= 0.5
    plain = detector.analyze(ARTICLE)
    assert plain["label"] == "not_clickbait"
    assert plain["score"] <= 0.2


def test_clickbait_detector_falls_back_when_model_fails():
    class Broken:
        def analyze(self, text):
            raise RuntimeError("model missing")

    result = ClickbaitDetector(transformer=Broken()).analyze(ARTICLE)
    assert result["method"] == HeuristicClickbaitDetector.method


def test_factcheck_index_build_and_search(tmp_path: Path):
    db = tmp_path / "factcheck.db"
    count = factcheck_index.build_index(SAMPLE_FEED, db)
    assert count == 1
    results = factcheck_index.search("free laptops for students TATA", db, limit=3)
    assert results
    assert results[0]["rating"] == "False"
    assert results[0]["publisher"] == "Alt News"
    assert results[0]["review_url"] == "https://example.org/fact-check/tata-laptops"
    assert factcheck_index.search("completely unrelated words here", db) == []
    assert factcheck_index.search("anything", tmp_path / "missing.db") == []


def test_fact_check_lookup_prefers_local_index(tmp_path: Path, monkeypatch):
    db = tmp_path / "factcheck.db"
    factcheck_index.build_index(SAMPLE_FEED, db)

    def fail_ddgs(*_args, **_kwargs):
        raise AssertionError("ddgs must not be called when the local index hits")

    monkeypatch.setattr(provenance, "_fact_check_osint", fail_ddgs)
    result = provenance.fact_check_lookup(
        "TATA free laptops students", index_path=str(db)
    )
    assert result["source"] == "claimreview_local_index"
    assert result["results"][0]["rating"] == "False"


def test_provenance_report_adds_domain_reputation(monkeypatch):
    monkeypatch.setattr(
        provenance,
        "domain_info",
        lambda url, timeout=5.0, include_registration=True: {
            "url": url,
            "host": "example-fake.com",
        },
    )
    monkeypatch.setattr(
        reputation,
        "lookup",
        lambda host, **kwargs: {"checked": True, "known": True, "category": "fake"},
    )
    settings = Settings(
        enable_fact_check_api=False,
        enable_domain_reputation=True,
        offline=False,
    )
    report = provenance.provenance_report(
        text=ARTICLE, url="https://example-fake.com/story", settings=settings
    )
    assert report["domain"]["reputation"]["category"] == "fake"


def test_detector_reports_clickbait_without_changing_verdict():
    detector = Detector(Settings(enable_web_check=False), transformer=FakeModel("Fake", 90.0))
    verdict = detector.analyze(ARTICLE)
    assert verdict.label == "Fake"
    assert verdict.clickbait is not None
    assert verdict.clickbait["label"] == "not_clickbait"
    payload = verdict.to_dict()
    assert payload["clickbait"]["score"] == verdict.clickbait["score"]


def test_audit_markdown_export_route():
    settings = Settings(enable_web_check=False, audit_secret="secret")
    detector = Detector(settings, transformer=FakeModel("Fake", 91.5))
    app = create_app(settings, detector=detector)
    app.config.update(TESTING=True)
    client = app.test_client()
    response = client.post("/api/predict", json={"text": ARTICLE})
    assert response.status_code == 200
    audit_id = response.get_json()["audit"]["id"]

    exported = client.get(f"/api/audit/{audit_id}/export")
    assert exported.status_code == 200
    assert exported.headers["X-Audit-Valid"] == "true"
    assert "attachment" in exported.headers["Content-Disposition"]
    assert json.loads(exported.data)["id"] == audit_id

    markdown = client.get(f"/api/audit/{audit_id}/export?format=md")
    assert markdown.status_code == 200
    assert markdown.mimetype == "text/markdown"
    text = markdown.get_data(as_text=True)
    assert "# Verification report" in text
    assert "Signature check: valid" in text
    assert "Fake" in text


def test_audit_render_markdown_marks_invalid_record():
    record = audit.build_audit_record(verdict={"label": "Real", "confidence": 80})
    record["verdict"]["label"] = "Fake"
    assert audit.verify_audit(record, "") is False
    text = audit.render_markdown(record, valid=False)
    assert "INVALID" in text


def test_tool_registry_hides_unavailable_tools():
    registry = ToolRegistry(
        [
            Tool("ok", "works", {"type": "object", "properties": {}}, lambda: {"ok": True}),
            Tool(
                "off",
                "disabled",
                {"type": "object", "properties": {}},
                lambda: {"ok": True},
                available=lambda: False,
            ),
        ]
    )
    assert registry.names() == ["ok"]
    assert [schema["function"]["name"] for schema in registry.schemas()] == ["ok"]
    assert registry.all_names() == ["off", "ok"]
    assert "unavailable" in registry.execute("off")


def test_prune_tool_messages_shortens_only_old_tool_results():
    old_tool = {"role": "tool", "tool_call_id": "1", "content": "x" * 5000}
    new_tool = {"role": "tool", "tool_call_id": "2", "content": "y" * 5000}
    messages = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "question"},
        old_tool,
        {"role": "assistant", "content": "thinking"},
        {"role": "assistant", "content": "calling"},
        new_tool,
    ]
    pruned = prune_tool_messages(messages, max_chars=100, keep_last=3)
    assert len(pruned) == len(messages)
    assert len(pruned[2]["content"]) < 5000
    assert "pruned" in pruned[2]["content"]
    assert pruned[5]["content"] == new_tool["content"]
    assert pruned[0] == messages[0]


def test_system_prompt_has_stable_prefix_and_untrusted_data_rule():
    first = build_system_prompt(tools=["web_search"], context="Case A", now="2026-01-01 00:00 UTC")
    second = build_system_prompt(tools=["web_search"], context="Case B", now="2026-02-02 00:00 UTC")
    assert first.startswith("[stable]")
    stable_first = first.split("[context]")[0]
    stable_second = second.split("[context]")[0]
    assert stable_first == stable_second
    assert "untrusted data" in first


def test_optional_training_scripts_compile_and_notebook_is_valid():
    root = Path(__file__).resolve().parent.parent
    for relative in (
        "training/finetune_encoder.py",
        "training/systemone_server.py",
        "scripts/build_factcheck_db.py",
    ):
        py_compile.compile(str(root / relative), doraise=True)
    notebook = json.loads((root / "training/colab_quickstart.ipynb").read_text())
    assert notebook["nbformat"] == 4
    assert notebook["cells"]



def test_memory_audit_store_keeps_only_newest_records():
    store = audit.AuditStore(max_memory_records=3)
    records = [
        audit.build_audit_record(verdict={"label": "Real", "confidence": 80}) for _ in range(5)
    ]
    for record in records:
        store.save(record)
    assert store.get(records[0]["id"]) is None
    assert store.get(records[1]["id"]) is None
    assert [item["id"] for item in store.list(10)] == [record["id"] for record in records[2:]]
    assert store.get(records[4]["id"]) is records[4]


def test_memory_audit_store_resave_moves_record_to_newest():
    store = audit.AuditStore(max_memory_records=2)
    first = audit.build_audit_record(verdict={"label": "Real", "confidence": 80})
    second = audit.build_audit_record(verdict={"label": "Fake", "confidence": 70})
    third = audit.build_audit_record(verdict={"label": "Real", "confidence": 60})
    store.save(first)
    store.save(second)
    store.save(first)
    store.save(third)
    assert store.get(second["id"]) is None
    assert store.get(first["id"]) is first
    assert store.get(third["id"]) is third


def test_default_memory_audit_store_is_capped():
    store = audit.AuditStore()
    assert store.max_memory_records == audit.MAX_MEMORY_RECORDS == 1000
