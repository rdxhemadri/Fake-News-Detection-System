from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path

from helpers import FakeModel

from fnd import audit, evidence
from fnd.app import create_app
from fnd.config import Settings
from fnd.detector import Detector
from fnd.web_check import Evidence, WebResult

ARTICLE = (
    "The ministry of health confirmed that the vaccination campaign will start in "
    "April and that two million doses have been ordered."
)


def _snapshot(**kwargs):
    defaults = dict(
        url="https://example.org/fact-check",
        source_kind="fact_checker",
        query="vaccination campaign April",
        claim="vaccination campaign April",
        title="Vaccination check",
        snippet="Officials confirmed the campaign starts in April.",
        policy=evidence.SnapshotPolicy(),
    )
    defaults.update(kwargs)
    return evidence.capture_snapshot(**defaults)


def test_capture_snapshot_records_hash_bounds_and_metadata():
    snapshot, content = _snapshot()
    assert snapshot["schema"] == evidence.SNAPSHOT_SCHEMA
    assert re.fullmatch(r"snap_[0-9a-f]{20}", snapshot["id"])
    assert snapshot["source_kind"] == "fact_checker"
    assert snapshot["query"] == "vaccination campaign April"
    assert snapshot["url"] == "https://example.org/fact-check"
    assert snapshot["retrieval_method"] == "search_result"
    assert snapshot["retrieved_at"].endswith("Z")
    assert len(snapshot["content_sha256"]) == 64
    assert evidence.verify_snapshot(snapshot, content) is True
    assert evidence.verify_snapshot(snapshot, content + " tampered") is False
    assert snapshot["excerpt"] == content
    assert snapshot["excerpt_complete"] is True
    assert snapshot["truncated"] is False
    assert snapshot["storage"] == "inline"


def test_capture_snapshot_handles_missing_and_oversized_content():
    missing, content = _snapshot(title="", snippet="")
    assert content == ""
    assert missing["retrieval_method"] == "link_only"
    assert missing["content_bytes"] == 0
    assert evidence.verify_snapshot(missing, "") is True

    policy = evidence.SnapshotPolicy(max_content_bytes=1000, max_excerpt_chars=120)
    oversized, content = _snapshot(snippet="word " * 1000, policy=policy)
    assert oversized["truncated"] is True
    assert oversized["original_bytes"] > oversized["content_bytes"] == len(content.encode())
    assert oversized["content_bytes"] == 1000
    assert len(oversized["excerpt"]) == 120
    assert oversized["excerpt_complete"] is False
    assert evidence.verify_snapshot(oversized, content) is True


def test_capture_snapshot_fetch_success_failure_and_archive():
    calls = []

    def fetcher(url):
        calls.append(url)
        return {
            "final_url": "https://example.org/final",
            "http_status": 200,
            "content_type": "text/html; charset=utf-8",
            "text": "<html>Final page text</html>",
        }

    policy = evidence.SnapshotPolicy(fetch_pages=True, use_wayback=True)
    snapshot, content = _snapshot(
        fetcher=fetcher,
        archive_fetcher=lambda url: "https://web.archive.org/web/2026/" + url,
        policy=policy,
    )
    assert calls == ["https://example.org/fact-check"]
    assert snapshot["retrieval_method"] == "http_fetch"
    assert snapshot["http_status"] == 200
    assert snapshot["content_type"].startswith("text/html")
    assert snapshot["url"] == "https://example.org/final"
    assert snapshot["archive_url"].startswith("https://web.archive.org/")
    assert "Final page text" in content
    assert snapshot["error"] == ""

    def broken(url):
        raise TimeoutError("timed out")

    failed, content = _snapshot(fetcher=broken, policy=policy)
    assert "timed out" in failed["error"]
    assert failed["retrieval_method"] == "http_fetch"
    # Falls back to the search-result snippet when the page fetch fails.
    assert "Officials confirmed" in content
    assert failed["http_status"] is None


def test_snapshot_redaction_removes_emails_secrets_and_query_tokens():
    snapshot, content = _snapshot(
        url="https://example.org/page?token=supersecret&x=1",
        snippet="Contact editor@example.org with Bearer abc.def.ghi and sk-1234567890abcdefghij.",
        query="api_key=abcd1234 report",
        policy=evidence.SnapshotPolicy(redact=True),
    )
    assert snapshot["redacted"] is True
    assert "editor@example.org" not in content
    assert "abc.def.ghi" not in content
    assert "sk-1234567890abcdefghij" not in content
    assert "supersecret" not in snapshot["url"]
    assert "supersecret" not in snapshot["original_url"]
    assert "abcd1234" not in snapshot["query"]
    assert "[email]" in content
    assert evidence.verify_snapshot(snapshot, content) is True

    unredacted, raw = _snapshot(
        snippet="Contact editor@example.org",
        policy=evidence.SnapshotPolicy(redact=False),
    )
    assert unredacted["redacted"] is False
    assert "editor@example.org" in raw


def test_local_snapshot_store_round_trip_verification_and_retention(tmp_path: Path):
    store = evidence.LocalSnapshotStore(tmp_path)
    old, old_content = _snapshot(
        fetched_at="2025-01-01T00:00:00Z",
        policy=evidence.SnapshotPolicy(),
    )
    fresh, fresh_content = _snapshot(
        fetched_at="2026-12-30T00:00:00Z",
        policy=evidence.SnapshotPolicy(),
    )
    old["storage"] = store.name
    fresh["storage"] = store.name
    old["storage_key"] = store.save(old, old_content)
    fresh["storage_key"] = store.save(fresh, fresh_content)
    assert (tmp_path / f"{old['id']}.json").is_file()

    payload = store.get(old["id"])
    assert payload["content"] == old_content
    assert evidence.verify_audit_snapshots({"evidence_snapshots": [old, fresh]}, store) is True
    assert evidence.verify_stored_snapshot(old, store) is True

    # Missing payload fails external verification.
    assert store.get("snap_missing") is None
    assert evidence.verify_stored_snapshot(old, evidence.LocalSnapshotStore(tmp_path / "empty")) is False

    # Tampered stored content fails hash verification.
    tampered = dict(payload)
    tampered["content"] = old_content + " changed"
    (tmp_path / f"{old['id']}.json").write_text(json.dumps(tampered), encoding="utf-8")
    assert evidence.verify_stored_snapshot(old, store) is False
    # Restore and check retention removes only the old snapshot.
    store.save(old, old_content)
    removed = store.purge_expired(
        30, now=datetime(2026, 12, 31, tzinfo=timezone.utc)
    )
    assert removed == 1
    assert not (tmp_path / f"{old['id']}.json").exists()
    assert (tmp_path / f"{fresh['id']}.json").is_file()


def test_snapshot_evidence_collects_sources_dedupes_and_respects_offline():
    verdict = {
        "evidence": [
            {
                "url": "https://reuters.com/story",
                "source": "reuters.com",
                "title": "Story",
                "claim": "claim",
                "snippet": "Search snippet",
                "source_kind": "search",
                "query": "claim query",
            },
            {
                "url": "https://reuters.com/story",
                "source": "reuters.com",
                "title": "Duplicate",
                "claim": "claim",
                "snippet": "Duplicate snippet",
                "source_kind": "search",
                "query": "claim query",
            },
        ]
    }
    provenance = {
        "fact_checks": {
            "source": "claimreview_local_index",
            "query": "claim query",
            "method": "Local ClaimReview index",
            "results": [
                {
                    "review_url": "https://factcheck.org/review",
                    "publisher": "FactCheck",
                    "rating": "False",
                    "text": "claim",
                    "snippet": "Local index snippet",
                }
            ],
        }
    }
    snapshots = evidence.snapshot_evidence(
        verdict=verdict,
        provenance=provenance,
        input_url="https://news.example/article",
        input_text="Submitted article text " * 50,
        settings=Settings(enable_evidence_snapshots=True),
        store=evidence.InlineSnapshotStore(),
        now="2026-12-31T00:00:00Z",
    )
    assert [item["source_kind"] for item in snapshots] == [
        "search",
        "claimreview_index",
        "user_url",
    ]
    assert len({item["id"] for item in snapshots}) == 3
    assert snapshots[0]["query"] == "claim query"
    assert snapshots[1]["query"] == "claim query"
    assert snapshots[2]["url"] == "https://news.example/article"
    assert len(snapshots[2]["excerpt"]) <= 2000

    evidence.attach_snapshot_refs(
        verdict=verdict, provenance=provenance, snapshots=snapshots
    )
    assert verdict["evidence"][0]["snapshot_id"] == snapshots[0]["id"]
    assert verdict["evidence"][0]["snapshot_sha256"] == snapshots[0]["content_sha256"]
    assert provenance["fact_checks"]["results"][0]["snapshot_id"] == snapshots[1]["id"]

    def fail_fetch(url):
        raise AssertionError("offline mode must not fetch snapshots")

    offline = evidence.snapshot_evidence(
        verdict=verdict,
        provenance=None,
        settings=Settings(offline=True, evidence_snapshot_fetch=True),
        fetcher=fail_fetch,
    )
    assert all(item["retrieval_method"] != "http_fetch" for item in offline)

    disabled = evidence.snapshot_evidence(
        verdict=verdict,
        provenance=None,
        settings=Settings(enable_evidence_snapshots=False),
    )
    assert disabled == []


def test_audit_record_carries_snapshots_and_verification_still_works():
    snapshot, content = _snapshot()
    record = audit.build_audit_record(
        verdict={"label": "Real", "confidence": 80, "evidence": [
            {"url": snapshot["url"], "snapshot_id": snapshot["id"],
             "snapshot_sha256": snapshot["content_sha256"]}
        ]},
        evidence_snapshots=[snapshot],
        settings=Settings(audit_secret="test-secret"),
    )
    assert record["schema"] == "fnd.audit.v2"
    assert record["evidence_snapshots"][0]["id"] == snapshot["id"]
    assert audit.verify_audit(record, "test-secret") is True
    assert evidence.verify_audit_snapshots(record) is True

    tampered = json.loads(json.dumps(record))
    tampered["evidence_snapshots"][0]["content_sha256"] = "0" * 64
    assert audit.verify_audit(tampered, "test-secret") is False
    assert evidence.verify_audit_snapshots(tampered) is False

    # Old v1 records without snapshots still verify unchanged.
    legacy = {"schema": "fnd.audit.v1", "id": "old", "verdict": {"label": "Real"}}
    legacy["record_hash"] = audit.record_hash(legacy)
    assert audit.verify_audit(legacy) is True
    assert evidence.verify_audit_snapshots(legacy) is True


def test_markdown_export_includes_snapshot_ids_hashes_and_caveat():
    snapshot, _content = _snapshot()
    record = audit.build_audit_record(
        verdict={
            "label": "Fake",
            "confidence": 80,
            "evidence": [
                {
                    "source": "example.org",
                    "url": snapshot["url"],
                    "stance": "contradicts",
                    "snapshot_id": snapshot["id"],
                    "snapshot_sha256": snapshot["content_sha256"],
                }
            ],
        },
        provenance={
            "fact_checks": {
                "results": [
                    {
                        "rating": "False",
                        "publisher": "example.org",
                        "review_url": snapshot["url"],
                        "snapshot_id": snapshot["id"],
                        "snapshot_sha256": snapshot["content_sha256"],
                    }
                ]
            }
        },
        evidence_snapshots=[snapshot],
    )
    text = audit.render_markdown(record, valid=True)
    assert "## Evidence snapshots" in text
    assert snapshot["id"] in text
    assert snapshot["content_sha256"] in text
    assert "what was retrieved at that time, not that the claim is true" in text
    assert "retrieved 20" in text
    assert "method search_result" in text


def test_predict_api_and_html_include_evidence_snapshots():
    settings = Settings(
        enable_web_check=True,
        enable_fact_check_api=False,
        enable_external_osint=False,
        enable_evidence_snapshots=True,
        audit_secret="secret",
    )
    web_result = WebResult(
        label="Fake",
        confidence=83.0,
        reason="Fact-checkers report a correction.",
        evidence=[
            Evidence(
                "factcheck.org",
                "https://factcheck.org/review",
                "contradicts",
                "Review title",
                "claim",
                "The claim is false.",
                "fact_checker",
                "claim query",
            )
        ],
    )
    detector = Detector(
        settings,
        transformer=FakeModel("Real", 55.0),
        web_checker=lambda _text: web_result,
    )
    app = create_app(settings, detector=detector)
    app.config.update(TESTING=True)
    client = app.test_client()

    response = client.post("/api/predict", json={"text": ARTICLE})
    assert response.status_code == 200
    payload = response.get_json()
    snapshots = payload["audit"]["evidence_snapshots"]
    assert len(snapshots) == 1
    assert snapshots[0]["source_kind"] == "fact_checker"
    assert snapshots[0]["query"] == "claim query"
    assert payload["evidence"][0]["snapshot_id"] == snapshots[0]["id"]
    assert payload["evidence"][0]["snapshot_sha256"] == snapshots[0]["content_sha256"]

    audit_id = payload["audit"]["id"]
    fetched = client.get(f"/api/audit/{audit_id}").get_json()
    assert fetched["valid"] is True
    assert fetched["record"]["evidence_snapshots"][0]["id"] == snapshots[0]["id"]
    exported = client.get(f"/api/audit/{audit_id}/export?format=md").get_data(as_text=True)
    assert snapshots[0]["id"] in exported
    assert "## Evidence snapshots" in exported

    page = client.post("/predict", data={"news_text": ARTICLE})
    assert page.status_code == 200
    body = page.get_data(as_text=True)
    assert "Evidence snapshots" in body
    assert re.search(r"snap_[0-9a-f]{20}", body)
    assert "not that the claim is true" in body


def test_snapshot_settings_come_from_environment(monkeypatch):
    monkeypatch.setenv("FND_ENABLE_EVIDENCE_SNAPSHOTS", "false")
    monkeypatch.setenv("FND_EVIDENCE_SNAPSHOT_FETCH", "true")
    monkeypatch.setenv("FND_EVIDENCE_SNAPSHOT_MAX_BYTES", "4096")
    monkeypatch.setenv("FND_EVIDENCE_SNAPSHOT_RETENTION_DAYS", "30")
    monkeypatch.setenv("FND_EVIDENCE_SNAPSHOT_STORE", "local")
    monkeypatch.setenv("FND_EVIDENCE_SNAPSHOT_DIR", "/tmp/opencode/evidence-test")
    monkeypatch.setenv("FND_EVIDENCE_SNAPSHOT_REDACT", "false")
    settings = Settings.from_env()
    assert settings.enable_evidence_snapshots is False
    assert settings.evidence_snapshot_fetch is True
    assert settings.evidence_snapshot_max_bytes == 4096
    assert settings.evidence_snapshot_retention_days == 30
    assert settings.evidence_snapshot_store == "local"
    assert settings.evidence_snapshot_dir == "/tmp/opencode/evidence-test"
    assert settings.evidence_snapshot_redact is False
    store = evidence.build_snapshot_store(settings)
    assert isinstance(store, evidence.LocalSnapshotStore)


def test_unknown_or_unwritable_snapshot_store_falls_back_to_inline(tmp_path: Path):
    settings = Settings(evidence_snapshot_store="unknown-backend")
    assert isinstance(evidence.build_snapshot_store(settings), evidence.InlineSnapshotStore)

    # A file where the local directory should be triggers a fallback, not a crash.
    blocker = tmp_path / "not-a-dir"
    blocker.write_text("x", encoding="utf-8")
    local = Settings(evidence_snapshot_store="local", evidence_snapshot_dir=str(blocker))
    assert isinstance(evidence.build_snapshot_store(local), evidence.InlineSnapshotStore)


def test_snapshot_store_failure_keeps_audit_inline():
    class BrokenStore:
        name = "broken"

        def save(self, snapshot, content):
            raise RuntimeError("disk full")

    verdict = {"evidence": [{"url": "https://example.org/a", "snippet": "text"}]}
    snapshots = evidence.snapshot_evidence(
        verdict=verdict,
        provenance=None,
        settings=Settings(),
        store=BrokenStore(),
    )
    assert snapshots[0]["storage"] == "inline"
    assert "store failed: disk full" in snapshots[0]["error"]
