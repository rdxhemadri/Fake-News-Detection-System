from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load_script(name: str):
    path = ROOT / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"script_{name}", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


runner = _load_script("run_error_rate_probe")
builder = _load_script("build_error_rate_probe")


def _items() -> list[dict]:
    return [
        {"id": "ERR-NEWS-001", "category": "news", "source": "bbc_news", "text": "a", "title": "A"},
        {"id": "ERR-NEWS-002", "category": "news", "source": "bbc_news", "text": "b", "title": "B"},
        {"id": "ERR-OP-001", "category": "opinion", "source": "nyt_opinion", "text": "c", "title": "C"},
        {"id": "ERR-SAT-001", "category": "satire", "source": "the_onion", "text": "d", "title": "D"},
        {"id": "ERR-SAT-002", "category": "satire", "source": "the_onion", "text": "e", "title": "E"},
    ]


def _predictions(labels: list[str]) -> list[dict]:
    rows = []
    for item, label in zip(_items(), labels, strict=True):
        rows.append(
            {
                "id": item["id"],
                "category": item["category"],
                "source": item["source"],
                "title": item["title"],
                "label": label,
                "confidence": 80.0,
                "method": "test",
                "reason": "test reason",
                "latency_ms": 10.0,
            }
        )
    return rows


def test_select_ids_is_a_reproducible_stratified_sample():
    items = [
        {"id": f"ERR-NEWS-{i:03d}", "category": "news"} for i in range(1, 8)
    ] + [
        {"id": f"ERR-OP-{i:03d}", "category": "opinion"} for i in range(1, 7)
    ] + [
        {"id": f"ERR-SAT-{i:03d}", "category": "satire"} for i in range(1, 6)
    ]
    first = runner.select_ids(items, "", 2, 42)
    assert first == runner.select_ids(items, "", 2, 42)
    assert len(first) == 6
    assert sum(1 for item_id in first if item_id.startswith("ERR-NEWS")) == 2
    assert sum(1 for item_id in first if item_id.startswith("ERR-OP")) == 2
    assert sum(1 for item_id in first if item_id.startswith("ERR-SAT")) == 2
    # Item order is preserved.
    assert first == [row["id"] for row in items if row["id"] in set(first)]
    # Different seeds pick different samples (with these pool sizes).
    assert first != runner.select_ids(items, "", 2, 7)
    # Explicit IDs win and are returned verbatim so missing IDs can be reported.
    assert runner.select_ids(items, "ERR-OP-001,ERR-SAT-003", 2, 42) == [
        "ERR-OP-001",
        "ERR-SAT-003",
    ]
    assert runner.select_ids(items, "", 0, 42) == []


def test_wilson_interval_and_metrics_for_news_opinion_satire():
    assert runner.wilson(0, 0) is None
    low, high = runner.wilson(10, 20)
    assert 0.0 < low < 0.5 < high < 1.0
    # Real/Fake/Satire predictions on news, opinion and satire.
    predictions = _predictions(["Fake", "Real", "Satire", "Satire", "Fake"])
    result = runner.compute_metrics(_items(), predictions)
    assert result["n_items"] == 5
    assert result["n_predictions"] == 5
    assert result["categories"]["news"]["n"] == 2
    assert result["categories"]["news"]["label_counts"]["Fake"] == 1
    assert result["categories"]["opinion"]["label_counts"]["Satire"] == 1
    non_fake = result["legitimate_non_fake"]
    assert non_fake["n"] == 3
    assert non_fake["fake_false_positive_rate"]["count"] == 1
    assert non_fake["fake_false_positive_rate"]["n"] == 3
    assert non_fake["satire_false_positive_rate"]["count"] == 1
    satire = result["satire"]
    assert satire["n"] == 2
    assert satire["recall"]["count"] == 1
    assert satire["labeled_fake_rate"]["count"] == 1
    # Precision over all predicted Satire labels: 1 TP of 2 predictions.
    assert satire["precision"]["count"] == 1
    assert satire["precision"]["n"] == 2
    assert [row["id"] for row in result["examples"]["fake_on_news_or_opinion"]] == [
        "ERR-NEWS-001"
    ]
    assert [row["id"] for row in result["examples"]["satire_on_news_or_opinion"]] == [
        "ERR-OP-001"
    ]
    assert [row["id"] for row in result["examples"]["non_satire_on_satire"]] == [
        "ERR-SAT-002"
    ]


def test_build_settings_controls_web_agent_and_ignores_dotenv(monkeypatch):
    monkeypatch.delenv("FND_AGENT_ESCALATE_WITHOUT_EVIDENCE", raising=False)
    base = argparse.Namespace(
        multilingual_model="",
        satire_model="",
        multilingual_english=False,
        temperature=0.0,
        model="",
        nli_model="",
        multilingual_nli_model="",
    )
    settings = runner.build_settings(base)
    assert settings.web_enabled is False
    assert settings.enable_agent is False
    assert settings.enable_ai_check is False
    assert settings.enable_legacy is False

    online = argparse.Namespace(**vars(base), web=True, agent=True)
    settings = runner.build_settings(online)
    assert settings.web_enabled is True
    assert settings.enable_agent is True
    assert settings.agent_escalate_without_evidence is True
    assert settings.offline is False


def test_build_settings_agent_reads_brain_vars_from_dotenv(tmp_path, monkeypatch):
    keys = (
        "FND_BRAIN_PROVIDER",
        "FND_BRAIN_BASE_URL",
        "FND_BRAIN_MODEL",
        "FND_BRAIN_TIMEOUT",
        "FND_BRAIN_API_KEY",
        "CUSTOM_API_KEY",
    )
    saved = {key: os.environ.get(key) for key in keys}
    for key in keys:
        os.environ.pop(key, None)
    env_file = tmp_path / ".env"
    env_file.write_text(
        "FND_BRAIN_PROVIDER=custom\n"
        "FND_BRAIN_BASE_URL=http://127.0.0.1:9/v1\n"
        "FND_BRAIN_MODEL=probe-model\n"
        "FND_BRAIN_TIMEOUT=17\n"
        "FND_BRAIN_API_KEY=test-key\n"
        "CUSTOM_API_KEY=provider-key\n"
        "FND_SATIRE_TRANSFORMER_MODEL=/ignored\n"
        "FND_ENABLE_AGENT=true\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(runner, "DOTENV_PATH", env_file)
    base = argparse.Namespace(
        multilingual_model="",
        satire_model="",
        multilingual_english=False,
        temperature=0.0,
        model="",
        nli_model="",
        multilingual_nli_model="",
    )
    try:
        local = runner.build_settings(base)
        assert local.brain_provider == ""
        assert local.satire_transformer_model == ""

        settings = runner.build_settings(argparse.Namespace(**vars(base), agent=True))
        assert settings.enable_agent is True
        assert settings.brain_provider == "custom"
        assert settings.brain_base_url == "http://127.0.0.1:9/v1"
        assert settings.brain_model == "probe-model"
        assert settings.brain_timeout == 17.0
        assert settings.brain_api_key == "test-key"
        # Provider API keys are injected for the brain runtime as well.
        assert os.environ.get("CUSTOM_API_KEY") == "provider-key"
        # Only agent/brain variables are read from .env.
        assert settings.satire_transformer_model == ""
        assert os.environ.get("FND_SATIRE_TRANSFORMER_MODEL") is None
    finally:
        for key, value in saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def test_load_probe_rejects_a_sha256_mismatch(tmp_path):
    items = tmp_path / "items.jsonl"
    items.write_text('{"id": "x"}\n', encoding="utf-8")
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"sha256": "0" * 64}), encoding="utf-8")
    with pytest.raises(ValueError, match="sha256 mismatch"):
        runner.load_probe(items, manifest)

    digest = hashlib.sha256(items.read_bytes()).hexdigest()
    manifest.write_text(json.dumps({"sha256": digest}), encoding="utf-8")
    rows, loaded, actual = runner.load_probe(items, manifest)
    assert rows == [{"id": "x"}]
    assert loaded["sha256"] == digest
    assert actual == digest


def test_run_detector_reuses_existing_rows_and_reports_progress(monkeypatch):
    calls: list[str] = []

    class FakeVerdict:
        def __init__(self, text: str):
            self.text = text

        def to_dict(self) -> dict:
            return {
                "label": "Fake",
                "confidence": 91.0,
                "reason": "fake reason",
                "method": "Fake model",
                "evidence": [],
                "trail": [{"stage": "transformer", "status": "hit", "detail": "Fake"}],
                "decision": {"route": "news_report"},
            }

    class FakeDetector:
        def analyze(self, text: str):
            calls.append(text)
            return FakeVerdict(text)

    monkeypatch.setattr(
        runner.Detector,
        "from_settings",
        classmethod(lambda cls, _settings: FakeDetector()),
    )
    items = _items()
    existing = {
        "ERR-NEWS-001": {"id": "ERR-NEWS-001", "label": "Real", "latency_ms": 5.0},
    }
    seen: list[tuple[int, int, str]] = []

    def on_prediction(index, total, row):
        seen.append((index, total, row["id"]))

    settings = runner.build_settings(
        argparse.Namespace(
            multilingual_model="",
            satire_model="",
            multilingual_english=False,
            temperature=0.0,
            model="",
            nli_model="",
            multilingual_nli_model="",
            web=False,
            agent=False,
        )
    )
    predictions, versions = runner.run_detector(
        items, settings, existing=existing, on_prediction=on_prediction
    )
    assert [row["id"] for row in predictions] == [row["id"] for row in items]
    assert calls == ["b", "c", "d", "e"]
    assert predictions[0]["label"] == "Real"
    assert predictions[1]["label"] == "Fake"
    # on_prediction is called only for new rows, with the probe-wide indexes.
    assert [(index, total, item_id) for index, total, item_id in seen] == [
        (1, 5, "ERR-NEWS-002"),
        (2, 5, "ERR-OP-001"),
        (3, 5, "ERR-SAT-001"),
        (4, 5, "ERR-SAT-002"),
    ]
    assert versions["web_check"] is False
    assert versions["agent_enabled"] is False
    assert versions["agent"] is None


def test_render_report_reports_agent_configuration_and_subset():
    items = _items()
    predictions = _predictions(["Fake", "Real", "Real", "Satire", "Satire"])
    result = runner.compute_metrics(items, predictions)
    result["run_meta"] = {
        "web": True,
        "agent": {
            "provider": "custom",
            "model": "deepseek-test",
            "max_turns": 3,
        },
        "finished_at": "2027-01-02T00:00:00Z",
        "subset": True,
        "sample_per_category": 2,
        "sample_seed": 42,
    }
    report = runner.render_report(
        result,
        {"collected_at": "2027-01-02T00:00:00Z", "honest_limits": ["a limit"]},
        name="test-run",
        dataset_sha256="abc",
        items_path=ROOT / "benchmark" / "error_rates" / "items.jsonl",
    )
    assert "live web: on · System 2 agent: on (custom/deepseek-test, max 3 turns)" in report
    assert "seed-42 stratified sample, up to 2 per category" in report
    assert "Fake false-positive rate on news + opinion" in report
    assert "a limit" in report


def test_builder_dedupes_repeated_entries_within_one_feed():
    title = "Council approves the annual budget after debate"
    summary = "The council voted on Tuesday to approve the budget for schools and roads."
    duplicate_feed = (
        '<rss version="2.0"><channel>'
        f"<item><title>{title}</title><description>{summary}</description>"
        "<link>https://example.test/story?utm=1</link></item>"
        f"<item><title>{title}</title><description>{summary}</description>"
        "<link>https://example.test/story?utm=1#top</link></item>"
        "<item><title>Second distinct story headline</title>"
        "<description>A different summary with enough words to pass every length filter.</description>"
        "<link>https://example.test/other</link></item>"
        "</channel></rss>"
    )
    feeds = (
        {
            "name": "test_feed",
            "source_name": "Test Feed",
            "category": "news",
            "url": "https://example.test/feed.xml",
            "quota": 5,
            "license": "test",
        },
    )
    items, manifest = builder.build_items(
        {"test_feed": duplicate_feed}, feeds=feeds, frozen=[]
    )
    assert len(items) == 2
    assert len({row["source_url"] for row in items}) == 2
    assert manifest["counts"]["by_category"]["news"] == 2
    assert manifest["feeds"][0]["eligible_after_filters"] == 2


def test_committed_error_rate_probe_is_frozen_and_well_formed():
    probe_dir = ROOT / "benchmark" / "error_rates"
    items_path = probe_dir / "items.jsonl"
    manifest = json.loads((probe_dir / "manifest.json").read_text(encoding="utf-8"))
    digest = hashlib.sha256(items_path.read_bytes()).hexdigest()
    assert manifest["sha256"] == digest
    assert manifest["not_v1_gate"] is True
    rows = [
        json.loads(line)
        for line in items_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(rows) == manifest["counts"]["total"] == 180
    for category, count in manifest["counts"]["by_category"].items():
        assert sum(1 for row in rows if row["category"] == category) == count
    ids = [row["id"] for row in rows]
    assert len(ids) == len(set(ids))
    for row in rows:
        for field in ("id", "category", "source", "source_url", "license", "title", "text"):
            assert row[field], (row.get("id"), field)
        assert row["category"] in {"news", "opinion", "satire"}
    assert len({row["source_url"] for row in rows}) == len(rows)


def test_committed_error_rate_result_files_match_their_run_metadata():
    results = ROOT / "benchmark" / "error_rates" / "results"
    if not results.is_dir():
        pytest.skip("no committed error-rate results yet")
    for metrics_path in sorted(results.glob("*-metrics.json")):
        stem = metrics_path.name.removesuffix("-metrics.json")
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        predictions_path = results / f"{stem}-predictions.jsonl"
        report_path = results / f"{stem}-report.md"
        assert predictions_path.exists(), stem
        assert report_path.exists(), stem
        rows = [
            json.loads(line)
            for line in predictions_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        assert len(rows) == metrics["n_items"] == metrics["n_predictions"], stem
        assert metrics["schema"] == "fnd.error_rate_probe_result.v1"
        assert metrics["run_meta"]["dataset_sha256"] == metrics["dataset_sha256"]
        assert metrics["run_name"] == stem
        ids = [row["id"] for row in rows]
        assert len(ids) == len(set(ids)), stem
        assert "# Error-rate probe report" in report_path.read_text(encoding="utf-8")
