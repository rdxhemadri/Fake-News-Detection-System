from __future__ import annotations

import importlib.util
import json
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


builder = _load_script("build_external_benchmark")
runner = _load_script("run_external_benchmark")


FAKE_STATEMENT = "The fake claim says the moon is made of cheese and taxes are optional today."
REAL_STATEMENT = "The council approved the budget on Monday after a long public debate about schools."


def _fake_source_rows() -> dict[str, list[dict]]:
    return {
        "liar2_test": [
            {"label": "0", "statement": FAKE_STATEMENT},
            {"label": "1", "statement": FAKE_STATEMENT + " Again."},
            {"label": "4", "statement": REAL_STATEMENT},
            {"label": "5", "statement": REAL_STATEMENT + " Today."},
            # borderline ratings are excluded by the label mapping
            {"label": "2", "statement": "A barely true statement that should be left out entirely."},
            {"label": "3", "statement": "A half true statement that should also be left out entirely."},
            # duplicate should be dropped
            {"label": "0", "statement": FAKE_STATEMENT},
            {"label": "0", "statement": "too short"},
        ],
        "pt_fakebr": [
            {
                "label": "fake",
                "text_no_url": "Texto falso " * 40,
            },
            {
                "label": "true",
                "text_no_url": "Texto verdadeiro " * 40,
            },
        ],
        "pt_covid": [
            {"label": "fake", "text_no_url": "Covid falso " * 30},
            {"label": "true", "text_no_url": "Covid verdadeiro " * 30},
        ],
        "xf_test": [
            {"language": "hi", "label": "false", "claim": "दावा एक " * 10},
            {"language": "ta", "label": "true", "claim": "தமிழ் உரிமை " * 10},
            {"language": "ta", "label": "false", "claim": "தமிழ் தவறு " * 10},
            {"language": "ta", "label": "partly true/misleading", "claim": "ignored label"},
            {"language": "es", "label": "false", "claim": "ignored language"},
        ],
        "xf_zeroshot": [
            {"language": "bn", "label": "mostly false", "claim": "বাংলা দাবি " * 10},
        ],
    }


def test_build_items_is_deterministic_and_respects_plan_quotas():
    rows = _fake_source_rows()
    first, notes = builder.build_items(rows, [])
    second, _ = builder.build_items(rows, [])
    assert [(item["id"], item["text"]) for item in first] == [
        (item["id"], item["text"]) for item in second
    ]
    labels = {}
    for item in first:
        labels.setdefault(item["stratum"], []).append(item["label"])
    assert sorted(labels["en_claims"]) == ["Fake", "Fake", "Real", "Real"]
    assert sorted(labels["pt_news"]) == ["Fake", "Fake", "Real", "Real"]
    assert sorted(labels["xf_hi"]) == ["Fake"]
    assert sorted(labels["xf_ta"]) == ["Fake", "Real"]
    assert labels["xf_bn"] == ["Fake"]
    # Deduplicate, drop short rows and drop borderline labels.
    en_texts = [item["text"] for item in first if item["stratum"] == "en_claims"]
    assert len(en_texts) == len(set(en_texts)) == 4
    assert all(len(item["text"]) >= 40 for item in first if item["stratum"] == "en_claims")
    assert not any("barely true" in item["text"] for item in first)
    assert not any("half true" in item["text"] for item in first)
    # Every item records provenance and licensing.
    for item in first:
        assert item["dataset_page"].startswith("https://huggingface.co/datasets/")
        assert item["license"] in {"apache-2.0", "mit"}
        assert item["provenance"]
    notes_by_stratum = {note["stratum"]: note for note in notes}
    assert notes_by_stratum["en_claims"]["selected"] == 4
    assert notes_by_stratum["xf_ta"]["selected"] == 2


def test_build_items_excludes_rows_overlapping_frozen_files():
    rows = _fake_source_rows()
    frozen = [builder.shingles(FAKE_STATEMENT)]
    items, _ = builder.build_items(rows, frozen)
    assert not any(
        item["label"] == "Fake" and item["stratum"] == "en_claims" for item in items
    )
    assert any(
        item["label"] == "Real" and item["stratum"] == "en_claims" for item in items
    )


def test_build_items_uses_statement_claim_and_text_columns():
    rows = _fake_source_rows()
    items, _ = builder.build_items(rows, [])
    pt = [item for item in items if item["language"] == "pt"]
    assert pt and all("text_no_url" not in item for item in pt)
    en = [item for item in items if item["language"] == "en"]
    assert en and all("statement" not in item for item in en)
    assert all(item["speaker"] == "" for item in en)
    xf = [item for item in items if item["language"] in {"hi", "ta", "bn"}]
    assert xf and all("source_file" in item for item in xf)


def test_build_manifest_sha256_matches_jsonl_bytes_and_is_not_gate():
    rows = _fake_source_rows()
    items, notes = builder.build_items(rows, [])
    manifest, sha = builder.build_manifest(items, notes, ["benchmark/heldout.jsonl"])
    payload = builder.dump_jsonl(items)
    assert sha == builder.hashlib.sha256(payload.encode("utf-8")).hexdigest()
    assert manifest["not_v1_gate"] is True
    assert manifest["counts"]["total"] == len(items)
    assert manifest["not_v1_gate_reasons"]
    assert manifest["honest_limits"]
    assert manifest["selection"]["excluded_repository_files"] == ["benchmark/heldout.jsonl"]


def test_read_delimited_uses_tsv_suffix_even_when_text_has_commas(tmp_path):
    path = tmp_path / "sample.tsv"
    path.write_text(
        "label\ttext\n0\tHello, world, with commas\n",
        encoding="utf-8",
    )
    rows = builder.read_delimited(path)
    assert rows == [{"label": "0", "text": "Hello, world, with commas"}]


def test_read_parquet_reports_missing_optional_dependency(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "pandas", None)
    with pytest.raises(RuntimeError, match="pandas"):
        builder.read_parquet(tmp_path / "missing.parquet")


def test_load_external_verifies_manifest_sha(tmp_path):
    items_path = tmp_path / "items.jsonl"
    manifest_path = tmp_path / "manifest.json"
    payload = builder.dump_jsonl(
        [
            {
                "id": "EXT-EN-0001",
                "label": "Fake",
                "stratum": "en_news",
                "language": "en",
                "text": "x" * 30,
            }
        ]
    )
    items_path.write_text(payload, encoding="utf-8")
    manifest_path.write_text(
        json.dumps(
            {
                "sha256": builder.hashlib.sha256(payload.encode()).hexdigest(),
                "counts": {"total": 1},
                "not_v1_gate": True,
            }
        ),
        encoding="utf-8",
    )
    items, manifest, digest = runner.load_external(items_path, manifest_path)
    assert len(items) == 1
    assert manifest["sha256"] == digest
    items_path.write_text(payload.replace("x", "y"), encoding="utf-8")
    with pytest.raises(ValueError, match="sha256"):
        runner.load_external(items_path, manifest_path)


def test_run_detector_joins_title_and_text_and_records_versions():
    from fnd.config import Settings

    class FakeDetector:
        def __init__(self):
            self.calls = []

        def analyze(self, text):
            from types import SimpleNamespace

            self.calls.append(text)
            return SimpleNamespace(
                to_dict=lambda: {
                    "label": "Fake",
                    "confidence": 77.0,
                    "reason": "fake",
                    "method": "Fake model",
                    "evidence": [],
                    "trail": [],
                    "decision": {"language": {"language": "en"}},
                }
            )

    items = [
        {"id": "EXT-EN-0001", "title": "Title", "text": "Body text"},
        {"id": "EXT-EN-0002", "text": "No title"},
    ]
    detector = FakeDetector()
    raw, versions = runner.run_detector(items, Settings(), detector=detector)
    assert detector.calls == ["Title\n\nBody text", "No title"]
    assert raw[0]["label"] == "Fake"
    assert raw[0]["language"] == {"language": "en"}
    assert raw[0]["model_versions"]["fnd_version"]
    assert versions["run_started_at"] == raw[0]["model_versions"]["run_started_at"]


def test_write_outputs_publishes_metrics_and_report(tmp_path):
    items = [
        {
            "id": "EXT-EN-0001",
            "label": "Fake",
            "stratum": "en_news",
            "language": "en",
            "text": "Fake body " * 10,
            "dataset": "test/ds",
        },
        {
            "id": "EXT-HI-0001",
            "label": "Fake",
            "stratum": "xf_hi",
            "language": "hi",
            "text": "दावा " * 10,
            "dataset": "test/ds",
        },
        {
            "id": "EXT-EN-0002",
            "label": "Real",
            "stratum": "en_news",
            "language": "en",
            "text": "Real body " * 10,
            "dataset": "test/ds",
        },
    ]
    manifest = {
        "sha256": "abc123",
        "seed": 42,
        "not_v1_gate": True,
        "not_v1_gate_reasons": ["No satire strata."],
        "honest_limits": ["Source-level labels."],
    }
    predictions = [
        {
            "id": "EXT-EN-0001",
            "label": "Fake",
            "confidence": 80.0,
            "method": "RoBERTa",
            "model_versions": {"fnd_version": "0.3.0"},
        },
        {
            "id": "EXT-HI-0001",
            "label": "Unknown",
            "confidence": 0.0,
            "method": "Abstain",
            "model_versions": {"fnd_version": "0.3.0"},
        },
        {
            "id": "EXT-EN-0002",
            "label": "Real",
            "confidence": 90.0,
            "method": "RoBERTa",
            "model_versions": {"fnd_version": "0.3.0"},
        },
    ]
    summary = runner.write_outputs(
        output_dir=tmp_path,
        name="smoke",
        items=items,
        manifest=manifest,
        predictions=predictions,
        run_meta={"run_name": "smoke"},
    )
    assert summary["n_items"] == 3
    assert summary["n_predictions"] == 3
    assert summary["accuracy"] == pytest.approx(2 / 3, abs=1e-4)
    assert summary["answered_accuracy"] == 1.0
    assert summary["coverage"] == pytest.approx(2 / 3, abs=1e-4)
    assert summary["binary_macro_f1"] == pytest.approx(5 / 6, abs=1e-4)
    assert (tmp_path / "smoke-predictions.jsonl").is_file()
    metrics = json.loads((tmp_path / "smoke-metrics.json").read_text(encoding="utf-8"))
    assert metrics["binary"]["fake_recall"] == 0.5
    assert metrics["binary"]["real_recall"] == 1.0
    assert metrics["subgroups"]["language"]["hi"]["abstention_rate"] == 1.0
    report = (tmp_path / "smoke-report.md").read_text(encoding="utf-8")
    assert "Not the v1.0 release gate" in report
    assert "No satire strata." in report
    assert "Source-level labels." in report
    assert "### Language" in report
    assert "hi | 1 |" in report


def test_runner_defaults_disable_web_and_auxiliary_stages():
    args = runner.build_parser().parse_args([])
    settings = runner.build_runner_settings(args)
    assert settings.enable_web_check is False
    assert settings.offline is False
    assert settings.enable_nli is True
    assert settings.enable_multilingual is True
    assert settings.enable_ai_check is False
    assert settings.enable_legacy is False
    web_settings = runner.build_runner_settings(
        runner.build_parser().parse_args(["--web"])
    )
    assert web_settings.enable_web_check is True


def test_committed_external_benchmark_is_frozen_and_disjoint():
    items_path = ROOT / "benchmark" / "external" / "items.jsonl"
    manifest_path = ROOT / "benchmark" / "external" / "manifest.json"
    if not items_path.is_file() or not manifest_path.is_file():
        pytest.skip("external benchmark has not been built in this checkout")
    items, manifest, digest = runner.load_external(items_path, manifest_path)
    assert manifest["not_v1_gate"] is True
    assert len(items) >= 500
    assert digest == manifest["sha256"]
    frozen, _ = builder.load_forbidden_shingles()
    for item in items:
        assert not builder.overlaps_frozen(item["text"], frozen), item["id"]
    labels = {item["label"] for item in items}
    assert labels == {"Fake", "Real"}
    languages = {item["language"] for item in items}
    assert {"en", "pt", "hi", "ta", "bn"} <= languages
