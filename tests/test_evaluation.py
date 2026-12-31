from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from fnd import evaluation

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL_PATH = ROOT / "benchmark" / "evaluation" / "protocol.json"


def _protocol(**overrides):
    protocol = json.loads(PROTOCOL_PATH.read_text(encoding="utf-8"))
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(protocol.get(key), dict):
            protocol[key].update(value)
        else:
            protocol[key] = value
    return protocol


def _item(index: int, **overrides):
    categories = ("real", "hoax", "satire", "satirical_looking_real")
    category = categories[index % len(categories)]
    labels = {
        "real": "Real",
        "hoax": "Fake",
        "satire": "Satire",
        "satirical_looking_real": "Real",
    }
    languages = ("en", "hi", "bn", "ta")
    domains = ("politics", "health", "science", "regional")
    item = {
        "id": f"item-{index:03d}",
        "title": f"Evaluated item {index}",
        "text": (
            f"Evaluated independent held-out article number {index} with enough "
            "text to pass the minimum length rule and be clearly unique."
        ),
        "category": category,
        "expected_label": labels[category],
        "language": languages[index % len(languages)],
        "domain": domains[index % len(domains)],
        "source_url": f"https://source.example/{index}",
        "license": "CC BY 4.0",
        "label_provenance": "two blind annotators; adjudicated 2026-12-30",
        "split": "heldout",
    }
    item.update(overrides)
    return item


def _with_claims(items):
    for item in items:
        item["claims"] = [
            {
                "id": "c1",
                "text": f"Checkable claim for {item['id']}",
                "expected_label": item["expected_label"],
            }
        ]
    return items


def _small_protocol():
    return _protocol(
        dataset={
            "min_items": 8,
            "item_types": {
                "real": 2,
                "hoax": 2,
                "satire": 2,
                "satirical_looking_real": 2,
            },
            "domains": {"politics": 2, "health": 2, "science": 2, "regional": 2},
            "min_domains": 4,
            "required_languages": ["en"],
            "min_languages": 2,
            "min_indic_items": 2,
            "min_claim_annotations": 2,
            "min_annotator_agreement": 0.67,
        },
        metrics={"bootstrap_iterations": 40},
    )


def _manifest(items=None, protocol=None, **metadata):
    protocol = protocol or _small_protocol()
    items = items or [_item(index) for index in range(8)]
    base = {
        "name": "fixture-heldout",
        "frozen_by": "evaluator",
        "annotator_agreement": 0.81,
        "annotation_guidelines": "docs/evaluation-guidelines.md",
        "label_provenance": "two independent blind annotators",
    }
    base.update(metadata)
    return evaluation.build_manifest(items, base, protocol)


def _predictions(items, *, abstain=False, claims=True):
    rows = []
    for index, item in enumerate(items):
        label = "Unknown" if abstain and index == 0 else item["expected_label"]
        confidence = 100.0
        row = {
            "id": item["id"],
            "label": label,
            "confidence": confidence,
            "method": "fixture",
            "evidence": [
                {
                    "url": f"https://evidence.example/{index}",
                    "snapshot_id": f"snap_{index:020x}",
                    "snapshot_sha256": "a" * 64,
                }
            ],
            "latency_ms": 100.0 + index,
            "cost_usd": 0.01,
            "model_versions": {"fnd_version": "fixture", "transformer_model": "fixture"},
        }
        if claims and item.get("claims"):
            row["claims"] = [
                {
                    "id": claim["id"],
                    "label": claim["expected_label"],
                    "confidence": 80.0,
                }
                for claim in item["claims"]
            ]
        rows.append(row)
    return rows


def test_protocol_is_pre_registered_and_committed():
    protocol = json.loads(PROTOCOL_PATH.read_text(encoding="utf-8"))
    assert protocol["schema"] == evaluation.PROTOCOL_SCHEMA
    assert protocol["status"] == "pre_registered_dataset_pending"
    assert protocol["dataset"]["min_items"] >= 500
    assert protocol["release_thresholds"]["per_class.Fake.precision"]["min"] == 0.80
    assert protocol["v1_release_blocker"]["status"].startswith("blocked")
    assert "issues/119" in protocol["v1_release_blocker"]["issue"]
    assert "issues/39" in protocol["v1_release_blocker"]["related_issues"][0]
    forbidden = {entry["path"] for entry in protocol["forbidden_overlap_sets"]}
    assert {
        "benchmark/dataset.jsonl",
        "benchmark/heldout.jsonl",
        "data/satire_train_extra.jsonl",
    } <= forbidden
    schema = json.loads(
        (ROOT / "benchmark" / "evaluation" / "items.schema.json").read_text(encoding="utf-8")
    )
    assert schema["required"] == list(evaluation.REQUIRED_ITEM_FIELDS)
    assert not list((ROOT / "benchmark" / "evaluation" / "frozen").glob("*.jsonl"))


def test_validate_dataset_accepts_qualified_fixture_and_manifest():
    protocol = _small_protocol()
    items = [_item(index, claims=[{"id": "c1", "text": "claim text", "expected_label": "Real"}]) for index in range(8)]
    manifest = _manifest(items, protocol)
    assert evaluation.validate_dataset(items, protocol, manifest=manifest) == []
    assert manifest["dataset_sha256"] == evaluation.dataset_sha256(items)
    assert manifest["item_count"] == 8
    assert manifest["claim_count"] == 8
    assert manifest["strata"]["item_types"]["satire"] == 2


def test_validate_dataset_reports_missing_fields_bad_strata_and_duplicates():
    protocol = _small_protocol()
    items = [_item(index) for index in range(4)]
    items[0].pop("license")
    items[1]["split"] = "train"
    items[2]["category"] = "satire"
    items[2]["expected_label"] = "Real"
    items[3]["text"] = items[0]["text"]
    items[1]["language"] = "en"
    items[2]["language"] = "en"
    items[3]["language"] = "en"
    errors = evaluation.validate_dataset(items, protocol)
    joined = "\n".join(errors)
    assert "missing required field 'license'" in joined
    assert "split must be 'heldout'" in joined
    assert "expected_label for satire must be Satire" in joined
    assert "duplicate text content" in joined
    assert "at least 8" in joined
    assert "annotated claims" in joined
    assert "Indic-language" in joined


def test_validate_dataset_rejects_forbidden_overlap_and_bad_manifest():
    protocol = _small_protocol()
    items = [_item(index) for index in range(8)]
    forbidden = {
        evaluation.hashlib.sha256(
            " ".join(items[0]["text"].split()).lower().encode("utf-8")
        ).hexdigest(): "benchmark-50:1"
    }
    errors = evaluation.validate_dataset(items, protocol, forbidden_texts=forbidden)
    assert any("overlaps frozen tuning/benchmark set" in error for error in errors)

    manifest = _manifest(items, protocol)
    manifest["annotator_agreement"] = 0.2
    manifest["dataset_sha256"] = "0" * 64
    manifest["frozen"] = False
    manifest.pop("license_rule", None)
    errors = evaluation.validate_dataset(items, protocol, manifest=manifest)
    joined = "\n".join(errors)
    assert "annotator agreement 0.2 is below 0.67" in joined
    assert "dataset_sha256 does not match" in joined
    assert "manifest is not marked frozen" in joined


def test_build_manifest_requires_metadata_and_agreement():
    protocol = _small_protocol()
    items = [_item(index) for index in range(8)]
    with pytest.raises(ValueError, match="freeze metadata is missing"):
        evaluation.build_manifest(items, {"name": "x"}, protocol)
    with pytest.raises(ValueError, match="below required"):
        _manifest(items, protocol, annotator_agreement=0.1)


def test_core_metrics_abstention_calibration_ci_and_subgroups():
    protocol = _small_protocol()
    items = [_item(index) for index in range(8)]
    predictions = _predictions(items, abstain=True)
    result = evaluation.evaluate_predictions(items, predictions, protocol)
    metrics = result["metrics"]
    assert metrics["n"] == 8
    assert metrics["abstentions"] == 1
    assert metrics["answered"] == 7
    assert metrics["coverage"] == 0.875
    assert metrics["abstention_rate"] == 0.125
    assert metrics["accuracy"] == 0.875
    assert metrics["answered_accuracy"] == 1.0
    assert metrics["per_class"]["Fake"]["precision"] == 1.0
    assert metrics["confusion_matrix"]["Real"]["abstain"] == 1
    assert metrics["calibration"]["n"] == 7
    assert metrics["ece"] is not None and metrics["brier"] is not None
    assert metrics["confidence_intervals"]["bootstrap_95"]["accuracy"] is not None
    assert metrics["confidence_intervals"]["wilson_95"]["coverage"] is not None
    assert result["subgroups"]["language"]["hi"]["n"] == 2
    assert result["latency_cost"]["latency_ms"]["count"] == 8
    assert result["latency_cost"]["cost_usd"]["total"] == pytest.approx(0.08)
    assert len(result["model_versions"]) == 1
    assert "uncalibrated" in result["confidence_note"]


def test_evaluate_predictions_counts_missing_wrong_and_claim_metrics():
    protocol = _small_protocol()
    items = [_item(index) for index in range(8)]
    for index, item in enumerate(items):
        item["claims"] = [
            {"id": "c1", "text": f"claim {index}", "expected_label": "Fake" if index % 2 else "Real"}
        ]
    predictions = _predictions(items)
    predictions = predictions[:6]
    predictions[0]["label"] = "Fake"
    predictions[0]["claims"][0]["label"] = "Real"
    result = evaluation.evaluate_predictions(items, predictions, protocol)
    assert result["missing_predictions"] == 2
    assert result["metrics"]["per_class"]["Real"]["fp"] + result["metrics"]["per_class"]["Real"]["fn"] >= 1
    claims = result["claims"]
    assert claims["total_annotated_claims"] == 8
    assert claims["missing_claim_predictions"] == 2
    assert claims["accuracy"] < 1.0


def test_evaluate_gate_blocks_until_dataset_manifest_and_predictions_complete(tmp_path: Path):
    protocol = _small_protocol()
    protocol["release_thresholds"]["abstention_rate"] = {"max": 0.10}
    items = _with_claims([_item(index) for index in range(8)])
    manifest = _manifest(items, protocol)
    predictions = _predictions(items, abstain=True)
    for row in predictions:
        row["confidence"] = 0.0 if row["label"] == "Unknown" else 60.0
    gate = evaluation.evaluate_gate(
        protocol, items, predictions, manifest=manifest, forbidden_texts={}
    )
    checks = {check["name"]: check for check in gate["checks"]}
    assert checks["dataset_frozen_and_qualified"]["passed"]
    assert checks["predictions_complete"]["passed"]
    assert checks["model_versions_reported"]["passed"]
    assert checks["evidence_snapshots_for_web_evidence"]["passed"]
    assert gate["pass"] is False
    assert "threshold:abstention_rate" in gate["blockers"]
    assert "threshold:ece" in gate["blockers"]

    predictions[0]["evidence"][0].pop("snapshot_sha256")
    gate = evaluation.evaluate_gate(
        protocol, items, predictions, manifest=manifest, forbidden_texts={}
    )
    checks = {check["name"]: check for check in gate["checks"]}
    assert checks["evidence_snapshots_for_web_evidence"]["passed"] is False

    # Missing predictions block the gate too.
    gate = evaluation.evaluate_gate(
        protocol, items, predictions[:2], manifest=manifest, forbidden_texts={}
    )
    checks = {check["name"]: check for check in gate["checks"]}
    assert checks["predictions_complete"]["passed"] is False


def test_run_evaluation_cli_with_saved_predictions(tmp_path: Path):
    protocol_path = tmp_path / "protocol.json"
    protocol = _small_protocol()
    protocol_path.write_text(json.dumps(protocol), encoding="utf-8")
    items = _with_claims([_item(index) for index in range(8)])
    dataset = tmp_path / "heldout.jsonl"
    dataset.write_text(evaluation.dump_jsonl(items), encoding="utf-8")
    manifest = _manifest(items, protocol)
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    predictions = _predictions(items)
    predictions_path = tmp_path / "predictions.jsonl"
    predictions_path.write_text(evaluation.dump_jsonl(predictions), encoding="utf-8")
    out_dir = tmp_path / "run"
    completed = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "run_evaluation.py"),
            "--dataset",
            str(dataset),
            "--manifest",
            str(manifest_path),
            "--protocol",
            str(protocol_path),
            "--predictions",
            str(predictions_path),
            "--output-dir",
            str(out_dir),
            "--name",
            "fixture",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr + completed.stdout
    summary = json.loads(completed.stdout)
    assert summary["gate_pass"] is True
    assert (out_dir / "predictions-fixture.jsonl").is_file()
    report = (out_dir / "report-fixture.md").read_text(encoding="utf-8")
    assert "# Evaluation gate report" in report
    assert "**Overall: PASS**" in report
    assert "Reliability bins" in report
    result = json.loads((out_dir / "evaluation-fixture.json").read_text(encoding="utf-8"))
    assert result["gate"]["pass"] is True
    assert result["dataset_sha256"] == manifest["dataset_sha256"]


def test_freeze_cli_validates_and_refuses_overwrite(tmp_path: Path):
    protocol_path = tmp_path / "protocol.json"
    protocol = _small_protocol()
    protocol_path.write_text(json.dumps(protocol), encoding="utf-8")
    items = [_item(index) for index in range(8)]
    for item in items:
        item["claims"] = [{"id": "c1", "text": "claim", "expected_label": item["expected_label"]}]
    items_path = tmp_path / "candidate.jsonl"
    items_path.write_text(
        "\n".join(json.dumps(item) for item in items) + "\n", encoding="utf-8"
    )
    meta_path = tmp_path / "meta.json"
    meta_path.write_text(
        json.dumps(
            {
                "name": "fixture-heldout",
                "frozen_by": "evaluator",
                "annotator_agreement": 0.8,
                "annotation_guidelines": "guidelines",
                "label_provenance": "two independent annotators",
            }
        ),
        encoding="utf-8",
    )
    out = tmp_path / "frozen.jsonl"
    manifest_path = tmp_path / "frozen.manifest.json"
    command = [
        sys.executable,
        str(ROOT / "scripts" / "freeze_eval_set.py"),
        "--items",
        str(items_path),
        "--meta",
        str(meta_path),
        "--output",
        str(out),
        "--manifest",
        str(manifest_path),
        "--protocol",
        str(protocol_path),
    ]
    first = subprocess.run(command, capture_output=True, text=True, check=False)
    assert first.returncode == 0, first.stderr + first.stdout
    assert "Frozen 8 items" in first.stdout
    assert manifest_path.is_file()
    assert evaluation.dataset_sha256(evaluation.load_jsonl(out)) == json.loads(
        manifest_path.read_text(encoding="utf-8")
    )["dataset_sha256"]
    second = subprocess.run(command, capture_output=True, text=True, check=False)
    assert second.returncode == 2
    assert "refusing to overwrite" in second.stderr

    # A tuning-set overlap is rejected as well.
    forbidden = next(
        row["text"]
        for row in evaluation.load_jsonl(ROOT / "benchmark" / "dataset.jsonl")
        if len(str(row.get("text") or "")) > 20
    )
    items[0]["text"] = forbidden
    items_path.write_text(
        "\n".join(json.dumps(item) for item in items) + "\n", encoding="utf-8"
    )
    third = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "freeze_eval_set.py"),
            "--items",
            str(items_path),
            "--meta",
            str(meta_path),
            "--output",
            str(tmp_path / "new.jsonl"),
            "--manifest",
            str(tmp_path / "new.manifest.json"),
            "--protocol",
            str(protocol_path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert third.returncode == 1
    assert "overlaps frozen tuning/benchmark set" in third.stdout


def test_render_study_markdown_has_caveat_and_abstention_sections():
    protocol = _small_protocol()
    items = [_item(index) for index in range(8)]
    for item in items:
        item["claims"] = [{"id": "c1", "text": "claim", "expected_label": item["expected_label"]}]
    predictions = _predictions(items, abstain=True)
    result = evaluation.evaluate_predictions(items, predictions, protocol)
    text = evaluation.render_study_markdown(result)
    for expected in (
        "Accuracy (abstentions count as misses)",
        "Abstention rate",
        "Reliability bins",
        "## Claim-level metrics",
        "## Subgroups",
        "## Latency and cost",
        "uncalibrated",
    ):
        assert expected in text


def test_detector_api_and_html_document_uncalibrated_scores_and_abstention():
    from helpers import FakeModel

    from fnd.app import create_app
    from fnd.config import Settings
    from fnd.detector import Detector

    article = (
        "The ministry of health confirmed that the vaccination campaign will start in "
        "April and that two million doses have been ordered."
    )
    settings = Settings(enable_web_check=False, enable_transformer=True, offline=True)
    app = create_app(
        settings,
        detector=Detector(settings, transformer=FakeModel("Real", 88.0)),
    )
    app.config.update(TESTING=True)
    client = app.test_client()
    payload = client.post("/api/predict", json={"text": article}).get_json()
    assert payload["confidence_note"] == (
        "Model scores are uncalibrated and are not probabilities that the claim is true."
    )
    assert payload["abstained"] is False

    short = client.post("/api/predict", json={"text": "too short"})
    assert short.status_code == 422
    assert short.get_json()["abstained"] is True
    page = client.post("/predict", data={"news_text": article}).get_data(as_text=True)
    assert "Model score (uncalibrated)" in page
    assert "not probabilities that the claim is true" in page
    abstaining = create_app(
        settings,
        detector=Detector(settings, transformer=FakeModel("Unknown", 0.0)),
    )
    abstaining.config.update(TESTING=True)
    unknown = abstaining.test_client().post("/predict", data={"news_text": article})
    assert unknown.status_code == 200
    body = unknown.get_data(as_text=True)
    assert "No clear verdict" in body
    assert "Abstained" in body
