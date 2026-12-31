"""Tests for the benchmark calibration report script (no models, no network)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "benchmark" / "calibrate.py"


def _load_module():
    spec = importlib.util.spec_from_file_location("benchmark_calibrate", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


calibrate = _load_module()


def _item(identifier, category, expected, pipeline=None, transformer=None):
    return {
        "id": identifier,
        "category": category,
        "expected": expected,
        "pipeline": pipeline or {"label": None, "confidence": None},
        "transformer": transformer or {"label": None, "confidence": None},
        "legacy": {"label": None, "confidence": None},
        "web": {"label": None, "confidence": None},
    }


def test_ece_and_brier_on_synthetic_overconfident_stage():
    doc = {
        "results": [
            _item(
                "R1",
                "real",
                "Real",
                pipeline={"label": "Real", "confidence": 90.0},
            ),
            _item(
                "H1",
                "hoax",
                "Fake",
                pipeline={"label": "Real", "confidence": 90.0},
            ),
            _item(
                "H2",
                "hoax",
                "Fake",
                pipeline={"label": None, "confidence": None},
            ),
        ]
    }
    report = calibrate.compute_calibration(doc)
    pipeline = report["stages"]["pipeline"]["overall"]
    assert pipeline["answered"] == 2
    assert pipeline["total"] == 3
    assert pipeline["coverage"] == pytest.approx(0.6667, abs=1e-4)
    assert pipeline["accuracy_answered"] == 0.5
    assert pipeline["accuracy_all"] == pytest.approx(0.3333, abs=1e-4)
    # One occupied bin (0.9): |0.9 - 0.5| = 0.4; Brier mean of 0.01 and 0.81 = 0.41.
    assert pipeline["ece"] == pytest.approx(0.4)
    assert pipeline["brier"] == pytest.approx(0.41)


def test_categories_are_reported_separately_and_satire_label_must_match():
    doc = {
        "results": [
            _item(
                "R1",
                "real",
                "Real",
                transformer={"label": "Real", "confidence": 100.0},
            ),
            _item(
                "S1",
                "satire",
                "Satire",
                transformer={"label": "Real", "confidence": 100.0},
            ),
            _item(
                "H1",
                "hoax",
                "Fake",
                transformer={"label": "Fake", "confidence": 80.0},
            ),
        ]
    }
    report = calibrate.compute_calibration(doc)
    transformer = report["stages"]["transformer"]
    assert transformer["overall"]["answered"] == 3
    assert transformer["overall"]["accuracy_answered"] == pytest.approx(2 / 3, abs=1e-4)
    assert transformer["categories"]["real"]["ece"] == 0.0
    assert transformer["categories"]["satire"]["ece"] == 1.0
    assert transformer["categories"]["hoax"]["brier"] == pytest.approx(0.04)


def test_invalid_and_out_of_range_confidence_are_treated_as_unanswered():
    doc = {
        "results": [
            _item(
                "R1",
                "real",
                "Real",
                pipeline={"label": "Real", "confidence": 101.0},
            ),
            _item(
                "R2",
                "real",
                "Real",
                pipeline={"label": "Unclear", "confidence": 50.0},
            ),
            _item(
                "R3",
                "real",
                "Real",
                pipeline={"label": "Real", "confidence": True},
            ),
        ]
    }
    report = calibrate.compute_calibration(doc)
    overall = report["stages"]["pipeline"]["overall"]
    assert overall["answered"] == 0
    assert overall["ece"] is None
    assert overall["accuracy_answered"] is None


def test_reliability_bins_cover_edge_confidence_values():
    doc = {
        "results": [
            _item(
                "R1",
                "real",
                "Real",
                pipeline={"label": "Real", "confidence": 100.0},
            ),
            _item(
                "R2",
                "real",
                "Real",
                pipeline={"label": "Real", "confidence": 0.0},
            ),
        ]
    }
    report = calibrate.compute_calibration(doc)
    bins = report["stages"]["pipeline"]["overall"]["reliability"]
    assert len(bins) == 10
    assert bins[0]["count"] == 1 and bins[0]["accuracy"] == 1.0
    assert bins[0]["mean_confidence"] == 0.0
    assert bins[-1]["count"] == 1 and bins[-1]["accuracy"] == 1.0


def test_render_markdown_states_the_caveat_and_stage_table():
    doc = {
        "generated_at": "2026-12-20 16:59 UTC",
        "results": [
            _item(
                "R1",
                "real",
                "Real",
                pipeline={"label": "Real", "confidence": 80.0},
            )
        ],
    }
    report = calibrate.compute_calibration(doc)
    text = calibrate.render_markdown(report)
    assert "Diagnostic only, not the v1.0 gate" in text
    assert "| Full pipeline | 1 / 1 | 100.0% | 100.0% | 100.0% | 0.200 | 0.040 |" in text
    assert "### RoBERTa" in text
    assert "Known limits" in text


def test_cli_writes_json(tmp_path):
    results = tmp_path / "results.json"
    results.write_text(
        json.dumps(
            {
                "results": [
                    _item(
                        "R1",
                        "real",
                        "Real",
                        pipeline={"label": "Real", "confidence": 75.0},
                    )
                ]
            }
        ),
        encoding="utf-8",
    )
    output = tmp_path / "calibration.json"
    assert calibrate.main(["--results", str(results), "--output", str(output)]) == 0
    payload = json.loads(output.read_text(encoding="utf-8"))
    assert payload["item_count"] == 1
    assert payload["stages"]["pipeline"]["overall"]["brier"] == pytest.approx(0.0625)


def test_repository_results_produce_the_published_report():
    report = calibrate.compute_calibration(
        json.loads((ROOT / "benchmark" / "results.json").read_text(encoding="utf-8"))
    )
    assert report["item_count"] == 50
    pipeline = report["stages"]["pipeline"]["overall"]
    assert pipeline["answered"] == 50
    assert pipeline["ece"] is not None and pipeline["brier"] is not None
    published = (ROOT / "benchmark" / "CALIBRATION.md").read_text(encoding="utf-8")
    assert published.strip() == calibrate.render_markdown(report).strip()
