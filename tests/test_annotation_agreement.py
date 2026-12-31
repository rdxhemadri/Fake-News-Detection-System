"""Tests for the held-out annotation agreement helper (no network, no models)."""

from __future__ import annotations

import csv
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "annotation_agreement.py"


def _load_module():
    spec = importlib.util.spec_from_file_location("annotation_agreement", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


agreement = _load_module()


def test_perfect_agreement_alpha_is_one():
    units = {
        "u1": {"a": "Real", "b": "Real"},
        "u2": {"a": "Fake", "b": "Fake"},
        "u3": {"a": "Satire", "b": "Satire"},
    }
    result = agreement.krippendorff_alpha(units)
    assert result["alpha"] == 1.0
    assert result["items_used"] == 3
    assert result["constant_ratings"] is False


def test_nominal_alpha_matches_hand_computed_example():
    # u1 [Real,Real], u2 [Real,Fake], u3 [Fake,Fake]:
    # coincidence total 6 (1 agreeing unit adds 2), marginals 3/3,
    # Do = 2/6 = 1/3, De = 18/30 = 0.6, alpha = 1 - 5/9 = 4/9.
    units = {
        "u1": {"a": "Real", "b": "Real"},
        "u2": {"a": "Real", "b": "Fake"},
        "u3": {"a": "Fake", "b": "Fake"},
    }
    result = agreement.krippendorff_alpha(units, level="nominal")
    assert result["alpha"] == pytest.approx(4 / 9, abs=1e-4)


def test_ordinal_alpha_uses_the_registered_category_order():
    # u1 [Real,Satire], u2 [Real,Satire], u3 [Real,Fake], u4 [Real,Fake].
    # Do = 17/49, De = 576/2744, alpha = 1 - (17/49)/(576/2744) = -0.6528.
    units = {
        "u1": {"a": "Real", "b": "Satire"},
        "u2": {"a": "Real", "b": "Satire"},
        "u3": {"a": "Real", "b": "Fake"},
        "u4": {"a": "Real", "b": "Fake"},
    }
    result = agreement.krippendorff_alpha(units, level="ordinal")
    assert result["alpha"] == pytest.approx(-0.6528, abs=1e-3)
    assert result["order"] == ["Real", "Satire", "Fake"]


def test_units_with_fewer_than_two_ratings_are_ignored():
    units = {
        "u1": {"a": "Real"},
        "u2": {"a": "Fake", "b": "Fake"},
    }
    result = agreement.krippendorff_alpha(units, level="nominal")
    assert result["items_used"] == 1
    assert result["alpha"] == 1.0
    assert result["constant_ratings"] is True


def test_constant_ratings_are_flagged():
    units = {"u1": {"a": "Real", "b": "Real"}, "u2": {"a": "Real", "b": "Real"}}
    result = agreement.krippendorff_alpha(units, level="ordinal")
    assert result["alpha"] == 1.0
    assert result["constant_ratings"] is True


def test_less_than_two_ratings_raises():
    with pytest.raises(ValueError, match="at least one item"):
        agreement.krippendorff_alpha({"u1": {"a": "Real"}})


def test_pairwise_agreement_and_disagreement_list():
    records = [
        {"item_id": "u1", "annotator": "a", "label": "Real"},
        {"item_id": "u1", "annotator": "b", "label": "Real"},
        {"item_id": "u2", "annotator": "a", "label": "Fake"},
        {"item_id": "u2", "annotator": "b", "label": "Satire"},
        {"item_id": "u3", "annotator": "a", "label": "Real"},
        {"item_id": "u3", "annotator": "b", "label": "Fake"},
        {"item_id": "u3", "annotator": "c", "label": "Fake"},
    ]
    report = agreement.build_report(records)
    # u1: 1/1 agree; u2: 0/1; u3: pairs (a,b) no, (a,c) no, (b,c) yes = 1/3.
    # Pooled across 5 pairs: 2/5.
    assert report["pairwise_agreement"] == pytest.approx(0.4)
    assert report["items_total"] == 3
    assert report["items_multi_rated"] == 3
    assert report["items_single_rated"] == 0
    assert report["annotators"] == {"a": 3, "b": 3, "c": 1}
    assert [row["item_id"] for row in report["disagreements"]] == ["u2", "u3"]
    assert report["disagreements"][1]["ratings"] == {"a": "Real", "b": "Fake", "c": "Fake"}


def test_load_annotations_csv_and_jsonl_and_aliases(tmp_path):
    csv_path = tmp_path / "labels.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["item_id", "annotator", "label"])
        writer.writeheader()
        writer.writerow({"item_id": "u1", "annotator": "a", "label": "real"})
        writer.writerow({"item_id": "u1", "annotator": "b", "label": "HOAX"})
    records = agreement.load_annotations(csv_path)
    assert records[0] == {"item_id": "u1", "annotator": "a", "label": "Real"}
    assert records[1]["label"] == "Fake"

    jsonl_path = tmp_path / "labels.jsonl"
    jsonl_path.write_text(
        json.dumps({"id": "u2", "coder": "x", "expected_label": "Satirical"}) + "\n",
        encoding="utf-8",
    )
    loaded = agreement.load_annotations(jsonl_path)
    assert loaded == [{"item_id": "u2", "annotator": "x", "label": "Satire"}]


def test_load_annotations_rejects_bad_rows_and_duplicates(tmp_path):
    bad = tmp_path / "bad.csv"
    bad.write_text("item_id,annotator,label\nu1,a,Maybe\n", encoding="utf-8")
    with pytest.raises(ValueError, match="unknown label"):
        agreement.load_annotations(bad)

    duplicate = tmp_path / "duplicate.csv"
    duplicate.write_text(
        "item_id,annotator,label\nu1,a,Real\nu1,a,Fake\n", encoding="utf-8"
    )
    with pytest.raises(ValueError, match="more than once"):
        agreement.build_report(agreement.load_annotations(duplicate))


def test_markdown_report_and_cli_threshold(tmp_path, capsys):
    labels = tmp_path / "labels.csv"
    labels.write_text(
        "item_id,annotator,label\n"
        "u1,a,Real\n"
        "u1,b,Fake\n"
        "u2,a,Real\n"
        "u2,b,Fake\n",
        encoding="utf-8",
    )
    output = tmp_path / "agreement.json"
    markdown = tmp_path / "agreement.md"
    code = agreement.main(
        [
            "--input",
            str(labels),
            "--output",
            str(output),
            "--markdown",
            str(markdown),
            "--min-alpha",
            "0.67",
        ]
    )
    assert code == 1
    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["alpha"] < 0.67
    text = markdown.read_text(encoding="utf-8")
    assert "Krippendorff's alpha" in text
    assert "u1" in text and "u2" in text
    assert "below required 0.67" in capsys.readouterr().err


def test_template_has_required_columns():
    template = ROOT / "benchmark" / "annotation" / "TEMPLATE.csv"
    header = template.read_text(encoding="utf-8").splitlines()[0]
    assert header == "item_id,annotator,label"
