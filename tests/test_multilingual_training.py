"""Offline tests for the multilingual verdict training scripts."""

from __future__ import annotations

import importlib.util
import json
import py_compile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _load(relative: str):
    path = ROOT / relative
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_multilingual_training_scripts_compile():
    for relative in (
        "training/build_multilingual_verdict_data.py",
        "training/finetune_multilingual_verdict.py",
        "training/calibrate_multilingual_verdict.py",
        "training/finetune_satire_transformer.py",
    ):
        py_compile.compile(str(ROOT / relative), doraise=True)


def test_finetune_script_saves_real_fake_label_names():
    module = _load("training/finetune_multilingual_verdict.py")
    assert module.ID2LABEL == {0: "REAL", 1: "FAKE"}
    assert module.LABEL2ID == {"REAL": 0, "FAKE": 1}
    # fnd/transformer.py maps both names to the verdict labels.
    from fnd.transformer import LABEL_MAP

    assert LABEL_MAP["REAL"] == "Real"
    assert LABEL_MAP["FAKE"] == "Fake"


def test_macro_f1_and_length_chunks():
    module = _load("training/finetune_multilingual_verdict.py")
    assert module._macro_f1([0, 1, 0, 1], [0, 1, 0, 1]) == 1.0
    assert module._macro_f1([0, 1], [1, 0]) == 0.0
    assert module._chunks([0, 1, 2, 3, 4], 2) == [[0, 1], [2, 3], [4]]


def test_overlap_guard_matches_shared_shingles():
    module = _load("training/build_multilingual_verdict_data.py")
    frozen_text = "the ministry said the campaign starts in april and two million doses were ordered"
    frozen = [module.shingles(frozen_text)]
    index = {}
    for i, value in enumerate(frozen):
        for shingle in value:
            index.setdefault(shingle, []).append(i)
    assert module.overlaps_frozen(frozen_text, frozen, index) is True
    assert (
        module.overlaps_frozen(
            "a completely different report about local weather and traffic", frozen, index
        )
        is False
    )


def test_builder_never_reads_frozen_test_splits():
    source = (ROOT / "training" / "build_multilingual_verdict_data.py").read_text(
        encoding="utf-8"
    )
    assert "liar2_test" not in source
    assert "test-00000-of-00001.csv" not in source
    assert "zeroshot-00000-of-00001.csv" not in source
    assert "train-00000-of-00001.csv" in source
    assert "dev-00000-of-00001.csv" in source
    assert "benchmark" in source and "items.jsonl" in source


def test_model_card_and_manifest_document_multilingual_encoder():
    card = (ROOT / "training" / "models" / "multilingual-verdict.md").read_text(
        encoding="utf-8"
    )
    for expected in (
        "google-bert/bert-base-multilingual-cased",
        "Apache-2.0",
        "33,527",
        "4,195",
        "FND_MULTILINGUAL_TRANSFORMER_MODEL",
        "2027-01-01-multilingual-verdict",
        "not the v1.0 release gate",
        "in-distribution",
        "Bengali",
        "Known failures and limitations",
    ):
        assert expected in card, expected

    manifest = json.loads((ROOT / "models" / "manifest.json").read_text(encoding="utf-8"))
    by_id = {entry["id"]: entry for entry in manifest["components"]}
    for dataset_id in (
        "chengxuphd/liar2",
        "ju-resplande/portuguese-fact-checking",
        "utahnlp/x-fact",
    ):
        assert dataset_id in by_id
        assert by_id[dataset_id]["license_verified"] is True
        assert by_id[dataset_id]["commercial_use"] == "allowed"

    licenses = (ROOT / "MODEL_LICENSES.md").read_text(encoding="utf-8")
    for expected in (
        "chengxuphd/liar2",
        "ju-resplande/portuguese-fact-checking",
        "utahnlp/x-fact",
        "multilingual-verdict.md",
    ):
        assert expected in licenses, expected
