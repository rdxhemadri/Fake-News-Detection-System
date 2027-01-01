"""Offline tests for label-name inference in training/finetune_encoder.py."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "training" / "finetune_encoder.py"


def _load_script():
    spec = importlib.util.spec_from_file_location("finetune_encoder", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_fake_news_labels_infer_real_fake_names():
    module = _load_script()
    names = module._infer_label_names(["fake", "real", "fake"])
    assert names == ("REAL", "FAKE")
    id2label, label2id = module._label_maps(names)
    assert id2label == {0: "REAL", 1: "FAKE"}
    assert label2id == {"REAL": 0, "FAKE": 1}


def test_ai_and_clickbait_labels_infer_matching_runtime_names():
    module = _load_script()
    assert module._infer_label_names(["ai", "human"]) == ("HUMAN", "AI")
    assert module._infer_label_names(["clickbait", "not_clickbait"]) == (
        "not_clickbait",
        "clickbait",
    )
    assert module._infer_label_names([0, 1]) == ("REAL", "FAKE")


def test_label_names_override_wins_and_is_validated():
    module = _load_script()
    assert module._infer_label_names(["fake", "real"], "Fake,Real") == ("Fake", "Real")
    assert module._infer_label_names(["0", "1"], "REAL,FAKE") == ("REAL", "FAKE")
    with pytest.raises(ValueError, match="exactly two"):
        module._infer_label_names(["fake"], "REAL")
    with pytest.raises(ValueError, match="exactly two"):
        module._infer_label_names(["fake"], "REAL,REAL")
    with pytest.raises(ValueError, match="different"):
        module._label_maps(("FAKE", "FAKE"))
