"""Tests for claim-safe satire gating, English routing and temperature scaling."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from helpers import FakeModel

from fnd.config import Settings
from fnd.decision import SystemOneGatekeeper
from fnd.detector import Detector
from fnd.satire import TransformerSatireClassifier, _read_threshold
from fnd.transformer import TransformerClassifier, read_calibration_temperature

ROOT = Path(__file__).resolve().parents[1]
ENGLISH = (
    "The city council approved the new budget on Monday after a long debate. "
    "The plan includes funding for two new schools and a bus route."
)


def _load_script(relative: str):
    path = ROOT / relative
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_read_calibration_temperature_handles_missing_and_invalid_files(tmp_path):
    assert read_calibration_temperature(str(tmp_path)) is None

    bad = tmp_path / "calibration.json"
    bad.write_text("not json", encoding="utf-8")
    assert read_calibration_temperature(str(tmp_path)) is None

    bad.write_text(json.dumps({"temperature": "hot"}), encoding="utf-8")
    assert read_calibration_temperature(str(tmp_path)) is None

    bad.write_text(json.dumps({"temperature": 0.01}), encoding="utf-8")
    assert read_calibration_temperature(str(tmp_path)) is None

    bad.write_text(json.dumps({"temperature": 1.555}), encoding="utf-8")
    assert read_calibration_temperature(str(tmp_path)) == 1.555

    explicit = tmp_path / "custom.json"
    explicit.write_text(json.dumps({"temperature": 2.5}), encoding="utf-8")
    assert read_calibration_temperature("hub/model", explicit) == 2.5


def test_transformer_confidence_is_temperature_scaled_without_changing_label(tmp_path):
    pipeline = lambda text: [{"label": "TRUE", "score": 0.9}]  # noqa: E731
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    (model_dir / "calibration.json").write_text(
        json.dumps({"temperature": 2.0}), encoding="utf-8"
    )
    classifier = TransformerClassifier(
        model_name=str(model_dir),
        pipeline_factory=lambda *args, **kwargs: pipeline,
    )
    assert classifier.temperature == 2.0
    # logit(0.9)=2.1972; /2=1.0986; sigmoid=0.75.
    label, confidence = classifier.predict("The council published its minutes today.")
    assert label == "Real"
    assert confidence == pytest.approx(75.0, abs=0.1)

    low = TransformerClassifier(
        pipeline_factory=lambda *args, **kwargs: lambda text: [
            {"label": "FAKE", "score": 0.1}
        ],
        temperature=2.0,
    )
    label, confidence = low.predict("The council published its minutes today.")
    assert label == "Fake"
    assert confidence == pytest.approx(25.0, abs=0.1)

    unscaled = TransformerClassifier(
        pipeline_factory=lambda *args, **kwargs: pipeline,
        temperature=1.0,
    )
    assert unscaled.predict("The council published its minutes today.") == (
        "Real",
        90.0,
    )


def test_transformer_temperature_override_and_calibration_path(tmp_path):
    calibration = tmp_path / "calibration.json"
    calibration.write_text(json.dumps({"temperature": 1.5}), encoding="utf-8")
    classifier = TransformerClassifier(
        calibration_path=calibration,
        pipeline_factory=lambda *args, **kwargs: None,
    )
    assert classifier.temperature == 1.5

    override = TransformerClassifier(
        calibration_path=calibration,
        temperature=3.0,
        pipeline_factory=lambda *args, **kwargs: None,
    )
    assert override.temperature == 3.0


def test_transformer_satire_threshold_reading(tmp_path):
    assert _read_threshold(str(tmp_path)) is None
    (tmp_path / "satire_metrics.json").write_text(
        json.dumps({"threshold_chosen_on_validation": 0.72}), encoding="utf-8"
    )
    assert _read_threshold(str(tmp_path)) == 0.72
    (tmp_path / "metrics.json").write_text(
        json.dumps({"threshold": 0.64}), encoding="utf-8"
    )
    assert _read_threshold(str(tmp_path)) == 0.64
    invalid = tmp_path / "invalid"
    invalid.mkdir()
    (invalid / "metrics.json").write_text(
        json.dumps({"threshold": 2}), encoding="utf-8"
    )
    assert _read_threshold(str(invalid)) is None


def test_transformer_satire_classifier_uses_scorer_and_threshold(tmp_path):
    (tmp_path / "metrics.json").write_text(
        json.dumps({"threshold": 0.7}), encoding="utf-8"
    )
    classifier = TransformerSatireClassifier(
        str(tmp_path),
        scorer_factory=lambda name: (lambda text: 0.9 if "moon" in text else 0.1, 0),
    )
    assert classifier.threshold() == 0.7
    assert classifier.probability("The moon applied for citizenship.") == 0.9
    assert classifier.analyze("The moon applied for citizenship.")["label"] == "satire"
    assert classifier.analyze("The council approved the budget.")["label"] == "not_satire"
    assert classifier.analyze("")["satire_probability"] == 0.0


def test_transformer_satire_classifier_is_lazy_and_safe_on_errors():
    def broken_factory(_name):
        raise RuntimeError("weights missing")

    classifier = TransformerSatireClassifier("missing-model", scorer_factory=broken_factory)
    assert classifier.probability("The moon applied for citizenship.") is None
    result = classifier.analyze("The moon applied for citizenship.")
    assert result["label"] == "unavailable"
    assert "weights missing" in result["error"]


def test_gatekeeper_prefers_configured_transformer_satire_model():
    settings = Settings(
        enable_satire_classifier=True,
        satire_model_path="ignored.json.gz",
        satire_transformer_model="claim-safe-satire",
    )
    gatekeeper = SystemOneGatekeeper(settings)
    assert isinstance(gatekeeper.satire_classifier, TransformerSatireClassifier)
    assert gatekeeper.satire_classifier.model_name == "claim-safe-satire"


def test_english_can_opt_into_multilingual_verdict_model():
    multilingual = FakeModel("Real", 81.0)
    english = FakeModel("Fake", 90.0)
    detector = Detector(
        Settings(
            enable_decision=False,
            enable_ai_check=False,
            enable_clickbait=False,
            enable_web_check=False,
            enable_multilingual=True,
            multilingual_transformer_english=True,
        ),
        transformer=english,
        web_checker=lambda _text: None,
        multilingual_transformer=multilingual,
    )
    verdict = detector.analyze(ENGLISH)
    assert verdict.label == "Real"
    assert verdict.method == "Multilingual transformer"
    assert verdict.confidence == 81.0
    assert multilingual.calls
    assert english.calls == []
    stages = {step["stage"]: step for step in verdict.trail}
    assert stages["multilingual_model"]["status"] == "hit"


def test_english_keeps_default_model_unless_opted_in():
    multilingual = FakeModel("Real", 81.0)
    english = FakeModel("Fake", 90.0)
    detector = Detector(
        Settings(
            enable_decision=False,
            enable_ai_check=False,
            enable_clickbait=False,
            enable_web_check=False,
            multilingual_transformer_english=False,
        ),
        transformer=english,
        web_checker=lambda _text: None,
        multilingual_transformer=multilingual,
    )
    verdict = detector.analyze(ENGLISH)
    assert verdict.label == "Fake"
    assert english.calls
    assert multilingual.calls == []


def test_english_opt_in_falls_back_when_no_multilingual_model():
    english = FakeModel("Fake", 90.0)
    detector = Detector(
        Settings(
            enable_decision=False,
            enable_ai_check=False,
            enable_clickbait=False,
            enable_web_check=False,
            multilingual_transformer_english=True,
            multilingual_transformer_model="",
        ),
        transformer=english,
        web_checker=lambda _text: None,
    )
    verdict = detector.analyze(ENGLISH)
    assert verdict.label == "Fake"
    assert english.calls


def test_new_env_flags_are_parsed(monkeypatch):
    for key in (
        "FND_SATIRE_TRANSFORMER_MODEL",
        "FND_MULTILINGUAL_TRANSFORMER_ENGLISH",
        "FND_MULTILINGUAL_TRANSFORMER_TEMPERATURE",
    ):
        monkeypatch.delenv(key, raising=False)
    defaults = Settings.from_env()
    assert defaults.satire_transformer_model == ""
    assert defaults.multilingual_transformer_english is False
    assert defaults.multilingual_transformer_temperature == 0.0

    monkeypatch.setenv("FND_SATIRE_TRANSFORMER_MODEL", "local/satire")
    monkeypatch.setenv("FND_MULTILINGUAL_TRANSFORMER_ENGLISH", "true")
    monkeypatch.setenv("FND_MULTILINGUAL_TRANSFORMER_TEMPERATURE", "1.555")
    configured = Settings.from_env()
    assert configured.satire_transformer_model == "local/satire"
    assert configured.multilingual_transformer_english is True
    assert configured.multilingual_transformer_temperature == 1.555


def test_external_runner_accepts_satire_and_calibrated_english_flags():
    runner = _load_script("scripts/run_external_benchmark.py")
    args = runner.build_parser().parse_args(
        [
            "--multilingual-model",
            "local/verdict",
            "--multilingual-english",
            "--satire-model",
            "local/satire",
        ]
    )
    settings = runner.build_runner_settings(args)
    assert settings.multilingual_transformer_model == "local/verdict"
    assert settings.multilingual_transformer_english is True
    assert settings.satire_transformer_model == "local/satire"


def test_satire_training_helpers_select_safe_threshold():
    module = _load_script("training/finetune_satire_transformer.py")
    metrics = module.binary_metrics([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9], 0.5)
    assert metrics["tp"] == 2
    assert metrics["tn"] == 2
    assert metrics["precision"] == 1.0
    assert metrics["recall"] == 1.0
    threshold, validation = module.choose_threshold(
        ([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]),
        ([0, 1], [0.05, 0.95]),
        ([0, 0, 0, 0], [0.1, 0.2, 0.3, 0.4]),
    )
    assert 0.30 <= threshold <= 0.95
    assert validation["headline"]["f1"] == 1.0
    assert validation["claims"]["fp"] == 0


def test_satire_training_claim_loader_filters_language_and_short_text(tmp_path):
    module = _load_script("training/finetune_satire_transformer.py")
    csv_path = tmp_path / "claims.csv"
    csv_path.write_text(
        "text,label,language\n"
        '"The council approved the new budget on Monday, officials said.",0,en\n'
        '"Le conseil a approuve le nouveau budget lundi, ont dit les elus.",1,fr\n'
        "too short,0,en\n",
        encoding="utf-8",
    )
    rows = module.load_claims(csv_path, "en")
    assert rows == ["The council approved the new budget on Monday, officials said."]
    with pytest.raises(FileNotFoundError):
        module.load_claims(tmp_path / "missing.csv", "en")


def test_calibration_helpers_preserve_predictions_and_reduce_nll():
    pytest.importorskip("numpy")
    module = _load_script("training/calibrate_multilingual_verdict.py")
    probs = [0.95, 0.9, 0.85, 0.8, 0.2, 0.15, 0.1, 0.05]
    labels = [1, 1, 1, 0, 0, 0, 0, 1]
    temperature, _ = module.fit_temperature(probs, labels)
    assert temperature > 1.0
    before = module.calibration_metrics(probs, labels)
    margins = module.margins_from_probs(probs)
    calibrated = module.probs_from_margins(margins, temperature)
    after = module.calibration_metrics(calibrated, labels)
    assert after["accuracy"] == before["accuracy"]
    assert after["nll"] <= before["nll"]
    assert after["ece"] <= before["ece"]


def test_calibration_csv_reader_parses_labels(tmp_path):
    module = _load_script("training/calibrate_multilingual_verdict.py")
    path = tmp_path / "val.csv"
    path.write_text(
        "text,label,language\n"
        "First claim text here,Fake,en\n"
        "Second claim text here,0,pt\n"
        "Third ignored row,maybe,en\n",
        encoding="utf-8",
    )
    texts, labels = module.read_validation_csv(path)
    assert texts == ["First claim text here", "Second claim text here"]
    assert labels == [1, 0]
    assert module.parse_label("real") == 0
    assert module.parse_label("1") == 1
    assert module.parse_label("unknown") is None


def test_satire_and_calibration_scripts_compile():
    for relative in (
        "training/finetune_satire_transformer.py",
        "training/calibrate_multilingual_verdict.py",
    ):
        source = (ROOT / relative).read_text(encoding="utf-8")
        compile(source, str(ROOT / relative), "exec")


def test_runner_metadata_records_new_settings():
    runner = _load_script("scripts/run_external_benchmark.py")
    settings = Settings(
        enable_web_check=False,
        enable_ai_check=False,
        enable_ai_transformer=False,
        enable_legacy=False,
        enable_domain_reputation=False,
        enable_external_osint=False,
        enable_agent=False,
        enable_decision=False,
        multilingual_transformer_model="local/verdict",
        multilingual_transformer_english=True,
        satire_transformer_model="local/satire",
    )
    _, versions = runner.run_detector(
        [],
        settings,
        detector=SimpleNamespace(),
    )
    assert versions["multilingual_transformer_model"] == "local/verdict"
    assert versions["multilingual_transformer_english"] is True
    assert versions["satire_transformer_model"] == "local/satire"


def test_satire_transformer_card_manifest_and_external_run_are_documented():
    card = (ROOT / "training" / "models" / "satire-transformer.md").read_text(
        encoding="utf-8"
    )
    for expected in (
        "distilbert/distilbert-base-uncased",
        "Apache-2.0",
        "Claim validation negatives (FPR)",
        "1,521",
        "0.34",
        "FND_SATIRE_TRANSFORMER_MODEL",
        "not the v1.0",
        "Known failures and limitations",
    ):
        assert expected in card, expected

    multilingual = (
        ROOT / "training" / "models" / "multilingual-verdict.md"
    ).read_text(encoding="utf-8")
    for expected in (
        "T = 1.555",
        "FND_MULTILINGUAL_TRANSFORMER_ENGLISH",
        "FND_MULTILINGUAL_TRANSFORMER_TEMPERATURE",
        "2027-01-01-calibrated-claim-safe",
        "not the v1.0",
    ):
        assert expected in multilingual, expected

    manifest = json.loads(
        (ROOT / "models" / "manifest.json").read_text(encoding="utf-8")
    )
    both = {entry["id"]: entry for entry in manifest["components"]}
    for model_id in ("distilbert/distilbert-base-uncased", "fnd-satire-transformer-v0.1"):
        assert model_id in both
        assert both[model_id]["license"] == "Apache-2.0"
        assert both[model_id]["license_verified"] is True
        assert both[model_id]["bundled"] is False

    licenses = (ROOT / "MODEL_LICENSES.md").read_text(encoding="utf-8")
    assert "satire-transformer.md" in licenses
    assert "calibration" in licenses

    for suffix in ("metrics.json", "predictions.jsonl", "report.md"):
        assert (
            ROOT
            / "benchmark"
            / "external"
            / "results"
            / f"2027-01-01-calibrated-claim-safe-{suffix}"
        ).is_file()
    external = (ROOT / "benchmark" / "external" / "README.md").read_text(
        encoding="utf-8"
    )
    assert "2027-01-01-calibrated-claim-safe" in external
    assert "0.8345" in external
