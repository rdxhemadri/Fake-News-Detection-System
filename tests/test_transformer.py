import sys
from unittest.mock import Mock

import pytest

from fnd.transformer import ModelUnavailable, TransformerClassifier

TEXT = "The council published its meeting minutes today."


@pytest.mark.parametrize(
    ("label", "verdict"),
    [
        ("FAKE", "Fake"),
        ("FALSE", "Fake"),
        ("MISLEADING", "Fake"),
        ("LABEL_0", "Fake"),
        ("TRUE", "Real"),
        ("REAL", "Real"),
        ("LABEL_1", "Real"),
    ],
)
def test_predict_maps_labels(label, verdict):
    pipeline = Mock(return_value=[{"label": label.lower(), "score": 0.91234}])
    classifier = TransformerClassifier(pipeline_factory=Mock(return_value=pipeline))

    assert classifier.predict(TEXT) == (verdict, 91.2)
    pipeline.assert_called_once_with(TEXT)


def test_predict_accepts_dict_output():
    pipeline = Mock(return_value={"label": "REAL", "score": 0.87654})
    classifier = TransformerClassifier(pipeline_factory=Mock(return_value=pipeline))

    assert classifier.predict(TEXT) == ("Real", 87.7)


def test_load_reuses_pipeline():
    pipeline = Mock(return_value=[{"label": "TRUE", "score": 0.95}])
    factory = Mock(return_value=pipeline)
    classifier = TransformerClassifier(model_name="test-model", pipeline_factory=factory)

    assert not classifier.is_loaded
    assert classifier.load_error is None

    classifier.load()
    classifier.load()
    classifier.predict(TEXT)
    classifier.predict(TEXT)

    assert classifier.is_loaded
    assert classifier.load_error is None
    factory.assert_called_once_with(
        "text-classification", model="test-model", truncation=True, max_length=512
    )
    assert pipeline.call_count == 2


def test_missing_transformers(monkeypatch):
    monkeypatch.setitem(sys.modules, "transformers", None)
    classifier = TransformerClassifier()

    with pytest.raises(ModelUnavailable, match="transformers is not installed") as exc:
        classifier.load()

    assert classifier.load_error == str(exc.value)
    assert not classifier.is_loaded


def test_factory_failure_records_load_error():
    factory = Mock(side_effect=RuntimeError("test model unavailable"))
    classifier = TransformerClassifier(model_name="test-model", pipeline_factory=factory)

    with pytest.raises(ModelUnavailable, match="model test-model could not be loaded") as exc:
        classifier.load()

    assert "test model unavailable" in str(exc.value)
    assert classifier.load_error == str(exc.value)
    assert not classifier.is_loaded


def test_inference_failure():
    pipeline = Mock(side_effect=RuntimeError("test inference failure"))
    classifier = TransformerClassifier(pipeline_factory=Mock(return_value=pipeline))

    with pytest.raises(ModelUnavailable, match="inference failed: test inference failure"):
        classifier.predict(TEXT)

    assert classifier.is_loaded
    assert classifier.load_error is None


@pytest.mark.parametrize(
    ("output", "message"),
    [
        ([], "The model returned no label"),
        ([{"label": "UNEXPECTED", "score": 0.5}], "unknown model label 'UNEXPECTED'"),
    ],
)
def test_invalid_output(output, message):
    pipeline = Mock(return_value=output)
    classifier = TransformerClassifier(pipeline_factory=Mock(return_value=pipeline))

    with pytest.raises(ModelUnavailable, match=message):
        classifier.predict(TEXT)


def test_short_text_never_reaches_pipeline():
    pipeline = Mock()
    classifier = TransformerClassifier(pipeline_factory=Mock(return_value=pipeline))

    with pytest.raises(ModelUnavailable, match="Not enough text"):
        classifier.predict("Short text.")

    pipeline.assert_not_called()


def test_predict_truncates_before_inference():
    pipeline = Mock(return_value=[{"label": "TRUE", "score": 1.0}])
    classifier = TransformerClassifier(
        max_chars=len(TEXT) + 10, pipeline_factory=Mock(return_value=pipeline)
    )

    assert classifier.predict(TEXT + " Another sentence follows.") == ("Real", 100.0)
    pipeline.assert_called_once_with(TEXT)
