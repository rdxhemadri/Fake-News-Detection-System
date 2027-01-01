"""RoBERTa classifier stage.

The model is loaded on first use, not at import time. That keeps start-up fast
and lets the app run without ``torch`` installed (the stage is then skipped
with a clear log line).
"""

from __future__ import annotations

import json
import logging
import math
import threading
from pathlib import Path

from .text_utils import truncate_sentences

logger = logging.getLogger(__name__)


def read_calibration_temperature(
    model_name: str, calibration_path: str | Path | None = None
) -> float | None:
    """Read a fitted temperature-scaling factor for a binary classifier.

    Looks at ``calibration_path`` when given, otherwise at
    ``<model_name>/calibration.json`` for a local model directory. Returns
    ``None`` when no valid calibration file exists, so callers keep the raw
    model score.
    """
    candidate = (
        Path(calibration_path)
        if calibration_path
        else Path(str(model_name)) / "calibration.json"
    )
    try:
        payload = json.loads(candidate.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(payload, dict):
        return None
    value = payload.get("temperature")
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    temperature = float(value)
    if 0.05 <= temperature <= 20.0:
        return temperature
    return None

# Labels published in the model config: {"0": "FAKE", "1": "TRUE"}.
LABEL_MAP: dict[str, str] = {
    "FAKE": "Fake",
    "FALSE": "Fake",
    "MISLEADING": "Fake",
    "LABEL_0": "Fake",
    "TRUE": "Real",
    "REAL": "Real",
    "LABEL_1": "Real",
}


class ModelUnavailable(RuntimeError):
    """Raised when the transformer cannot be loaded or used."""


class TransformerClassifier:
    """Thin wrapper around a Hugging Face text-classification pipeline."""

    def __init__(
        self,
        model_name: str = "hamzab/roberta-fake-news-classification",
        *,
        max_chars: int = 1_500,
        pipeline_factory=None,
        temperature: float | None = None,
        calibration_path: str | Path | None = None,
    ) -> None:
        self.model_name = model_name
        self.max_chars = max_chars
        self._pipeline = None
        self._factory = pipeline_factory
        self._lock = threading.Lock()
        self._load_error: str | None = None
        self._temperature_override = temperature
        self.calibration_path = calibration_path
        self._resolved_temperature: float | None = None

    @property
    def is_loaded(self) -> bool:
        return self._pipeline is not None

    @property
    def load_error(self) -> str | None:
        return self._load_error

    @property
    def temperature(self) -> float:
        """Temperature-scaling factor applied to reported confidence (1.0 = off)."""
        if self._resolved_temperature is None:
            value = self._temperature_override
            if value is None:
                value = read_calibration_temperature(
                    self.model_name, self.calibration_path
                )
            if value is None or float(value) <= 0.0:
                value = 1.0
            self._resolved_temperature = float(value)
        return self._resolved_temperature

    def _calibrate(self, score: float) -> float:
        """Rescale a top-class probability with temperature scaling.

        For a binary classifier the top-class score is the larger softmax
        probability, so its logit is ``log(p / (1 - p))``. Dividing it by the
        fitted temperature changes confidence without changing the predicted
        label, because a positive temperature preserves the sign.
        """
        factor = self.temperature
        if factor == 1.0:
            return score
        probability = min(max(float(score), 1e-6), 1.0 - 1e-6)
        logit = math.log(probability / (1.0 - probability)) / factor
        if logit >= 0:
            return 1.0 / (1.0 + math.exp(-logit))
        exp = math.exp(logit)
        return exp / (1.0 + exp)

    def load(self) -> None:
        """Load the pipeline once. Safe to call from several threads."""
        if self._pipeline is not None:
            return
        with self._lock:
            if self._pipeline is not None:
                return
            factory = self._factory
            if factory is None:
                try:
                    from transformers import pipeline as factory  # noqa: PLC0415
                except Exception as exc:  # noqa: BLE001 - optional dependency
                    self._load_error = f"transformers is not installed: {exc}"
                    raise ModelUnavailable(self._load_error) from exc
            try:
                logger.info("Loading transformer model %s", self.model_name)
                self._pipeline = factory(
                    "text-classification",
                    model=self.model_name,
                    truncation=True,
                    max_length=512,
                )
            except Exception as exc:  # noqa: BLE001 - bad id, no cache, no disk
                self._load_error = f"model {self.model_name} could not be loaded: {exc}"
                raise ModelUnavailable(self._load_error) from exc
            logger.info("Transformer model ready")

    def predict(self, text: str) -> tuple[str, float]:
        """Return ``(verdict, confidence_percent)`` for a piece of text."""
        self.load()
        if self._pipeline is None:  # pragma: no cover - defensive
            raise ModelUnavailable("The model is not loaded.")

        cleaned = truncate_sentences(text, self.max_chars)
        if len(cleaned) < 20:
            raise ModelUnavailable("Not enough text for the model.")

        try:
            output = self._pipeline(cleaned)
        except Exception as exc:  # noqa: BLE001 - inference errors must not crash
            raise ModelUnavailable(f"inference failed: {exc}") from exc

        if isinstance(output, list):
            if not output:
                raise ModelUnavailable("The model returned no label.")
            top = output[0]
        else:  # pragma: no cover - some versions return a dict for single input
            top = output

        raw_label = str(top.get("label", "")).upper()
        score = float(top.get("score", 0.0))
        verdict = LABEL_MAP.get(raw_label)
        if verdict is None:
            raise ModelUnavailable(f"unknown model label {raw_label!r}")

        return verdict, round(self._calibrate(score) * 100.0, 1)
