"""Trained satire / parody classifier (pure Python, no ML package at runtime).

The model is a small TF-IDF unigram+bigram logistic regression trained by
``training/train_satire.py`` on the open CC BY 4.0 News Headlines Dataset for
Sarcasm Detection (The Onion vs HuffPost) plus a small curated Indian-context
set from ``data/satire_train_extra.jsonl``. The trained weights live in
``models/satire_model.json.gz``.

Scoring is implemented here in plain Python so the app can use the trained
model without scikit-learn, torch or a network call. If the model file is
missing or unreadable, callers fall back to the generic heuristic.
"""

from __future__ import annotations

import gzip
import json
import logging
import math
import re
from pathlib import Path

from .resources import resource_root

logger = logging.getLogger(__name__)

DEFAULT_MODEL_PATH = resource_root() / "models" / "satire_model.json.gz"
_TOKEN_RE = re.compile(r"(?u)\b\w\w+\b")
_MAX_CHARS = 800

_CACHE: dict[str, dict | None] = {}


class SatireClassifier:
    """Pure-Python scorer for a trained satire / parody model."""

    def __init__(self, path: str | Path | None = None, *, threshold: float | None = None):
        self.path = Path(path) if path else DEFAULT_MODEL_PATH
        self._threshold_override = threshold
        self.method = "Trained satire classifier (TF-IDF logistic regression)"
        self.error = ""

    def load(self) -> dict | None:
        key = str(self.path)
        if key in _CACHE:
            return _CACHE[key]
        model: dict | None = None
        try:
            with gzip.open(self.path, "rt", encoding="utf-8") as handle:
                data = json.load(handle)
            if (
                isinstance(data, dict)
                and isinstance(data.get("features"), dict)
                and isinstance(data.get("intercept"), (int, float))
            ):
                model = data
            else:
                self.error = "model file has an unexpected format"
        except Exception as exc:  # noqa: BLE001 - optional model must not crash the app
            self.error = "model file is missing or unreadable"
            logger.info("Satire classifier not available (%s): %s", self.path, exc)
        _CACHE[key] = model
        return model

    @property
    def available(self) -> bool:
        return self.load() is not None

    def _features(self, text: str) -> list[str]:
        tokens = _TOKEN_RE.findall((text or "").lower()[: _MAX_CHARS * 2])
        if not tokens:
            return []
        return tokens + [f"{tokens[i]} {tokens[i + 1]}" for i in range(len(tokens) - 1)]

    def probability(self, text: str) -> float | None:
        """Return P(satire) in 0..1, or ``None`` when the model is unavailable."""
        model = self.load()
        if model is None:
            return None
        cleaned = (text or "").strip()
        if not cleaned:
            return 0.0
        features = self._features(cleaned[:_MAX_CHARS])
        if not features:
            return 0.0
        counts: dict[str, int] = {}
        for token in features:
            counts[token] = counts.get(token, 0) + 1

        weighted: list[tuple[float, float]] = []
        for token, count in counts.items():
            entry = model["features"].get(token)
            if not entry:
                continue
            idf = float(entry[0])
            coef = float(entry[1])
            tf = 1.0 + math.log(count)
            weighted.append((tf * idf, coef))
        norm = math.sqrt(sum(value * value for value, _ in weighted))
        if norm == 0.0:
            return 0.0
        score = float(model["intercept"]) + sum(
            (value / norm) * coef for value, coef in weighted
        )
        score = max(-30.0, min(30.0, score))
        return round(1.0 / (1.0 + math.exp(-score)), 4)

    def threshold(self) -> float:
        if self._threshold_override is not None:
            return float(self._threshold_override)
        model = self.load()
        if model is None:
            return 0.5
        return float(model.get("threshold", 0.5))

    def analyze(self, text: str, *, threshold: float | None = None) -> dict:
        """Return a small dict with label, probability and threshold."""
        probability = self.probability(text)
        cut = self.threshold() if threshold is None else float(threshold)
        if probability is None:
            return {
                "label": "unavailable",
                "satire_probability": None,
                "threshold": cut,
                "method": self.method,
                "error": self.error,
            }
        is_satire = probability >= cut
        return {
            "label": "satire" if is_satire else "not_satire",
            "satire_probability": probability,
            "threshold": cut,
            "method": self.method,
        }
