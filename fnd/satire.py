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
import threading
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


def _read_threshold(model_name: str) -> float | None:
    """Read the validation-selected threshold next to a local model folder."""
    folder = Path(str(model_name))
    if not folder.is_dir():
        return None
    for name in ("metrics.json", "satire_metrics.json"):
        path = folder / name
        if not path.is_file():
            continue
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        key = "threshold" if "threshold" in payload else "threshold_chosen_on_validation"
        value = payload.get(key)
        if isinstance(value, (int, float)) and 0.0 < float(value) < 1.0:
            return float(value)
    return None


class TransformerSatireClassifier:
    """Optional transformer satire classifier trained with claim hard negatives.

    The compact TF-IDF classifier in :class:`SatireClassifier` was trained on
    satirical and real headlines only and marks a noticeable share of short
    fact-checked claims as satire. This optional model adds claim statements as
    hard negatives and is the recommended satire gate when the ML extras are
    installed (``FND_SATIRE_TRANSFORMER_MODEL``).

    It exposes the same small interface as :class:`SatireClassifier`
    (``probability``, ``threshold``, ``method``) so the gatekeeper can use it
    unchanged. A failed load or inference returns ``None``/no probability and
    never breaks the request.
    """

    def __init__(
        self,
        model_name_or_path: str,
        *,
        threshold: float | None = None,
        max_chars: int = 800,
        scorer_factory=None,
    ) -> None:
        self.model_name = str(model_name_or_path)
        self.max_chars = max_chars
        self._threshold_override = threshold
        self._scorer_factory = scorer_factory
        self._scorer = None
        self._satire_index = 1
        self._lock = threading.Lock()
        self._load_error = ""
        label = Path(self.model_name).name or self.model_name
        self.method = f"Transformer satire classifier ({label})"
        self.error = ""

    def _resolve_satire_index(self, id2label: dict | None, num_labels: int) -> int:
        if isinstance(id2label, dict):
            for key, value in id2label.items():
                name = str(value).strip().lower()
                if "satire" in name and not name.startswith("not"):
                    try:
                        return int(key)
                    except (TypeError, ValueError):
                        continue
        return 1 if num_labels >= 2 else 0

    def _load(self) -> None:
        if self._scorer is not None or self._load_error:
            return
        with self._lock:
            if self._scorer is not None or self._load_error:
                return
            try:
                if self._scorer_factory is not None:
                    self._scorer, index = self._scorer_factory(self.model_name)
                    self._satire_index = int(index)
                else:
                    import torch  # noqa: PLC0415 - optional ML dependency
                    from transformers import (  # noqa: PLC0415
                        AutoModelForSequenceClassification,
                        AutoTokenizer,
                    )

                    tokenizer = AutoTokenizer.from_pretrained(self.model_name)
                    model = AutoModelForSequenceClassification.from_pretrained(
                        self.model_name
                    )
                    device = "cuda" if torch.cuda.is_available() else "cpu"
                    model.to(device).eval()
                    config = getattr(model, "config", None)
                    id2label = getattr(config, "id2label", None)
                    num_labels = int(getattr(config, "num_labels", 2) or 2)
                    self._satire_index = self._resolve_satire_index(
                        id2label, num_labels
                    )

                    def score(text: str) -> float:
                        encoded = tokenizer(
                            [text],
                            truncation=True,
                            max_length=256,
                            return_tensors="pt",
                        ).to(device)
                        with torch.no_grad():
                            logits = model(**encoded).logits.float()
                        probs = torch.softmax(logits, dim=-1)[0]
                        return float(probs[self._satire_index].item())

                    self._scorer = score
            except Exception as exc:  # noqa: BLE001 - optional model must not crash
                self._load_error = f"satire transformer unavailable: {exc}"
                self.error = self._load_error
                logger.info("Transformer satire classifier not available: %s", exc)

    @property
    def available(self) -> bool:
        self._load()
        return self._scorer is not None

    @property
    def load_error(self) -> str:
        self._load()
        return self._load_error

    def probability(self, text: str) -> float | None:
        """Return P(satire) in 0..1, or ``None`` when the model is unavailable."""
        cleaned = " ".join(str(text or "").split())[: self.max_chars]
        if not cleaned:
            return 0.0
        self._load()
        if self._scorer is None:
            return None
        try:
            value = float(self._scorer(cleaned))
        except Exception as exc:  # noqa: BLE001 - never break a request
            self.error = f"satire transformer inference failed: {exc}"
            logger.info(self.error)
            return None
        return round(max(0.0, min(1.0, value)), 4)

    def threshold(self) -> float:
        if self._threshold_override is not None:
            return float(self._threshold_override)
        found = _read_threshold(self.model_name)
        return float(found) if found is not None else 0.5

    def analyze(self, text: str, *, threshold: float | None = None) -> dict:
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
        return {
            "label": "satire" if probability >= cut else "not_satire",
            "satire_probability": probability,
            "threshold": cut,
            "method": self.method,
        }
