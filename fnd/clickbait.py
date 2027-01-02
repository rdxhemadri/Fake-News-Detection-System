"""Separate clickbait and sensationalism signal.

This score never changes the Real/Fake verdict. It is a style signal for the
gatekeeper and the UI, like the AI-text check. The default is a fast local
heuristic that needs no model download. You can set ``FND_CLICKBAIT_MODEL`` to
a Hugging Face text-classification model (for example
``ENTUM-AI/distilbert-clickbait-classifier``) when ``transformers`` is
installed. If the model cannot load, the heuristic is used.
"""

from __future__ import annotations

import logging
import re
import threading

from .text_utils import normalize_whitespace

logger = logging.getLogger(__name__)

CLICKBAIT_LABEL = "clickbait"
NOT_CLICKBAIT_LABEL = "not_clickbait"
UNCERTAIN_LABEL = "uncertain"

_PHRASES = (
    "you won't believe",
    "you wont believe",
    "what happened next",
    "this is why",
    "doctors hate",
    "one weird trick",
    "must see",
    "must watch",
    "breaks the internet",
    "went viral",
    "shocking",
    "jaw-dropping",
    "mind-blowing",
    "the truth about",
    "finally revealed",
    "here's why",
    "heres why",
    "number will surprise",
    "will blow your mind",
    "can't stop",
    "cannot stop",
    "top 10",
    "top 5",
)
_PHRASE_RE = re.compile("|".join(re.escape(item) for item in _PHRASES), re.IGNORECASE)
_WORD_RE = re.compile(r"[A-Za-z][A-Za-z'’-]*")
_EXCLAIM_RE = re.compile(r"!")
_QUESTION_END_RE = re.compile(r"\?\s*$")
_NUMBER_RE = re.compile(r"\b\d+\b")

_MODELS: dict[str, object] = {}
_LOCK = threading.Lock()


def _headline(text: str) -> str:
    lines = filter(None, map(normalize_whitespace, (text or "").splitlines()))
    first_line = next(lines, "")
    if not first_line:
        return ""
    if len(first_line) <= 200 and next(lines, ""):
        return first_line
    first = re.split(r"(?<=[.!?])\s+", first_line, maxsplit=1)[0]
    return first[:300]


class HeuristicClickbaitDetector:
    """Fast rule-based estimate of clickbait phrasing."""

    method = "Clickbait heuristic (offline)"

    def analyze(self, text: str) -> dict:
        headline = _headline(text)
        words = _WORD_RE.findall(headline)
        if len(words) < 3:
            return {
                "label": UNCERTAIN_LABEL,
                "score": 0.0,
                "signals": [],
                "method": self.method,
                "reason": "The text is too short for a clickbait check.",
            }

        score = 0.0
        signals: list[str] = []
        matches = _PHRASE_RE.findall(headline)
        if matches:
            unique = list(dict.fromkeys(item.lower() for item in matches))
            score += min(0.6, 0.3 * len(unique))
            signals.append("clickbait phrases: " + ", ".join(unique[:3]))
        if _QUESTION_END_RE.search(headline):
            score += 0.15
            signals.append("question headline")
        exclamations = len(_EXCLAIM_RE.findall(headline))
        if exclamations >= 2:
            score += 0.2
            signals.append("many exclamation marks")
        elif exclamations == 1:
            score += 0.08
        upper = sum(1 for word in words if len(word) >= 3 and word.isupper())
        if words and upper / len(words) >= 0.3:
            score += 0.25
            signals.append("all-caps words")
        numbers = _NUMBER_RE.findall(headline)
        if numbers:
            score += 0.1
            signals.append("number in headline")
        if len(words) <= 10:
            score += 0.05

        score = round(min(1.0, max(0.0, score)), 3)
        if score >= 0.5:
            label = CLICKBAIT_LABEL
            reason = "The headline uses several attention-grabbing style cues."
        elif score <= 0.2:
            label = NOT_CLICKBAIT_LABEL
            reason = "The headline has few clickbait style cues."
        else:
            label = UNCERTAIN_LABEL
            reason = "The clickbait cues are mixed or weak."
        return {
            "label": label,
            "score": score,
            "signals": signals,
            "method": self.method,
            "reason": reason,
        }


class TransformerClickbaitDetector:
    """Thin wrapper around a Hugging Face clickbait text classifier."""

    def __init__(self, model_name: str) -> None:
        self.model_name = model_name
        self.method = f"Clickbait classifier ({model_name})"
        self._pipeline = None

    def _load(self):
        if self._pipeline is None:
            with _LOCK:
                pipeline = _MODELS.get(self.model_name)
                if pipeline is None:
                    from transformers import pipeline as factory  # noqa: PLC0415

                    pipeline = factory(
                        "text-classification", model=self.model_name, truncation=True
                    )
                    _MODELS[self.model_name] = pipeline
                self._pipeline = pipeline
        return self._pipeline

    def analyze(self, text: str) -> dict:
        output = self._load()(_headline(text) or normalize_whitespace(text)[:300])
        if isinstance(output, list):
            output = output[0] if output else {}
        label = str(output.get("label", "")).lower()
        score = float(output.get("score", 0.0))
        if any(token in label for token in ("not", "non", "real", "no")):
            probability = 1.0 - score
        else:
            probability = score
        probability = round(min(1.0, max(0.0, probability)), 3)
        if probability >= 0.6:
            clickbait_label = CLICKBAIT_LABEL
        elif probability <= 0.4:
            clickbait_label = NOT_CLICKBAIT_LABEL
        else:
            clickbait_label = UNCERTAIN_LABEL
        return {
            "label": clickbait_label,
            "score": probability,
            "signals": [f"model label: {label}"],
            "method": self.method,
            "reason": "The clickbait classifier scored the headline style.",
        }


class ClickbaitDetector:
    """Use the optional classifier, else the local heuristic."""

    def __init__(self, *, transformer=None, heuristic=None) -> None:
        self.transformer = transformer
        self.heuristic = heuristic or HeuristicClickbaitDetector()

    @classmethod
    def from_settings(cls, settings) -> ClickbaitDetector:
        from .model_assets import configure_hf_offline  # noqa: PLC0415

        configure_hf_offline(bool(getattr(settings, "offline", False)))
        model_name = getattr(settings, "clickbait_model", "") or ""
        transformer = TransformerClickbaitDetector(model_name) if model_name else None
        return cls(transformer=transformer)

    def analyze(self, text: str) -> dict:
        if self.transformer is not None:
            try:
                return self.transformer.analyze(text)
            except Exception as exc:  # noqa: BLE001 - optional model falls back
                logger.info("Clickbait classifier unavailable, using heuristic: %s", exc)
        return self.heuristic.analyze(text)
