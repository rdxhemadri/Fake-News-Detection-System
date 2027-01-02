"""Separate AI-generated text check.

This stage never changes the Real/Fake verdict. It reports its own label:
``AI-generated``, ``Human-written`` or ``Uncertain``, with a 0..100
``ai_probability``.

Two backends are used:

* a Hugging Face sequence classifier (``Hello-SimpleAI/chatgpt-detector-roberta``)
  when ``torch`` and ``transformers`` are installed;
* a dependency-free stylometric heuristic as the offline fallback.

Both are weak signals. Classifiers and heuristics can be wrong on short text,
edited text and text written by non-native English speakers.
"""

from __future__ import annotations

import logging
import math
import re
import statistics
import threading
from dataclasses import dataclass

from .text_utils import normalize_whitespace, truncate_sentences

logger = logging.getLogger(__name__)

AI_LABEL = "AI-generated"
HUMAN_LABEL = "Human-written"
UNCERTAIN_LABEL = "Uncertain"

AI_THRESHOLD = 70.0
HUMAN_THRESHOLD = 35.0
MIN_HEURISTIC_CHARS = 100
# chatgpt-detector-roberta was trained on long-form answers. On short headlines
# and summaries it flags roughly half of real news as AI-generated, so shorter
# text falls back to the stylometric heuristic instead.
MIN_CLASSIFIER_CHARS = 400

_WORD_RE = re.compile(r"[A-Za-z][A-Za-z'’-]*")
_CONTRACTION_RE = re.compile(
    r"\b\w+(?:'|’)t\b|\b(?:i'm|i've|i'll|i'd|you're|we're|they're|it's|that's|"
    r"there's|what's|let's|he's|she's)\b",
    re.IGNORECASE,
)
_EMOJI_RE = re.compile(
    "[\U0001f300-\U0001faff\u2600-\u27bf]"
)
_LIST_RE = re.compile(r"(?m)^\s*(?:\d+[.)]|[-*•])\s+")

_AI_MARKERS = (
    "furthermore",
    "moreover",
    "in conclusion",
    "additionally",
    "it is important to note",
    "delve",
    "tapestry",
    "landscape",
    "navigate",
    "crucial",
    "overall",
    "ultimately",
    "comprehensive",
    "multifaceted",
    "underscores",
    "underscored",
    "pivotal",
    "leveraging",
    "foster",
    "realm",
    "testament",
    "notably",
    "in today's",
    "ever-evolving",
    "plays a vital role",
    "it is worth noting",
    "key takeaways",
    "in summary",
    "consequently",
    "nevertheless",
    "thereby",
    "enhance",
)
_HUMAN_MARKERS = (
    "lol",
    "haha",
    "omg",
    "pls",
    "plz",
    "btw",
    "idk",
    "tbh",
    "smh",
    "gonna",
    "wanna",
    "kinda",
    "ain't",
    "lmao",
    "wtf",
    "bro",
    "seriously",
)
_FIRST_PERSON = frozenset(
    ["i", "i'm", "i've", "we", "we're", "you", "you're", "my", "our", "your", "me", "us"]
)


@dataclass(frozen=True)
class AIResult:
    """Outcome of the AI-generated text check."""

    label: str  # "AI-generated" | "Human-written" | "Uncertain"
    ai_probability: float  # 0..100, likelihood the text was written by AI
    method: str
    reason: str
    signals: tuple[str, ...] = ()
    ai_span_ratio: float = 0.0  # 0..1 share of sentences flagged as AI-style
    flagged_spans: tuple[dict, ...] = ()
    # Method that produced the span flags. It stays separate from ``method``
    # because the classifier can give the overall label while sentence flags
    # come from the stylometric heuristic (they may disagree).
    span_method: str = ""

    def to_dict(self) -> dict:
        return {
            "label": self.label,
            "ai_probability": self.ai_probability,
            "method": self.method,
            "reason": self.reason,
            "signals": list(self.signals),
            "ai_span_ratio": self.ai_span_ratio,
            "flagged_spans": list(self.flagged_spans),
            "span_method": self.span_method,
        }


def _sigmoid(value: float) -> float:
    return 1.0 / (1.0 + math.exp(-value))


def _compile_markers(markers: tuple[str, ...]) -> dict[str, re.Pattern[str]]:
    return {marker: re.compile(r"\b" + re.escape(marker) + r"\b") for marker in markers}


_AI_PATTERNS = _compile_markers(_AI_MARKERS)
_HUMAN_PATTERNS = _compile_markers(_HUMAN_MARKERS)


def _sentence_ai_probability(sentence: str) -> float:
    """Score one sentence with a small subset of the heuristic signals."""
    words = _WORD_RE.findall(sentence)
    if len(words) < 4:
        return 50.0
    lower = sentence.lower()
    logit = -0.8
    ai_hits = [marker for marker, pattern in _AI_PATTERNS.items() if pattern.search(lower)]
    if ai_hits:
        logit += min(2.2, 0.75 * len(ai_hits))
    human_hits = [marker for marker, pattern in _HUMAN_PATTERNS.items() if pattern.search(lower)]
    if human_hits:
        logit -= min(1.5, 0.6 * len(human_hits))
    if _CONTRACTION_RE.search(sentence):
        logit -= 0.6
    if "!" in sentence or _EMOJI_RE.search(sentence):
        logit -= 0.7
    capitals = sum(1 for word in words if len(word) >= 3 and word.isupper())
    if capitals >= 2:
        logit -= 0.6
    if len(words) >= 24:
        logit += 0.25
    logit = max(-3.0, min(3.0, logit))
    return round(min(97.0, max(3.0, _sigmoid(logit) * 100.0)), 1)


def _iter_sentence_spans(text: str):
    """Yield linear-time ``(start, end)`` spans that end at ``.!?`` runs.

    Equivalent to ``[^.!?]+(?:[.!?]+|$)`` without the regex backtracking cost
    on adversarial text.
    """
    length = len(text)
    index = 0
    while index < length:
        while index < length and text[index] in ".!?":
            index += 1
        if index >= length:
            return
        start = index
        while index < length and text[index] not in ".!?":
            index += 1
        while index < length and text[index] in ".!?":
            index += 1
        yield start, index


def _split_sentences(text: str) -> list[str]:
    """Split on ``.!?`` runs followed by whitespace or end, in linear time."""
    sentences: list[str] = []
    length = len(text)
    start = 0
    index = 0
    while index < length:
        if text[index] not in ".!?":
            index += 1
            continue
        punctuation_end = index + 1
        while punctuation_end < length and text[punctuation_end] in ".!?":
            punctuation_end += 1
        if punctuation_end == length or text[punctuation_end].isspace():
            sentences.append(text[start:index])
            if punctuation_end == length:
                start = length
                break
            while punctuation_end < length and text[punctuation_end].isspace():
                punctuation_end += 1
            start = punctuation_end
            index = punctuation_end
        else:
            index = punctuation_end
    if start < length:
        sentences.append(text[start:])
    return sentences


def _score_spans(text: str) -> tuple[float, tuple[dict, ...]]:
    """Score sliding two-sentence windows and report the flagged spans."""
    spans: list[tuple[int, int, str]] = []
    for span_start, span_end in _iter_sentence_spans(text):
        raw = text[span_start:span_end]
        stripped = raw.strip()
        if len(_WORD_RE.findall(stripped)) < 4 or len(stripped) < 20:
            continue
        leading = len(raw) - len(raw.lstrip())
        start = span_start + leading
        spans.append((start, start + len(stripped), stripped))
    if not spans:
        return 0.0, ()

    probabilities: list[float] = []
    for index in range(len(spans)):
        window = " ".join(item[2] for item in spans[index : index + 2])
        probabilities.append(_sentence_ai_probability(window))

    flagged: list[dict] = []
    for index, (start, end, sentence) in enumerate(spans):
        probability = probabilities[index]
        if probability >= AI_THRESHOLD:
            flagged.append(
                {
                    "text": sentence[:240],
                    "start": start,
                    "end": end,
                    "ai_probability": probability,
                }
            )
    ratio = round(len(flagged) / len(spans), 3)
    return ratio, tuple(flagged[:20])


class HeuristicAIDetector:
    """Dependency-free stylometric estimate of AI-generated text.

    It measures sentence-length uniformity, formulaic phrases, contractions,
    informal punctuation and structure. It is a weak signal, not proof.
    """

    method = "Stylometric heuristic (offline)"

    def __init__(self, min_chars: int = MIN_HEURISTIC_CHARS) -> None:
        self.min_chars = min_chars

    def analyze(self, text: str) -> AIResult:
        cleaned = normalize_whitespace(text)
        words = _WORD_RE.findall(cleaned)
        word_count = len(words)
        if len(cleaned) < self.min_chars or word_count < 20:
            return AIResult(
                label=UNCERTAIN_LABEL,
                ai_probability=50.0,
                method=self.method,
                reason="The text is too short for a reliable AI-text style check.",
                signals=(),
            )

        # Start slightly on the human side: formal news writing must not be
        # called AI-generated from a few weak style signs alone.
        logit = -1.0
        contributions: list[tuple[float, str]] = []
        lower = cleaned.lower()
        raw_lower = (text or "").lower()

        def add(delta: float, message: str) -> None:
            nonlocal logit
            logit += delta
            contributions.append((delta, message))

        # 1. Sentence-length uniformity (low burstiness is common in AI text).
        sentences = [
            part for part in _split_sentences(cleaned) if len(_WORD_RE.findall(part)) >= 3
        ]
        if len(sentences) >= 3:
            lengths = [len(_WORD_RE.findall(part)) for part in sentences]
            mean_length = statistics.mean(lengths)
            variation = statistics.pstdev(lengths) / mean_length if mean_length else 0.0
            if variation < 0.35:
                add(0.8, f"very even sentence lengths (variation {variation:.2f})")
            elif variation > 0.7:
                add(-1.2, f"varied sentence lengths (variation {variation:.2f})")
            if mean_length >= 24:
                add(0.3, "long sentences on average")

        # 2. Formulaic AI-style phrases.
        ai_hits = [marker for marker, pattern in _AI_PATTERNS.items() if pattern.search(lower)]
        if len(ai_hits) >= 2:
            add(min(3.0, 0.7 * len(ai_hits)), "formulaic phrases: " + ", ".join(ai_hits[:4]))
        elif ai_hits:
            add(0.35, "one formulaic phrase: " + ai_hits[0])

        # 3. Informal human markers and contractions.
        human_hits = [marker for marker, pattern in _HUMAN_PATTERNS.items() if pattern.search(lower)]
        if human_hits:
            add(
                -min(1.8, 0.6 * len(human_hits)),
                "informal wording: " + ", ".join(human_hits[:4]),
            )

        contractions = len(_CONTRACTION_RE.findall(cleaned))
        if word_count >= 40 and contractions == 0:
            add(0.25, "no contractions at all")
        elif contractions / word_count * 100 >= 1.0:
            add(-1.0, "frequent contractions")

        # 4. Punctuation and formatting that people use in casual writing.
        exclamations = cleaned.count("!")
        capitals = sum(1 for word in words if len(word) >= 3 and word.isupper())
        if exclamations >= 2 or capitals >= 2 or _EMOJI_RE.search(cleaned):
            add(-1.3, "exclamation marks, all-caps or emoji")

        list_items = len(_LIST_RE.findall(text or ""))
        if list_items >= 2:
            add(0.7, "list-like structure")

        # 5. Personal, conversational voice.
        first_person = sum(1 for word in words if word.lower() in _FIRST_PERSON)
        if first_person / word_count >= 0.02:
            add(-0.7, "personal, conversational voice")

        # 6. Explicit AI self-reference (rare, but strong when present).
        if "as an ai language model" in raw_lower or "as a large language model" in raw_lower:
            add(3.0, "mentions being an AI language model")

        logit = max(-4.0, min(4.0, logit))
        probability = round(min(97.0, max(3.0, _sigmoid(logit) * 100.0)), 1)

        if probability >= AI_THRESHOLD:
            label = AI_LABEL
            reason = "The wording shows several style signs that are common in AI-generated text."
        elif probability <= HUMAN_THRESHOLD:
            label = HUMAN_LABEL
            reason = "The wording shows several signs of informal human writing."
        else:
            label = UNCERTAIN_LABEL
            reason = "The style signals are mixed or weak, so no clear answer is given."

        contributions.sort(key=lambda item: abs(item[0]), reverse=True)
        signals = tuple(message for _, message in contributions[:4])
        span_ratio, flagged_spans = _score_spans(cleaned)
        return AIResult(
            label=label,
            ai_probability=probability,
            method=self.method,
            reason=reason,
            signals=signals,
            ai_span_ratio=span_ratio,
            flagged_spans=flagged_spans,
            span_method=self.method,
        )


class AIUnavailable(RuntimeError):
    """Raised when the AI-text classifier cannot be loaded or used."""


class AITextClassifier:
    """Thin wrapper around a Hugging Face AI-text detection pipeline."""

    LABEL_MAP: dict[str, str] = {
        "HUMAN": HUMAN_LABEL,
        "REAL": HUMAN_LABEL,
        "LABEL_0": HUMAN_LABEL,
        "CHATGPT": AI_LABEL,
        "GPT": AI_LABEL,
        "AI": AI_LABEL,
        "MACHINE": AI_LABEL,
        "FAKE": AI_LABEL,
        "LABEL_1": AI_LABEL,
    }

    def __init__(
        self,
        model_name: str = "Hello-SimpleAI/chatgpt-detector-roberta",
        *,
        max_chars: int = 1_500,
        min_chars: int = MIN_CLASSIFIER_CHARS,
        pipeline_factory=None,
    ) -> None:
        self.model_name = model_name
        self.max_chars = max_chars
        self.min_chars = min_chars
        self._pipeline = None
        self._factory = pipeline_factory
        self._lock = threading.Lock()
        self._load_error: str | None = None

    @property
    def is_loaded(self) -> bool:
        return self._pipeline is not None

    @property
    def load_error(self) -> str | None:
        return self._load_error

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
                    raise AIUnavailable(self._load_error) from exc
            try:
                logger.info("Loading AI-text model %s", self.model_name)
                self._pipeline = factory(
                    "text-classification",
                    model=self.model_name,
                    truncation=True,
                    max_length=512,
                )
            except Exception as exc:  # noqa: BLE001 - bad id, no cache, no disk
                self._load_error = f"model {self.model_name} could not be loaded: {exc}"
                raise AIUnavailable(self._load_error) from exc
            logger.info("AI-text model ready")

    def classify(self, text: str) -> tuple[str, float]:
        """Return ``(label, ai_probability)`` where probability is 0..100."""
        cleaned = truncate_sentences(text, self.max_chars)
        if len(cleaned) < 40:
            raise AIUnavailable("Not enough text for the AI-text model.")
        if len(cleaned) < self.min_chars:
            raise AIUnavailable(
                "Text is too short for the AI-text classifier; using the heuristic."
            )
        self.load()
        if self._pipeline is None:  # pragma: no cover - defensive
            raise AIUnavailable("The AI-text model is not loaded.")

        try:
            output = self._pipeline(cleaned)
        except Exception as exc:  # noqa: BLE001 - inference errors must not crash
            raise AIUnavailable(f"inference failed: {exc}") from exc

        if isinstance(output, list):
            if not output:
                raise AIUnavailable("The model returned no label.")
            top = output[0]
        else:  # pragma: no cover - some versions return a dict for single input
            top = output

        raw_label = str(top.get("label", "")).upper()
        score = float(top.get("score", 0.0))
        label = self.LABEL_MAP.get(raw_label)
        if label is None:
            raise AIUnavailable(f"unknown AI-text model label {raw_label!r}")

        # The pipeline score is confidence in the predicted class. Convert it
        # to one consistent number: likelihood that the text is AI-generated.
        ai_probability = score * 100.0 if label == AI_LABEL else (1.0 - score) * 100.0
        return label, round(ai_probability, 1)


class AIDetector:
    """Prefer the classifier when available, otherwise use the heuristic."""

    def __init__(
        self,
        *,
        transformer: AITextClassifier | None = None,
        heuristic: HeuristicAIDetector | None = None,
    ) -> None:
        self.transformer = transformer
        self.heuristic = heuristic or HeuristicAIDetector()

    @classmethod
    def from_settings(cls, settings) -> AIDetector:
        from .model_assets import configure_hf_offline  # noqa: PLC0415

        configure_hf_offline(bool(getattr(settings, "offline", False)))
        transformer = None
        if settings.enable_ai_transformer:
            transformer = AITextClassifier(
                settings.ai_model, max_chars=settings.max_model_chars
            )
        return cls(transformer=transformer)

    def analyze(self, text: str) -> AIResult:
        if self.transformer is not None:
            try:
                label, probability = self.transformer.classify(text)
            except Exception as exc:  # noqa: BLE001 - fall back to the heuristic
                logger.info("AI-text classifier unavailable, using heuristic: %s", exc)
            else:
                heuristic_result = self.heuristic.analyze(text)
                reason = (
                    "The AI-text classifier judged the wording as likely AI-generated."
                    if label == AI_LABEL
                    else "The AI-text classifier judged the wording as likely human-written."
                )
                return AIResult(
                    label=label,
                    ai_probability=probability,
                    method=f"AI text classifier ({self.transformer.model_name})",
                    reason=reason,
                    signals=heuristic_result.signals[:3],
                    ai_span_ratio=heuristic_result.ai_span_ratio,
                    flagged_spans=heuristic_result.flagged_spans,
                    span_method=heuristic_result.span_method
                    or heuristic_result.method,
                )
        return self.heuristic.analyze(text)
