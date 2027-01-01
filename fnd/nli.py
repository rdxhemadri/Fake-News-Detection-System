"""Optional local NLI model for evidence stance.

The gatekeeper uses local rules when no NLI model is available. When a local
sequence-classification NLI model is installed, this module scores the evidence
passage as the NLI *premise* and the claim as the *hypothesis*:

    (premise = evidence passage, hypothesis = claim) -> entailment / neutral / contradiction

That is the standard NLI pairing: entailment means the evidence supports the
claim, contradiction means it refutes the claim and neutral means unrelated.
It runs fully offline after the first download and needs no API key.

Default English model: ``cross-encoder/nli-deberta-v3-xsmall`` (Apache-2.0,
about 70M parameters). Multilingual routing uses
``MoritzLaurer/mDeBERTa-v3-base-mnli-xnli`` (MIT). Any local NLI classifier
with standard entailment/neutral/contradiction labels can be set with
``FND_NLI_MODEL`` or ``FND_MULTILINGUAL_NLI_MODEL``.
"""

from __future__ import annotations

import importlib.util
import logging
import threading

logger = logging.getLogger(__name__)

DEFAULT_MODEL = "cross-encoder/nli-deberta-v3-xsmall"
DEFAULT_MULTILINGUAL_MODEL = "MoritzLaurer/mDeBERTa-v3-base-mnli-xnli"


def map_stance_label(label: str) -> str | None:
    """Map an NLI label name to the gatekeeper's stance vocabulary."""
    text = str(label or "").strip().lower().replace("-", "_").replace(" ", "_")
    if text in {"contradiction", "contradicts", "contradict", "refutes", "refute", "refuted", "false", "fake"}:
        return "refutes_debunks"
    if text in {"entailment", "entails", "entail", "supports", "support", "supported", "true", "real"}:
        return "supports"
    if text in {"neutral", "unrelated", "unknown", "not_mentioned", "mentions_only"}:
        return "unrelated"
    # Tolerate decorated labels such as "contradiction (entailment model)".
    if "contradict" in text or "refut" in text:
        return "refutes_debunks"
    if "entail" in text or "support" in text:
        return "supports"
    if "neutral" in text or "unrelated" in text:
        return "unrelated"
    return None


def stance_from_scores(
    labels: list[str] | tuple[str, ...],
    scores: list[float] | tuple[float, ...],
) -> tuple[str, float] | None:
    """Return ``(stance, confidence)`` for the highest-scoring known NLI label."""
    if not labels or not scores or len(labels) != len(scores):
        return None
    pairs = [(float(score), str(label)) for label, score in zip(labels, scores, strict=False)]
    best_score, best_label = max(pairs, key=lambda item: item[0])
    stance = map_stance_label(best_label)
    if stance is None:
        return None
    return stance, max(0.0, min(1.0, best_score))


class LocalNLI:
    """Lazy local NLI stance scorer with a safe fallback on any failure."""

    def __init__(self, model_name: str = DEFAULT_MODEL, *, max_length: int = 512) -> None:
        self.model_name = model_name
        self.name = f"Local NLI ({model_name})"
        self.max_length = max_length
        self._pipeline = None
        self._failed = False
        self._lock = threading.Lock()

    @property
    def available(self) -> bool:
        """Whether the optional runtime is installed and the model has not failed."""
        if self._pipeline is not None:
            return True
        if self._failed:
            return False
        return (
            importlib.util.find_spec("torch") is not None
            and importlib.util.find_spec("transformers") is not None
        )

    @property
    def loaded(self) -> bool:
        return self._pipeline is not None

    def _load(self):
        if self._pipeline is not None:
            return self._pipeline
        if self._failed:
            return None
        with self._lock:
            if self._pipeline is not None:
                return self._pipeline
            try:
                import torch  # noqa: PLC0415 - optional dependency
                from transformers import (  # noqa: PLC0415 - optional dependency
                    AutoModelForSequenceClassification,
                    AutoTokenizer,
                )

                tokenizer = AutoTokenizer.from_pretrained(self.model_name)
                model = AutoModelForSequenceClassification.from_pretrained(self.model_name)
                device = "cuda" if torch.cuda.is_available() else "cpu"
                model.to(device)
                model.eval()
                self._pipeline = (tokenizer, model, torch, device)
            except Exception as exc:  # noqa: BLE001 - missing model or dependency
                logger.info("Local NLI model unavailable: %s", exc)
                self._failed = True
                return None
        return self._pipeline

    def stance(self, claim: str, passage: str) -> tuple[str, float] | None:
        """Return ``(stance, confidence)`` or ``None`` when the model cannot run."""
        cleaned_claim = (claim or "").strip()
        cleaned_passage = (passage or "").strip()
        if not cleaned_claim or not cleaned_passage:
            return None
        if not self.available:
            return None
        loaded = self._load()
        if loaded is None:
            return None
        tokenizer, model, torch, device = loaded
        try:
            encoded = tokenizer(
                cleaned_passage[:2_000],
                cleaned_claim[:500],
                return_tensors="pt",
                truncation=True,
                max_length=self.max_length,
            )
            encoded = {
                key: value.to(device) if hasattr(value, "to") else value
                for key, value in encoded.items()
            }
            with torch.no_grad():
                logits = model(**encoded).logits[0]
            probabilities = torch.softmax(logits, dim=-1).detach().cpu().tolist()
            id2label = {
                int(key): str(value)
                for key, value in (getattr(model.config, "id2label", {}) or {}).items()
            }
            labels = [id2label.get(index, f"LABEL_{index}") for index in range(len(probabilities))]
            return stance_from_scores(labels, probabilities)
        except Exception as exc:  # noqa: BLE001 - never break a check
            logger.info("Local NLI scoring failed: %s", exc)
            return None
