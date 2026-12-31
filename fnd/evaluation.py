"""Evaluation gate for the v1.0 held-out set.

The current 50-item benchmark is a failure analysis, not a general accuracy
claim. This module implements the pre-registered evaluation gate described in
``docs/EVALUATION_GATE.md``: dataset validation/freezing, per-article and
per-claim metrics, abstention, calibration (ECE, Brier, reliability bins),
bootstrap confidence intervals, subgroup breakdowns, latency/cost summaries and
release pass/fail checks.

Nothing here invents labels or a dataset. Run it only on a frozen, licensed,
independently labelled held-out set.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

PROTOCOL_SCHEMA = "fnd.evaluation_protocol.v1"
MANIFEST_SCHEMA = "fnd.evaluation_manifest.v1"
RESULT_SCHEMA = "fnd.evaluation_result.v1"
DATASET_SCHEMA = "fnd.evaluation_item.v1"

LABELS = ("Real", "Fake", "Satire")
ABSTAIN = "abstain"
ITEM_TYPES = ("real", "hoax", "satire", "satirical_looking_real")
EXPECTED_BY_TYPE = {
    "real": "Real",
    "hoax": "Fake",
    "satire": "Satire",
    "satirical_looking_real": "Real",
}
INDIC_LANGUAGE_CODES = (
    "as",
    "bn",
    "gu",
    "hi",
    "kn",
    "ml",
    "mr",
    "ne",
    "or",
    "pa",
    "si",
    "ta",
    "te",
    "ur",
)
REQUIRED_ITEM_FIELDS = (
    "id",
    "title",
    "text",
    "category",
    "expected_label",
    "language",
    "domain",
    "source_url",
    "license",
    "label_provenance",
    "split",
)
DEFAULT_SUBGROUP_FIELDS = ("category", "language", "domain")


def utc_now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def canonical_dataset_bytes(items: list[dict]) -> bytes:
    """Return deterministic JSONL bytes for a frozen dataset (sorted by id)."""
    lines = [
        canonical_json(item)
        for item in sorted(items, key=lambda row: str(row.get("id", "")))
    ]
    return ("\n".join(lines) + ("\n" if lines else "")).encode("utf-8")


def dataset_sha256(items: list[dict]) -> str:
    return hashlib.sha256(canonical_dataset_bytes(items)).hexdigest()


def load_jsonl(path: str | Path) -> list[dict]:
    rows: list[dict] = []
    with Path(path).open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            text = line.strip()
            if not text:
                continue
            try:
                row = json.loads(text)
            except json.JSONDecodeError as exc:
                raise ValueError(f"line {line_number}: invalid JSON: {exc}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"line {line_number}: expected a JSON object")
            rows.append(row)
    return rows


def dump_jsonl(rows: list[dict]) -> str:
    return "\n".join(canonical_json(row) for row in rows) + ("\n" if rows else "")


def load_protocol(path: str | Path) -> dict:
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError("protocol must be a JSON object")
    return value


def normalize_label(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    lowered = text.lower()
    for label in LABELS:
        if lowered == label.lower():
            return label
    return None


def _confidence(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number) or number < 0 or number > 100:
        return None
    return number


def _normalized_text(text: str) -> str:
    return " ".join(str(text or "").split()).lower()


def load_forbidden_texts(protocol: dict, root: str | Path) -> dict[str, str]:
    """Return normalized text hashes from tuning/benchmark sets that must not leak."""
    root_path = Path(root)
    forbidden: dict[str, str] = {}
    for entry in protocol.get("forbidden_overlap_sets") or []:
        path = root_path / str(entry.get("path", ""))
        if not path.is_file():
            continue
        if path.suffix.lower() == ".jsonl":
            try:
                rows = load_jsonl(path)
            except ValueError:
                continue
            for row in rows:
                text = str(row.get("text") or "")
                if text:
                    digest = hashlib.sha256(_normalized_text(text).encode("utf-8")).hexdigest()
                    forbidden[digest] = f"{entry.get('name', path.name)}:{row.get('id', '')}"
    return forbidden


def _check_item(item: dict) -> list[str]:
    errors: list[str] = []
    item_id = str(item.get("id") or "")
    if not item_id:
        errors.append("item id is required")
    for field in REQUIRED_ITEM_FIELDS:
        if field not in item or item.get(field) in (None, ""):
            errors.append(f"{item_id or 'item'}: missing required field {field!r}")
    category = str(item.get("category") or "")
    if category and category not in ITEM_TYPES:
        errors.append(f"{item_id}: category must be one of {', '.join(ITEM_TYPES)}")
    expected = str(item.get("expected_label") or "")
    if category in EXPECTED_BY_TYPE and expected != EXPECTED_BY_TYPE[category]:
        errors.append(
            f"{item_id}: expected_label for {category} must be "
            f"{EXPECTED_BY_TYPE[category]}"
        )
    if str(item.get("split") or "") != "heldout":
        errors.append(f"{item_id}: split must be 'heldout'")
    if len(str(item.get("text") or "").strip()) < 20:
        errors.append(f"{item_id}: text is too short to evaluate")
    claims = item.get("claims")
    if claims is not None:
        if not isinstance(claims, list):
            errors.append(f"{item_id}: claims must be a list")
        else:
            for index, claim in enumerate(claims):
                if not isinstance(claim, dict):
                    errors.append(f"{item_id}: claim {index} must be an object")
                    continue
                if not claim.get("id") or not claim.get("text"):
                    errors.append(f"{item_id}: claim {index} needs id and text")
                if normalize_label(claim.get("expected_label")) is None:
                    errors.append(
                        f"{item_id}: claim {index} expected_label must be Real/Fake/Satire"
                    )
    return errors


def _quota_errors(items: list[dict], protocol: dict) -> list[str]:
    errors: list[str] = []
    rules = protocol.get("dataset") or {}
    minimum = int(rules.get("min_items", 0) or 0)
    if len(items) < minimum:
        errors.append(f"dataset has {len(items)} items; at least {minimum} are required")

    type_counts = Counter(str(item.get("category") or "") for item in items)
    for category, count in (rules.get("item_types") or {}).items():
        if type_counts.get(category, 0) < int(count):
            errors.append(
                f"item type {category!r} has {type_counts.get(category, 0)}; "
                f"need at least {count}"
            )

    domain_counts = Counter(str(item.get("domain") or "") for item in items)
    for domain, count in (rules.get("domains") or {}).items():
        if domain_counts.get(domain, 0) < int(count):
            errors.append(
                f"domain {domain!r} has {domain_counts.get(domain, 0)}; need at least {count}"
            )
    min_domains = int(rules.get("min_domains", 0) or 0)
    if len([domain for domain, count in domain_counts.items() if count > 0]) < min_domains:
        errors.append(f"dataset has fewer than {min_domains} distinct domains")

    languages = Counter(str(item.get("language") or "") for item in items)
    for language in rules.get("required_languages") or []:
        if languages.get(language, 0) <= 0:
            errors.append(f"required language {language!r} is missing")
    min_languages = int(rules.get("min_languages", 0) or 0)
    if len([lang for lang, count in languages.items() if count > 0]) < min_languages:
        errors.append(f"dataset has fewer than {min_languages} languages")
    indic_codes = set(rules.get("indic_languages") or INDIC_LANGUAGE_CODES)
    indic_count = sum(count for lang, count in languages.items() if lang in indic_codes)
    min_indic = int(rules.get("min_indic_items", 0) or 0)
    if indic_count < min_indic:
        errors.append(
            f"dataset has {indic_count} Indic-language items; need at least {min_indic}"
        )

    min_claims = int(rules.get("min_claim_annotations", 0) or 0)
    claim_count = sum(
        len(item.get("claims") or []) for item in items if isinstance(item.get("claims"), list)
    )
    if claim_count < min_claims:
        errors.append(
            f"dataset has {claim_count} annotated claims; need at least {min_claims}"
        )
    return errors


def validate_dataset(
    items: list[dict],
    protocol: dict,
    *,
    manifest: dict | None = None,
    forbidden_texts: dict[str, str] | None = None,
) -> list[str]:
    """Return every reason the dataset does not satisfy the protocol.

    An empty list means the dataset structure, strata, licensing, provenance
    and (when provided) freeze manifest meet the pre-registered gate.
    """
    errors: list[str] = []
    if not items:
        return ["dataset is empty"]
    seen_ids: set[str] = set()
    seen_texts: dict[str, str] = {}
    for item in items:
        errors.extend(_check_item(item))
        item_id = str(item.get("id") or "")
        if item_id in seen_ids:
            errors.append(f"duplicate item id {item_id!r}")
        seen_ids.add(item_id)
        body_digest = hashlib.sha256(
            _normalized_text(str(item.get("text") or "")).encode("utf-8")
        ).hexdigest()
        if body_digest in seen_texts:
            errors.append(
                f"duplicate text content between {seen_texts[body_digest]!r} and {item_id!r}"
            )
        seen_texts[body_digest] = item_id
        if forbidden_texts and body_digest in forbidden_texts:
            errors.append(
                f"{item_id}: text overlaps frozen tuning/benchmark set "
                f"{forbidden_texts[body_digest]}"
            )
    errors.extend(_quota_errors(items, protocol))

    if manifest is not None:
        rules = protocol.get("dataset") or {}
        for field in (
            "name",
            "frozen_at",
            "frozen_by",
            "dataset_sha256",
            "annotator_agreement",
            "annotation_guidelines",
            "label_provenance",
            "licenses",
        ):
            if manifest.get(field) in (None, "", []):
                errors.append(f"manifest is missing {field!r}")
        if not manifest.get("frozen"):
            errors.append("manifest is not marked frozen")
        agreement = manifest.get("annotator_agreement")
        try:
            agreement_value = float(agreement)
        except (TypeError, ValueError):
            agreement_value = 0.0
        min_agreement = float(rules.get("min_annotator_agreement", 0.0) or 0.0)
        if agreement_value < min_agreement:
            errors.append(
                f"annotator agreement {agreement_value} is below {min_agreement}"
            )
        if manifest.get("dataset_sha256") and manifest.get("dataset_sha256") != dataset_sha256(items):
            errors.append("manifest dataset_sha256 does not match the dataset content")
    return errors


def build_manifest(
    items: list[dict],
    metadata: dict,
    protocol: dict,
) -> dict:
    """Build a freeze manifest from validated dataset items and reviewer metadata."""
    rules = protocol.get("dataset") or {}
    required = (
        "name",
        "frozen_by",
        "annotator_agreement",
        "annotation_guidelines",
        "label_provenance",
    )
    missing = [field for field in required if metadata.get(field) in (None, "", [])]
    if missing:
        raise ValueError(f"freeze metadata is missing: {', '.join(missing)}")
    try:
        agreement = float(metadata["annotator_agreement"])
    except (TypeError, ValueError) as exc:
        raise ValueError("annotator_agreement must be a number") from exc
    min_agreement = float(rules.get("min_annotator_agreement", 0.0) or 0.0)
    if agreement < min_agreement:
        raise ValueError(
            f"annotator_agreement {agreement} is below required {min_agreement}"
        )
    type_counts = Counter(str(item.get("category") or "") for item in items)
    domain_counts = Counter(str(item.get("domain") or "") for item in items)
    language_counts = Counter(str(item.get("language") or "") for item in items)
    license_counts = Counter(str(item.get("license") or "") for item in items)
    claim_count = sum(
        len(item.get("claims") or []) for item in items if isinstance(item.get("claims"), list)
    )
    return {
        "manifest_schema": MANIFEST_SCHEMA,
        "name": str(metadata["name"]),
        "frozen": bool(metadata.get("frozen", True)),
        "frozen_at": str(metadata.get("frozen_at") or utc_now()),
        "frozen_by": str(metadata["frozen_by"]),
        "dataset_sha256": dataset_sha256(items),
        "item_count": len(items),
        "claim_count": claim_count,
        "annotator_agreement": agreement,
        "annotation_guidelines": str(metadata["annotation_guidelines"]),
        "label_provenance": str(metadata["label_provenance"]),
        "licenses": dict(sorted(license_counts.items())),
        "strata": {
            "item_types": dict(sorted(type_counts.items())),
            "domains": dict(sorted(domain_counts.items())),
            "languages": dict(sorted(language_counts.items())),
        },
        "notes": str(metadata.get("notes") or ""),
        "external_evaluators": list(metadata.get("external_evaluators") or []),
    }


# -- metrics ---------------------------------------------------------------


def _answered(label: str | None) -> bool:
    return label in LABELS


def _per_class(rows: list[dict]) -> dict[str, dict]:
    result: dict[str, dict] = {}
    for label in LABELS:
        tp = sum(1 for row in rows if row["expected"] == label and row["predicted"] == label)
        fp = sum(
            1 for row in rows if row["expected"] != label and row["predicted"] == label
        )
        fn = sum(
            1 for row in rows if row["expected"] == label and row["predicted"] != label
        )
        support = tp + fn
        predicted = tp + fp
        precision = tp / predicted if predicted else 0.0
        recall = tp / support if support else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        result[label] = {
            "support": support,
            "predicted": predicted,
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
        }
    return result


def _calibration(rows: list[dict], bins: int = 10) -> dict:
    answered = [
        row
        for row in rows
        if row["answered"] and row.get("confidence") is not None
    ]
    if not answered:
        return {
            "n": 0,
            "ece": None,
            "brier": None,
            "reliability": [],
        }
    histogram = []
    for index in range(bins):
        lower = index / bins
        upper = (index + 1) / bins
        bucket = [
            row
            for row in answered
            if lower <= (row["confidence"] / 100.0) < upper
            or (index == bins - 1 and (row["confidence"] / 100.0) == 1.0)
        ]
        if not bucket:
            histogram.append(
                {
                    "lower": round(lower, 2),
                    "upper": round(upper, 2),
                    "count": 0,
                    "mean_confidence": None,
                    "accuracy": None,
                    "gap": None,
                }
            )
            continue
        mean_conf = sum(row["confidence"] for row in bucket) / len(bucket) / 100.0
        accuracy = sum(1 for row in bucket if row["correct"]) / len(bucket)
        histogram.append(
            {
                "lower": round(lower, 2),
                "upper": round(upper, 2),
                "count": len(bucket),
                "mean_confidence": round(mean_conf, 4),
                "accuracy": round(accuracy, 4),
                "gap": round(abs(mean_conf - accuracy), 4),
            }
        )
    ece = sum(
        (bucket["count"] / len(answered)) * bucket["gap"]
        for bucket in histogram
        if bucket["count"]
    )
    brier = sum(
        ((row["confidence"] / 100.0) - (1.0 if row["correct"] else 0.0)) ** 2
        for row in answered
    ) / len(answered)
    return {
        "n": len(answered),
        "ece": round(ece, 4),
        "brier": round(brier, 4),
        "reliability": histogram,
    }


def calibration_metrics(rows: list[dict], bins: int = 10) -> dict:
    """Public calibration summary for rows with ``answered``, ``confidence`` and ``correct``."""
    return _calibration(rows, bins=bins)


def _bootstrap_ci(
    rows: list[dict],
    metric_fn,
    *,
    iterations: int,
    seed: int,
    alpha: float = 0.05,
) -> list[float] | None:
    if not rows or iterations <= 0:
        return None
    rng = random.Random(seed)
    samples: list[float] = []
    n = len(rows)
    for _ in range(iterations):
        sample = [rows[rng.randrange(n)] for _ in range(n)]
        value = metric_fn(sample)
        if value is not None and math.isfinite(float(value)):
            samples.append(float(value))
    if not samples:
        return None
    samples.sort()
    lower_index = max(0, int((alpha / 2) * len(samples)) - 1)
    upper_index = min(len(samples) - 1, int((1 - alpha / 2) * len(samples)))
    return [round(samples[lower_index], 4), round(samples[upper_index], 4)]


def _wilson(successes: int, total: int, z: float = 1.96) -> list[float] | None:
    if total <= 0:
        return None
    p = successes / total
    denominator = 1 + z * z / total
    center = (p + z * z / (2 * total)) / denominator
    margin = (
        z
        * math.sqrt((p * (1 - p) + z * z / (4 * total)) / total)
        / denominator
    )
    return [round(max(0.0, center - margin), 4), round(min(1.0, center + margin), 4)]


def _core_metrics(
    rows: list[dict],
    *,
    iterations: int = 0,
    seed: int = 42,
    alpha: float = 0.05,
    confidence_bins: int = 10,
) -> dict:
    total = len(rows)
    answered_rows = [row for row in rows if row["answered"]]
    correct = sum(1 for row in rows if row["correct"])
    answered_correct = sum(1 for row in answered_rows if row["correct"])
    per_class = _per_class(rows)
    macro_f1 = sum(item["f1"] for item in per_class.values()) / len(LABELS)
    weighted_f1 = sum(
        item["f1"] * item["support"] for item in per_class.values()
    ) / max(1, sum(item["support"] for item in per_class.values()))
    accuracy = correct / total if total else 0.0
    coverage = len(answered_rows) / total if total else 0.0
    abstention_rate = 1.0 - coverage
    answered_accuracy = answered_correct / len(answered_rows) if answered_rows else 0.0
    confusion: dict[str, dict[str, int]] = {}
    for expected in (*LABELS, ABSTAIN):
        counts = Counter(
            row["predicted"] if row["predicted"] in LABELS else ABSTAIN
            for row in rows
            if row["expected"] == expected
        )
        confusion[expected] = {
            label: counts.get(label, 0) for label in (*LABELS, ABSTAIN)
        }
    calibration = _calibration(rows, bins=confidence_bins)

    def accuracy_value(subset: list[dict]) -> float:
        return sum(1 for row in subset if row["correct"]) / len(subset)

    def macro_f1_value(subset: list[dict]) -> float:
        classes = _per_class(subset)
        return sum(item["f1"] for item in classes.values()) / len(LABELS)

    def ece_value(subset: list[dict]) -> float | None:
        return _calibration(subset, bins=confidence_bins)["ece"]

    def brier_value(subset: list[dict]) -> float | None:
        return _calibration(subset, bins=confidence_bins)["brier"]

    cis: dict[str, list[float] | None] = {}
    if iterations > 0:
        cis = {
            "accuracy": _bootstrap_ci(
                rows, accuracy_value, iterations=iterations, seed=seed, alpha=alpha
            ),
            "macro_f1": _bootstrap_ci(
                rows, macro_f1_value, iterations=iterations, seed=seed + 1, alpha=alpha
            ),
            "ece": _bootstrap_ci(
                rows, ece_value, iterations=iterations, seed=seed + 2, alpha=alpha
            ),
            "brier": _bootstrap_ci(
                rows, brier_value, iterations=iterations, seed=seed + 3, alpha=alpha
            ),
        }
    wilson = {
        "accuracy": _wilson(correct, total),
        "coverage": _wilson(len(answered_rows), total),
        "abstention_rate": _wilson(total - len(answered_rows), total),
    }
    return {
        "n": total,
        "answered": len(answered_rows),
        "abstentions": total - len(answered_rows),
        "accuracy": round(accuracy, 4),
        "answered_accuracy": round(answered_accuracy, 4),
        "coverage": round(coverage, 4),
        "abstention_rate": round(abstention_rate, 4),
        "macro_f1": round(macro_f1, 4),
        "weighted_f1": round(weighted_f1, 4),
        "per_class": per_class,
        "confusion_matrix": confusion,
        "calibration": calibration,
        "ece": calibration["ece"],
        "brier": calibration["brier"],
        "confidence_intervals": {"bootstrap_95": cis, "wilson_95": wilson},
    }


def _latency_cost_stats(predictions: list[dict]) -> dict:
    def numbers(field: str) -> list[float]:
        values = []
        for row in predictions:
            value = row.get(field)
            if value is None or isinstance(value, bool):
                continue
            try:
                number = float(value)
            except (TypeError, ValueError):
                continue
            if math.isfinite(number) and number >= 0:
                values.append(number)
        return sorted(values)

    def summary(values: list[float]) -> dict:
        if not values:
            return {"count": 0, "mean": None, "p50": None, "p95": None, "max": None, "total": None}
        def percentile(fraction: float) -> float:
            index = min(len(values) - 1, max(0, int(round(fraction * (len(values) - 1)))))
            return round(values[index], 4)

        return {
            "count": len(values),
            "mean": round(sum(values) / len(values), 4),
            "p50": percentile(0.50),
            "p95": percentile(0.95),
            "max": round(values[-1], 4),
            "total": round(sum(values), 4),
        }

    return {
        "latency_ms": summary(numbers("latency_ms")),
        "cost_usd": summary(numbers("cost_usd")),
    }


def _claim_rows(items: list[dict], prediction_map: dict[str, dict]) -> tuple[list[dict], int, int]:
    rows: list[dict] = []
    missing = 0
    total = 0
    for item in items:
        item_id = str(item.get("id") or "")
        item_claims = item.get("claims") or []
        if not isinstance(item_claims, list):
            continue
        prediction = prediction_map.get(item_id) or {}
        predicted_claims = prediction.get("claims") or []
        predicted_by_id: dict[str, dict] = {}
        if isinstance(predicted_claims, list):
            for index, claim in enumerate(predicted_claims):
                if isinstance(claim, dict):
                    key = str(claim.get("id") or index)
                    predicted_by_id[key] = claim
        for index, claim in enumerate(item_claims):
            if not isinstance(claim, dict):
                continue
            total += 1
            claim_id = str(claim.get("id") or index)
            claim_pred = predicted_by_id.get(claim_id)
            if claim_pred is None and index < len(predicted_claims):
                candidate = predicted_claims[index]
                if isinstance(candidate, dict):
                    claim_pred = candidate
            expected = normalize_label(claim.get("expected_label"))
            if expected is None:
                continue
            if claim_pred is None:
                missing += 1
                predicted_label = None
                confidence = None
            else:
                predicted_label = normalize_label(claim_pred.get("label"))
                confidence = _confidence(claim_pred.get("confidence"))
            answered = _answered(predicted_label)
            rows.append(
                {
                    "id": f"{item_id}#{claim_id}",
                    "item_id": item_id,
                    "expected": expected,
                    "predicted": predicted_label if answered else None,
                    "answered": answered,
                    "confidence": confidence,
                    "correct": answered and predicted_label == expected,
                }
            )
    return rows, missing, total


def evaluate_predictions(
    items: list[dict],
    predictions: list[dict],
    protocol: dict | None = None,
    *,
    bootstrap: bool = True,
    created_at: str | None = None,
) -> dict:
    """Compute article/claim metrics, calibration, CIs, subgroups and costs."""
    protocol = protocol or {}
    evaluation_rules = protocol.get("metrics") or {}
    iterations = (
        int(evaluation_rules.get("bootstrap_iterations", 1000) or 1000)
        if bootstrap
        else 0
    )
    seed = int(evaluation_rules.get("bootstrap_seed", 42) or 42)
    alpha = 1.0 - float(evaluation_rules.get("confidence_level", 0.95) or 0.95)
    bins = int(evaluation_rules.get("calibration_bins", 10) or 10)
    subgroup_fields = list(
        evaluation_rules.get("subgroup_fields") or DEFAULT_SUBGROUP_FIELDS
    )

    prediction_map: dict[str, dict] = {}
    extra = 0
    item_ids = {str(item.get("id") or "") for item in items}
    for prediction in predictions:
        if not isinstance(prediction, dict):
            continue
        prediction_id = str(prediction.get("id") or "")
        if prediction_id not in item_ids:
            extra += 1
            continue
        prediction_map[prediction_id] = prediction

    rows: list[dict] = []
    missing_predictions = 0
    for item in items:
        item_id = str(item.get("id") or "")
        expected = normalize_label(item.get("expected_label"))
        prediction = prediction_map.get(item_id)
        if prediction is None:
            missing_predictions += 1
            predicted_label = None
            confidence = None
        else:
            predicted_label = normalize_label(prediction.get("label"))
            confidence = _confidence(prediction.get("confidence"))
        answered = _answered(predicted_label)
        row = {
            "id": item_id,
            "expected": expected,
            "predicted": predicted_label if answered else None,
            "answered": answered,
            "confidence": confidence,
            "correct": answered and predicted_label == expected,
            "category": str(item.get("category") or ""),
            "language": str(item.get("language") or ""),
            "domain": str(item.get("domain") or ""),
            "prediction": prediction or {},
        }
        rows.append(row)

    overall = _core_metrics(
        rows,
        iterations=iterations,
        seed=seed,
        alpha=alpha,
        confidence_bins=bins,
    )
    subgroups: dict[str, dict[str, dict]] = {}
    for field in subgroup_fields:
        groups: dict[str, list[dict]] = defaultdict(list)
        for row in rows:
            groups[str(row.get(field) or "unknown")].append(row)
        subgroups[field] = {
            value: _core_metrics(
                group_rows,
                iterations=iterations,
                seed=seed,
                alpha=alpha,
                confidence_bins=bins,
            )
            for value, group_rows in sorted(groups.items())
        }

    claim_rows, missing_claims, total_claims = _claim_rows(items, prediction_map)
    claim_metrics = None
    if total_claims:
        claim_metrics = _core_metrics(
            claim_rows,
            iterations=iterations,
            seed=seed,
            alpha=alpha,
            confidence_bins=bins,
        )
        claim_metrics["total_annotated_claims"] = total_claims
        claim_metrics["missing_claim_predictions"] = missing_claims

    model_versions = []
    for prediction in prediction_map.values():
        versions = prediction.get("model_versions")
        if versions not in (None, "", {}, []):
            model_versions.append(versions)
    unique_models = sorted({canonical_json(value) for value in model_versions})

    return {
        "schema": RESULT_SCHEMA,
        "created_at": created_at or utc_now(),
        "protocol_version": protocol.get("version"),
        "protocol_id": protocol.get("id"),
        "n_items": len(items),
        "n_predictions": len(prediction_map),
        "missing_predictions": missing_predictions,
        "extra_predictions": extra,
        "metrics": overall,
        "claims": claim_metrics,
        "subgroups": subgroups,
        "latency_cost": _latency_cost_stats(list(prediction_map.values())),
        "model_versions": [json.loads(value) for value in unique_models],
        "confidence_note": (
            "Model confidence values are uncalibrated scores, not probabilities "
            "that a claim is true. ECE and Brier measure calibration on this set only."
        ),
    }


def _lookup_metric(evaluation: dict, path: str) -> float | None:
    value: Any = evaluation
    for part in path.split("."):
        if not isinstance(value, dict) or part not in value:
            return None
        value = value[part]
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    return None


def evaluate_gate(
    protocol: dict,
    items: list[dict],
    predictions: list[dict],
    *,
    manifest: dict | None = None,
    forbidden_texts: dict[str, str] | None = None,
    evaluation: dict | None = None,
) -> dict:
    """Evaluate all pre-registered release-gate checks and return pass/fail detail."""
    errors = validate_dataset(
        items,
        protocol,
        manifest=manifest,
        forbidden_texts=forbidden_texts,
    )
    checks: list[dict] = [
        {
            "name": "dataset_frozen_and_qualified",
            "passed": not errors,
            "detail": "ok" if not errors else "; ".join(errors[:12]),
        }
    ]
    if evaluation is None:
        evaluation = evaluate_predictions(
            items,
            predictions,
            protocol,
            bootstrap=bool((protocol.get("metrics") or {}).get("bootstrap_iterations", 1000)),
        )
    complete = evaluation.get("missing_predictions", 0) == 0 and evaluation.get(
        "n_predictions", 0
    ) >= evaluation.get("n_items", 0)
    checks.append(
        {
            "name": "predictions_complete",
            "passed": complete,
            "detail": (
                f"{evaluation.get('n_predictions', 0)}/{evaluation.get('n_items', 0)} predictions; "
                f"{evaluation.get('missing_predictions', 0)} missing"
            ),
        }
    )
    models = evaluation.get("model_versions") or []
    checks.append(
        {
            "name": "model_versions_reported",
            "passed": bool(models),
            "detail": f"{len(models)} distinct model/provider version record(s)",
        }
    )
    rules = protocol.get("dataset") or {}
    if int(rules.get("min_claim_annotations", 0) or 0) > 0:
        claims = evaluation.get("claims") or {}
        claims_ok = bool(claims) and claims.get("missing_claim_predictions", 1) == 0
        checks.append(
            {
                "name": "claim_level_predictions_complete",
                "passed": claims_ok,
                "detail": (
                    f"{claims.get('total_annotated_claims', 0)} annotated claims; "
                    f"{claims.get('missing_claim_predictions', 0)} missing predictions"
                ),
            }
        )

    # Every live-web evidence item must carry a snapshot ID and hash.
    unsnapshotted = 0
    evidence_total = 0
    for prediction in predictions:
        if not isinstance(prediction, dict):
            continue
        for evidence in prediction.get("evidence") or []:
            if not isinstance(evidence, dict):
                continue
            evidence_total += 1
            if not evidence.get("snapshot_id") or not evidence.get("snapshot_sha256"):
                unsnapshotted += 1
    checks.append(
        {
            "name": "evidence_snapshots_for_web_evidence",
            "passed": unsnapshotted == 0,
            "detail": (
                f"{evidence_total - unsnapshotted}/{evidence_total} evidence items have "
                "snapshot IDs and hashes"
            ),
        }
    )

    thresholds = protocol.get("release_thresholds") or {}
    for metric_path, rule in sorted(thresholds.items()):
        value = _lookup_metric(evaluation, metric_path)
        if value is None:
            value = _lookup_metric(evaluation.get("metrics") or {}, metric_path)
        passed = value is not None
        details = [f"{metric_path}={value}"]
        if value is not None:
            if "min" in rule and value < float(rule["min"]):
                passed = False
            if "max" in rule and value > float(rule["max"]):
                passed = False
            details.append(f"rule={rule}")
        else:
            details.append("metric missing")
        checks.append(
            {
                "name": f"threshold:{metric_path}",
                "passed": passed,
                "detail": "; ".join(details),
            }
        )

    contracts = protocol.get("ui_api_contract") or {}
    if contracts:
        checks.append(
            {
                "name": "ui_api_copy_contract",
                "passed": bool(contracts.get("uncalibrated_score_disclaimer")),
                "detail": str(contracts.get("uncalibrated_score_disclaimer", "missing")),
            }
        )

    passed = all(check["passed"] for check in checks)
    return {
        "pass": passed,
        "checks": checks,
        "blockers": [check["name"] for check in checks if not check["passed"]],
        "caveat": (
            "Passing the gate describes error rates on the frozen held-out set; it "
            "does not make individual verdicts true."
        ),
    }


def render_study_markdown(result: dict, gate: dict | None = None) -> str:
    """Render an evaluation result (and optional gate) as a reviewable report."""
    metrics = result["metrics"]
    lines = [
        "# Evaluation gate report",
        "",
        f"- Created: {result['created_at']}",
        f"- Protocol: {result.get('protocol_id')} ({result.get('protocol_version')})",
        f"- Items: {result['n_items']} · predictions: {result['n_predictions']} · "
        f"missing: {result['missing_predictions']}",
        "",
        "## Article-level metrics",
        "",
        "| Metric | Value | 95% CI (bootstrap) |",
        "| --- | ---: | --- |",
    ]
    bootstrap = metrics["confidence_intervals"]["bootstrap_95"]
    def ci(name: str) -> str:
        value = bootstrap.get(name)
        return f"{value[0]:.3f} – {value[1]:.3f}" if value else "n/a"

    lines.extend(
        [
            f"| Accuracy (abstentions count as misses) | {metrics['accuracy']:.4f} | {ci('accuracy')} |",
            f"| Answered accuracy | {metrics['answered_accuracy']:.4f} | n/a |",
            f"| Abstention rate | {metrics['abstention_rate']:.4f} | "
            f"{_wilson_text(metrics['confidence_intervals']['wilson_95']['abstention_rate'])} |",
            f"| Macro F1 (Real/Fake/Satire) | {metrics['macro_f1']:.4f} | {ci('macro_f1')} |",
            f"| ECE (top-label) | {metrics['ece'] if metrics['ece'] is not None else 'n/a'} | {ci('ece')} |",
            f"| Brier (top-label) | {metrics['brier'] if metrics['brier'] is not None else 'n/a'} | {ci('brier')} |",
            "",
            "## Per-class metrics",
            "",
            "| Class | Support | Precision | Recall | F1 |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
    )
    for label, row in metrics["per_class"].items():
        lines.append(
            f"| {label} | {row['support']} | {row['precision']:.4f} | "
            f"{row['recall']:.4f} | {row['f1']:.4f} |"
        )
    lines.extend(
        [
            "",
            "## Confusion matrix",
            "",
            "| Expected \\ Predicted | Real | Fake | Satire | Abstain |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
    )
    for expected, counts in metrics["confusion_matrix"].items():
        lines.append(
            f"| {expected} | {counts.get('Real', 0)} | {counts.get('Fake', 0)} | "
            f"{counts.get('Satire', 0)} | {counts.get('abstain', 0)} |"
        )
    lines.extend(["", "## Reliability bins", "", "| Bin | Count | Mean confidence | Accuracy | Gap |", "| --- | ---: | ---: | ---: | ---: |"])
    for bucket in metrics["calibration"]["reliability"]:
        lines.append(
            f"| {bucket['lower']:.1f}–{bucket['upper']:.1f} | {bucket['count']} | "
            f"{bucket['mean_confidence'] if bucket['mean_confidence'] is not None else 'n/a'} | "
            f"{bucket['accuracy'] if bucket['accuracy'] is not None else 'n/a'} | "
            f"{bucket['gap'] if bucket['gap'] is not None else 'n/a'} |"
        )
    if result.get("claims"):
        claims = result["claims"]
        lines.extend(
            [
                "",
                "## Claim-level metrics",
                "",
                f"- Annotated claims: {claims['total_annotated_claims']} · missing: "
                f"{claims['missing_claim_predictions']}",
                f"- Accuracy: {claims['accuracy']:.4f} · macro F1: {claims['macro_f1']:.4f} · "
                f"abstention: {claims['abstention_rate']:.4f}",
            ]
        )
    lines.extend(["", "## Subgroups", ""])
    for field, groups in result["subgroups"].items():
        lines.extend(
            [
                f"### {field}",
                "",
                "| Value | N | Accuracy | Abstention | Macro F1 | ECE | Brier |",
                "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for value, row in groups.items():
            lines.append(
                f"| {value} | {row['n']} | {row['accuracy']:.4f} | "
                f"{row['abstention_rate']:.4f} | {row['macro_f1']:.4f} | "
                f"{row['ece'] if row['ece'] is not None else 'n/a'} | "
                f"{row['brier'] if row['brier'] is not None else 'n/a'} |"
            )
        lines.append("")
    latency = result["latency_cost"]["latency_ms"]
    cost = result["latency_cost"]["cost_usd"]
    lines.extend(
        [
            "## Latency and cost",
            "",
            f"- Latency (ms): mean {latency['mean']}, p50 {latency['p50']}, p95 {latency['p95']}, "
            f"total {latency['total']}",
            f"- Cost (USD): mean {cost['mean']}, p50 {cost['p50']}, p95 {cost['p95']}, total {cost['total']}",
            "",
            "## Model and provider versions",
            "",
        ]
    )
    if result.get("model_versions"):
        lines.append("```json")
        lines.append(json.dumps(result["model_versions"], indent=2, ensure_ascii=False))
        lines.append("```")
    else:
        lines.append("- Not reported.")
    if gate is not None:
        lines.extend(["", "## v1.0 release gate", "", f"**Overall: {'PASS' if gate['pass'] else 'BLOCKED'}**", "", "| Check | Result | Detail |", "| --- | --- | --- |"])
        for check in gate["checks"]:
            lines.append(
                f"| {check['name']} | {'pass' if check['passed'] else 'fail'} | "
                f"{str(check['detail']).replace('|', '/')} |"
            )
        lines.extend(["", gate["caveat"]])
    lines.extend(
        [
            "",
            "Model scores are uncalibrated and are not probabilities that a claim is true. "
            "Abstentions are reported rather than hidden.",
            "",
        ]
    )
    return "\n".join(lines)


def _wilson_text(interval: list[float] | None) -> str:
    if not interval:
        return "n/a"
    return f"{interval[0]:.3f} – {interval[1]:.3f}"
