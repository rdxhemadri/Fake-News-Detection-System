#!/usr/bin/env python3
"""Fit temperature scaling for the multilingual Real/Fake verdict encoder.

``fnd/transformer.py`` automatically applies a temperature factor stored in
``calibration.json`` next to a local model directory (or passed with
``FND_MULTILINGUAL_TRANSFORMER_TEMPERATURE``). This script fits that factor on
the validation split only: it minimises negative log-likelihood over a grid of
positive temperatures. Temperature scaling preserves the predicted label
(positive temperature keeps the sign of the Real-vs-Fake margin) while making
the reported confidence closer to the observed accuracy.

Example:

    python training/calibrate_multilingual_verdict.py \\
        --model .cache/multilingual-verdict \\
        --val .cache/multilingual-verdict-data/val.csv
"""

from __future__ import annotations

import argparse
import csv
import json
from datetime import UTC, datetime
from pathlib import Path


def parse_label(raw: str) -> int | None:
    value = str(raw or "").strip().lower()
    if value in {"0", "real", "true"}:
        return 0
    if value in {"1", "fake", "false"}:
        return 1
    return None


def read_validation_csv(path: Path) -> tuple[list[str], list[int]]:
    texts: list[str] = []
    labels: list[int] = []
    with path.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            text = " ".join(str(row.get("text") or "").split())
            label = parse_label(str(row.get("label") or ""))
            if text and label is not None:
                texts.append(text)
                labels.append(label)
    return texts, labels


def margins_from_probs(probs):
    """Logit of P(Fake) from a positive-class probability array."""
    import numpy as np  # noqa: PLC0415 - optional training dependency

    clipped = np.clip(np.asarray(probs, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    return np.log(clipped / (1.0 - clipped))


def probs_from_margins(margins, temperature: float):
    import numpy as np  # noqa: PLC0415 - optional training dependency

    return 1.0 / (1.0 + np.exp(-np.asarray(margins) / float(temperature)))


def negative_log_likelihood(probs, labels) -> float:
    import numpy as np  # noqa: PLC0415 - optional training dependency

    p = np.clip(np.asarray(probs, dtype=np.float64), 1e-9, 1.0 - 1e-9)
    y = np.asarray(labels, dtype=np.float64)
    return float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))


def fit_temperature(probs, labels) -> tuple[float, float]:
    """Return ``(temperature, nll)`` minimising NLL over a fine grid."""
    import numpy as np  # noqa: PLC0415 - optional training dependency

    margins = margins_from_probs(probs)
    y = np.asarray(labels, dtype=np.float64)
    best_t, best_nll = 1.0, float("inf")
    for step in range(50, 2001):  # 0.25 .. 10.00
        temperature = step / 200.0
        value = negative_log_likelihood(probs_from_margins(margins, temperature), y)
        if value < best_nll:
            best_t, best_nll = temperature, value
    return round(float(best_t), 4), round(float(best_nll), 6)


def calibration_metrics(probs, labels) -> dict:
    import numpy as np  # noqa: PLC0415 - optional training dependency

    probs = np.asarray(probs, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    predictions = (probs >= 0.5).astype(np.int64)
    confidence = np.maximum(probs, 1.0 - probs)
    correct = (predictions == y).astype(np.float64)
    ece = 0.0
    total = max(1, len(y))
    for index in range(10):
        low, high = index / 10.0, (index + 1) / 10.0
        if index == 0:
            mask = (confidence >= low) & (confidence <= high)
        else:
            mask = (confidence > low) & (confidence <= high)
        count = int(mask.sum())
        if count:
            ece += count / total * abs(correct[mask].mean() - confidence[mask].mean())
    brier = float(np.mean((probs - y) ** 2))
    f1s = []
    for label in (0, 1):
        tp = int(((y == label) & (predictions == label)).sum())
        fp = int(((y != label) & (predictions == label)).sum())
        fn = int(((y == label) & (predictions != label)).sum())
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1s.append(2 * precision * recall / (precision + recall) if precision + recall else 0.0)
    return {
        "n": int(len(y)),
        "accuracy": round(float(correct.mean()) if len(y) else 0.0, 4),
        "macro_f1": round(float(sum(f1s) / 2.0), 4),
        "ece": round(float(ece), 4),
        "brier": round(brier, 4),
        "nll": round(negative_log_likelihood(probs, y), 4),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="Trained encoder folder or hub id")
    parser.add_argument("--val", required=True, help="Validation CSV (text,label[,language])")
    parser.add_argument(
        "--output",
        default="",
        help="Output JSON path (default: <model>/calibration.json for a local folder)",
    )
    parser.add_argument("--max-length", type=int, default=192)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    args = parser.parse_args(argv)

    import numpy as np  # noqa: PLC0415 - optional training dependency

    texts, labels = read_validation_csv(Path(args.val))
    if len(texts) < 50:
        parser.error("validation CSV needs at least 50 labelled rows")

    import torch  # noqa: PLC0415
    from transformers import (  # noqa: PLC0415
        AutoModelForSequenceClassification,
        AutoTokenizer,
    )

    if args.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = args.device
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSequenceClassification.from_pretrained(args.model).to(device).eval()
    config = model.config
    id2label = getattr(config, "id2label", {0: "REAL", 1: "FAKE"}) or {}
    fake_index = 1
    for key, name in id2label.items():
        if str(name).strip().upper() in {"FAKE", "FALSE"}:
            fake_index = int(key)
    probabilities: list[float] = []
    with torch.no_grad():
        for start in range(0, len(texts), args.batch_size):
            batch = texts[start : start + args.batch_size]
            encoded = tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=args.max_length,
                return_tensors="pt",
            ).to(device)
            logits = model(**encoded).logits.float()
            probabilities.extend(
                torch.softmax(logits, dim=-1)[:, fake_index].cpu().tolist()
            )

    probs = np.asarray(probabilities, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    temperature, _ = fit_temperature(probs, y)
    margins = margins_from_probs(probs)
    calibrated = probs_from_margins(margins, temperature)
    before = calibration_metrics(probs, y)
    after = calibration_metrics(calibrated, y)
    if before["accuracy"] != after["accuracy"]:
        raise RuntimeError("temperature scaling must not change predicted labels")

    payload = {
        "schema": "fnd.temperature_calibration.v1",
        "method": "temperature_scaling",
        "temperature": temperature,
        "fitted_on": "validation split only; not an evaluation or gate set",
        "max_length": args.max_length,
        "created_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "metrics_before": before,
        "metrics_after": after,
    }
    output = Path(args.output) if args.output else Path(args.model) / "calibration.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))
    print(f"wrote {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
