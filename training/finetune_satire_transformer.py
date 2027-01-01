#!/usr/bin/env python3
"""Fine-tune an optional claim-safe transformer satire classifier.

The bundled pure-Python satire model (``training/train_satire.py``) is trained
on satirical and real headlines. On short fact-checked claim statements it
marks a noticeable share of real/false claims as satire, because fake claims
and satire share a sensational headline style. This script adds those claims
as hard negatives and fine-tunes a small pretrained transformer
(``distilbert-base-uncased`` by default) as a binary NOT_SATIRE/SATIRE
classifier.

Data sources (all public and permissively licensed):

- News Headlines Dataset for Sarcasm Detection, CC BY 4.0 (The Onion vs
  HuffPost headlines).
- ``data/satire_train_extra.jsonl`` (curated satire/non-satire examples).
- Claim statements used only as non-satire hard negatives: the CSV files built
  by ``training/build_multilingual_verdict_data.py`` (LIAR2 English claims,
  Apache-2.0). The validation CSV is used for threshold selection only.

The thresholds and the best epoch are chosen on validation data only. The
repository held-out satire set (``benchmark/heldout.jsonl``) and the 50-item
failure-analysis benchmark are only evaluated once at the end.

Example:

    python training/build_multilingual_verdict_data.py \\
        --output-dir .cache/multilingual-verdict-data
    python training/finetune_satire_transformer.py \\
        --claims-train .cache/multilingual-verdict-data/train.csv \\
        --claims-val .cache/multilingual-verdict-data/val.csv \\
        --output .cache/satire-transformer

Then enable the saved model:

    export FND_SATIRE_TRANSFORMER_MODEL=$PWD/.cache/satire-transformer
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
HEADLINES_URL = (
    "https://raw.githubusercontent.com/rishabhmisra/"
    "News-Headlines-Dataset-For-Sarcasm-Detection/master/"
    "Sarcasm_Headlines_Dataset.json"
)
ID2LABEL = {0: "NOT_SATIRE", 1: "SATIRE"}
LABEL2ID = {"NOT_SATIRE": 0, "SATIRE": 1}
THRESHOLD_MIN = 0.30
THRESHOLD_MAX = 0.95
PRECISION_FLOOR = 0.90
CURATED_RECALL_FLOOR = 0.85
CLAIM_FPR_CEILING = 0.01


def read_jsonl(path: Path) -> list[dict]:
    rows: list[dict] = []
    if not path.exists():
        return rows
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def load_headlines(source: str, cache: Path) -> list[tuple[str, int]]:
    """Load ``(headline, is_sarcastic)`` pairs from a URL or local JSONL."""
    path = Path(source)
    if not path.exists():
        if cache.exists():
            path = cache
        else:
            import requests  # noqa: PLC0415

            print(f"Downloading {source} ...")
            response = requests.get(source, timeout=60)
            response.raise_for_status()
            cache.parent.mkdir(parents=True, exist_ok=True)
            cache.write_bytes(response.content)
            path = cache
    items: list[tuple[str, int]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        row = json.loads(line)
        headline = str(row.get("headline", "")).strip()
        if headline:
            items.append((headline, int(row.get("is_sarcastic", 0))))
    return items


def load_claims(path: Path, language: str) -> list[str]:
    """Load non-satire claim statements from a builder CSV (label ignored)."""
    rows: list[str] = []
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found; run training/build_multilingual_verdict_data.py "
            "--output-dir .cache/multilingual-verdict-data first"
        )
    with path.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            if language and str(row.get("language") or "").strip().lower() != language:
                continue
            text = " ".join(str(row.get("text") or "").split())
            if len(text) >= 20:
                rows.append(text)
    return rows


def load_extra(path: Path, upsample: int, seed: int):
    """Return curated train/validation rows (stratified 80/20 when possible)."""
    from sklearn.model_selection import train_test_split  # noqa: PLC0415

    rows = read_jsonl(path)
    texts = [str(row.get("text") or "").strip() for row in rows]
    labels = [int(row.get("label", 0)) for row in rows]
    pairs = [(text, label) for text, label in zip(texts, labels, strict=True) if text]
    if not pairs:
        return [], [], [], []
    texts = [text for text, _ in pairs]
    labels = [label for _, label in pairs]
    if len(set(labels)) == 2 and len(pairs) >= 10:
        train_x, val_x, train_y, val_y = train_test_split(
            texts, labels, test_size=0.2, random_state=seed, stratify=labels
        )
    else:
        train_x, val_x, train_y, val_y = texts, [], labels, []
    return train_x * max(1, upsample), train_y * max(1, upsample), val_x, val_y


def binary_metrics(y_true: list[int], probs: list[float], threshold: float) -> dict:
    """Precision/recall/F1/accuracy for the SATIRE class at ``threshold``."""
    tp = sum(1 for y, p in zip(y_true, probs, strict=False) if y == 1 and p >= threshold)
    tn = sum(1 for y, p in zip(y_true, probs, strict=False) if y == 0 and p < threshold)
    fp = sum(1 for y, p in zip(y_true, probs, strict=False) if y == 0 and p >= threshold)
    fn = sum(1 for y, p in zip(y_true, probs, strict=False) if y == 1 and p < threshold)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "threshold": round(threshold, 3),
        "accuracy": round((tp + tn) / max(1, len(y_true)), 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "total": len(y_true),
    }


def choose_threshold(
    headline: tuple[list[int], list[float]],
    curated: tuple[list[int], list[float]],
    claims: tuple[list[int], list[float]],
) -> tuple[float, dict]:
    """Pick a threshold on validation data only under precision/FPR floors."""
    best = (-1.0, 0.5, {})
    steps = int(round((THRESHOLD_MAX - THRESHOLD_MIN) / 0.01)) + 1
    for step in range(steps):
        threshold = round(THRESHOLD_MIN + step * 0.01, 2)
        h = binary_metrics(headline[0], headline[1], threshold)
        c = binary_metrics(curated[0], curated[1], threshold) if curated[0] else None
        k = binary_metrics(claims[0], claims[1], threshold)
        if h["precision"] < PRECISION_FLOOR:
            continue
        if c is not None and (
            c["recall"] < CURATED_RECALL_FLOOR or c["precision"] < PRECISION_FLOOR
        ):
            continue
        if claims[0] and k["fp"] / max(1, len(claims[0])) > CLAIM_FPR_CEILING:
            continue
        score = 0.6 * h["f1"] + (0.4 * c["f1"] if c else 0.0)
        if score > best[0]:
            best = (score, threshold, {"headline": h, "curated": c, "claims": k})
    score, threshold, metrics = best
    return threshold, {"selection_score": round(max(0.0, score), 4), **metrics}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--headlines", default=HEADLINES_URL)
    parser.add_argument(
        "--headline-cache",
        default=str(ROOT / ".cache" / "satire-transformer" / "Sarcasm_Headlines_Dataset.json"),
    )
    parser.add_argument("--extra", default=str(ROOT / "data" / "satire_train_extra.jsonl"))
    parser.add_argument(
        "--claims-train",
        default=str(ROOT / ".cache" / "multilingual-verdict-data" / "train.csv"),
    )
    parser.add_argument(
        "--claims-val",
        default=str(ROOT / ".cache" / "multilingual-verdict-data" / "val.csv"),
    )
    parser.add_argument("--claims-language", default="en")
    parser.add_argument("--heldout", default=str(ROOT / "benchmark" / "heldout.jsonl"))
    parser.add_argument(
        "--failure-benchmark", default=str(ROOT / "benchmark" / "dataset.jsonl")
    )
    parser.add_argument("--model", default="distilbert-base-uncased")
    parser.add_argument("--output", required=True)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--curated-upsample", type=int, default=8)
    parser.add_argument("--max-headlines", type=int, default=0)
    parser.add_argument("--max-claims", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    try:
        claims_train = load_claims(Path(args.claims_train), args.claims_language)
        claims_val = load_claims(Path(args.claims_val), args.claims_language)
    except FileNotFoundError as exc:
        parser.error(str(exc))
    if not claims_train or not claims_val:
        parser.error("no claim rows found; check --claims-language and the builder output")

    import torch  # noqa: PLC0415
    import torch.nn as nn  # noqa: PLC0415
    from sklearn.metrics import roc_auc_score  # noqa: PLC0415
    from sklearn.model_selection import train_test_split  # noqa: PLC0415
    from torch.utils.data import DataLoader  # noqa: PLC0415
    from transformers import (  # noqa: PLC0415
        AutoModelForSequenceClassification,
        AutoTokenizer,
    )

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    items = load_headlines(args.headlines, Path(args.headline_cache))
    if args.max_headlines:
        items = items[: args.max_headlines]
    headlines = [text for text, _ in items]
    labels = [label for _, label in items]
    h_train_x, h_rest_x, h_train_y, h_rest_y = train_test_split(
        headlines, labels, test_size=0.2, random_state=args.seed, stratify=labels
    )
    h_val_x, h_test_x, h_val_y, h_test_y = train_test_split(
        h_rest_x, h_rest_y, test_size=0.5, random_state=args.seed, stratify=h_rest_y
    )
    extra_train_x, extra_train_y, curated_val_x, curated_val_y = load_extra(
        Path(args.extra), args.curated_upsample, args.seed
    )
    if args.max_claims:
        claims_train = claims_train[: args.max_claims]

    train_x = h_train_x + extra_train_x + claims_train
    train_y = h_train_y + extra_train_y + [0] * len(claims_train)
    print(
        f"train rows: {len(train_x)} (headlines {len(h_train_x)}, curated "
        f"{len(extra_train_x)}, claims {len(claims_train)}), validation: "
        f"headline {len(h_val_x)}, curated {len(curated_val_x)}, claims {len(claims_val)}"
    )

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model,
        num_labels=2,
        id2label=ID2LABEL,
        label2id=LABEL2ID,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    loader = DataLoader(list(zip(train_x, train_y, strict=True)), batch_size=args.batch_size, shuffle=True)
    total_steps = max(1, args.epochs * len(loader))
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=args.lr, total_steps=total_steps, pct_start=0.1
    )
    loss_fn = nn.CrossEntropyLoss()

    def predict(texts: list[str]) -> list[float]:
        if not texts:
            return []
        model.eval()
        output: list[float] = []
        with torch.no_grad():
            for start in range(0, len(texts), 128):
                batch = texts[start : start + 128]
                encoded = tokenizer(
                    batch,
                    padding=True,
                    truncation=True,
                    max_length=args.max_length,
                    return_tensors="pt",
                ).to(device)
                logits = model(**encoded).logits.float()
                output.extend(torch.softmax(logits, dim=-1)[:, 1].cpu().tolist())
        return output

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    best_score = -1.0
    best_epoch = 0
    best_threshold = 0.5
    best_validation: dict = {}
    history: list[dict] = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        started = time.time()
        total_loss = 0.0
        for texts, targets in loader:
            encoded = tokenizer(
                list(texts),
                padding=True,
                truncation=True,
                max_length=args.max_length,
                return_tensors="pt",
            ).to(device)
            target_tensor = torch.tensor(list(targets), dtype=torch.long, device=device)
            logits = model(**encoded).logits
            loss = loss_fn(logits, target_tensor)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step()
            total_loss += float(loss.item()) * len(texts)

        headline_val_probs = predict(h_val_x)
        curated_val_probs = predict(curated_val_x)
        claim_val_probs = predict(claims_val)
        threshold, validation = choose_threshold(
            (h_val_y, headline_val_probs),
            (curated_val_y, curated_val_probs),
            ([0] * len(claims_val), claim_val_probs),
        )
        score = float(validation.get("selection_score", 0.0))
        epoch_dir = output_dir / f"epoch-{epoch}"
        model.save_pretrained(epoch_dir)
        tokenizer.save_pretrained(epoch_dir)
        history.append(
            {
                "epoch": epoch,
                "train_loss": round(total_loss / max(1, len(train_x)), 4),
                "seconds": round(time.time() - started, 1),
                "threshold": threshold,
                "selection_score": round(score, 4),
                "validation": validation,
            }
        )
        print(
            f"epoch {epoch}: loss={total_loss / max(1, len(train_x)):.4f} "
            f"threshold={threshold} score={score:.4f}"
        )
        if score > best_score:
            best_score, best_epoch, best_threshold = score, epoch, threshold
            best_validation = validation

    best_dir = output_dir / f"epoch-{best_epoch}"
    # Replace the output root files with the selected epoch.
    for path in best_dir.iterdir():
        if path.is_file():
            (output_dir / path.name).write_bytes(path.read_bytes())
    for epoch in range(1, args.epochs + 1):
        epoch_dir = output_dir / f"epoch-{epoch}"
        for path in epoch_dir.iterdir():
            path.unlink()
        epoch_dir.rmdir()

    # Load the saved best model back for the one-time test evaluations.
    model = AutoModelForSequenceClassification.from_pretrained(output_dir).to(device)
    tokenizer = AutoTokenizer.from_pretrained(output_dir)

    def test_metrics(texts: list[str], labels: list[int]) -> dict:
        probs = predict(texts)
        metrics = binary_metrics(labels, probs, best_threshold)
        if len(set(labels)) == 2:
            metrics["roc_auc"] = round(float(roc_auc_score(labels, probs)), 4)
        return metrics

    heldout_rows = read_jsonl(Path(args.heldout))
    heldout_metrics = None
    if heldout_rows:
        heldout_metrics = test_metrics(
            [str(row.get("text") or "") for row in heldout_rows],
            [1 if row.get("category") == "satire" else 0 for row in heldout_rows],
        )
    benchmark_rows = read_jsonl(Path(args.failure_benchmark))
    benchmark_metrics = None
    if benchmark_rows:
        benchmark_metrics = test_metrics(
            [str(row.get("text") or "") for row in benchmark_rows],
            [1 if row.get("category") == "satire" else 0 for row in benchmark_rows],
        )

    summary = {
        "schema": "fnd.satire_transformer.v1",
        "base_model": args.model,
        "labels": ID2LABEL,
        "threshold": round(best_threshold, 3),
        "threshold_chosen_on_validation": True,
        "best_epoch": best_epoch,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.lr,
        "max_length": args.max_length,
        "curated_upsample": args.curated_upsample,
        "seed": args.seed,
        "device": device,
        "rows": {
            "headline_train": len(h_train_x),
            "headline_validation": len(h_val_x),
            "headline_test": len(h_test_x),
            "curated_train": len(extra_train_x),
            "curated_validation": len(curated_val_x),
            "claim_train_negatives": len(claims_train),
            "claim_validation": len(claims_val),
        },
        "validation": best_validation,
        "headline_test": test_metrics(h_test_x, h_test_y),
        "heldout_domain_test": heldout_metrics,
        "failure_benchmark": benchmark_metrics,
        "history": history,
    }
    (output_dir / "metrics.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
