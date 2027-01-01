#!/usr/bin/env python3
"""Fine-tune a multilingual Real/Fake text encoder with validation selection.

Training CSV columns: ``text,label`` (optional ``language`` and ``source``
columns are kept for metrics). Labels are ``0`` = REAL and ``1`` = FAKE. The
saved model writes explicit ``id2label``/``label2id`` so Hugging Face pipelines
return ``REAL``/``FAKE`` instead of ``LABEL_0``/``LABEL_1``.

The CSVs are built by ``training/build_multilingual_verdict_data.py``.

Example (CUDA GPU, free Colab/Kaggle T4 or a local 6 GB GPU):

    pip install -r requirements-ml.txt pyarrow
    python training/build_multilingual_verdict_data.py \
        --output-dir .cache/multilingual-verdict-data
    python training/finetune_multilingual_verdict.py \
        --train .cache/multilingual-verdict-data/train.csv \
        --val .cache/multilingual-verdict-data/val.csv \
        --model google-bert/bert-base-multilingual-cased \
        --output .cache/multilingual-verdict \
        --epochs 3 --batch-size 16 --max-length 192 --class-weights

Then point the multilingual route at the saved folder:

    export FND_MULTILINGUAL_TRANSFORMER_MODEL=$PWD/.cache/multilingual-verdict

The script uses validation data only for checkpoint selection; evaluate on a
separate frozen set (for example ``scripts/run_external_benchmark.py``).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import time
from pathlib import Path

ID2LABEL = {0: "REAL", 1: "FAKE"}
LABEL2ID = {"REAL": 0, "FAKE": 1}


def _read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    examples = []
    for row in rows:
        text = " ".join(str(row.get("text") or "").split())
        raw = str(row.get("label") or "").strip().lower()
        if not text:
            continue
        if raw in {"0", "real", "true"}:
            label = 0
        elif raw in {"1", "fake", "false"}:
            label = 1
        else:
            continue
        examples.append(
            {
                "text": text,
                "label": label,
                "language": str(row.get("language") or "unknown").strip().lower(),
                "source": str(row.get("source") or "unknown").strip().lower(),
            }
        )
    return examples


def _macro_f1(y_true: list[int], y_pred: list[int]) -> float:
    scores = []
    for label in (0, 1):
        tp = sum(1 for t, p in zip(y_true, y_pred, strict=True) if t == label and p == label)
        fp = sum(1 for t, p in zip(y_true, y_pred, strict=True) if t != label and p == label)
        fn = sum(1 for t, p in zip(y_true, y_pred, strict=True) if t == label and p != label)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        scores.append(
            2 * precision * recall / (precision + recall) if precision + recall else 0.0
        )
    return sum(scores) / len(scores)


def _chunks(indices: list[int], size: int) -> list[list[int]]:
    return [indices[i : i + size] for i in range(0, len(indices), size)]


def _main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", required=True, help="Training CSV (text,label[,language,source])")
    parser.add_argument("--val", default="", help="Validation CSV; defaults to a 10%% slice of train")
    parser.add_argument("--model", default="bert-base-multilingual-cased")
    parser.add_argument("--output", required=True)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--eval-batch-size", type=int, default=32)
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-ratio", type=float, default=0.06)
    parser.add_argument("--max-length", type=int, default=192)
    parser.add_argument("--max-train-samples", type=int, default=0)
    parser.add_argument("--max-val-samples", type=int, default=0)
    parser.add_argument("--class-weights", action="store_true", help="Use balanced class weights in the loss")
    parser.add_argument("--no-fp16", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    import torch  # noqa: PLC0415 - optional ML dependency
    from torch.utils.data import DataLoader, Dataset  # noqa: PLC0415
    from transformers import (  # noqa: PLC0415
        AutoModelForSequenceClassification,
        AutoTokenizer,
    )

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    train_rows = _read_csv(Path(args.train))
    if args.max_train_samples and len(train_rows) > args.max_train_samples:
        train_rows = train_rows[: args.max_train_samples]
    if args.val:
        val_rows = _read_csv(Path(args.val))
        if args.max_val_samples and len(val_rows) > args.max_val_samples:
            val_rows = val_rows[: args.max_val_samples]
    else:
        rng = random.Random(args.seed)
        shuffled = train_rows[:]
        rng.shuffle(shuffled)
        cut = max(1, int(len(shuffled) * 0.9))
        train_rows, val_rows = shuffled[:cut], shuffled[cut:] or shuffled[:1]
    if not train_rows or not val_rows:
        raise SystemExit("No usable training or validation rows.")

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model,
        num_labels=2,
        id2label=ID2LABEL,
        label2id=LABEL2ID,
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_fp16 = device.type == "cuda" and not args.no_fp16
    model.to(device)

    weights = None
    if args.class_weights:
        counts = [sum(1 for row in train_rows if row["label"] == label) for label in (0, 1)]
        total = sum(counts)
        weights = torch.tensor(
            [total / (2 * max(1, count)) for count in counts], dtype=torch.float32, device=device
        )
        print(f"class weights: REAL={weights[0].item():.3f} FAKE={weights[1].item():.3f}")

    class TextDataset(Dataset):
        def __init__(self, rows: list[dict]) -> None:
            self.rows = rows

        def __len__(self) -> int:
            return len(self.rows)

        def __getitem__(self, index: int) -> dict:
            return self.rows[index]

    def make_collate():
        def collate(batch: list[dict]) -> dict:
            encoded = tokenizer(
                [row["text"] for row in batch],
                truncation=True,
                max_length=args.max_length,
                padding=True,
                return_tensors="pt",
            )
            encoded["labels"] = torch.tensor([row["label"] for row in batch], dtype=torch.long)
            return encoded

        return collate

    collate = make_collate()

    class LengthBucketSampler:
        """Shuffle length-bucketed batches to cut padding while keeping randomness."""

        def __init__(self, rows: list[dict], batch_size: int, seed: int) -> None:
            self.rows = rows
            self.batch_size = batch_size
            self.seed = seed
            self.epoch = 0

        def __iter__(self):
            rng = random.Random(self.seed + self.epoch)
            self.epoch += 1
            order = sorted(
                range(len(self.rows)),
                key=lambda i: (len(self.rows[i]["text"]) + rng.randint(0, 64)),
            )
            batches = _chunks(order, self.batch_size)
            rng.shuffle(batches)
            return iter(batches)

        def __len__(self) -> int:
            return math.ceil(len(self.rows) / self.batch_size)

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    train_loader = DataLoader(
        TextDataset(train_rows),
        batch_sampler=LengthBucketSampler(train_rows, args.batch_size * args.grad_accum, args.seed),
        collate_fn=collate,
    )
    val_loader = DataLoader(
        TextDataset(val_rows),
        batch_size=args.eval_batch_size,
        shuffle=False,
        collate_fn=collate,
    )
    loss_fn = torch.nn.CrossEntropyLoss(weight=weights)

    total_steps = max(1, len(train_loader) * args.epochs)
    warmup_steps = int(total_steps * args.warmup_ratio)

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return step / max(1, warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    scaler = torch.amp.GradScaler("cuda", enabled=use_fp16)

    def evaluate() -> dict:
        model.eval()
        losses = []
        y_true: list[int] = []
        y_pred: list[int] = []
        by_language: dict[str, list[tuple[int, int]]] = {}
        by_source: dict[str, list[tuple[int, int]]] = {}
        offset = 0
        with torch.no_grad():
            for batch in val_loader:
                labels = batch.pop("labels").to(device)
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_fp16):
                    logits = model(**{k: v.to(device) for k, v in batch.items()}).logits
                losses.append(float(loss_fn(logits.float(), labels).item()) * len(labels))
                preds = logits.argmax(dim=-1).cpu().tolist()
                true = labels.cpu().tolist()
                y_true.extend(true)
                y_pred.extend(preds)
                for i, (t, p) in enumerate(zip(true, preds, strict=True)):
                    row = val_rows[offset + i]
                    by_language.setdefault(row["language"], []).append((t, p))
                    by_source.setdefault(row["source"], []).append((t, p))
                offset += len(true)
        result = {
            "loss": sum(losses) / max(1, len(y_true)),
            "accuracy": sum(t == p for t, p in zip(y_true, y_pred, strict=True)) / max(1, len(y_true)),
            "macro_f1": _macro_f1(y_true, y_pred),
            "n": len(y_true),
            "by_language": {
                key: {
                    "n": len(pairs),
                    "accuracy": sum(t == p for t, p in pairs) / len(pairs),
                }
                for key, pairs in sorted(by_language.items())
            },
            "by_source": {
                key: {
                    "n": len(pairs),
                    "accuracy": sum(t == p for t, p in pairs) / len(pairs),
                }
                for key, pairs in sorted(by_source.items())
            },
        }
        return result

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    best = {"macro_f1": -1.0, "loss": float("inf"), "epoch": 0}
    history = []
    global_step = 0
    optimizer.zero_grad()
    for epoch in range(1, max(1, args.epochs) + 1):
        model.train()
        started = time.monotonic()
        epoch_loss = 0.0
        batches = 0
        for step, batch in enumerate(train_loader, start=1):
            labels = batch.pop("labels").to(device)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_fp16):
                logits = model(**{k: v.to(device) for k, v in batch.items()}).logits
            loss = loss_fn(logits.float(), labels) / args.grad_accum
            scaler.scale(loss).backward()
            epoch_loss += float(loss.item()) * args.grad_accum
            batches += 1
            if step % args.grad_accum == 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()
                scheduler.step()
                global_step += 1
                if global_step % 100 == 0:
                    elapsed = time.monotonic() - started
                    print(
                        f"epoch {epoch} step {global_step}/{total_steps} "
                        f"loss {epoch_loss / max(1, batches):.4f} "
                        f"lr {scheduler.get_last_lr()[0]:.2e} {elapsed:.0f}s",
                        flush=True,
                    )
        metrics = evaluate()
        duration = time.monotonic() - started
        history.append({"epoch": epoch, "train_loss": epoch_loss / max(1, batches), "eval": metrics, "seconds": round(duration, 1)})
        print(
            f"epoch {epoch} eval: loss {metrics['loss']:.4f} acc {metrics['accuracy']:.4f} "
            f"macro_f1 {metrics['macro_f1']:.4f} ({metrics['n']} rows, {duration:.0f}s)",
            flush=True,
        )
        if metrics["macro_f1"] > best["macro_f1"] or (
            abs(metrics["macro_f1"] - best["macro_f1"]) < 1e-6 and metrics["loss"] < best["loss"]
        ):
            best = {
                "macro_f1": metrics["macro_f1"],
                "loss": metrics["loss"],
                "accuracy": metrics["accuracy"],
                "epoch": epoch,
            }
            model.save_pretrained(output)
            tokenizer.save_pretrained(output)
            print(f"  saved best checkpoint to {output}", flush=True)

    summary = {
        "base_model": args.model,
        "task": "fake-news-binary",
        "labels": {"0": "REAL", "1": "FAKE"},
        "id2label": ID2LABEL,
        "label2id": LABEL2ID,
        "train_rows": len(train_rows),
        "val_rows": len(val_rows),
        "args": vars(args),
        "best": best,
        "history": history,
        "device": str(device),
        "fp16": use_fp16,
    }
    (output / "training_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"saved model to {output.resolve()}")
    print(f"try: export FND_MULTILINGUAL_TRANSFORMER_MODEL={output.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
