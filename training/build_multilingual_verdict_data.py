#!/usr/bin/env python3
"""Build de-duplicated train/validation CSVs for the multilingual verdict model.

Sources (all permissive, public, downloaded from Hugging Face):

- ``chengxuphd/liar2`` train + valid splits (Apache-2.0): English PolitiFact
  statements; ratings 0/1 -> Fake, 4/5 -> Real, 2/3 excluded, >= 40 chars.
- ``ju-resplande/portuguese-fact-checking`` Fake.br + COVID19.BR parquet files
  (MIT): labels fake -> Fake, true -> Real; >= 200 / >= 100 chars; the remaining
  rows are split 90/10 into train/validation per source and label (seed 42).
- ``utahnlp/x-fact`` train + dev splits across all languages (MIT): false /
  mostly false -> Fake, true / mostly true -> Real, other labels excluded.

Rows that match (exact casefolded fingerprint or >= 50% 8-word shingle overlap)
any text in ``benchmark/external/items.jsonl`` or the frozen repository sets
(``benchmark/dataset.jsonl``, ``benchmark/heldout.jsonl``,
``data/satire_train_extra.jsonl``) are removed, so the frozen external
benchmark and the failure-analysis sets are never trained on. Labels are
written as 0 = REAL / 1 = FAKE for ``training/finetune_multilingual_verdict.py``.

The frozen test/zeroshot splits of LIAR2 and X-Fact are deliberately not read.
``pandas`` and ``pyarrow`` are needed for the Portuguese parquet files
(``pip install -r requirements-ml.txt pyarrow``).

    python training/build_multilingual_verdict_data.py \
        --output-dir .cache/multilingual-verdict-data
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import re
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LIAR2 = "chengxuphd/liar2"
PT = "ju-resplande/portuguese-fact-checking"
XF = "utahnlp/x-fact"
SEED = 42

FILES = {
    "liar2_train.csv": f"https://huggingface.co/datasets/{LIAR2}/resolve/main/train.csv",
    "liar2_valid.csv": f"https://huggingface.co/datasets/{LIAR2}/resolve/main/valid.csv",
    "Fake.br.parquet": f"https://huggingface.co/datasets/{PT}/resolve/main/Fake.br.parquet",
    "COVID19.BR.parquet": f"https://huggingface.co/datasets/{PT}/resolve/main/COVID19.BR.parquet",
    "xf_train.csv": f"https://huggingface.co/datasets/{XF}/resolve/main/all_languages/train-00000-of-00001.csv",
    "xf_dev.csv": f"https://huggingface.co/datasets/{XF}/resolve/main/all_languages/dev-00000-of-00001.csv",
}

FROZEN_PATHS = (
    ROOT / "benchmark" / "external" / "items.jsonl",
    ROOT / "benchmark" / "dataset.jsonl",
    ROOT / "benchmark" / "heldout.jsonl",
    ROOT / "data" / "satire_train_extra.jsonl",
)

_WORD_RE = re.compile(r"\w+", re.UNICODE)
_XF_LABELS = {"false": 1, "mostly false": 1, "true": 0, "mostly true": 0}


def normalize_ws(value: object) -> str:
    return " ".join(str(value or "").split())


def normalize_text(value: object) -> str:
    return normalize_ws(value).casefold()


def fingerprint(value: str) -> str:
    return hashlib.sha256(normalize_text(value).encode("utf-8")).hexdigest()


def shingles(text: str, size: int = 8) -> set[tuple[str, ...]]:
    words = _WORD_RE.findall(normalize_text(text))
    if len(words) < size:
        return {tuple(words)} if words else set()
    return {tuple(words[i : i + size]) for i in range(len(words) - size + 1)}


def load_frozen() -> tuple[list[set[tuple[str, ...]]], dict[tuple[str, ...], list[int]]]:
    sets: list[set[tuple[str, ...]]] = []

    def add(text: str) -> None:
        value = shingles(text)
        if value:
            sets.append(value)

    for path in FROZEN_PATHS:
        if not path.is_file():
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            add(
                " ".join(
                    str(part)
                    for part in (
                        row.get("title") or "",
                        row.get("text") or row.get("headline") or "",
                    )
                    if part
                )
            )
    index: dict[tuple[str, ...], list[int]] = defaultdict(list)
    for i, value in enumerate(sets):
        for shingle in value:
            index[shingle].append(i)
    return sets, index


def overlaps_frozen(
    text: str,
    frozen: list[set[tuple[str, ...]]],
    index: dict[tuple[str, ...], list[int]],
) -> bool:
    candidate = shingles(text)
    if not candidate:
        return False
    counts: Counter[int] = Counter()
    for shingle in candidate:
        for frozen_id in index.get(shingle, ()):
            counts[frozen_id] += 1
    return any(
        shared and shared / min(len(candidate), len(frozen[frozen_id])) >= 0.5
        for frozen_id, shared in counts.items()
    )


def download(url: str, dest: Path, *, no_network: bool = False) -> Path:
    if dest.is_file() and dest.stat().st_size > 0:
        return dest
    if no_network:
        raise FileNotFoundError(f"missing cached file {dest}; remove --no-network to download")
    request = urllib.request.Request(
        url, headers={"User-Agent": "fnd-multilingual-verdict-data/1.0"}
    )
    with urllib.request.urlopen(request, timeout=300) as response:
        dest.write_bytes(response.read())
    return dest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        default=str(ROOT / ".cache" / "multilingual-verdict-data"),
        help="Directory for downloaded raw files and train.csv/val.csv/stats.json",
    )
    parser.add_argument("--no-network", action="store_true")
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args(argv)

    import pandas as pd  # noqa: PLC0415 - optional training dependency

    output = Path(args.output_dir)
    raw = output / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    paths = {
        name: download(url, raw / name, no_network=args.no_network)
        for name, url in FILES.items()
    }
    frozen, frozen_index = load_frozen()

    train_rows: list[dict] = []
    val_rows: list[dict] = []
    stats: dict[str, Counter] = defaultdict(Counter)

    def add(rows: list[dict], text: object, label: int | None, language: str, source: str, key: str) -> None:
        cleaned = normalize_ws(text)
        stats[key]["raw"] += 1
        if not cleaned:
            stats[key]["empty"] += 1
            return
        if label is None:
            stats[key]["label_excluded"] += 1
            return
        if overlaps_frozen(cleaned, frozen, frozen_index):
            stats[key]["overlap"] += 1
            return
        rows.append(
            {"text": cleaned, "label": label, "language": language, "source": source}
        )

    for key, target in (("liar2_train.csv", train_rows), ("liar2_valid.csv", val_rows)):
        frame = pd.read_csv(paths[key], low_memory=False)
        for _, row in frame.iterrows():
            rating = int(row["label"])
            mapped = 1 if rating in (0, 1) else (0 if rating in (4, 5) else None)
            text = normalize_ws(row.get("statement"))
            if mapped is not None and len(text) < 40:
                stats[key]["short"] += 1
                continue
            add(target, text, mapped, "en", "liar2", key)

    for key, target in (("xf_train.csv", train_rows), ("xf_dev.csv", val_rows)):
        frame = pd.read_csv(paths[key], low_memory=False)
        for _, row in frame.iterrows():
            label = _XF_LABELS.get(str(row.get("label") or "").strip().lower())
            language = str(row.get("language") or "").strip().lower() or "unknown"
            add(target, row.get("claim"), label, language, "xfact", key)

    for filename, source, min_chars in (
        ("Fake.br.parquet", "fakebr", 200),
        ("COVID19.BR.parquet", "covidbr", 100),
    ):
        frame = pd.read_parquet(paths[filename])
        pool: list[dict] = []
        for _, row in frame.iterrows():
            label = {"fake": 1, "true": 0}.get(
                str(row.get("label") or "").strip().lower()
            )
            text = normalize_ws(row.get("text_no_url"))
            if label is not None and len(text) < min_chars:
                stats[filename]["short"] += 1
                continue
            staged: list[dict] = []
            add(staged, text, label, "pt", source, filename)
            pool.extend(staged)
        rng = random.Random(args.seed)
        by_label: dict[int, list[dict]] = defaultdict(list)
        for row in pool:
            by_label[row["label"]].append(row)
        for items in by_label.values():
            rng.shuffle(items)
            cut = max(1, round(len(items) * 0.1))
            val_rows.extend(items[:cut])
            train_rows.extend(items[cut:])

    val_fps = {fingerprint(row["text"]) for row in val_rows}
    seen: set[str] = set()
    deduped_train: list[dict] = []
    for row in train_rows:
        fp = fingerprint(row["text"])
        if fp in val_fps:
            stats["dedupe"]["train_matches_val"] += 1
            continue
        if fp in seen:
            stats["dedupe"]["train_duplicate"] += 1
            continue
        seen.add(fp)
        deduped_train.append(row)
    seen_val: set[str] = set()
    deduped_val: list[dict] = []
    for row in val_rows:
        fp = fingerprint(row["text"])
        if fp in seen_val or fp in seen:
            stats["dedupe"]["val_duplicate"] += 1
            continue
        seen_val.add(fp)
        deduped_val.append(row)

    def write_csv(path: Path, rows: list[dict]) -> str:
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=["text", "label", "language", "source"])
            writer.writeheader()
            writer.writerows(rows)
        return hashlib.sha256(path.read_bytes()).hexdigest()

    train_sha = write_csv(output / "train.csv", deduped_train)
    val_sha = write_csv(output / "val.csv", deduped_val)

    def summarize(rows: list[dict]) -> dict:
        counts: Counter[str] = Counter()
        for row in rows:
            counts[f"{row['source']}/{row['language']}/{'Fake' if row['label'] else 'Real'}"] += 1
        return dict(sorted(counts.items()))

    summary = {
        "schema": "fnd.multilingual_verdict_data.v1",
        "seed": args.seed,
        "train_rows": len(deduped_train),
        "val_rows": len(deduped_val),
        "train_sha256": train_sha,
        "val_sha256": val_sha,
        "sources": {
            name: {"url": url, "sha256": hashlib.sha256(paths[name].read_bytes()).hexdigest()}
            for name, url in FILES.items()
        },
        "overlap_guard": [str(path.relative_to(ROOT)) for path in FROZEN_PATHS if path.is_file()],
        "counts": {
            "train": summarize(deduped_train),
            "val": summarize(deduped_val),
        },
        "filters": {key: dict(value) for key, value in stats.items()},
        "notes": [
            "The frozen LIAR2 test split, X-Fact test split and X-Fact zeroshot split are never read.",
            "Portuguese training rows come from the remaining Fake.br/COVID19.BR rows after removing every frozen external-benchmark item; they are in-distribution with the Portuguese benchmark stratum.",
            "Labels are 0 = REAL, 1 = FAKE.",
        ],
    }
    (output / "stats.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"train rows: {len(deduped_train)} (sha256 {train_sha[:16]}...)")
    print(f"val rows:   {len(deduped_val)} (sha256 {val_sha[:16]}...)")
    print(f"wrote {output / 'train.csv'}, {output / 'val.csv'} and {output / 'stats.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
