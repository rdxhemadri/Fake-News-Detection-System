#!/usr/bin/env python3
"""Build the supplementary external benchmark from public human-labelled data.

This is **not** the pre-registered v1.0 held-out gate set. It is a reproducible
external benchmark that anyone can rebuild from public, licensed datasets to
check the pipeline while the double-annotated v1.0 set (#138) is still being
collected. Sources (all human-labelled, none from this repository):

- English claims: ``chengxuphd/liar2`` (Apache-2.0, human fact-checked PolitiFact
  statements; test split; pants-fire/false -> Fake, mostly-true/true -> Real,
  borderline barely-true/half-true excluded). Independent of the ISOT corpus the
  default RoBERTa model was trained on.
- Portuguese articles: ``ju-resplande/portuguese-fact-checking`` (MIT; Fake.br
  and COVID19.BR, labels fake/true).
- Multilingual claims: ``utahnlp/x-fact`` (MIT; Hindi/Tamil test split and
  Bengali zero-shot split, fact-checker labels mapped true/mostly true -> Real
  and false/mostly false -> Fake; mixed/misleading/other labels are excluded).

Selection is deterministic (seed 42), de-duplicated and checked against this
repository's frozen benchmark files. Raw source downloads are cached under
``.cache/external-benchmark/``. Parquet sources (Portuguese) need pandas with
pyarrow; CSV/TSV sources use only the standard library.

Examples::

    python scripts/build_external_benchmark.py
    python scripts/build_external_benchmark.py --no-network --raw-dir .cache/external-benchmark
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import random
import re
import sys
import urllib.request
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUT = ROOT / "benchmark" / "external"
DEFAULT_CACHE = ROOT / ".cache" / "external-benchmark"
SEED = 42

LIAR2 = "chengxuphd/liar2"
PT = "ju-resplande/portuguese-fact-checking"
XF = "utahnlp/x-fact"

SOURCES = {
    "liar2_test": {
        "dataset": LIAR2,
        "license": "apache-2.0",
        "split": "test",
        "file": "liar2_test.csv",
        "url": f"https://huggingface.co/datasets/{LIAR2}/resolve/main/test.csv",
        "page": f"https://huggingface.co/datasets/{LIAR2}",
    },
    "pt_fakebr": {
        "dataset": PT,
        "license": "mit",
        "config": "Fake.br",
        "split": "train",
        "file": "Fake.br.parquet",
        "url": f"https://huggingface.co/datasets/{PT}/resolve/main/Fake.br.parquet",
        "page": f"https://huggingface.co/datasets/{PT}",
    },
    "pt_covid": {
        "dataset": PT,
        "license": "mit",
        "config": "COVID19.BR",
        "split": "train",
        "file": "COVID19.BR.parquet",
        "url": f"https://huggingface.co/datasets/{PT}/resolve/main/COVID19.BR.parquet",
        "page": f"https://huggingface.co/datasets/{PT}",
    },
    "xf_test": {
        "dataset": XF,
        "license": "mit",
        "split": "test",
        "file": "xf_test.csv",
        "url": f"https://huggingface.co/datasets/{XF}/resolve/main/all_languages/test-00000-of-00001.csv",
        "page": f"https://huggingface.co/datasets/{XF}",
    },
    "xf_zeroshot": {
        "dataset": XF,
        "license": "mit",
        "split": "zeroshot",
        "file": "xf_zeroshot.csv",
        "url": f"https://huggingface.co/datasets/{XF}/resolve/main/all_languages/zeroshot-00000-of-00001.csv",
        "page": f"https://huggingface.co/datasets/{XF}",
    },
}

FORBIDDEN_FILES = (
    ROOT / "benchmark" / "dataset.jsonl",
    ROOT / "benchmark" / "heldout.jsonl",
    ROOT / "data" / "satire_train_extra.jsonl",
)

_WORD_RE = re.compile(r"\w+", re.UNICODE)

# Stratum plan: (prefix, dataset source key, source-label -> benchmark label,
# per-class quotas, language, minimum characters).
PLAN = (
    {
        "stratum": "en_claims",
        "prefix": "EXT-EN",
        "source": "liar2_test",
        "language": "en",
        "min_chars": 40,
        "quotas": {"Fake": 125, "Real": 125},
        "mapping": {
            "0": "Fake",
            "1": "Fake",
            "4": "Real",
            "5": "Real",
        },
        "filter": None,
        "note": (
            "LIAR2 PolitiFact statements: 0=pants-fire and 1=false -> Fake; "
            "4=mostly-true and 5=true -> Real; 2=barely-true and 3=half-true excluded "
            "to keep only clear ratings. Statements of at least 40 characters."
        ),
    },
    {
        "stratum": "pt_news",
        "prefix": "EXT-PT",
        "source": "pt_fakebr",
        "language": "pt",
        "min_chars": 200,
        "quotas": {"Fake": 50, "Real": 50},
        "mapping": {"fake": "Fake", "true": "Real"},
        "filter": None,
        "note": "Fake.br general news articles; labels fake/true.",
    },
    {
        "stratum": "pt_news",
        "prefix": "EXT-PT",
        "source": "pt_covid",
        "language": "pt",
        "min_chars": 100,
        "quotas": {"Fake": 25, "Real": 25},
        "mapping": {"fake": "Fake", "true": "Real"},
        "filter": None,
        "note": "COVID19.BR health articles; labels fake/true.",
    },
    {
        "stratum": "xf_hi",
        "prefix": "EXT-HI",
        "source": "xf_test",
        "language": "hi",
        "min_chars": 1,
        "quotas": {"Fake": 60, "Real": 0},
        "mapping": {"false": "Fake", "mostly false": "Fake", "true": "Real", "mostly true": "Real"},
        "filter": {"language": "hi"},
        "note": "X-Fact Hindi fact-checked claims; the test split has only false/mostly-false binary-mappable claims.",
    },
    {
        "stratum": "xf_ta",
        "prefix": "EXT-TA",
        "source": "xf_test",
        "language": "ta",
        "min_chars": 1,
        "quotas": {"Fake": 30, "Real": 25},
        "mapping": {"false": "Fake", "mostly false": "Fake", "true": "Real", "mostly true": "Real"},
        "filter": {"language": "ta"},
        "note": "X-Fact Tamil fact-checked claims; false/mostly-false -> Fake, true/mostly-true -> Real.",
    },
    {
        "stratum": "xf_bn",
        "prefix": "EXT-BN",
        "source": "xf_zeroshot",
        "language": "bn",
        "min_chars": 1,
        "quotas": {"Fake": 35, "Real": 0},
        "mapping": {"false": "Fake", "mostly false": "Fake", "true": "Real", "mostly true": "Real"},
        "filter": {"language": "bn"},
        "note": "X-Fact Bengali zero-shot fact-checked claims; almost all labels are false/mostly false.",
    },
)

NOT_V1_GATE_REASONS = (
    "No satire or satirical_looking_real strata; only binary Real/Fake labels.",
    "No verified domain quotas (politics/health/science/regional) across strata.",
    "Not double-annotated with Krippendorff's alpha and an adjudicator; labels come from public dataset curators/fact-checkers.",
    "The English and Indic strata are claim-level fact-checks, not full articles; there are no Real Hindi/Bengali items in the selected split.",
    "Portuguese labels are curator/source-level article labels, not per-article independent human review by this project.",
    "The pre-registered v1.0 protocol remains blocked on its own frozen set (#138).",
)


def normalize_ws(value: str) -> str:
    return " ".join(str(value or "").split())


def normalize_text(value: str) -> str:
    return normalize_ws(value).casefold()


def text_fingerprint(value: str) -> str:
    return hashlib.sha256(normalize_text(value).encode("utf-8")).hexdigest()


def shingles(text: str, size: int = 8) -> set[tuple[str, ...]]:
    words = _WORD_RE.findall(normalize_text(text))
    if len(words) < size:
        return {tuple(words)} if words else set()
    return {tuple(words[i : i + size]) for i in range(len(words) - size + 1)}


def overlaps_frozen(text: str, frozen_shingles: list[set[tuple[str, ...]]]) -> bool:
    candidate = shingles(text)
    if not candidate:
        return False
    for frozen in frozen_shingles:
        if not frozen:
            continue
        shared = len(candidate & frozen)
        if shared and shared / min(len(candidate), len(frozen)) >= 0.5:
            return True
    return False


def load_forbidden_shingles(root: Path = ROOT) -> tuple[list[set[tuple[str, ...]]], list[str]]:
    shingle_sets: list[set[tuple[str, ...]]] = []
    labels: list[str] = []
    for path in (
        root / "benchmark" / "dataset.jsonl",
        root / "benchmark" / "heldout.jsonl",
        root / "data" / "satire_train_extra.jsonl",
    ):
        if not path.is_file():
            continue
        labels.append(str(path.relative_to(root)))
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            text = " ".join(
                str(part)
                for part in (row.get("title") or "", row.get("text") or row.get("headline") or "")
                if part
            )
            if text.strip():
                shingle_sets.append(shingles(text))
    return shingle_sets, labels


def download(url: str, dest: Path, *, no_network: bool = False) -> Path:
    if dest.is_file() and dest.stat().st_size > 0:
        return dest
    if no_network:
        raise FileNotFoundError(
            f"{dest} is not cached; rerun without --no-network or copy the source file there"
        )
    dest.parent.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(
        url,
        headers={"User-Agent": "fake-news-detection-system external benchmark builder"},
    )
    with urllib.request.urlopen(request, timeout=180) as response:
        data = response.read()
    dest.write_bytes(data)
    return dest


def read_delimited(path: Path) -> list[dict]:
    text = path.read_text(encoding="utf-8-sig", errors="replace")
    if path.suffix.lower() == ".tsv":
        delimiter = "\t"
    elif path.suffix.lower() == ".csv":
        delimiter = ","
    else:
        sample = text[:4096]
        delimiter = "\t" if sample.count("\t") > sample.count(",") else ","
    return list(csv.DictReader(io.StringIO(text), delimiter=delimiter))


def read_parquet(path: Path) -> list[dict]:
    try:
        import pandas as pd  # noqa: PLC0415 - optional, only for parquet sources
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(
            "Reading the Portuguese parquet sources needs pandas and pyarrow. "
            "Install requirements-ml.txt or use the committed frozen JSONL."
        ) from exc
    frame = pd.read_parquet(path)
    return frame.where(frame.notna(), None).to_dict(orient="records")


def rows_from_source(source_key: str, raw_dir: Path, *, no_network: bool = False) -> list[dict]:
    source = SOURCES[source_key]
    path = download(source["url"], raw_dir / source["file"], no_network=no_network)
    if path.suffix == ".parquet":
        return read_parquet(path)
    return read_delimited(path)


def _row_text(row: dict, source_key: str) -> str | None:
    """Pick the text column used by a source; ``None`` when missing."""
    if source_key.startswith("xf_"):
        value = row.get("claim")
    elif source_key == "liar2_test":
        value = row.get("statement")
    else:
        value = row.get("text") or row.get("text_no_url")
    if value is None:
        return None
    return normalize_ws(str(value))


def _sort_key(row: dict) -> str:
    text = normalize_text(
        str(
            row.get("statement")
            or row.get("text")
            or row.get("text_no_url")
            or row.get("claim")
            or ""
        )
    )
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def select_candidates(
    rows: list[dict],
    *,
    plan: dict,
    seed: int,
    frozen_shingles: list[set[tuple[str, ...]]],
    seen_text: set[str],
) -> list[tuple[dict, str, str]]:
    """Return selected ``(raw_row, benchmark_label, normalized_text)`` rows."""
    mapping = {str(key).strip().lower(): value for key, value in plan["mapping"].items()}
    filters = plan.get("filter") or {}
    min_chars = int(plan.get("min_chars", 1))
    candidates: dict[str, list[tuple[dict, str, str]]] = {"Fake": [], "Real": []}
    deduped: set[str] = set()
    for row in rows:
        if any(str(row.get(key, "")).strip() != str(value) for key, value in filters.items()):
            continue
        text = _row_text(row, plan["source"])
        if text is None:
            continue
        if len(text) < min_chars:
            continue
        label = mapping.get(str(row.get("label", "")).strip().lower())
        if label is None:
            continue
        fingerprint = text_fingerprint(text)
        if fingerprint in deduped or fingerprint in seen_text:
            continue
        if overlaps_frozen(text, frozen_shingles):
            continue
        deduped.add(fingerprint)
        candidates[label].append((row, label, text))

    rng = random.Random(f"{seed}:{plan['stratum']}:{plan['source']}:{plan['prefix']}")
    selected: list[tuple[dict, str, str]] = []
    for label in ("Fake", "Real"):
        quota = int(plan["quotas"].get(label, 0))
        pool = sorted(candidates[label], key=lambda item: _sort_key(item[0]))
        rng.shuffle(pool)
        selected.extend(pool[:quota])
    selected.sort(key=lambda item: _sort_key(item[0]))
    return selected


def build_items(
    source_rows: dict[str, list[dict]],
    frozen_shingles: list[set[tuple[str, ...]]],
    *,
    seed: int = SEED,
) -> tuple[list[dict], list[dict]]:
    """Build benchmark items and per-plan selection notes from raw source rows."""
    items: list[dict] = []
    notes: list[dict] = []
    seen_text: set[str] = set()
    counters: Counter[str] = Counter()
    for plan in PLAN:
        selected = select_candidates(
            source_rows.get(plan["source"], []),
            plan=plan,
            seed=seed,
            frozen_shingles=frozen_shingles,
            seen_text=seen_text,
        )
        source = SOURCES[plan["source"]]
        for raw, label, text in selected:
            counters[plan["prefix"]] += 1
            item_id = f"{plan['prefix']}-{counters[plan['prefix']]:04d}"
            seen_text.add(text_fingerprint(text))
            original_label = str(raw.get("label", "")).strip()
            item = {
                "id": item_id,
                "stratum": plan["stratum"],
                "dataset": source["dataset"],
                "dataset_page": source["page"],
                "source_file": source["url"],
                "source_split": source["split"],
                "license": source["license"],
                "language": plan["language"],
                "label": label,
                "original_label": original_label,
                "text": text,
                "provenance": plan["note"],
            }
            if plan["source"] == "liar2_test":
                item["statement_date"] = normalize_ws(str(raw.get("date") or ""))
                item["speaker"] = normalize_ws(str(raw.get("speaker") or ""))
            elif not plan["source"].startswith("xf_"):
                title = normalize_ws(str(raw.get("title") or ""))
                if title:
                    item["title"] = title
            else:
                if raw.get("site"):
                    item["source_site"] = str(raw.get("site"))
            items.append(item)
        notes.append(
            {
                "stratum": plan["stratum"],
                "prefix": plan["prefix"],
                "source_dataset": source["dataset"],
                "source_file": source["url"],
                "license": source["license"],
                "language": plan["language"],
                "quotas": plan["quotas"],
                "selected": len(selected),
                "selected_labels": dict(Counter(label for _, label, _ in selected)),
            }
        )
    return items, notes


def dump_jsonl(items: list[dict]) -> str:
    return "".join(
        json.dumps(item, ensure_ascii=False, sort_keys=True) + "\n" for item in items
    )


def build_manifest(items: list[dict], notes: list[dict], frozen_files: list[str]) -> tuple[dict, str]:
    payload = dump_jsonl(items)
    sha = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    by_stratum = Counter(item["stratum"] for item in items)
    by_language = Counter(item["language"] for item in items)
    by_label = Counter(item["label"] for item in items)
    by_dataset = Counter(item["dataset"] for item in items)
    manifest = {
        "name": "FND supplementary external benchmark v1",
        "status": "supplementary external benchmark; NOT the pre-registered v1.0 gate set",
        "not_v1_gate": True,
        "not_v1_gate_reasons": list(NOT_V1_GATE_REASONS),
        "created_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "seed": SEED,
        "sha256": sha,
        "bytes": len(payload.encode("utf-8")),
        "counts": {
            "total": len(items),
            "by_stratum": dict(sorted(by_stratum.items())),
            "by_language": dict(sorted(by_language.items())),
            "by_label": dict(sorted(by_label.items())),
            "by_dataset": dict(sorted(by_dataset.items())),
        },
        "sources": [
            {
                "dataset": source["dataset"],
                "license": source["license"],
                "page": source["page"],
                "file_url": source["url"],
                "split": source["split"],
            }
            for source in SOURCES.values()
        ],
        "selection": {
            "deterministic_seed": SEED,
            "dedupe": "normalized whitespace + casefold SHA-256, first occurrence kept",
            "overlap_check": (
                "8-word shingle overlap >= 0.5 against the frozen repository files excluded "
                "any candidate matching them"
            ),
            "excluded_repository_files": frozen_files,
            "notes": notes,
        },
        "honest_limits": [
            "English items are short PolitiFact statements (LIAR2, 2011-2019), not full news articles; they test claim-level wording, not article-level detection.",
            "English and Portuguese datasets are from before 2021; domain and topic shift from today's news is likely.",
            "Portuguese texts are article bodies without titles; COVID19.BR includes short pieces.",
            "X-Fact claims are fact-checked statements, not full articles; selecting only true/false labels drops mixed/misleading claims.",
            "Hindi and Bengali selections contain no Real items; Real precision is undefined for those languages.",
            "This set cannot substitute for the v1.0 gate set (double annotation, satire strata, domain quotas, article-level Indic items).",
        ],
    }
    return manifest, sha


def run_build(
    *,
    out_dir: Path = DEFAULT_OUT,
    raw_dir: Path = DEFAULT_CACHE,
    no_network: bool = False,
) -> dict:
    source_rows = {
        key: rows_from_source(key, raw_dir, no_network=no_network) for key in SOURCES
    }
    frozen_shingles, frozen_files = load_forbidden_shingles()
    items, notes = build_items(source_rows, frozen_shingles)
    manifest, sha = build_manifest(items, notes, frozen_files)
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = dump_jsonl(items)
    (out_dir / "items.jsonl").write_text(payload, encoding="utf-8")
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return {
        "items_path": str(out_dir / "items.jsonl"),
        "manifest_path": str(out_dir / "manifest.json"),
        "sha256": sha,
        "total": len(items),
        "counts": manifest["counts"],
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default=str(DEFAULT_OUT), help="Output directory")
    parser.add_argument("--raw-dir", default=str(DEFAULT_CACHE), help="Raw download cache")
    parser.add_argument(
        "--no-network",
        action="store_true",
        help="Fail instead of downloading missing raw files",
    )
    parser.add_argument("--json", action="store_true", help="Print result as JSON")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        result = run_build(
            out_dir=Path(args.out),
            raw_dir=Path(args.raw_dir),
            no_network=args.no_network,
        )
    except Exception as exc:  # noqa: BLE001 - CLI boundary
        print(f"External benchmark build failed: {exc}", file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print(
            f"Wrote {result['items_path']} ({result['total']} items, sha256 {result['sha256']})"
        )
        print(f"Wrote {result['manifest_path']}")
        print(json.dumps(result["counts"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
