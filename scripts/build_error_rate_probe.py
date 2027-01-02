#!/usr/bin/env python3
"""Collect a frozen RSS probe for error-rate and false-positive measurement.

The probe has three strata, each labelled by the publishing section rather than
by a classifier or a single annotator:

- ``news``: general reporting feeds (BBC News, The Conversation, The Hindu
  National). These are real news articles and should not be labelled Fake.
- ``opinion``: opinion, editorial and columns feeds (The Hindu Opinion,
  Editorial and Columns, New York Times Opinion). Opinion is legitimate
  non-fake content and should not be labelled Fake or Satire.
- ``satire``: satire publications (The Onion, The Beaverton, The Chaser,
  ClickHole). A good pipeline labels these Satire; labelling them Fake is a
  false positive that harms trust.

Each item is the RSS/Atom title plus summary/description as published at
collection time, stored with its source URL, feed URL, label source, license
note and collection timestamp. The frozen file is the artifact to evaluate;
feeds change over time, so rebuilding later produces a new snapshot.

This probe is **not** the v1.0 held-out gate set: it has no double annotation,
no fake-news stratum (Real/Fake precision and recall come from the external
benchmark and the planned gate set), and its labels are section-based.

Examples::

    python scripts/build_error_rate_probe.py --out benchmark/error_rates
    python scripts/build_error_rate_probe.py --out /tmp/probe --quota-scale 0.2
"""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import random
import re
import sys
import urllib.request
import xml.etree.ElementTree as ET
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUT = ROOT / "benchmark" / "error_rates"
SEED = 42
USER_AGENT = "fnd-error-rate-probe/1.0 (+https://github.com/rdxhemadri/Fake-News-Detection-System)"

# Licenses are recorded for attribution only; publisher feed metadata remains
# the publisher's copyright and is used here for non-commercial evaluation.
_RSS_LICENSE = "publisher RSS metadata (attribution; evaluation use; takedown on request)"

FEEDS: tuple[dict, ...] = (
    {
        "name": "bbc_news",
        "source_name": "BBC News",
        "category": "news",
        "url": "https://feeds.bbci.co.uk/news/rss.xml",
        "quota": 30,
        "license": _RSS_LICENSE,
    },
    {
        "name": "the_conversation",
        "source_name": "The Conversation",
        "category": "news",
        "url": "https://theconversation.com/articles.atom",
        "quota": 30,
        "license": "CC BY-ND 4.0 (The Conversation)",
    },
    {
        "name": "the_hindu_national",
        "source_name": "The Hindu (National)",
        "category": "news",
        "url": "https://www.thehindu.com/news/national/feeder/default.rss",
        "quota": 20,
        "license": _RSS_LICENSE,
    },
    {
        "name": "the_hindu_opinion",
        "source_name": "The Hindu (Opinion)",
        "category": "opinion",
        "url": "https://www.thehindu.com/opinion/feeder/default.rss",
        "quota": 20,
        "license": _RSS_LICENSE,
    },
    {
        "name": "the_hindu_editorial",
        "source_name": "The Hindu (Editorial)",
        "category": "opinion",
        "url": "https://www.thehindu.com/opinion/editorial/feeder/default.rss",
        "quota": 20,
        "license": _RSS_LICENSE,
    },
    {
        "name": "the_hindu_columns",
        "source_name": "The Hindu (Columns)",
        "category": "opinion",
        "url": "https://www.thehindu.com/opinion/columns/feeder/default.rss",
        "quota": 10,
        "license": _RSS_LICENSE,
    },
    {
        "name": "nyt_opinion",
        "source_name": "The New York Times (Opinion)",
        "category": "opinion",
        "url": "https://rss.nytimes.com/services/xml/rss/nyt/Opinion.xml",
        "quota": 10,
        "license": _RSS_LICENSE,
    },
    {
        "name": "the_onion",
        "source_name": "The Onion",
        "category": "satire",
        "url": "https://www.theonion.com/rss",
        "quota": 10,
        "license": _RSS_LICENSE,
    },
    {
        "name": "the_beaverton",
        "source_name": "The Beaverton",
        "category": "satire",
        "url": "https://www.thebeaverton.com/feed/",
        "quota": 10,
        "license": _RSS_LICENSE,
    },
    {
        "name": "the_chaser",
        "source_name": "The Chaser",
        "category": "satire",
        "url": "https://www.chaser.com.au/feed/",
        "quota": 10,
        "license": _RSS_LICENSE,
    },
    {
        "name": "clickhole",
        "source_name": "ClickHole",
        "category": "satire",
        "url": "https://clickhole.com/feed/",
        "quota": 10,
        "license": _RSS_LICENSE,
    },
)

CATEGORIES = ("news", "opinion", "satire")
ID_PREFIX = {"news": "NEWS", "opinion": "OP", "satire": "SAT"}
MIN_TITLE_CHARS = 12
MIN_SUMMARY_CHARS = 20
MIN_TEXT_CHARS = 80

_TAG_RE = re.compile(r"<[^>]+>")
_WS_RE = re.compile(r"\s+")
_WORD_RE = re.compile(r"\w+", re.UNICODE)

FORBIDDEN_FILES = (
    "benchmark/dataset.jsonl",
    "benchmark/heldout.jsonl",
    "benchmark/external/items.jsonl",
    "data/satire_train_extra.jsonl",
)


def clean_text(value: str) -> str:
    """Strip HTML tags, unescape entities and collapse whitespace."""
    text = html.unescape(str(value or ""))
    text = _TAG_RE.sub(" ", text)
    text = html.unescape(text)
    return _WS_RE.sub(" ", text).strip()


def _local(tag: str) -> str:
    return str(tag).rsplit("}", 1)[-1].lower()


def parse_feed(payload: bytes | str) -> list[dict]:
    """Return title/summary/link rows from an RSS 2.0 or Atom feed."""
    if isinstance(payload, str):
        payload = payload.encode("utf-8")
    try:
        root = ET.fromstring(payload)
    except ET.ParseError:
        return []
    rows: list[dict] = []
    for entry in root.iter():
        if _local(entry.tag) not in {"item", "entry"}:
            continue
        title = ""
        summary = ""
        content_text = ""
        link = ""
        published = ""
        for child in entry:
            tag = _local(child.tag)
            if tag == "title" and not title:
                title = clean_text("".join(child.itertext()))
            elif tag in {"description", "summary"} and not summary:
                summary = clean_text("".join(child.itertext()))
            elif tag == "content" and not content_text:
                content_text = clean_text("".join(child.itertext()))
            elif tag == "link" and not link:
                href = str(child.attrib.get("href") or "").strip()
                text = clean_text("".join(child.itertext()))
                candidate = href or text
                if candidate.startswith(("http://", "https://")):
                    link = candidate
            elif tag in {"pubdate", "published", "updated"} and not published:
                published = clean_text("".join(child.itertext()))
        if title and link:
            rows.append(
                {
                    "title": title,
                    "summary": summary or content_text,
                    "link": link,
                    "published": published,
                }
            )
    return rows


def normalize_for_key(text: str) -> str:
    return _WS_RE.sub(" ", str(text or "").casefold()).strip()


def text_sha256(text: str) -> str:
    return hashlib.sha256(normalize_for_key(text).encode("utf-8")).hexdigest()


def shingles(text: str, size: int = 8) -> set[tuple[str, ...]]:
    words = _WORD_RE.findall(normalize_for_key(text))
    if len(words) < size:
        return {tuple(words)} if words else set()
    return {tuple(words[i : i + size]) for i in range(len(words) - size + 1)}


def load_forbidden_shingles(root: Path = ROOT) -> tuple[list[set[tuple[str, ...]]], list[str]]:
    frozen: list[set[tuple[str, ...]]] = []
    labels: list[str] = []
    for relative in FORBIDDEN_FILES:
        path = root / relative
        if not path.is_file():
            continue
        labels.append(relative)
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            text = " ".join(
                str(part)
                for part in (
                    row.get("title") or "",
                    row.get("text") or row.get("summary") or row.get("headline") or "",
                )
                if part
            )
            if text.strip():
                frozen.append(shingles(text))
    return frozen, labels


def overlaps_frozen(text: str, frozen: list[set[tuple[str, ...]]]) -> bool:
    candidate = shingles(text)
    if not candidate:
        return False
    for existing in frozen:
        if not existing:
            continue
        shared = len(candidate & existing)
        if shared and shared / min(len(candidate), len(existing)) >= 0.5:
            return True
    return False


def eligible_rows(
    rows: list[dict],
    *,
    seen_hashes: set[str],
    seen_links: set[str],
    frozen: list[set[tuple[str, ...]]],
) -> list[dict]:
    """Filter one feed's rows to usable, unique, non-overlapping items."""
    selected: list[dict] = []
    local_hashes: set[str] = set()
    local_links: set[str] = set()
    for row in rows:
        title = clean_text(row.get("title") or "")
        summary = clean_text(row.get("summary") or "")
        link = str(row.get("link") or "").strip()
        text = f"{title}\n\n{summary}".strip()
        if len(title) < MIN_TITLE_CHARS or len(summary) < MIN_SUMMARY_CHARS:
            continue
        if len(text) < MIN_TEXT_CHARS or not link.startswith(("http://", "https://")):
            continue
        digest = text_sha256(text)
        key_link = link.split("#", 1)[0]
        if (
            digest in seen_hashes
            or key_link in seen_links
            or digest in local_hashes
            or key_link in local_links
        ):
            continue
        if overlaps_frozen(text, frozen):
            continue
        local_hashes.add(digest)
        local_links.add(key_link)
        selected.append(
            {
                "title": title,
                "summary": summary,
                "text": text,
                "link": link,
                "published": str(row.get("published") or ""),
                "key": digest,
            }
        )
    return selected


def build_items(
    raw_feeds: dict[str, bytes | str],
    *,
    seed: int = SEED,
    collected_at: str = "",
    feeds: tuple[dict, ...] = FEEDS,
    frozen: list[set[tuple[str, ...]]] | None = None,
) -> tuple[list[dict], dict]:
    """Build frozen items and a manifest from raw feed payloads."""
    collected_at = collected_at or datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    if frozen is None:
        frozen, _labels = load_forbidden_shingles()
    seen_hashes: set[str] = set()
    seen_links: set[str] = set()
    items: list[dict] = []
    feed_meta: list[dict] = []
    counters = {category: 0 for category in CATEGORIES}

    for feed in feeds:
        payload = raw_feeds.get(feed["name"], b"")
        rows = parse_feed(payload)
        candidates = eligible_rows(
            rows, seen_hashes=seen_hashes, seen_links=seen_links, frozen=frozen
        )
        rng = random.Random(f"{seed}:{feed['name']}")
        rng.shuffle(candidates)
        chosen = candidates[: int(feed["quota"])]
        for row in chosen:
            seen_hashes.add(row["key"])
            seen_links.add(row["link"].split("#", 1)[0])
            category = feed["category"]
            counters[category] += 1
            items.append(
                {
                    "id": f"ERR-{ID_PREFIX[category]}-{counters[category]:03d}",
                    "category": category,
                    "source": feed["name"],
                    "source_name": feed["source_name"],
                    "source_url": row["link"],
                    "source_feed": feed["url"],
                    "published": row["published"],
                    "collected_at": collected_at,
                    "language": "en",
                    "title": row["title"],
                    "summary": row["summary"],
                    "text": row["text"],
                    "license": feed["license"],
                    "label_source": f"publisher section ({category})",
                }
            )
        feed_meta.append(
            {
                "name": feed["name"],
                "source_name": feed["source_name"],
                "category": feed["category"],
                "url": feed["url"],
                "license": feed["license"],
                "quota": int(feed["quota"]),
                "items_in_feed": len(rows),
                "eligible_after_filters": len(candidates),
                "selected": len(chosen),
            }
        )

    manifest = {
        "schema": "fnd.error_rate_probe.v1",
        "version": "1.0.0",
        "not_v1_gate": True,
        "description": (
            "Frozen RSS probe (news, opinion, satire) for false-positive and "
            "error-rate measurement. Not the v1.0 release gate."
        ),
        "collected_at": collected_at,
        "seed": seed,
        "categories": list(CATEGORIES),
        "counts": {
            "total": len(items),
            "by_category": {
                category: sum(1 for item in items if item["category"] == category)
                for category in CATEGORIES
            },
            "by_source": {
                feed["name"]: sum(1 for item in items if item["source"] == feed["name"])
                for feed in feeds
            },
        },
        "feeds": feed_meta,
        "selection": {
            "eligibility": (
                f"title >= {MIN_TITLE_CHARS} chars, summary >= {MIN_SUMMARY_CHARS} chars, "
                f"combined text >= {MIN_TEXT_CHARS} chars"
            ),
            "dedupe": "case-folded text sha256 and normalized source URL",
            "overlap_guard": (
                "excluded if 8-word shingles overlap an existing frozen repository "
                "item by at least 50% of the shorter set"
            ),
            "sampling": (
                "eligible items per feed shuffled with seed+f'{feed name}' and "
                "truncated to the per-feed quota"
            ),
            "overlap_checked_against": list(FORBIDDEN_FILES),
        },
        "not_v1_gate_reasons": [
            "Section labels only (news/opinion/satire from publisher feeds), not human double annotation with adjudication.",
            "No fake-news stratum: Real/Fake precision and recall are measured on the supplementary external benchmark and the planned v1.0 gate set.",
            "Short RSS title+summary text, not full article bodies; this is a harder headline/dek setting.",
            "Single snapshot; RSS feeds change continuously, so the frozen items carry the collection timestamp.",
            "No verified domain quotas; per-feed quotas are heuristic, and Wilson 95% intervals are wide at these sample sizes.",
        ],
        "honest_limits": [
            "The Onion headlines appear in the public News Headlines Dataset used to train the satire models; the other satire feeds are unseen publications, and all items are current 2027 feed entries.",
            "Opinion is legitimate non-fake content; a Fake label on it is a false positive, but it is not a factual claim that should be rated Real or Fake in journalism.",
            "The Conversation items are CC BY-ND 4.0; other items are RSS metadata under publisher copyright, included for attributed non-commercial evaluation with takedown on request.",
            "Small per-source quotas mean per-source rates are noisy; aggregate rates and Wilson intervals are the primary reporting level.",
        ],
    }
    return items, manifest


def fetch_feed(url: str, *, timeout: float = 25.0) -> bytes:
    request = urllib.request.Request(
        url,
        headers={"User-Agent": USER_AGENT, "Accept": "application/rss+xml, application/atom+xml, application/xml, text/xml"},
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:  # noqa: S310 - fixed public feed URLs
        return response.read()


def dump_jsonl(rows: list[dict]) -> str:
    return "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default=str(DEFAULT_OUT), help="Output directory")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument(
        "--quota-scale",
        type=float,
        default=1.0,
        help="Scale every per-feed quota (e.g. 0.2 for a quick smoke probe)",
    )
    parser.add_argument("--force", action="store_true", help="Overwrite existing files")
    args = parser.parse_args(argv)

    out = Path(args.out)
    if (out / "items.jsonl").exists() and not args.force:
        print(
            f"{out / 'items.jsonl'} already exists; pass --force to replace the frozen probe.",
            file=sys.stderr,
        )
        return 2

    feeds = tuple(
        {**feed, "quota": max(1, round(int(feed["quota"]) * args.quota_scale))}
        for feed in FEEDS
    )
    raw: dict[str, bytes] = {}
    for feed in feeds:
        try:
            raw[feed["name"]] = fetch_feed(feed["url"])
        except Exception as exc:  # noqa: BLE001 - report and continue with other feeds
            print(f"warning: could not fetch {feed['name']} ({feed['url']}): {exc}", file=sys.stderr)
            raw[feed["name"]] = b""
    items, manifest = build_items(
        raw, seed=args.seed, feeds=feeds, frozen=load_forbidden_shingles()[0]
    )
    payload = dump_jsonl(items)
    manifest["sha256"] = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    out.mkdir(parents=True, exist_ok=True)
    (out / "items.jsonl").write_text(payload, encoding="utf-8")
    (out / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(
        f"Wrote {len(items)} items to {out / 'items.jsonl'} "
        f"(sha256 {manifest['sha256']})"
    )
    print("Counts:", json.dumps(manifest["counts"]["by_category"]))
    return 0 if items else 1


if __name__ == "__main__":
    raise SystemExit(main())
