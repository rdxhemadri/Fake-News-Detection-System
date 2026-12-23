#!/usr/bin/env python3
"""Build a local SQLite fact-check index from the open ClaimReview feed.

The Data Commons feed is free, keyless and CC BY 4.0, but it is about 200 MB.
Download it once, then build a small local index for offline lookups:

    python scripts/build_factcheck_db.py --feed data/claimreview.json --db data/factcheck.db
    # or download the feed in one step:
    python scripts/build_factcheck_db.py --download --db data/factcheck.db

Then start the app with:

    export FND_FACTCHECK_INDEX=./data/factcheck.db

Optional: ``pip install ijson`` lets the script stream-parse the feed with
less memory. Without it the whole JSON file is loaded into memory.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from collections.abc import Iterator
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fnd import factcheck_index  # noqa: E402

DEFAULT_URL = "https://storage.googleapis.com/datacommons-feeds/factcheck/latest/data.json"


def _download(url: str, target: Path) -> None:
    import requests  # noqa: PLC0415

    target.parent.mkdir(parents=True, exist_ok=True)
    with requests.get(url, stream=True, timeout=120) as response:
        response.raise_for_status()
        with target.open("wb") as handle:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    handle.write(chunk)


def _load_feed(path: Path) -> Iterator[dict]:
    try:
        import ijson  # noqa: PLC0415 - optional streaming parser
    except ImportError:
        pass
    else:
        with path.open("rb") as handle:
            elements = ijson.items(handle, "dataFeedElement.item")
            for first in elements:
                yield first
                yield from elements
                return

    with path.open(encoding="utf-8") as handle:
        feed = json.load(handle)
    if isinstance(feed, dict):
        yield from feed.get("dataFeedElement", [feed]) or []
    elif isinstance(feed, list):
        yield from feed


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--feed", help="Path to a downloaded ClaimReview JSON file")
    source.add_argument("--download", action="store_true", help="Download the feed first")
    parser.add_argument("--url", default=DEFAULT_URL, help="Feed URL for --download")
    parser.add_argument("--db", default="data/factcheck.db", help="Output SQLite path")
    args = parser.parse_args()

    temp_name = ""
    try:
        if args.download:
            with tempfile.NamedTemporaryFile(delete=False, suffix=".json") as handle:
                temp_name = handle.name
            feed_path = Path(temp_name)
            print(f"Downloading {args.url} ...")
            _download(args.url, feed_path)
        else:
            feed_path = Path(args.feed)
        count = factcheck_index.build_index(_load_feed(feed_path), args.db)
        print(f"Indexed {count} ClaimReview items into {args.db}")
        return 0
    finally:
        if temp_name:
            Path(temp_name).unlink(missing_ok=True)


if __name__ == "__main__":
    raise SystemExit(main())
