"""Text rows shared by the command line and batch HTTP endpoint."""

from __future__ import annotations

import csv
import io
import json
from collections.abc import Iterator
from itertools import count

MIN_ARTICLE_CHARS = 40
MAX_BATCH_ITEMS = 50
JSONL_TYPES = ("application/x-ndjson", "application/jsonl", "application/ndjson")
Row = tuple[dict, str, str | None]


def _item(item: object, number: int) -> Row:
    row: dict = {"line": number}
    if not isinstance(item, dict):
        return row, "", 'Expected a JSON object with a "text" field.'
    if "id" in item:
        row["id"] = item["id"]
    text = item.get("text", "")
    if not isinstance(text, str):
        return row, "", 'The "text" field must be a string.'
    return row, text.strip(), None


def parse_line(line: str, number: int) -> Row:
    """A CLI input line may be plain article text, including a bracketed headline."""
    row = {"line": number}
    if not line.startswith(("{", "[")):
        return row, line, None
    try:
        item = json.loads(line)
    except json.JSONDecodeError as exc:
        if line.startswith("["):
            return row, line, None
        return row, "", f"Line is not valid JSON: {exc.msg}."
    except (ValueError, RecursionError):
        return row, "", "Line is not valid JSON."
    return _item(item, number)


def iter_rows(body: str, mimetype: str) -> Iterator[Row]:
    if mimetype in JSONL_TYPES:
        for number, line in enumerate(io.StringIO(body, newline=None), start=1):
            if line.strip():
                yield parse_line(line.strip(), number)
    elif mimetype == "text/csv":
        reader = csv.DictReader(io.StringIO(body, newline=""), strict=True)
        fields = reader.fieldnames or []
        if "text" not in fields or len(fields) != len(set(fields)):
            raise ValueError("Expected a CSV header with a text column and unique names.")
        for number in count(1):
            try:
                item = next(reader)
            except StopIteration:
                break
            except csv.Error:
                yield {"line": number}, "", "Invalid CSV record."
                continue
            row, text, error = _item(item, number)
            yield row, text, "Too many CSV fields." if None in item else error
    else:
        payload = json.loads(body)
        if not isinstance(payload, dict) or not isinstance(payload.get("items"), list):
            raise ValueError("Expected an object with an items array.")
        for number, item in enumerate(payload["items"], start=1):
            yield _item(item, number)
