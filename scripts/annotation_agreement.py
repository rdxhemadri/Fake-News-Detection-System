#!/usr/bin/env python3
"""Compute inter-annotator agreement for the v1.0 held-out evaluation set.

Reads long-format labels (CSV or JSONL with item id, annotator id and label
columns) and reports Krippendorff's alpha, pairwise percent agreement and the
list of items where annotators disagreed. No network or model is needed.

Example::

    python scripts/annotation_agreement.py \
      --input annotations.csv \
      --output benchmark/evaluation/agreement.json \
      --markdown benchmark/evaluation/agreement.md
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

UNIT_KEYS = ("item_id", "id", "unit", "article_id")
ANNOTATOR_KEYS = ("annotator", "annotator_id", "coder", "rater")
LABEL_KEYS = ("label", "expected_label", "rating")
DEFAULT_ORDER = ("Real", "Satire", "Fake")
LABEL_ALIASES = {
    "real": "Real",
    "true": "Real",
    "satire": "Satire",
    "satirical": "Satire",
    "fake": "Fake",
    "hoax": "Fake",
    "false": "Fake",
}


def normalize_label(value: object) -> str:
    """Map common spellings to the canonical Real / Fake / Satire labels."""
    text = str(value or "").strip()
    if not text:
        raise ValueError("label is empty")
    canonical = LABEL_ALIASES.get(text.lower())
    if canonical is None:
        raise ValueError(f"unknown label {text!r}; expected Real, Fake or Satire")
    return canonical


def load_annotations(path: str | Path) -> list[dict[str, str]]:
    """Load long-format annotations from CSV/TSV or JSONL."""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".jsonl":
        rows = []
        for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"line {line_number}: invalid JSON: {exc}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"line {line_number}: expected an object")
            rows.append(row)
    else:
        delimiter = "\t" if suffix == ".tsv" else ","
        with path.open(encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle, delimiter=delimiter))
    records = []
    for index, row in enumerate(rows, 1):
        lowered = {str(key).strip().lower(): value for key, value in row.items()}
        unit = next((lowered[key] for key in UNIT_KEYS if lowered.get(key)), "")
        annotator = next(
            (lowered[key] for key in ANNOTATOR_KEYS if lowered.get(key)), ""
        )
        label_value = next((lowered[key] for key in LABEL_KEYS if lowered.get(key)), "")
        if not str(unit).strip() or not str(annotator).strip():
            raise ValueError(f"row {index}: item_id and annotator are required")
        try:
            label = normalize_label(label_value)
        except ValueError as exc:
            raise ValueError(f"row {index}: {exc}") from exc
        records.append(
            {
                "item_id": str(unit).strip(),
                "annotator": str(annotator).strip(),
                "label": label,
            }
        )
    if not records:
        raise ValueError("no annotation rows found")
    return records


def group_units(records: list[dict[str, str]]) -> dict[str, dict[str, str]]:
    """Group labels by item; a repeated (item, annotator) is an error."""
    units: dict[str, dict[str, str]] = defaultdict(dict)
    for record in records:
        item_id = record["item_id"]
        annotator = record["annotator"]
        if annotator in units[item_id]:
            raise ValueError(
                f"annotator {annotator!r} labelled item {item_id!r} more than once"
            )
        units[item_id][annotator] = record["label"]
    return dict(units)


def _distance(level: str, labels: list[str], marginals: list[int], total: int):
    """Return the pairwise difference function for nominal or ordinal alpha."""
    if level == "nominal":
        return lambda c, k: 0.0 if c == k else 1.0

    def ordinal(c: int, k: int) -> float:
        if c == k:
            return 0.0
        low, high = sorted((c, k))
        cumulative = sum(marginals[low : high + 1]) - (marginals[low] + marginals[high]) / 2.0
        return (cumulative / max(1, total - 1)) ** 2

    return ordinal


def krippendorff_alpha(
    units: dict[str, dict[str, str]],
    *,
    level: str = "ordinal",
    order: tuple[str, ...] = DEFAULT_ORDER,
) -> dict:
    """Compute Krippendorff's alpha from ``{item_id: {annotator: label}}``.

    ``level`` is ``"ordinal"`` (the metric fixed by the evaluation protocol) or
    ``"nominal"``. ``order`` gives the ordinal category order.
    """
    if level not in {"nominal", "ordinal"}:
        raise ValueError("level must be 'nominal' or 'ordinal'")
    order_index = {label: index for index, label in enumerate(order)}
    usable: list[list[int]] = []
    for item_id, ratings in units.items():
        if len(ratings) < 2:
            continue
        try:
            usable.append([order_index[ratings[annotator]] for annotator in sorted(ratings)])
        except KeyError as exc:
            raise ValueError(f"item {item_id!r}: label {exc.args[0]!r} is not in order") from exc
    if not usable:
        raise ValueError("at least one item with two or more ratings is required")

    category_count = len(order)
    coincidence = [[0.0] * category_count for _ in range(category_count)]
    for values in usable:
        counts = Counter(values)
        m = len(values)
        for c in range(category_count):
            for k in range(category_count):
                if c == k:
                    coincidence[c][k] += counts[c] * (counts[c] - 1) / (m - 1)
                else:
                    coincidence[c][k] += counts[c] * counts[k] / (m - 1)
    total = sum(sum(row) for row in coincidence)
    marginals = [sum(row) for row in coincidence]
    distance = _distance(level, list(order), marginals, total)
    observed = sum(
        coincidence[c][k] * distance(c, k)
        for c in range(category_count)
        for k in range(category_count)
    ) / total
    expected = sum(
        marginals[c] * marginals[k] * distance(c, k)
        for c in range(category_count)
        for k in range(category_count)
    ) / (total * (total - 1)) if total > 1 else 0.0
    if expected == 0.0:
        alpha = 1.0 if observed == 0.0 else 0.0
        constant = True
    else:
        alpha = 1.0 - observed / expected
        constant = False
    return {
        "alpha": round(alpha, 4),
        "level": level,
        "order": list(order),
        "items_used": len(usable),
        "ratings_used": sum(len(values) for values in usable),
        "constant_ratings": constant,
    }


def pairwise_agreement(units: dict[str, dict[str, str]]) -> float | None:
    """Pooled pairwise percent agreement over items with two or more ratings."""
    agree = 0
    pairs = 0
    for ratings in units.values():
        values = list(ratings.values())
        if len(values) < 2:
            continue
        for left, right in combinations(values, 2):
            pairs += 1
            if left == right:
                agree += 1
    return round(agree / pairs, 4) if pairs else None


def build_report(
    records: list[dict[str, str]],
    *,
    level: str = "ordinal",
    order: tuple[str, ...] = DEFAULT_ORDER,
) -> dict:
    units = group_units(records)
    result = krippendorff_alpha(units, level=level, order=order)
    per_annotator = Counter(record["annotator"] for record in records)
    label_counts = Counter(record["label"] for record in records)
    disagreements = []
    for item_id in sorted(units):
        ratings = units[item_id]
        if len(ratings) >= 2 and len(set(ratings.values())) > 1:
            disagreements.append(
                {"item_id": item_id, "ratings": dict(sorted(ratings.items()))}
            )
    return {
        "items_total": len(units),
        "items_multi_rated": sum(1 for ratings in units.values() if len(ratings) >= 2),
        "items_single_rated": sum(1 for ratings in units.values() if len(ratings) == 1),
        "annotators": dict(sorted(per_annotator.items())),
        "label_counts": dict(sorted(label_counts.items())),
        "pairwise_agreement": pairwise_agreement(units),
        "disagreements": disagreements,
        **result,
    }


def render_markdown(report: dict) -> str:
    lines = [
        "# Annotation agreement report",
        "",
        f"- Annotators: {', '.join(report['annotators']) or '-'}",
        f"- Items: {report['items_total']} total, {report['items_multi_rated']} multi-rated, "
        f"{report['items_single_rated']} single-rated",
        f"- Ratings: {report['ratings_used']} ({report['label_counts']})",
        f"- Krippendorff's alpha ({report['level']}, order {' < '.join(report['order'])}): "
        f"**{report['alpha']}**",
        f"- Pairwise agreement: {report['pairwise_agreement']}",
        "",
    ]
    if report["constant_ratings"]:
        lines += [
            "> All usable ratings were identical, so alpha is reported as 1.0 by convention "
            "and is not informative.",
            "",
        ]
    lines += [
        "The pre-registered protocol requires ordinal alpha >= 0.67 reported **before** "
        "adjudication (see `benchmark/evaluation/protocol.json`).",
        "",
        "## Disagreements",
        "",
    ]
    if not report["disagreements"]:
        lines.append("None.")
    else:
        lines += ["| Item | Ratings |", "| --- | --- |"]
        for row in report["disagreements"]:
            ratings = ", ".join(f"{who}={label}" for who, label in row["ratings"].items())
            lines.append(f"| {row['item_id']} | {ratings} |")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input", required=True, help="CSV, TSV or JSONL label file")
    parser.add_argument("--output", help="Write the JSON report to this path")
    parser.add_argument("--markdown", help="Write a Markdown report to this path")
    parser.add_argument("--level", choices=("ordinal", "nominal"), default="ordinal")
    parser.add_argument(
        "--order",
        default=",".join(DEFAULT_ORDER),
        help="Comma-separated ordinal category order (default: Real,Satire,Fake)",
    )
    parser.add_argument(
        "--min-alpha",
        type=float,
        default=None,
        help="Exit non-zero when alpha is below this threshold",
    )
    args = parser.parse_args(argv)
    order = tuple(part.strip() for part in args.order.split(",") if part.strip())
    if set(order) != {"Real", "Fake", "Satire"}:
        parser.error("--order must contain Real, Fake and Satire exactly once")
    try:
        records = load_annotations(args.input)
        report = build_report(records, level=args.level, order=order)
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    text = json.dumps(report, indent=2, ensure_ascii=False) + "\n"
    if args.output:
        Path(args.output).write_text(text, encoding="utf-8")
        print(f"Wrote {args.output}")
    else:
        print(text, end="")
    if args.markdown:
        Path(args.markdown).write_text(render_markdown(report), encoding="utf-8")
        print(f"Wrote {args.markdown}")
    if args.min_alpha is not None and report["alpha"] < args.min_alpha:
        print(
            f"Alpha {report['alpha']} is below required {args.min_alpha}",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
