#!/usr/bin/env python3
"""Compute calibration numbers for the saved 50-item benchmark run.

Reads ``benchmark/results.json`` (the per-item output of ``run_benchmark.py``)
and reports top-label expected calibration error (ECE), Brier score and the
full reliability-bin table for every stage, overall and per expected category.
This is a diagnostic on a small development benchmark, **not** the v1.0
held-out evaluation gate (see ``docs/EVALUATION_GATE.md``).

Usage::

    python benchmark/calibrate.py
    python benchmark/calibrate.py --output benchmark/CALIBRATION.md
    python benchmark/calibrate.py --format json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fnd import evaluation  # noqa: E402

STAGES = ("pipeline", "transformer", "legacy", "web")
STAGE_NAMES = {
    "pipeline": "Full pipeline",
    "transformer": "RoBERTa",
    "legacy": "TF-IDF fallback",
    "web": "Live web check",
}
CATEGORIES = (
    ("real", "Real items"),
    ("hoax", "Hoax items"),
    ("satire", "Satire items"),
)


def _answered_row(stage_result: dict, expected: str) -> dict | None:
    """Convert one stage result into the evaluation row shape, or skip it."""
    label = evaluation.normalize_label(stage_result.get("label"))
    confidence = stage_result.get("confidence")
    if label is None or not isinstance(confidence, (int, float)) or isinstance(confidence, bool):
        return None
    if not 0.0 <= float(confidence) <= 100.0:
        return None
    return {
        "expected": expected,
        "predicted": label,
        "answered": True,
        "confidence": float(confidence),
        "correct": label == expected,
    }


def _summary(rows: list[dict], total: int) -> dict:
    calibration = evaluation.calibration_metrics(rows)
    answered = len(rows)
    correct = sum(1 for row in rows if row["correct"])
    return {
        "answered": answered,
        "total": total,
        "coverage": round(answered / total, 4) if total else 0.0,
        "accuracy_answered": round(correct / answered, 4) if answered else None,
        "accuracy_all": round(correct / total, 4) if total else None,
        "ece": calibration["ece"],
        "brier": calibration["brier"],
        "reliability": calibration["reliability"],
    }


def compute_calibration(results_doc: dict) -> dict:
    """Return calibration metrics for every stage in a results document."""
    items = results_doc.get("results") or []
    stages: dict[str, dict] = {}
    for stage in STAGES:
        all_rows: list[dict] = []
        per_category: dict[str, list[dict]] = {category: [] for category, _ in CATEGORIES}
        for item in items:
            stage_result = item.get(stage)
            if not isinstance(stage_result, dict):
                continue
            expected = evaluation.normalize_label(item.get("expected"))
            if expected is None:
                continue
            row = _answered_row(stage_result, expected)
            if row is None:
                continue
            all_rows.append(row)
            category = str(item.get("category") or "")
            if category in per_category:
                per_category[category].append(row)
        stages[stage] = {
            "name": STAGE_NAMES[stage],
            "overall": _summary(all_rows, len(items)),
            "categories": {
                category: _summary(per_category[category], sum(
                    1 for item in items if str(item.get("category") or "") == category
                ))
                for category, _ in CATEGORIES
            },
        }
    return {
        "generated_from": results_doc.get("dataset", "benchmark/dataset.jsonl"),
        "source_generated_at": results_doc.get("generated_at", ""),
        "source_environment": results_doc.get("environment", ""),
        "source_web_enabled": results_doc.get("web_enabled"),
        "item_count": len(items),
        "stages": stages,
    }


def _fmt(value: float | None, digits: int = 3) -> str:
    if value is None:
        return "-"
    return f"{value:.{digits}f}"


def _pct(value: float | None) -> str:
    if value is None:
        return "-"
    return f"{value * 100:.1f}%"


def render_markdown(report: dict) -> str:
    items = report["item_count"]
    lines = [
        "# Calibration report: 50-item benchmark",
        "",
        "Generated from the saved development benchmark run "
        f"(`{report['generated_from']}`, run {report['source_generated_at'] or 'unknown'}).",
        "Recompute with `python benchmark/calibrate.py --output benchmark/CALIBRATION.md`.",
        "",
        "> **Diagnostic only, not the v1.0 gate.** These numbers come from the small",
        "> 50-item development benchmark that also informed earlier feature work. They",
        f"> are not an independent accuracy claim and n={items} makes ECE/Brier noisy.",
        "> The independent held-out evaluation is gated by the pre-registered protocol",
        "> in `docs/EVALUATION_GATE.md` and needs the frozen set (#138).",
        "",
        "## How to read this",
        "",
        "- Only answered items (a Real/Fake/Satire label with a 0-100 confidence) enter",
        "  ECE and Brier; items with no clear answer are counted in coverage instead.",
        "- **Correct** means the stage label equals the item's expected label. This is",
        "  stricter for satire than `benchmark/REPORT.md`'s failure-analysis scoring",
        "  (which counts satire as a hit whenever it is not flagged Fake).",
        "- **ECE** is top-label expected calibration error over 10 equal-width bins:",
        "  the average gap between confidence and accuracy, weighted by bin size.",
        "- **Brier** is the mean squared error between confidence (0-1) and whether the",
        "  top label was correct (1) or wrong (0). Lower is better for both.",
        "- Confidence is the model's raw score, not a fitted probability. Nothing here",
        "  changes the runtime confidence; fitting a calibration curve is separate work.",
        "",
        "## Summary (all answered items)",
        "",
        "| Stage | Answered / total | Coverage | Accuracy (answered) | Accuracy (all) | ECE | Brier |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for stage in STAGES:
        data = report["stages"][stage]
        overall = data["overall"]
        lines.append(
            f"| {data['name']} | {overall['answered']} / {overall['total']} | "
            f"{_pct(overall['coverage'])} | {_pct(overall['accuracy_answered'])} | "
            f"{_pct(overall['accuracy_all'])} | {_fmt(overall['ece'])} | "
            f"{_fmt(overall['brier'])} |"
        )

    lines += [
        "",
        "## By expected category",
        "",
        "| Stage | Category | Answered / total | Accuracy (answered) | ECE | Brier |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for stage in STAGES:
        data = report["stages"][stage]
        for category, category_name in CATEGORIES:
            row = data["categories"][category]
            lines.append(
                f"| {data['name']} | {category_name} | {row['answered']} / {row['total']} | "
                f"{_pct(row['accuracy_answered'])} | {_fmt(row['ece'])} | {_fmt(row['brier'])} |"
            )

    lines += ["", "## Reliability bins (all answered items)", ""]
    for stage in STAGES:
        data = report["stages"][stage]
        lines += [
            f"### {data['name']}",
            "",
            "| Confidence bin | Count | Mean confidence | Accuracy | Gap |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
        for bucket in data["overall"]["reliability"]:
            lower = int(round(bucket["lower"] * 100))
            upper = int(round(bucket["upper"] * 100))
            lines.append(
                f"| {lower}-{upper}% | {bucket['count']} | "
                f"{_pct(bucket['mean_confidence'])} | {_pct(bucket['accuracy'])} | "
                f"{_fmt(bucket['gap'])} |"
            )
        lines.append("")

    lines += [
        "## Known limits",
        "",
        "- The set has 50 items (20 real, 20 hoaxes, 10 satire), so a single item moves",
        "  a bin by 5-10 points; treat the numbers as a bug-finding tool, not a benchmark.",
        "- The web stage answered only 13 of 50 items; its calibration row is tiny.",
        "- Satire is a routing decision. A future calibration fit should be validated on",
        "  the independent held-out set before any confidence value is presented as a",
        "  calibrated probability.",
        "",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--results",
        default=str(ROOT / "benchmark" / "results.json"),
        help="Path to the saved results.json from run_benchmark.py",
    )
    parser.add_argument("--output", help="Write the Markdown report to this file")
    parser.add_argument(
        "--format",
        choices=("markdown", "json"),
        default="markdown",
        help="Output format when --output is omitted (default: markdown)",
    )
    args = parser.parse_args(argv)
    results_doc = json.loads(Path(args.results).read_text(encoding="utf-8"))
    report = compute_calibration(results_doc)
    if args.output:
        path = Path(args.output)
        if args.format == "json" or path.suffix.lower() == ".json":
            text = json.dumps(report, indent=2, ensure_ascii=False) + "\n"
        else:
            text = render_markdown(report)
        path.write_text(text, encoding="utf-8")
        print(f"Wrote {path}")
        return 0
    if args.format == "json":
        print(json.dumps(report, indent=2, ensure_ascii=False))
    else:
        print(render_markdown(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
