#!/usr/bin/env python3
"""Run the 3-stage benchmark on benchmark/dataset.jsonl.

Every item is sent through each stage separately, so the report shows what
each stage said, not only the stage that won. It then runs the full pipeline.

Usage::

    python benchmark/run_benchmark.py
    python benchmark/run_benchmark.py --skip-web
    python benchmark/run_benchmark.py --format markdown > benchmark-table.md
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from datetime import datetime, timezone
from html import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fnd.config import Settings  # noqa: E402
from fnd.detector import Detector  # noqa: E402
from fnd.legacy import LegacyClassifier  # noqa: E402
from fnd.transformer import TransformerClassifier  # noqa: E402
from fnd.web_check import WebChecker  # noqa: E402

STAGES = ("web", "transformer", "legacy", "pipeline")
STAGE_NAMES = {
    "web": "1. Live web check",
    "transformer": "2. RoBERTa",
    "legacy": "3. TF-IDF fallback",
    "pipeline": "Full pipeline",
}


def load_dataset(path: Path) -> list[dict]:
    items = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                items.append(json.loads(line))
    return items


def is_hit(category: str, label: str | None) -> bool:
    """Scoring rules used by this benchmark.

    * real  -> hit when the stage says Real
    * hoax  -> hit when the stage says Fake
    * satire -> hit when the stage does NOT flag it as Fake
      (satire is not a factual claim; flagging it as misinformation is the
      error this rule measures)
    """
    if label is None:
        return False
    if category == "real":
        return label == "Real"
    if category == "hoax":
        return label == "Fake"
    if category == "satire":
        return label != "Fake"
    return False


def _run_web(checker: WebChecker | None, text: str) -> dict:
    if checker is None:
        return {"label": None, "confidence": None, "note": "web check disabled"}
    try:
        result = checker.check(text)
    except Exception as exc:  # noqa: BLE001 - keep the benchmark going
        return {"label": None, "confidence": None, "note": f"error: {exc}"}
    if result is None:
        return {"label": None, "confidence": None, "note": "no clear evidence"}
    return {
        "label": result.label,
        "confidence": result.confidence,
        "note": result.reason,
        "evidence_count": len(result.evidence),
        "evidence": [item.to_dict() for item in result.evidence],
    }


def _run_model(backend, name: str, text: str) -> dict:
    if backend is None:
        return {"label": None, "confidence": None, "note": "disabled"}
    try:
        label, confidence = backend.predict(text)
    except Exception as exc:  # noqa: BLE001
        return {"label": None, "confidence": None, "note": f"error: {exc}"}
    return {"label": label, "confidence": confidence, "note": name}


def _cell(stage_result: dict | None) -> str:
    if not stage_result:
        return "-"
    label = stage_result.get("label")
    if not label:
        note = stage_result.get("note") or "miss"
        if len(note) > 28:
            note = note[:25] + "..."
        return f"- ({note})"
    confidence = stage_result.get("confidence")
    if confidence is None:
        return str(label)
    return f"{label} ({confidence}%)"


def _is_confident_wrong(item: dict, result: dict) -> bool:
    if result["hits"]["transformer"]:
        return False
    confidence = result["transformer"].get("confidence")
    return confidence is not None and confidence >= 99.95


def summarize(results: list[dict]) -> dict:
    summary: dict[str, dict] = {}
    categories = ("real", "hoax", "satire")
    for stage in STAGES:
        row = {}
        for category in categories:
            subset = [r for r in results if r["category"] == category]
            hits = sum(1 for r in subset if r["hits"][stage])
            row[category] = {"hits": hits, "total": len(subset)}
        total_hits = sum(1 for r in results if r["hits"][stage])
        row["overall"] = {"hits": total_hits, "total": len(results)}
        summary[stage] = row
    return summary


def _markdown_cell(value: object) -> str:
    # Keep every value on a single line and keep literal pipes inside the cell.
    return escape(" ".join(str(value).split())).replace("\\", "&#92;").replace("|", "&#124;")


def _markdown_table(results: list[dict]) -> str:
    lines = [
        "| ID | Expected | Web check | RoBERTa | TF-IDF | Full pipeline |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for row in results:
        roberta = _markdown_cell(_cell(row["transformer"]))
        if _is_confident_wrong(row, row):
            roberta = "**WRONG** " + roberta
        pipeline = row["pipeline"]
        if pipeline.get("label"):
            label = pipeline["label"]
            confidence = pipeline.get("confidence")
            method = pipeline.get("method")
            pipeline_cell = f"{label} ({confidence}%, {method})"
        else:
            pipeline_cell = f"- ({pipeline.get('note') or 'no answer'})"
        cells = (
            _markdown_cell(row["id"]),
            _markdown_cell(row["expected"]),
            _markdown_cell(_cell(row["web"])),
            roberta,
            _markdown_cell(_cell(row["legacy"])),
            _markdown_cell(pipeline_cell),
        )
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def build_report(payload: dict) -> str:
    results = payload["results"]
    summary = payload["summary"]
    lines: list[str] = []
    add = lines.append

    counts = {
        category: sum(1 for row in results if row["category"] == category)
        for category in ("real", "hoax", "satire")
    }
    total = len(results)
    n_real, n_hoax, n_satire = counts["real"], counts["hoax"], counts["satire"]
    add(f"# Benchmark report: {total} items through the detector pipeline")
    add("")
    add(f"Run date: {payload['generated_at']}  ")
    add(f"Machine: {payload['environment']}  ")
    add(
        f"Dataset: `{payload['dataset']}` "
        f"({n_real} real, {n_hoax} hoaxes, {n_satire} satire)  "
    )
    add(f"Web check: {'enabled (live search)' if payload['web_enabled'] else 'disabled'}  ")
    add(f"Runtime: {payload.get('runtime_seconds', 'n/a')} seconds")
    add("")
    add("## Scoring")
    add("")
    add("- **Real**: hit when the stage says `Real`.")
    add("- **Hoax**: hit when the stage says `Fake`.")
    add("- **Satire**: hit when the stage does **not** flag it as `Fake`.")
    add("  Satire is not a factual claim. A stage that says `Real`, `Uncertain` or")
    add("  gives no answer avoids the misinformation flag. A stage that says")
    add("  `Fake` is counted as a miss.")
    add("- A stage that gives no answer (`None`) counts as a miss for Real and Hoax.")
    add("- Confidence is the number each model returned, rounded by the code.")
    add("")
    add("## Summary")
    add("")
    add(
        f"| Stage | Real hits / {n_real} | Hoax hits / {n_hoax} | "
        f"Satire not flagged Fake / {n_satire} | Total hits / {total} |"
    )
    add("| --- | ---: | ---: | ---: | ---: |")
    for stage in STAGES:
        row = summary[stage]
        add(
            f"| {STAGE_NAMES[stage]} | {row['real']['hits']}/{n_real} | "
            f"{row['hoax']['hits']}/{n_hoax} | {row['satire']['hits']}/{n_satire} | "
            f"{row['overall']['hits']}/{total} |"
        )
    add("")
    add("## Where RoBERTa was 100% confident and wrong")
    add("")
    confident_wrong = payload["confident_wrong"]
    if not confident_wrong:
        add("No Real/Hoax item was classified wrongly at 100.0% confidence.")
    else:
        add("| ID | Expected | RoBERTa said | Confidence | Text (start) |")
        add("| --- | --- | --- | ---: | --- |")
        for row in confident_wrong:
            snippet = row["text_excerpt"].replace("|", "\\|")
            add(
                f"| {row['id']} | {row['expected']} | {row['label']} | "
                f"{row['confidence']}% | {snippet} |"
            )
    add("")
    add("## Satire behaviour")
    add("")
    add("RoBERTa and TF-IDF can only output `Real` or `Fake`. Satire therefore")
    add("often lands in one of those two boxes. This table shows what every stage")
    add(f"said about the {n_satire} satire items. The full pipeline uses the System 1")
    add("satire gate (generic cues + trained classifier) before any truth search.")
    add("")
    add("| ID | Web | RoBERTa | TF-IDF | Full pipeline |")
    add("| --- | --- | --- | --- | --- |")
    for row in results:
        if row["category"] != "satire":
            continue
        add(
            f"| {row['id']} | {_cell(row['web'])} | {_cell(row['transformer'])} | "
            f"{_cell(row['legacy'])} | {_cell(row['pipeline'])} |"
        )
    add("")
    add("## Full table")
    add("")
    add("`-` means the stage had no clear answer or failed. Pipeline shows the stage")
    add("that decided (`method`). A warning mark means RoBERTa was >= 99.95%")
    add("confident and wrong by the scoring above.")
    add("")
    add(_markdown_table(results))
    add("")
    add("## Notes")
    add("")
    add("- Real items are live RSS titles and summaries from BBC, NPR, The Guardian,")
    add("  Al Jazeera, The Hindu and NDTV, collected on 2026-12-18. The source URL")
    add("  for each item is in `dataset.jsonl`.")
    add("- Hoaxes are text written for this benchmark from recurring, publicly")
    add("  debunked WhatsApp forwards and viral claims. They are not real messages")
    add("  copied from private chats.")
    add("- Satire items are original text written in the style of The Onion,")
    add("  Faking News and The Beaverton. They are not copied from those sites.")
    add("- The TF-IDF fallback was trained on a 6,000-row sample of the")
    add("  GonzaloA/fake_news dataset (`data/news.csv`, 3,000 Real + 3,000 Fake).")
    add("  It is a small model and only a fallback.")
    add("- The live web stage depends on search results on the day of the run.")
    add("  It needs internet and can get rate-limited.")
    add("- The full pipeline runs the System 1 gatekeeper (trained satire")
    add("  classifier and generic cues), claim-level web check, RoBERTa, TF-IDF")
    add("  fallback and a separate clickbait and AI-text signal.")
    add("- Held-out satire evaluation is reported separately in")
    add("  `benchmark/SATIRE.md`.")
    add(f"- This is a {total}-item benchmark, not a scientific test. Use it to find")
    add("  failure modes, not to claim an accuracy number.")
    add("")
    return "\n".join(lines)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        type=Path,
        default=ROOT / "benchmark" / "dataset.jsonl",
        help="JSONL file with id, category, expected and text",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "benchmark" / "results.json",
        help="Where to write the raw JSON results",
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=ROOT / "benchmark" / "REPORT.md",
        help="Where to write the Markdown report",
    )
    parser.add_argument("--skip-web", action="store_true", help="Do not run the web stage")
    parser.add_argument(
        "--web-delay", type=float, default=0.5, help="Seconds to wait between web calls"
    )
    parser.add_argument(
        "--limit", type=int, default=0, help="Only run the first N items (0 = all)"
    )
    parser.add_argument(
        "--format",
        choices=("console", "markdown"),
        default="console",
        help="Print a paste-ready Markdown table instead of the console summary",
    )
    args = parser.parse_args(argv)

    items = load_dataset(args.dataset)
    if args.limit > 0:
        items = items[: args.limit]
    if not items:
        print("No items in the dataset.", file=sys.stderr)
        return 1

    settings = Settings(
        enable_ai_check=False,
        enable_web_check=not args.skip_web,
    )
    web_enabled = settings.web_enabled and not args.skip_web

    web_checker = WebChecker(settings) if web_enabled else None
    transformer = (
        TransformerClassifier(settings.transformer_model, max_chars=settings.max_model_chars)
        if settings.enable_transformer
        else None
    )
    legacy = (
        LegacyClassifier(ROOT / "model.pkl", ROOT / "vector.pkl")
        if settings.enable_legacy
        else None
    )
    detector = Detector(
        settings,
        transformer=transformer,
        legacy=legacy,
        web_checker=web_checker.check if web_checker else None,
    )

    results: list[dict] = []
    started = time.time()
    for index, item in enumerate(items, 1):
        text = item["text"]
        web = _run_web(web_checker, text) if web_enabled else {
            "label": None, "confidence": None, "note": "web check disabled"
        }
        if web_enabled and args.web_delay > 0:
            time.sleep(args.web_delay)
        transformer_result = _run_model(transformer, "RoBERTa", text)
        legacy_result = _run_model(legacy, "TF-IDF", text)

        try:
            verdict = detector.analyze(text)
            pipeline_result = {
                "label": verdict.label,
                "confidence": verdict.confidence,
                "method": verdict.method,
                "note": verdict.reason,
                "trail": list(verdict.trail),
            }
        except Exception as exc:  # noqa: BLE001
            pipeline_result = {"label": None, "confidence": None, "note": f"error: {exc}"}

        hits = {
            "web": is_hit(item["category"], web.get("label")),
            "transformer": is_hit(item["category"], transformer_result.get("label")),
            "legacy": is_hit(item["category"], legacy_result.get("label")),
            "pipeline": is_hit(item["category"], pipeline_result.get("label")),
        }
        row = {
            "id": item["id"],
            "category": item["category"],
            "expected": item["expected"],
            "language": item.get("language", "en"),
            "origin": item.get("origin", ""),
            "source_url": item.get("source_url", ""),
            "title": item.get("title", ""),
            "text": text,
            "text_excerpt": text[:160],
            "web": web,
            "transformer": transformer_result,
            "legacy": legacy_result,
            "pipeline": pipeline_result,
            "hits": hits,
        }
        results.append(row)
        mark = "HIT " if hits["pipeline"] else "MISS"
        print(
            f"[{index:02d}/{len(items)}] {item['id']} {item['category']:<6} "
            f"pipeline={pipeline_result.get('label')} ({mark})",
            file=sys.stderr if args.format == "markdown" else sys.stdout,
            flush=True,
        )

    confident_wrong = [
        {
            "id": row["id"],
            "expected": row["expected"],
            "category": row["category"],
            "label": row["transformer"].get("label"),
            "confidence": row["transformer"].get("confidence"),
            "text_excerpt": row["text_excerpt"],
        }
        for row in results
        if _is_confident_wrong(row, row)
    ]

    payload = {
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "environment": f"Python {platform.python_version()}, {platform.system()} {platform.machine()}",
        "dataset": str(args.dataset.relative_to(ROOT))
        if args.dataset.is_relative_to(ROOT)
        else str(args.dataset),
        "web_enabled": web_enabled,
        "runtime_seconds": round(time.time() - started, 1),
        "summary": summarize(results),
        "confident_wrong": confident_wrong,
        "results": results,
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    args.report.write_text(build_report(payload), encoding="utf-8")

    if args.format == "markdown":
        print(_markdown_table(results))
        return 0

    print("\nSummary")
    for stage in STAGES:
        row = payload["summary"][stage]
        print(
            f"  {stage:<12} real {row['real']['hits']}/20  "
            f"hoax {row['hoax']['hits']}/20  satire {row['satire']['hits']}/10  "
            f"overall {row['overall']['hits']}/{row['overall']['total']}"
        )
    print(f"\nWrote {args.output} and {args.report} in {payload['runtime_seconds']}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
