#!/usr/bin/env python3
"""Evaluate the pipeline on the supplementary external benchmark.

This runs the frozen 550-item external benchmark built by
``scripts/build_external_benchmark.py`` and writes raw predictions, metrics
with bootstrap confidence intervals and a readable report.

It is **not** the pre-registered v1.0 release gate. The v1.0 gate still needs
its independently double-annotated held-out set (#138). Results here are
diagnostic and must not be used to tune thresholds on the gate set.

Default run configuration ("local cached models, no live web"):

- live web check disabled (deterministic; no search-provider quotas)
- NLI stance on for English and multilingual evidence
- RoBERTa English verdict on, multilingual verdict encoder only if
  ``FND_MULTILINGUAL_TRANSFORMER_MODEL`` is set
- AI-text, legacy TF-IDF, domain reputation and agent stages off (they do not
  produce the verdict and need extra models/network)
- ``Settings.offline`` stays false so NLI is active; set ``HF_HUB_OFFLINE=1``
  in the environment once models are cached to guarantee no network access.

A live-web run can be made with ``--web`` (needs ``ddgs`` and internet).
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import math
import platform
import random
import sys
import time
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fnd import __version__, evaluation  # noqa: E402
from fnd.config import Settings  # noqa: E402
from fnd.detector import Detector  # noqa: E402

EXTERNAL_DIR = ROOT / "benchmark" / "external"
DEFAULT_ITEMS = EXTERNAL_DIR / "items.jsonl"
DEFAULT_MANIFEST = EXTERNAL_DIR / "manifest.json"
DEFAULT_OUTPUT = EXTERNAL_DIR / "results"

EXTERNAL_PROTOCOL = {
    "schema": "fnd.external_benchmark_protocol.v1",
    "id": "fnd-external-benchmark-v1",
    "version": "1.0.0",
    "status": "supplementary_external_benchmark",
    "not_v1_gate": True,
    "description": (
        "Supplementary external benchmark over public human-labelled datasets. "
        "Not the pre-registered v1.0 release gate; see benchmark/external/manifest.json."
    ),
    "metrics": {
        "bootstrap_iterations": 1000,
        "bootstrap_seed": 42,
        "confidence_level": 0.95,
        "calibration_bins": 10,
        "subgroup_fields": ["category", "language", "domain"],
    },
}


def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_external(
    items_path: Path = DEFAULT_ITEMS,
    manifest_path: Path = DEFAULT_MANIFEST,
) -> tuple[list[dict], dict, str]:
    """Load the frozen external set and verify it against its manifest."""
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    payload = Path(items_path).read_bytes()
    digest = hashlib.sha256(payload).hexdigest()
    expected = manifest.get("sha256")
    if expected and expected != digest:
        raise ValueError(
            f"items sha256 {digest} does not match manifest sha256 {expected}; "
            "the frozen external benchmark was modified"
        )
    if not manifest.get("not_v1_gate"):
        raise ValueError("manifest must mark the set as not the v1.0 gate set")
    items = evaluation.load_jsonl(items_path)
    total = (manifest.get("counts") or {}).get("total")
    if total is not None and int(total) != len(items):
        raise ValueError(
            f"manifest says {total} items but {len(items)} were loaded"
        )
    return items, manifest, digest


def to_eval_items(items: list[dict]) -> list[dict]:
    """Map external items to the fields ``fnd.evaluation`` reads."""
    mapped: list[dict] = []
    for item in items:
        mapped.append(
            {
                "id": str(item.get("id") or ""),
                "expected_label": str(item.get("label") or ""),
                "category": str(item.get("stratum") or ""),
                "language": str(item.get("language") or ""),
                "domain": str(item.get("dataset") or ""),
                "split": "external",
                "text": str(item.get("text") or ""),
                "title": str(item.get("title") or ""),
                "claims": [],
            }
        )
    return mapped


def build_runner_settings(args: argparse.Namespace) -> Settings:
    """Settings used for the external benchmark run."""
    settings = Settings.from_env()
    changes = {
        "enable_web_check": bool(getattr(args, "web", False)),
        "offline": bool(getattr(args, "offline", False)),
        "enable_ai_check": False,
        "enable_ai_transformer": False,
        "enable_legacy": False,
        "enable_domain_reputation": False,
        "enable_external_osint": False,
        "enable_agent": False,
        "enable_provenance": True,
        "enable_nli": True,
        "enable_multilingual": True,
        "evidence_snapshot_fetch": False,
        "evidence_snapshot_wayback": False,
        "cache_ttl_seconds": 0,
        "max_content_chars": 20_000,
    }
    if getattr(args, "multilingual_model", ""):
        changes["multilingual_transformer_model"] = args.multilingual_model
    if getattr(args, "multilingual_english", False):
        changes["multilingual_transformer_english"] = True
    if getattr(args, "satire_model", ""):
        changes["satire_transformer_model"] = args.satire_model
    if getattr(args, "nli_model", ""):
        changes["nli_model"] = args.nli_model
    if getattr(args, "multilingual_nli_model", ""):
        changes["multilingual_nli_model"] = args.multilingual_nli_model
    if getattr(args, "model", ""):
        changes["transformer_model"] = args.model
    return dataclasses.replace(settings, **changes)


def run_detector(
    items: list[dict],
    settings: Settings,
    *,
    detector=None,
    limit: int | None = None,
) -> tuple[list[dict], dict]:
    """Run the detector on every item and return raw prediction rows."""
    backend = detector if detector is not None else Detector.from_settings(settings)
    selected = items[:limit] if limit else items
    model_versions = {
        "fnd_version": __version__,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "transformer_model": settings.transformer_model,
        "transformer_enabled": bool(settings.enable_transformer),
        "nli_enabled": bool(settings.enable_nli and not settings.offline),
        "nli_model": settings.nli_model,
        "multilingual_enabled": bool(
            settings.enable_multilingual and not settings.offline
        ),
        "multilingual_nli_model": settings.multilingual_nli_model,
        "multilingual_transformer_model": settings.multilingual_transformer_model
        or "none",
        "multilingual_transformer_english": bool(
            getattr(settings, "multilingual_transformer_english", False)
        ),
        "multilingual_transformer_temperature": float(
            getattr(settings, "multilingual_transformer_temperature", 0.0) or 0.0
        ),
        "satire_transformer_model": getattr(settings, "satire_transformer_model", "")
        or "none",
        "web_check": bool(settings.web_enabled),
        "offline": bool(settings.offline),
        "ai_check": False,
        "legacy_enabled": False,
        "run_started_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    raw: list[dict] = []
    for item in selected:
        text = "\n\n".join(
            part
            for part in (
                str(item.get("title") or ""),
                str(item.get("text") or ""),
            )
            if part
        )
        started = time.perf_counter()
        verdict = backend.analyze(text)
        latency_ms = round((time.perf_counter() - started) * 1000.0, 2)
        payload = verdict.to_dict()
        decision = payload.get("decision") if isinstance(payload.get("decision"), dict) else {}
        raw.append(
            {
                "id": item.get("id"),
                "label": payload.get("label"),
                "confidence": payload.get("confidence"),
                "reason": payload.get("reason"),
                "method": payload.get("method"),
                "evidence": payload.get("evidence") or [],
                "trail": payload.get("trail") or [],
                "decision": decision,
                "language": decision.get("language"),
                "latency_ms": latency_ms,
                "cost_usd": 0.0,
                "model_versions": model_versions,
            }
        )
    return raw, model_versions


def _binary_macro_f1(rows: list[dict]) -> float:
    """Macro F1 over the two labels present in this benchmark (Real/Fake)."""
    scores: list[float] = []
    for label in ("Real", "Fake"):
        tp = sum(1 for row in rows if row["expected"] == label and row["predicted"] == label)
        fp = sum(1 for row in rows if row["expected"] != label and row["predicted"] == label)
        fn = sum(1 for row in rows if row["expected"] == label and row["predicted"] != label)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        scores.append(
            2 * precision * recall / (precision + recall) if precision + recall else 0.0
        )
    return sum(scores) / len(scores)


def _bootstrap_binary_macro_f1(
    predictions: list[dict],
    items: list[dict],
    *,
    iterations: int,
    seed: int,
    alpha: float,
) -> list[float] | None:
    by_id = {str(item.get("id")): item for item in items}
    rows: list[dict] = []
    for prediction in predictions:
        item = by_id.get(str(prediction.get("id")))
        if item is None:
            continue
        predicted = evaluation.normalize_label(prediction.get("label"))
        rows.append(
            {
                "expected": evaluation.normalize_label(item.get("label")),
                "predicted": predicted if predicted in {"Real", "Fake"} else None,
            }
        )
    if not rows or iterations <= 0:
        return None
    rng = random.Random(seed)
    n = len(rows)
    samples: list[float] = []
    for _ in range(iterations):
        sample = [rows[rng.randrange(n)] for _ in range(n)]
        value = _binary_macro_f1(sample)
        if math.isfinite(value):
            samples.append(value)
    if not samples:
        return None
    samples.sort()
    lower = max(0, int((alpha / 2) * len(samples)) - 1)
    upper = min(len(samples) - 1, int((1 - alpha / 2) * len(samples)))
    return [round(samples[lower], 4), round(samples[upper], 4)]


def evaluate_external(
    items: list[dict],
    predictions: list[dict],
    protocol: dict | None = None,
) -> dict:
    """Compute evaluation metrics for the supplementary external benchmark."""
    protocol = protocol or EXTERNAL_PROTOCOL
    eval_items = to_eval_items(items)
    result = evaluation.evaluate_predictions(eval_items, predictions, protocol)
    rules = protocol.get("metrics") or {}
    iterations = int(rules.get("bootstrap_iterations", 1000) or 0)
    seed = int(rules.get("bootstrap_seed", 42) or 42)
    alpha = 1.0 - float(rules.get("confidence_level", 0.95) or 0.95)
    per_class = result["metrics"]["per_class"]
    result["binary"] = {
        "macro_f1": round(
            (float(per_class["Real"]["f1"]) + float(per_class["Fake"]["f1"])) / 2.0, 4
        ),
        "macro_f1_ci": _bootstrap_binary_macro_f1(
            predictions, items, iterations=iterations, seed=seed + 7, alpha=alpha
        ),
        "real_precision": per_class["Real"]["precision"],
        "real_recall": per_class["Real"]["recall"],
        "fake_precision": per_class["Fake"]["precision"],
        "fake_recall": per_class["Fake"]["recall"],
    }
    result["protocol_id"] = protocol["id"]
    result["protocol_version"] = protocol["version"]
    return result


def _percent(value) -> str:
    if value is None:
        return "n/a"
    return f"{float(value):.3f}"


def _ci_text(interval) -> str:
    if not interval:
        return "n/a"
    return f"{float(interval[0]):.3f} – {float(interval[1]):.3f}"


def _subgroup_table(items: list[dict], subgroup: dict, field: str) -> list[str]:
    item_field = {"category": "stratum", "domain": "dataset"}.get(field, field)
    counts = Counter(str(item.get(item_field) or "") for item in items)
    label_counts: dict[str, Counter[str]] = {}
    for item in items:
        label_counts.setdefault(str(item.get(item_field) or ""), Counter())[
            str(item.get("label") or "")
        ] += 1
    lines = [
        "| Value | N | Fake/Real | Answered | Accuracy | Answered acc. | Binary macro F1 | Real P/R | Fake P/R | ECE | Brier |",
        "| --- | ---: | --- | ---: | ---: | ---: | ---: | --- | --- | ---: | ---: |",
    ]
    for value, row in subgroup.items():
        labels = label_counts.get(value, Counter())
        n = row.get("n", counts.get(value, 0))
        answered = row.get("answered", 0)
        answered_acc = row.get("answered_accuracy") if answered else None
        real = row["per_class"]["Real"]
        fake = row["per_class"]["Fake"]
        binary_f1 = (float(real["f1"]) + float(fake["f1"])) / 2.0
        lines.append(
            f"| {value} | {n} | {labels.get('Fake', 0)}/{labels.get('Real', 0)} | "
            f"{answered}/{n} | {_percent(row.get('accuracy'))} | "
            f"{_percent(answered_acc)} | {binary_f1:.3f} | "
            f"{real['precision']:.3f}/{real['recall']:.3f} | "
            f"{fake['precision']:.3f}/{fake['recall']:.3f} | "
            f"{_percent(row.get('ece'))} | {_percent(row.get('brier'))} |"
        )
    return lines


def render_report(result: dict, manifest: dict, run_meta: dict) -> str:
    """Render a readable report for the supplementary external benchmark."""
    metrics = result["metrics"]
    binary = result.get("binary") or {}
    bootstrap = metrics["confidence_intervals"]["bootstrap_95"]
    lines = [
        "# Supplementary external benchmark report",
        "",
        "> **Not the v1.0 release gate.** This is a supplementary 550-item",
        "> evaluation built from public human-labelled datasets. The pre-registered",
        "> v1.0 gate still needs its independently double-annotated held-out set",
        "> (#138) and its own protocol thresholds. Do not present these numbers as",
        "> the v1.0 gate result.",
        "",
        f"- Created: {result['created_at']}",
        f"- Protocol: {result['protocol_id']} ({result['protocol_version']})",
        f"- Run: {run_meta.get('run_name', 'latest')}",
        f"- Items: {result['n_items']} · predictions: {result['n_predictions']} · "
        f"missing: {result['missing_predictions']}",
        f"- Frozen set sha256: `{manifest.get('sha256')}`",
        f"- Seed: {manifest.get('seed')}",
        "",
        "## Honest limits (from the frozen manifest)",
        "",
    ]
    for reason in manifest.get("not_v1_gate_reasons") or []:
        lines.append(f"- {reason}")
    for limit in manifest.get("honest_limits") or []:
        lines.append(f"- {limit}")
    lines.extend(
        [
            "",
            "## Overall metrics",
            "",
            "| Metric | Value | 95% CI |",
            "| --- | ---: | --- |",
            f"| Accuracy (abstentions count as misses) | {metrics['accuracy']:.4f} | {_ci_text(bootstrap.get('accuracy'))} |",
            f"| Answered accuracy | {metrics['answered_accuracy']:.4f} | n/a |",
            f"| Coverage (answered) | {metrics['coverage']:.4f} | {_ci_text(metrics['confidence_intervals']['wilson_95'].get('coverage'))} |",
            f"| Abstention rate | {metrics['abstention_rate']:.4f} | {_ci_text(metrics['confidence_intervals']['wilson_95'].get('abstention_rate'))} |",
            f"| Binary macro F1 (Real/Fake) | {binary.get('macro_f1', 0.0):.4f} | {_ci_text(binary.get('macro_f1_ci'))} |",
            f"| Protocol 3-class macro F1 (includes Satire) | {metrics['macro_f1']:.4f} | {_ci_text(bootstrap.get('macro_f1'))} |",
            f"| ECE (top-label, answered only) | {_percent(metrics['ece'])} | {_ci_text(bootstrap.get('ece'))} |",
            f"| Brier (top-label, answered only) | {_percent(metrics['brier'])} | {_ci_text(bootstrap.get('brier'))} |",
            "",
            "## Per-class metrics",
            "",
            "| Class | Support | Predicted | Precision | Recall | F1 |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for label, row in metrics["per_class"].items():
        lines.append(
            f"| {label} | {row['support']} | {row['predicted']} | "
            f"{row['precision']:.4f} | {row['recall']:.4f} | {row['f1']:.4f} |"
        )
    lines.extend(
        [
            "",
            "## Confusion matrix",
            "",
            "| Expected \\ Predicted | Real | Fake | Satire | Abstain |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
    )
    for expected, counts in metrics["confusion_matrix"].items():
        lines.append(
            f"| {expected} | {counts.get('Real', 0)} | {counts.get('Fake', 0)} | "
            f"{counts.get('Satire', 0)} | {counts.get('abstain', 0)} |"
        )
    methods = Counter(str(pred.get("method") or "unknown") for pred in result["_predictions"])
    labels = Counter(str(pred.get("label") or "unknown") for pred in result["_predictions"])
    lines.extend(["", "## Prediction paths", "", "| Value | Count |", "| --- | ---: |"])
    for value, count in sorted(labels.items()):
        lines.append(f"| label: {value} | {count} |")
    for value, count in sorted(methods.items()):
        lines.append(f"| method: {value} | {count} |")
    lines.extend(["", "## Subgroups", ""])
    subgroup_labels = {
        "category": "Stratum",
        "language": "Language",
        "domain": "Source dataset",
    }
    for field, groups in result["subgroups"].items():
        lines.extend(
            [
                f"### {subgroup_labels.get(field, field)}",
                "",
                *_subgroup_table(result["_items"], groups, field),
                "",
            ]
        )
    latency = result["latency_cost"]["latency_ms"]
    lines.extend(
        [
            "## Latency and cost",
            "",
            f"- Latency (ms): mean {latency['mean']}, p50 {latency['p50']}, "
            f"p95 {latency['p95']}, total {latency['total']}",
            "- Cost (USD): 0.0 for the local pipeline; no paid API is called.",
            "",
            "## Run configuration",
            "",
            "```json",
            json.dumps(run_meta, indent=2, ensure_ascii=False),
            "```",
            "",
            "## Reliability bins",
            "",
            "| Bin | Count | Mean confidence | Accuracy | Gap |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
    )
    for bucket in metrics["calibration"]["reliability"]:
        lines.append(
            f"| {bucket['lower']:.1f}–{bucket['upper']:.1f} | {bucket['count']} | "
            f"{bucket['mean_confidence'] if bucket['mean_confidence'] is not None else 'n/a'} | "
            f"{bucket['accuracy'] if bucket['accuracy'] is not None else 'n/a'} | "
            f"{bucket['gap'] if bucket['gap'] is not None else 'n/a'} |"
        )
    lines.extend(
        [
            "",
            "Model scores are uncalibrated and are not probabilities that a claim is true. "
            "Abstentions are reported rather than hidden. This set is diagnostic only and "
            "is not the pre-registered v1.0 release gate.",
            "",
        ]
    )
    return "\n".join(lines)


def write_outputs(
    *,
    output_dir: Path,
    name: str,
    items: list[dict],
    manifest: dict,
    predictions: list[dict],
    protocol: dict | None = None,
    run_meta: dict | None = None,
) -> dict:
    """Evaluate and write predictions, metrics JSON and report markdown."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    result = evaluate_external(items, predictions, protocol)
    run_meta = dict(run_meta or {})
    run_meta.setdefault("run_name", name)
    result["run_meta"] = run_meta
    result["manifest_sha256"] = manifest.get("sha256")
    result["dataset_sha256"] = evaluation.dataset_sha256(to_eval_items(items))
    result["_items"] = items
    result["_predictions"] = predictions
    report = render_report(result, manifest, run_meta)
    public_result = {
        key: value
        for key, value in result.items()
        if not key.startswith("_")
    }
    stem = "latest" if name == "latest" else name
    predictions_path = output_dir / f"{stem}-predictions.jsonl"
    metrics_path = output_dir / f"{stem}-metrics.json"
    report_path = output_dir / f"{stem}-report.md"
    predictions_path.write_text(
        evaluation.dump_jsonl(predictions), encoding="utf-8"
    )
    metrics_path.write_text(
        json.dumps(public_result, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    report_path.write_text(report, encoding="utf-8")
    return {
        "predictions_path": str(predictions_path),
        "metrics_path": str(metrics_path),
        "report_path": str(report_path),
        "n_items": result["n_items"],
        "n_predictions": result["n_predictions"],
        "accuracy": result["metrics"]["accuracy"],
        "answered_accuracy": result["metrics"]["answered_accuracy"],
        "coverage": result["metrics"]["coverage"],
        "abstention_rate": result["metrics"]["abstention_rate"],
        "binary_macro_f1": result["binary"]["macro_f1"],
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--items", default=str(DEFAULT_ITEMS), help="Frozen items.jsonl")
    parser.add_argument("--manifest", default=str(DEFAULT_MANIFEST), help="Frozen manifest.json")
    parser.add_argument(
        "--predictions",
        default="",
        help="Evaluate existing raw predictions JSONL instead of running the detector",
    )
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT))
    parser.add_argument(
        "--name",
        default="latest",
        help="Output file prefix ('latest' gives <stem>-predictions.jsonl etc.)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Only run the first N items (smoke tests; reported in run_meta)",
    )
    parser.add_argument(
        "--web",
        action="store_true",
        help="Enable live web claim checking (needs ddgs and internet; off by default)",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Set Settings.offline (disables web and NLI; for no-ML smoke runs)",
    )
    parser.add_argument("--model", default="", help="Override transformer model")
    parser.add_argument("--nli-model", default="", help="Override English NLI model")
    parser.add_argument(
        "--multilingual-nli-model", default="", help="Override multilingual NLI model"
    )
    parser.add_argument(
        "--multilingual-model",
        default="",
        help="Optional local multilingual fake/real verdict model",
    )
    parser.add_argument(
        "--multilingual-english",
        action="store_true",
        help="Route English verdicts through the multilingual model as well",
    )
    parser.add_argument(
        "--satire-model",
        default="",
        help="Optional local transformer satire classifier directory",
    )
    parser.add_argument("--json", action="store_true", help="Print summary as JSON")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        items, manifest, digest = load_external(Path(args.items), Path(args.manifest))
    except Exception as exc:  # noqa: BLE001 - CLI boundary
        print(f"External benchmark load failed: {exc}", file=sys.stderr)
        return 2
    started = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    if args.predictions:
        predictions = evaluation.load_jsonl(args.predictions)
        run_meta = {
            "mode": "evaluate-existing-predictions",
            "predictions_file": args.predictions,
            "dataset_sha256": digest,
            "evaluated_at": started,
        }
    else:
        settings = build_runner_settings(args)
        limit = args.limit if args.limit and args.limit > 0 else None
        if limit:
            items = items[:limit]
        predictions, versions = run_detector(items, settings, limit=None)
        run_meta = {
            "mode": "run-detector",
            "web": bool(args.web),
            "offline": bool(settings.offline),
            "limited_to": limit,
            "dataset_sha256": digest,
            "started_at": started,
            "finished_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "note": (
                "Limited smoke run; not a full benchmark result."
                if limit
                else "Full external benchmark run."
            ),
            "models": versions,
        }
    summary = write_outputs(
        output_dir=Path(args.output_dir),
        name=args.name,
        items=items,
        manifest=manifest,
        predictions=predictions,
        run_meta=run_meta,
    )
    if args.json:
        print(json.dumps(summary, indent=2))
    else:
        print(
            f"Evaluated {summary['n_items']} items -> {summary['report_path']}\n"
            f"accuracy={summary['accuracy']} answered_accuracy={summary['answered_accuracy']} "
            f"coverage={summary['coverage']} abstention={summary['abstention_rate']} "
            f"binary_macro_f1={summary['binary_macro_f1']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
