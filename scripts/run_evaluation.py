#!/usr/bin/env python3
"""Run the v1.0 evaluation gate or evaluate saved raw predictions.

Examples::

    # Evaluate raw predictions (offline, no models needed)
    python scripts/run_evaluation.py \
      --dataset benchmark/evaluation/frozen/v1-heldout.jsonl \
      --manifest benchmark/evaluation/frozen/v1-heldout.manifest.json \
      --predictions /secure/path/raw-predictions.jsonl \
      --output-dir benchmark/evaluation/runs/v1

    # Run the current detector on every item (models/network may be needed)
    python scripts/run_evaluation.py \
      --dataset benchmark/evaluation/frozen/v1-heldout.jsonl \
      --manifest benchmark/evaluation/frozen/v1-heldout.manifest.json \
      --run-detector --output-dir benchmark/evaluation/runs/v1
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fnd import __version__, evaluation  # noqa: E402
from fnd.config import Settings  # noqa: E402
from fnd.detector import Detector  # noqa: E402


def run_detector(items: list[dict], settings: Settings) -> tuple[list[dict], dict]:
    detector = Detector.from_settings(settings)
    model_versions = {
        "fnd_version": __version__,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "transformer_model": settings.transformer_model,
        "ai_model": settings.ai_model,
        "nli_model": settings.nli_model if settings.enable_nli else "disabled",
        "clickbait_model": settings.clickbait_model or "heuristic",
        "web_check": settings.web_enabled,
        "offline": settings.offline,
        "evidence_snapshot_fetch": settings.evidence_snapshot_fetch,
        "run_started_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    raw: list[dict] = []
    for item in items:
        text = "\n\n".join(
            part for part in (str(item.get("title") or ""), str(item.get("text") or "")) if part
        )
        started = time.perf_counter()
        verdict = detector.analyze(text)
        latency_ms = round((time.perf_counter() - started) * 1000.0, 2)
        payload = verdict.to_dict()
        audit = payload.get("audit") or {}
        if isinstance(audit, dict) and audit.get("evidence_snapshots"):
            snapshots = audit["evidence_snapshots"]
        else:
            # Detector.analyze does not save audits itself; build snapshots
            # from the verdict/provenance when using the raw detector runner.
            from fnd import evidence  # noqa: PLC0415

            snapshots = evidence.snapshot_evidence(
                verdict=payload,
                provenance=payload.get("provenance") or {},
                settings=settings,
            )
            evidence.attach_snapshot_refs(verdict=payload, provenance=None, snapshots=snapshots)
        claim_predictions = []
        for claim in item.get("claims") or []:
            if not isinstance(claim, dict):
                continue
            claim_text = str(claim.get("text") or "")
            claim_started = time.perf_counter()
            if len(claim_text) >= 40:
                claim_verdict = detector.analyze(claim_text)
                claim_payload = claim_verdict.to_dict()
                claim_label = claim_payload.get("label")
                claim_confidence = claim_payload.get("confidence")
                claim_method = claim_payload.get("method")
            else:
                claim_label = "Unknown"
                claim_confidence = 0.0
                claim_method = "Input too short"
            claim_predictions.append(
                {
                    "id": str(claim.get("id") or ""),
                    "label": claim_label,
                    "confidence": claim_confidence,
                    "method": claim_method,
                    "latency_ms": round((time.perf_counter() - claim_started) * 1000.0, 2),
                }
            )
        raw.append(
            {
                "id": item.get("id"),
                "label": payload.get("label"),
                "confidence": payload.get("confidence"),
                "reason": payload.get("reason"),
                "method": payload.get("method"),
                "evidence": payload.get("evidence") or [],
                "evidence_snapshots": snapshots,
                "trail": payload.get("trail") or [],
                "ai_generated": payload.get("ai_generated"),
                "clickbait": payload.get("clickbait"),
                "claims": claim_predictions,
                "latency_ms": latency_ms,
                "cost_usd": 0.0,
                "model_versions": model_versions,
            }
        )
    return raw, model_versions


def _write_outputs(
    *,
    output_dir: Path,
    run_name: str,
    items: list[dict],
    predictions: list[dict],
    protocol: dict,
    manifest: dict | None,
    raw_meta: dict | None = None,
) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    raw_path = output_dir / f"predictions-{run_name}.jsonl"
    raw_path.write_text(evaluation.dump_jsonl(predictions), encoding="utf-8")
    result = evaluation.evaluate_predictions(items, predictions, protocol)
    if raw_meta:
        result["run_meta"] = raw_meta
    forbidden = evaluation.load_forbidden_texts(protocol, ROOT)
    gate = evaluation.evaluate_gate(
        protocol,
        items,
        predictions,
        manifest=manifest,
        forbidden_texts=forbidden,
        evaluation=result,
    )
    result["gate"] = gate
    result["dataset_sha256"] = evaluation.dataset_sha256(items)
    result["raw_predictions_file"] = raw_path.name
    json_path = output_dir / f"evaluation-{run_name}.json"
    json_path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    report_path = output_dir / f"report-{run_name}.md"
    report_path.write_text(evaluation.render_study_markdown(result, gate), encoding="utf-8")
    return {
        "raw_predictions": str(raw_path),
        "evaluation_json": str(json_path),
        "report_markdown": str(report_path),
        "gate_pass": gate["pass"],
        "blockers": gate["blockers"],
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, help="Frozen held-out JSONL file")
    parser.add_argument("--protocol", default=str(ROOT / "benchmark" / "evaluation" / "protocol.json"))
    parser.add_argument("--manifest", default="", help="Freeze manifest JSON")
    parser.add_argument("--predictions", default="", help="Existing raw predictions JSONL")
    parser.add_argument("--run-detector", action="store_true", help="Run the current detector")
    parser.add_argument("--output-dir", default=str(ROOT / "benchmark" / "evaluation" / "runs"))
    parser.add_argument("--name", default="", help="Run name (default: UTC timestamp)")
    parser.add_argument("--offline", action="store_true", help="Disable all network stages")
    parser.add_argument("--skip-web", action="store_true", help="Disable live web checks")
    parser.add_argument("--no-evidence-fetch", action="store_true", help="Keep page fetching off")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    protocol = evaluation.load_protocol(args.protocol)
    items = evaluation.load_jsonl(args.dataset)
    manifest = None
    if args.manifest:
        manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    run_name = args.name or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    raw_meta = None
    if args.predictions:
        predictions = evaluation.load_jsonl(args.predictions)
    elif args.run_detector:
        settings = Settings.from_env()
        changes = {}
        if args.offline:
            changes["offline"] = True
        if args.skip_web:
            changes["enable_web_check"] = False
        if args.no_evidence_fetch:
            changes["evidence_snapshot_fetch"] = False
        else:
            # Live web evidence in the v1.0 gate must be reproducible.
            changes["evidence_snapshot_fetch"] = True
        changes["evidence_snapshot_wayback"] = True
        settings = dataclasses.replace(settings, **changes)
        predictions, raw_meta = run_detector(items, settings)
    else:
        print("ERROR: pass --predictions FILE or --run-detector", file=sys.stderr)
        return 2
    summary = _write_outputs(
        output_dir=Path(args.output_dir),
        run_name=run_name,
        items=items,
        predictions=predictions,
        protocol=protocol,
        manifest=manifest,
        raw_meta=raw_meta,
    )
    print(json.dumps(summary, indent=2))
    return 0 if summary["gate_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
