#!/usr/bin/env python3
"""Run the deterministic local pipeline on the frozen error-rate probe.

The probe (``scripts/build_error_rate_probe.py``) contains three
section-labelled strata:

- ``news``    general reporting (should not be Fake or Satire)
- ``opinion`` opinion/editorial/columns (should not be Fake or Satire)
- ``satire``  satire publications (should be Satire, not Fake)

The default run configuration matches the supplementary external benchmark
runner: no live web, no agent, no AI-text/legacy/domain-reputation stages,
English RoBERTa verdict model, NLI stance and the local satire/multilingual
checkpoints when passed. Hugging Face is put into offline mode by default so
the run is deterministic and uses only cached models; pass ``--allow-download``
to let Hugging Face fetch missing models.

Two optional flags measure the online pipeline on the same frozen probe:

- ``--web``: enable the live claim-level web check (network; non-deterministic).
- ``--agent``: enable the System 2 agent with a configured model brain
  (``FND_BRAIN_*`` environment variables; a local ``.env`` is read only for
  ``FND_BRAIN_*``, ``FND_AGENT_*`` and ``*_API_KEY``). With no web evidence,
  model-only verdicts escalate to the agent.

Long agent runs can be resumed: ``--resume`` reuses rows already present in
``<name>-predictions.jsonl`` (or the partial file) and only analyses missing
items. ``--ids ERR-OP-001,ERR-SAT-003`` restricts a run to specific items, and
``--sample-per-category N --seed 42`` draws a reproducible stratified sample
(the same seed picks the same item IDs from the frozen probe).

Outputs (under ``--output-dir``, prefix ``--name``):

- ``<name>-predictions.jsonl``: per-item labels, confidence, method, latency
- ``<name>-metrics.json``: rates with Wilson 95% intervals, per-category,
  per-source and satire-detection metrics, plus run metadata
- ``<name>-report.md``: a readable report with false-positive examples

This is **not** the v1.0 held-out gate: labels are publisher sections, not
double annotation, and there is no Fake-news stratum in this probe. Fake/Real
precision and recall come from the external benchmark.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import random
import sys
import time
from collections import Counter
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fnd import __version__  # noqa: E402
from fnd.config import DOTENV_PATH, Settings  # noqa: E402
from fnd.detector import Detector  # noqa: E402
from fnd.model_assets import configure_hf_offline  # noqa: E402

DEFAULT_ITEMS = ROOT / "benchmark" / "error_rates" / "items.jsonl"
DEFAULT_MANIFEST = ROOT / "benchmark" / "error_rates" / "manifest.json"
DEFAULT_OUTPUT = ROOT / "benchmark" / "error_rates" / "results"
CATEGORIES = ("news", "opinion", "satire")
LABELS = ("Real", "Fake", "Satire", "Unknown", "Error")
ABSTAIN_LABELS = {"Unknown", "Error"}


def wilson(k: int, n: int, z: float = 1.96) -> list[float] | None:
    if n <= 0:
        return None
    p = k / n
    denominator = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denominator
    half = z * math.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n)) / denominator
    return [round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)]


def rate(k: int, n: int) -> dict:
    return {
        "count": k,
        "n": n,
        "rate": round(k / n, 4) if n else None,
        "wilson_95": wilson(k, n),
    }


def normalize_label(label: object) -> str:
    text = str(label or "").strip()
    for known in LABELS:
        if text.lower() == known.lower():
            return known
    return text or "Unknown"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_probe(items_path: Path, manifest_path: Path) -> tuple[list[dict], dict, str]:
    rows = [
        json.loads(line)
        for line in items_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    digest = hashlib.sha256(items_path.read_bytes()).hexdigest()
    expected = manifest.get("sha256")
    if expected and expected != digest:
        raise ValueError(
            f"items sha256 mismatch: manifest says {expected}, file is {digest}"
        )
    return rows, manifest, digest


def _wants_agent_env(key: str) -> bool:
    return key.startswith(("FND_BRAIN_", "FND_AGENT_")) or key.endswith("_API_KEY")


def load_agent_env(path: Path | None = None) -> dict[str, str]:
    """Load only brain/agent variables from a local ``.env`` for ``--agent`` runs.

    The rest of the environment is ignored so cached-model selection stays
    reproducible from command-line flags, while the model-brain configuration
    (provider, base URL, model, API keys, user agent) can live in ``.env``.
    Existing environment variables always win.
    """
    env_path = path
    if env_path is None:
        env_path = DOTENV_PATH if DOTENV_PATH.is_file() else Path.cwd() / ".env"
    try:
        lines = env_path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return {}
    loaded: dict[str, str] = {}
    for raw in lines:
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        if key.startswith("export "):
            key = key[len("export ") :].strip()
        if not key or not key.replace("_", "").isalnum() or not _wants_agent_env(key):
            continue
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
            value = value[1:-1]
        if key in os.environ:
            continue
        os.environ[key] = value
        loaded[key] = value
    return loaded


def build_settings(args: argparse.Namespace) -> Settings:
    # Ignore a local .env for model selection so the run is reproducible from
    # command-line flags; --agent still reads FND_BRAIN_*/API keys from it.
    os.environ["FND_DISABLE_DOTENV"] = "true"
    if getattr(args, "agent", False):
        load_agent_env()
    settings = Settings.from_env()
    changes = {
        "enable_web_check": bool(getattr(args, "web", False)),
        "offline": False,
        "enable_ai_check": False,
        "enable_ai_transformer": False,
        "enable_legacy": False,
        "enable_domain_reputation": False,
        "enable_external_osint": False,
        "enable_agent": bool(getattr(args, "agent", False)),
        "enable_provenance": True,
        "enable_nli": True,
        "enable_multilingual": True,
        "evidence_snapshot_fetch": False,
        "evidence_snapshot_wayback": False,
        "cache_ttl_seconds": 0,
        "max_content_chars": 20_000,
        "multilingual_transformer_model": args.multilingual_model or "",
        "satire_transformer_model": args.satire_model or "",
        "multilingual_transformer_english": bool(args.multilingual_english),
        "multilingual_transformer_temperature": float(args.temperature or 0.0),
    }
    if getattr(args, "model", ""):
        changes["transformer_model"] = args.model
    if getattr(args, "nli_model", ""):
        changes["nli_model"] = args.nli_model
    if getattr(args, "multilingual_nli_model", ""):
        changes["multilingual_nli_model"] = args.multilingual_nli_model
    return replace(settings, **changes)


def agent_run_meta(settings: Settings) -> dict | None:
    """Describe the configured model brain for ``--agent`` runs (never keys)."""
    if not settings.enable_agent:
        return None
    meta = {
        "max_turns": int(settings.brain_max_turns),
        "max_retries": int(settings.brain_max_retries),
        "escalate_without_evidence": bool(settings.agent_escalate_without_evidence),
    }
    try:
        from fnd.brain.runtime import resolve_runtime  # noqa: PLC0415

        target = resolve_runtime(settings, probe=False).target
        meta.update(
            {
                "provider": target.provider,
                "model": target.model,
                "base_url": target.base_url,
                "api_mode": target.api_mode,
                "key_configured": target.has_key,
            }
        )
    except Exception as exc:  # noqa: BLE001 - report and let the run continue
        meta["resolution_error"] = str(exc)[:200]
    return meta


def run_detector(
    items: list[dict],
    settings: Settings,
    *,
    existing: dict[str, dict] | None = None,
    on_prediction=None,
) -> tuple[list[dict], dict]:
    backend = Detector.from_settings(settings)
    model_versions = {
        "fnd_version": __version__,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "transformer_model": settings.transformer_model,
        "transformer_enabled": bool(settings.enable_transformer),
        "nli_enabled": bool(settings.enable_nli and not settings.offline),
        "nli_model": settings.nli_model,
        "multilingual_enabled": bool(settings.enable_multilingual),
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
        "hf_offline": bool(os.environ.get("HF_HUB_OFFLINE")),
        "ai_check": False,
        "legacy_enabled": False,
        "agent_enabled": bool(settings.enable_agent),
        "agent": agent_run_meta(settings),
        "run_started_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    done: dict[str, dict] = dict(existing or {})
    total = len(items)
    for index, item in enumerate(items):
        item_id = item.get("id")
        if item_id in done:
            continue
        text = str(item.get("text") or "")
        started = time.perf_counter()
        verdict = backend.analyze(text)
        latency_ms = round((time.perf_counter() - started) * 1000.0, 2)
        payload = verdict.to_dict()
        label = normalize_label(payload.get("label"))
        decision = payload.get("decision") if isinstance(payload.get("decision"), dict) else {}
        row = {
            "id": item_id,
            "category": item.get("category"),
            "source": item.get("source"),
            "source_url": item.get("source_url"),
            "title": item.get("title"),
            "label": label,
            "raw_label": payload.get("label"),
            "confidence": payload.get("confidence"),
            "reason": payload.get("reason"),
            "method": payload.get("method"),
            "conflict": payload.get("conflict"),
            "decision": {
                key: decision.get(key)
                for key in ("route", "satire", "satire_probability", "gatekeeper")
                if key in decision
            },
            "trail": payload.get("trail") or [],
            "latency_ms": latency_ms,
            "cost_usd": 0.0,
            "model_versions": model_versions,
        }
        done[item_id] = row
        if on_prediction is not None:
            on_prediction(index, total, row)
    predictions = [done[item["id"]] for item in items if item["id"] in done]
    return predictions, model_versions


def label_counts(rows: list[dict]) -> dict[str, int]:
    counts = Counter(row["label"] for row in rows)
    return {label: counts.get(label, 0) for label in LABELS}


def summarize_group(rows: list[dict], category: str) -> dict:
    n = len(rows)
    counts = label_counts(rows)
    fake = counts["Fake"]
    satire = counts["Satire"]
    abstained = sum(counts[label] for label in ABSTAIN_LABELS)
    return {
        "n": n,
        "label_counts": counts,
        "fake_rate": rate(fake, n),
        "satire_rate": rate(satire, n),
        "real_rate": rate(counts["Real"], n),
        "abstention_or_error_rate": rate(abstained, n),
    }


def compute_metrics(items: list[dict], predictions: list[dict]) -> dict:
    by_id = {row["id"]: row for row in predictions}
    rows = [by_id[item["id"]] for item in items if item["id"] in by_id]

    categories: dict[str, dict] = {}
    for category in CATEGORIES:
        group = [row for row in rows if row["category"] == category]
        categories[category] = summarize_group(group, category)

    # Legitimate non-fake = news + opinion. A Fake or Satire label on it is a
    # false positive; Unknown/Error is an abstention, not a positive call.
    non_fake = [row for row in rows if row["category"] in {"news", "opinion"}]
    n_non_fake = len(non_fake)
    fake_fp = sum(1 for row in non_fake if row["label"] == "Fake")
    satire_fp = sum(1 for row in non_fake if row["label"] == "Satire")
    abstain_non_fake = sum(1 for row in non_fake if row["label"] in ABSTAIN_LABELS)

    satire_rows = [row for row in rows if row["category"] == "satire"]
    n_satire = len(satire_rows)
    satire_tp = sum(1 for row in satire_rows if row["label"] == "Satire")
    satire_labeled_fake = sum(1 for row in satire_rows if row["label"] == "Fake")
    satire_abstain = sum(1 for row in satire_rows if row["label"] in ABSTAIN_LABELS)

    satire_predictions = [row for row in rows if row["label"] == "Satire"]
    precision_denominator = len(satire_predictions)
    precision = satire_tp / precision_denominator if precision_denominator else None
    recall = satire_tp / n_satire if n_satire else None
    f1 = (
        round(2 * precision * recall / (precision + recall), 4)
        if precision and recall and (precision + recall) > 0
        else 0.0
    )

    per_source: list[dict] = []
    sources = sorted({row["source"] for row in rows})
    for source in sources:
        source_rows = [row for row in rows if row["source"] == source]
        counts = label_counts(source_rows)
        n = len(source_rows)
        per_source.append(
            {
                "source": source,
                "category": source_rows[0]["category"],
                "n": n,
                "label_counts": counts,
                "fake_rate": rate(counts["Fake"], n),
                "satire_rate": rate(counts["Satire"], n),
                "real_rate": rate(counts["Real"], n),
            }
        )

    label_totals = Counter(row["label"] for row in rows)
    method_totals = Counter(str(row.get("method") or "unknown") for row in rows)

    # Error examples: the exact items a reviewer would want to inspect.
    fake_false_positives = [
        {
            "id": row["id"],
            "category": row["category"],
            "source": row["source"],
            "label": row["label"],
            "confidence": row.get("confidence"),
            "method": row.get("method"),
            "reason": row.get("reason"),
            "title": row.get("title"),
        }
        for row in non_fake
        if row["label"] == "Fake"
    ]
    satire_false_negatives = [
        {
            "id": row["id"],
            "category": row["category"],
            "source": row["source"],
            "label": row["label"],
            "confidence": row.get("confidence"),
            "method": row.get("method"),
            "reason": row.get("reason"),
            "title": row.get("title"),
        }
        for row in satire_rows
        if row["label"] != "Satire"
    ]
    satire_false_positives = [
        {
            "id": row["id"],
            "category": row["category"],
            "source": row["source"],
            "label": row["label"],
            "confidence": row.get("confidence"),
            "method": row.get("method"),
            "reason": row.get("reason"),
            "title": row.get("title"),
        }
        for row in non_fake
        if row["label"] == "Satire"
    ]

    latencies = sorted(float(row.get("latency_ms") or 0.0) for row in rows)
    p50 = latencies[len(latencies) // 2] if latencies else 0.0
    p95 = latencies[min(len(latencies) - 1, int(len(latencies) * 0.95))] if latencies else 0.0

    return {
        "schema": "fnd.error_rate_probe_result.v1",
        "n_items": len(items),
        "n_predictions": len(predictions),
        "label_counts": {label: label_totals.get(label, 0) for label in LABELS},
        "method_counts": dict(sorted(method_totals.items())),
        "categories": categories,
        "legitimate_non_fake": {
            "categories": ["news", "opinion"],
            "n": n_non_fake,
            "fake_false_positive_rate": rate(fake_fp, n_non_fake),
            "satire_false_positive_rate": rate(satire_fp, n_non_fake),
            "abstention_or_error_rate": rate(abstain_non_fake, n_non_fake),
            "specificity_for_fake": rate(n_non_fake - fake_fp, n_non_fake),
        },
        "satire": {
            "n": n_satire,
            "recall": rate(satire_tp, n_satire),
            "labeled_fake_rate": rate(satire_labeled_fake, n_satire),
            "abstention_or_error_rate": rate(satire_abstain, n_satire),
            "predicted_positive_n": precision_denominator,
            "precision": (
                {
                    "count": satire_tp,
                    "n": precision_denominator,
                    "rate": round(precision, 4) if precision is not None else None,
                    "wilson_95": wilson(satire_tp, precision_denominator),
                }
                if precision_denominator
                else {"count": 0, "n": 0, "rate": None, "wilson_95": None}
            ),
            "f1": f1,
        },
        "satire_detection": {
            "positive_class": "Satire",
            "true_positive": satire_tp,
            "false_negative": n_satire - satire_tp,
            "false_positive": satire_fp,
            "true_negative": n_non_fake - satire_fp,
            "precision": round(precision, 4) if precision is not None else None,
            "recall": round(recall, 4) if recall is not None else None,
            "f1": f1,
            "note": (
                "Unknown/Error abstentions count as negatives (misses) here; "
                "precision is computed over all predicted Satire labels."
            ),
        },
        "per_source": per_source,
        "examples": {
            "fake_on_news_or_opinion": fake_false_positives,
            "non_satire_on_satire": satire_false_negatives,
            "satire_on_news_or_opinion": satire_false_positives,
        },
        "latency_ms": {
            "mean": round(sum(latencies) / len(latencies), 2) if latencies else 0.0,
            "p50": round(p50, 2),
            "p95": round(p95, 2),
            "total": round(sum(latencies), 2),
        },
    }


def pct(value: float | None) -> str:
    if value is None:
        return "n/a"
    return f"{value * 100:.1f}%"


def ci_text(interval: list[float] | None) -> str:
    if not interval:
        return "n/a"
    return f"{interval[0] * 100:.1f}–{interval[1] * 100:.1f}%"


def rate_cell(entry: dict) -> str:
    if entry["n"] == 0:
        return "n/a"
    return f"{pct(entry['rate'])} ({ci_text(entry['wilson_95'])})"


def _short(text: object, limit: int = 180) -> str:
    value = " ".join(str(text or "").split())
    return value if len(value) <= limit else value[: limit - 1].rstrip() + "…"


def render_report(
    result: dict,
    manifest: dict,
    *,
    name: str,
    dataset_sha256: str,
    items_path: Path,
) -> str:
    lines: list[str] = []
    add = lines.append
    add("# Error-rate probe report")
    add("")
    add("> **Not the v1.0 release gate.** Publisher-section labels on a single")
    add("> RSS snapshot, not double-annotated. No Fake-news stratum: Fake/Real")
    add("> precision and recall come from the supplementary external benchmark.")
    add("")
    try:
        probe_label = str(items_path.relative_to(ROOT))
    except ValueError:
        probe_label = str(items_path)
    add(f"- Run: `{name}`")
    add(f"- Frozen probe: `{probe_label}`")
    add(f"- Probe sha256: `{dataset_sha256}`")
    add(f"- Collected at: {manifest.get('collected_at', 'unknown')}")
    cats = result["categories"]
    add(f"- Items: {result['n_items']} (news {cats['news']['n']}, "
        f"opinion {cats['opinion']['n']}, satire {cats['satire']['n']})")
    meta = result.get("run_meta", {})
    add(f"- Run finished: {meta.get('finished_at', 'unknown')}")
    agent = meta.get("agent") or {}
    flags = [
        "live web: " + ("on" if meta.get("web") else "off"),
        "System 2 agent: " + (
            f"on ({agent.get('provider', '?')}/{agent.get('model', '?')}, "
            f"max {agent.get('max_turns', '?')} turns)"
            if meta.get("agent")
            else "off"
        ),
    ]
    add(f"- Configuration: {' · '.join(flags)}")
    if meta.get("sample_per_category"):
        add(
            f"- Subset run: seed-{meta.get('sample_seed')} stratified sample, "
            f"up to {meta['sample_per_category']} per category; rates cover this subset only."
        )
    elif meta.get("subset"):
        add("- Subset run: only selected item IDs were analysed; rates cover this subset only.")
    add("")
    add("## Headline rates")
    add("")
    non_fake = result["legitimate_non_fake"]
    satire = result["satire"]
    add("| Measure | Rate (Wilson 95% CI) | Count |")
    add("| --- | --- | ---: |")
    add(f"| Fake false-positive rate on news + opinion | {rate_cell(non_fake['fake_false_positive_rate'])} | {non_fake['fake_false_positive_rate']['count']}/{non_fake['n']} |")
    add(f"| Satire false-positive rate on news + opinion | {rate_cell(non_fake['satire_false_positive_rate'])} | {non_fake['satire_false_positive_rate']['count']}/{non_fake['n']} |")
    add(f"| Abstention/error rate on news + opinion | {rate_cell(non_fake['abstention_or_error_rate'])} | {non_fake['abstention_or_error_rate']['count']}/{non_fake['n']} |")
    add(f"| Satire recall (Satire labelled on satire) | {rate_cell(satire['recall'])} | {satire['recall']['count']}/{satire['n']} |")
    add(f"| Satire labelled Fake | {rate_cell(satire['labeled_fake_rate'])} | {satire['labeled_fake_rate']['count']}/{satire['n']} |")
    add(f"| Satire precision (all predicted Satire) | {rate_cell(satire['precision'])} | {satire['precision']['count']}/{satire['precision']['n']} |")
    add("")
    add("## By category")
    add("")
    add("| Category | N | Real | Fake | Satire | Unknown/Error | Fake rate | Satire rate |")
    add("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for category in CATEGORIES:
        entry = result["categories"][category]
        counts = entry["label_counts"]
        abstained = counts["Unknown"] + counts["Error"]
        add(
            f"| {category} | {entry['n']} | {counts['Real']} | {counts['Fake']} | "
            f"{counts['Satire']} | {abstained} | {rate_cell(entry['fake_rate'])} | "
            f"{rate_cell(entry['satire_rate'])} |"
        )
    add("")
    add("## Satire detection (positive class = Satire)")
    add("")
    sat = result["satire_detection"]
    add("| Metric | Value |")
    add("| --- | ---: |")
    add(f"| True positive | {sat['true_positive']} |")
    add(f"| False positive (news/opinion predicted Satire) | {sat['false_positive']} |")
    add(f"| False negative (satire not predicted Satire) | {sat['false_negative']} |")
    add(f"| True negative | {sat['true_negative']} |")
    add(f"| Precision | {pct(sat['precision'])} |")
    add(f"| Recall | {pct(sat['recall'])} |")
    add(f"| F1 | {pct(sat['f1'])} |")
    add("")
    add("Confusion naming above follows the positive class Satire:")
    add("TP = satire labelled Satire, FP = news/opinion labelled Satire,")
    add("FN = satire not labelled Satire (including Unknown/Error),")
    add("TN = news/opinion labelled anything else.")
    add("")
    add("## By source")
    add("")
    add("| Source | Category | N | Real | Fake | Satire | Unknown/Error | Fake rate | Satire rate |")
    add("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for entry in result["per_source"]:
        counts = entry["label_counts"]
        abstained = counts["Unknown"] + counts["Error"]
        add(
            f"| {entry['source']} | {entry['category']} | {entry['n']} | {counts['Real']} | "
            f"{counts['Fake']} | {counts['Satire']} | {abstained} | "
            f"{rate_cell(entry['fake_rate'])} | {rate_cell(entry['satire_rate'])} |"
        )
    add("")
    add("## Label and method paths")
    add("")
    add("| Label | Count |")
    add("| --- | ---: |")
    for label, count in result["label_counts"].items():
        add(f"| {label} | {count} |")
    add("")
    add("| Method | Count |")
    add("| --- | ---: |")
    for method, count in result["method_counts"].items():
        add(f"| {method} | {count} |")
    add("")
    add("## Error examples")
    add("")
    for key, title in (
        ("fake_on_news_or_opinion", "Fake on news/opinion (false positives)"),
        ("satire_on_news_or_opinion", "Satire on news/opinion (false positives)"),
        ("non_satire_on_satire", "Satire not labelled Satire (misses)"),
    ):
        examples = result["examples"][key]
        add(f"### {title}: {len(examples)}")
        add("")
        if not examples:
            add("None.")
            add("")
            continue
        add("| ID | Source | Label | Conf | Method | Title | Reason |")
        add("| --- | --- | --- | ---: | --- | --- | --- |")
        for row in examples[:25]:
            add(
                f"| {row['id']} | {row['source']} | {row['label']} | "
                f"{row.get('confidence')} | {row.get('method')} | "
                f"{_short(row.get('title'), 80)} | {_short(row.get('reason'), 140)} |"
            )
        if len(examples) > 25:
            add(f"| … | | | | | | +{len(examples) - 25} more in predictions JSONL |")
        add("")
    add("## Run configuration")
    add("")
    add("```json")
    add(json.dumps(result.get("run_meta", {}), indent=2, ensure_ascii=False))
    add("```")
    add("")
    add("## Honest limits")
    add("")
    for limit in manifest.get("honest_limits", []):
        add(f"- {limit}")
    add("")
    add("## Latency")
    add("")
    latency = result["latency_ms"]
    add(f"- Mean: {latency['mean']} ms · p50: {latency['p50']} ms · p95: {latency['p95']} ms · total: {latency['total']} ms")
    if meta.get("agent"):
        add("- Cost: $0 in this run for the local cached models and the configured free/self-hosted model brain; no paid API was called. Check your provider's pricing before using a paid model.")
    else:
        add("- Cost: $0 for this local configuration; no paid API is called.")
    add("")
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--items", default=str(DEFAULT_ITEMS), help="Frozen items.jsonl")
    parser.add_argument("--manifest", default=str(DEFAULT_MANIFEST), help="Frozen manifest.json")
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT), help="Output directory")
    parser.add_argument("--name", default="latest", help="Output file prefix")
    parser.add_argument(
        "--multilingual-model",
        default="",
        help="Optional local multilingual fake/real verdict model directory",
    )
    parser.add_argument(
        "--satire-model",
        default="",
        help="Optional local transformer satire classifier directory",
    )
    parser.add_argument(
        "--multilingual-english",
        action="store_true",
        help="Route English verdicts through the multilingual model as well",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.0,
        help="Optional temperature for the multilingual verdict model",
    )
    parser.add_argument("--model", default="", help="Override English verdict transformer model")
    parser.add_argument("--nli-model", default="", help="Override English NLI model")
    parser.add_argument(
        "--multilingual-nli-model", default="", help="Override multilingual NLI model"
    )
    parser.add_argument(
        "--allow-download",
        action="store_true",
        help="Allow Hugging Face network access (default: offline, cached models only)",
    )
    parser.add_argument(
        "--web",
        action="store_true",
        help="Enable the live claim-level web check (network; non-deterministic)",
    )
    parser.add_argument(
        "--agent",
        action="store_true",
        help="Enable the System 2 agent using the FND_BRAIN_* environment configuration",
    )
    parser.add_argument(
        "--ids",
        default="",
        help="Comma-separated item IDs to analyse (subset run); default: every item",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Reuse predictions already written for this --name and only run missing IDs",
    )
    parser.add_argument(
        "--sample-per-category",
        type=int,
        default=0,
        help="Draw a reproducible stratified sample of N items per category (0 = all)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Seed for --sample-per-category (default: 42)",
    )
    parser.add_argument("--json", action="store_true", help="Print summary as JSON")
    return parser


def select_ids(items: list[dict], ids: str = "", sample_per_category: int = 0, seed: int = 42) -> list[str]:
    """Return the item IDs selected by ``--ids`` and/or ``--sample-per-category``."""
    if ids:
        return [part.strip() for part in ids.split(",") if part.strip()]
    if sample_per_category <= 0:
        return []
    chosen: set[str] = set()
    for category in CATEGORIES:
        pool = sorted(
            str(row["id"]) for row in items if row.get("category") == category
        )
        rng = random.Random(f"{seed}:{category}")
        chosen.update(rng.sample(pool, min(sample_per_category, len(pool))))
    return [
        str(row["id"]) for row in items if str(row.get("id")) in chosen
    ]


def load_existing_predictions(path: Path) -> dict[str, dict]:
    """Read prediction rows from an existing JSONL file, keyed by item id."""
    rows: dict[str, dict] = {}
    if not path.exists():
        return rows
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(row, dict) and row.get("id"):
            rows[str(row["id"])] = row
    return rows


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    items_path = Path(args.items)
    manifest_path = Path(args.manifest)
    try:
        items, manifest, dataset_sha256 = load_probe(items_path, manifest_path)
    except Exception as exc:  # noqa: BLE001 - CLI boundary
        print(f"Error-rate probe load failed: {exc}", file=sys.stderr)
        return 2

    wanted = select_ids(
        items,
        args.ids,
        args.sample_per_category,
        args.seed,
    )
    if wanted:
        known = {str(row.get("id")) for row in items}
        missing = [item_id for item_id in wanted if item_id not in known]
        if missing:
            print(f"Unknown item IDs: {', '.join(missing)}", file=sys.stderr)
            return 2
        wanted_set = set(wanted)
        items = [row for row in items if str(row.get("id")) in wanted_set]

    if not args.allow_download:
        configure_hf_offline(True)

    settings = build_settings(args)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = "latest" if args.name == "latest" else args.name
    predictions_path = output_dir / f"{stem}-predictions.jsonl"
    metrics_path = output_dir / f"{stem}-metrics.json"
    report_path = output_dir / f"{stem}-report.md"
    partial_path = output_dir / f".{stem}-partial.jsonl"

    existing: dict[str, dict] = {}
    if args.resume:
        for path in (predictions_path, partial_path):
            existing.update(load_existing_predictions(path))

    def on_prediction(index: int, total: int, row: dict) -> None:
        # Append each finished item so a long live-agent run can be resumed.
        with partial_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
        print(
            f"[{index + 1}/{total}] {row['id']} {row['category']} {row['source']} -> "
            f"{row['label']} {row['confidence']} ({row['method']}, {row['latency_ms']:.0f} ms)",
            file=sys.stderr,
            flush=True,
        )

    started = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    predictions, versions = run_detector(
        items, settings, existing=existing, on_prediction=on_prediction
    )
    finished = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    run_meta = {
        "mode": "run-detector",
        "web": bool(settings.web_enabled),
        "agent": agent_run_meta(settings),
        "offline": bool(settings.offline),
        "subset": bool(wanted),
        "selected_ids": wanted or None,
        "sample_per_category": int(args.sample_per_category) or None,
        "sample_seed": int(args.seed) if args.sample_per_category else None,
        "resumed_predictions": len(existing),
        "dataset_sha256": dataset_sha256,
        "started_at": started,
        "finished_at": finished,
        "note": "Frozen error-rate probe run; not the v1.0 release gate.",
        "models": versions,
    }
    result = compute_metrics(items, predictions)
    result["run_meta"] = run_meta
    result["run_name"] = args.name
    result["dataset_sha256"] = dataset_sha256
    result["manifest_sha256"] = manifest.get("sha256")

    predictions_path.write_text(
        "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in predictions),
        encoding="utf-8",
    )
    metrics_path.write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    report_path.write_text(
        render_report(
            result,
            manifest,
            name=args.name,
            dataset_sha256=dataset_sha256,
            items_path=items_path.resolve(),
        ),
        encoding="utf-8",
    )
    partial_path.unlink(missing_ok=True)

    summary = {
        "n_items": result["n_items"],
        "fake_fp_rate_news_opinion": result["legitimate_non_fake"]["fake_false_positive_rate"],
        "satire_fp_rate_news_opinion": result["legitimate_non_fake"]["satire_false_positive_rate"],
        "satire_recall": result["satire"]["recall"],
        "satire_labeled_fake_rate": result["satire"]["labeled_fake_rate"],
        "predictions_path": str(predictions_path),
        "metrics_path": str(metrics_path),
        "report_path": str(report_path),
    }
    if args.json:
        print(json.dumps(summary, indent=2, ensure_ascii=False))
    else:
        print(f"Wrote {len(predictions)} predictions to {predictions_path}")
        print(f"Fake false-positive rate on news+opinion: {rate_cell(result['legitimate_non_fake']['fake_false_positive_rate'])}")
        print(f"Satire false-positive rate on news+opinion: {rate_cell(result['legitimate_non_fake']['satire_false_positive_rate'])}")
        print(f"Satire recall: {rate_cell(result['satire']['recall'])}")
        print(f"Satire labelled Fake: {rate_cell(result['satire']['labeled_fake_rate'])}")
        print(f"Report: {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
