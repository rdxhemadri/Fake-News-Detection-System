#!/usr/bin/env python3
"""Validate and freeze the v1.0 held-out evaluation set.

Refuses to overwrite an existing frozen file and refuses any dataset that does
not satisfy the pre-registered protocol (size, strata, licenses, label
provenance, annotator agreement, duplicates or overlap with tuning sets).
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


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--items", required=True, help="Candidate held-out JSONL file")
    parser.add_argument("--meta", required=True, help="JSON file with freeze metadata")
    parser.add_argument("--output", required=True, help="Destination frozen JSONL file")
    parser.add_argument("--manifest", required=True, help="Destination freeze manifest JSON")
    parser.add_argument(
        "--protocol",
        default=str(ROOT / "benchmark" / "evaluation" / "protocol.json"),
        help="Pre-registered protocol JSON",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    protocol = evaluation.load_protocol(args.protocol)
    items = evaluation.load_jsonl(args.items)
    metadata = json.loads(Path(args.meta).read_text(encoding="utf-8"))
    if not isinstance(metadata, dict):
        print("ERROR: metadata must be a JSON object", file=sys.stderr)
        return 2
    output = Path(args.output)
    manifest_path = Path(args.manifest)
    if output.exists() or manifest_path.exists():
        print("ERROR: refusing to overwrite an existing frozen set or manifest", file=sys.stderr)
        return 2
    try:
        manifest = evaluation.build_manifest(items, metadata, protocol)
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    forbidden = evaluation.load_forbidden_texts(protocol, ROOT)
    errors = evaluation.validate_dataset(
        items, protocol, manifest=manifest, forbidden_texts=forbidden
    )
    if errors:
        print(f"Dataset does not satisfy the v1.0 evaluation protocol ({len(errors)} issues):")
        for error in errors[:50]:
            print(f"- {error}")
        if len(errors) > 50:
            print(f"- ... and {len(errors) - 50} more")
        return 1
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(evaluation.canonical_dataset_bytes(items))
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        f"Frozen {len(items)} items -> {output} "
        f"(sha256 {manifest['dataset_sha256']}); manifest -> {manifest_path}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
