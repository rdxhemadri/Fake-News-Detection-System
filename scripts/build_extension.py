#!/usr/bin/env python3
"""Build deterministic Chromium and Firefox extension packages.

The unpacked ``extension/`` folder is the Chromium source of truth. Firefox
needs a few extra manifest keys, kept separately in
``extension/manifest.firefox.json`` so the shared manifest stays valid in
Chrome and Edge. This script merges that fragment for the Firefox package and
writes reproducible zip archives (no browser is required).

Examples::

    python scripts/build_extension.py
    python scripts/build_extension.py --out dist/extension
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EXT = ROOT / "extension"
ZIP_DATE = (1980, 1, 1, 0, 0, 0)

# Files shipped in both packages. Tests, store metadata and docs stay behind.
PACKAGE_FILES = (
    "popup.html",
    "popup.js",
    "popup_helpers.js",
    "popup.css",
    "PRIVACY.md",
)
ICON_FILES = (
    "icons/icon16.png",
    "icons/icon32.png",
    "icons/icon48.png",
    "icons/icon128.png",
)


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _deep_merge(base: dict, extra: dict) -> dict:
    merged = copy.deepcopy(base)
    for key, value in extra.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def build_manifests() -> tuple[dict, dict]:
    """Return ``(chromium_manifest, firefox_manifest)``."""
    base = load_json(EXT / "manifest.json")
    fragment_path = EXT / "manifest.firefox.json"
    if not fragment_path.is_file():
        raise FileNotFoundError(f"missing {fragment_path}")
    fragment = load_json(fragment_path)
    # The Firefox fragment must only add Firefox-specific keys.
    extra_keys = set(fragment) - {"browser_specific_settings"}
    if extra_keys:
        raise ValueError(
            "extension/manifest.firefox.json may only override browser_specific_settings, "
            f"found: {sorted(extra_keys)}"
        )
    gecko = (fragment.get("browser_specific_settings") or {}).get("gecko") or {}
    for key in ("id", "strict_min_version"):
        if not gecko.get(key):
            raise ValueError(f"manifest.firefox.json is missing browser_specific_settings.gecko.{key}")
    firefox = _deep_merge(base, fragment)
    return base, firefox


def package_entries(manifest: dict) -> list[tuple[str, bytes]]:
    entries: list[tuple[str, bytes]] = [
        ("manifest.json", (json.dumps(manifest, indent=2, ensure_ascii=False) + "\n").encode("utf-8"))
    ]
    for rel in PACKAGE_FILES + ICON_FILES:
        path = EXT / rel
        if not path.is_file():
            raise FileNotFoundError(f"missing extension file: {rel}")
        entries.append((rel, path.read_bytes()))
    return entries


def write_zip(path: Path, entries: list[tuple[str, bytes]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name, data in sorted(entries):
            info = zipfile.ZipInfo(name, date_time=ZIP_DATE)
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            archive.writestr(info, data)


def build(out_dir: Path | None = None) -> dict:
    """Build both packages and return their metadata."""
    chromium, firefox = build_manifests()
    version = str(chromium.get("version") or "0.0.0")
    target = out_dir or (ROOT / "dist" / "extension")
    target.mkdir(parents=True, exist_ok=True)
    results: dict[str, dict] = {}
    for name, manifest, suffix in (
        ("chromium", chromium, ".zip"),
        ("firefox", firefox, ".zip"),
    ):
        archive_path = target / f"fake-news-detection-{name}-{version}{suffix}"
        write_zip(archive_path, package_entries(manifest))
        digest = hashlib.sha256(archive_path.read_bytes()).hexdigest()
        results[name] = {
            "path": str(archive_path),
            "sha256": digest,
            "bytes": archive_path.stat().st_size,
            "version": version,
        }
    return {"output_dir": str(target), "packages": results}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="", help="Output directory (default: dist/extension)")
    parser.add_argument("--json", action="store_true", help="Print machine-readable JSON")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        result = build(Path(args.out) if args.out else None)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"Extension build failed: {exc}", file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        for name, info in result["packages"].items():
            print(f"{name}: {info['path']} ({info['bytes']} bytes, sha256 {info['sha256']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
