"""Command line interface for Fake News Detection System.

Examples::

    python -m fnd check "The central bank left interest rates unchanged on Thursday."
    python -m fnd check --url https://example.com/story --json
    python -m fnd check --jsonl articles.jsonl
    python -m fnd media photo.jpg --json
    python -m fnd serve
    python -m fnd version
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Iterable
from dataclasses import replace
from pathlib import Path

from . import __version__, media
from .batch import MIN_ARTICLE_CHARS, parse_line
from .config import Settings
from .detector import Detector, Verdict
from .model_assets import PRESETS as _MODEL_PRESETS

PRESET_NAMES = tuple(_MODEL_PRESETS)


def build_detector(settings: Settings) -> Detector:
    """Build the real detector. Tests replace this function."""
    return Detector.from_settings(settings)


def _scrape(url: str, settings: Settings) -> str:
    from .scraper import scrape_url  # noqa: PLC0415 - keep CLI start fast

    article = scrape_url(
        url,
        timeout=settings.url_timeout,
        allow_private=settings.allow_private_urls,
    )
    return article.full_text if article is not None else ""


def _print_verdict(verdict: Verdict) -> None:
    print(f"Label:      {verdict.label}")
    print(f"Confidence: {verdict.confidence:.1f}")
    print(f"Method:     {verdict.method}")
    print(f"Reason:     {verdict.reason}")
    if verdict.content_type:
        print(f"Content:    {verdict.content_type}")
    if verdict.ai_generated:
        label = verdict.ai_generated.get("label", "unknown")
        probability = verdict.ai_generated.get("probability")
        suffix = f" ({probability:.1f})" if isinstance(probability, (int, float)) else ""
        print(f"AI text:    {label}{suffix} (separate signal)")
    if verdict.clickbait:
        label = verdict.clickbait.get("label", "unknown")
        score = verdict.clickbait.get("score")
        suffix = f" ({score:.1f})" if isinstance(score, (int, float)) else ""
        print(f"Clickbait:  {label}{suffix} (separate signal)")
    for item in list(verdict.evidence)[:5]:
        title = item.get("title") or item.get("url") or "source"
        stance = item.get("stance", "")
        print(f"Evidence:   [{stance}] {title} {item.get('url', '')}".rstrip())
    for step in verdict.trail:
        detail = f" - {step['detail']}" if step.get("detail") else ""
        print(f"Trail:      {step.get('stage', '?')} {step.get('status', '?')}{detail}")


def _cmd_check(args: argparse.Namespace) -> int:
    settings = Settings.from_env()
    if args.offline:
        settings = replace(settings, offline=True)
    if args.jsonl:
        return _cmd_check_batch(args, settings)
    text = (args.text or "").strip()
    if args.url:
        if settings.offline:
            print(
                "URL checks are disabled in offline mode. Pass article text instead.",
                file=sys.stderr,
            )
            return 2
        text = _scrape(args.url, settings).strip()
        if not text:
            print(
                "Could not read that URL. Check that the link is public and reachable.",
                file=sys.stderr,
            )
            return 2
    if len(text) < MIN_ARTICLE_CHARS:
        print("Add at least a few sentences of news text to analyse.", file=sys.stderr)
        return 2
    verdict = build_detector(settings).analyze(text)
    if args.json:
        print(json.dumps(verdict.to_dict(), indent=2, ensure_ascii=False))
    else:
        _print_verdict(verdict)
    return 1 if verdict.is_error else 0


def _cmd_check_batch(args: argparse.Namespace, settings: Settings) -> int:
    if args.jsonl == "-":
        return _check_lines(sys.stdin, settings)
    path = Path(args.jsonl)
    try:
        handle = path.open(encoding="utf-8")
    except OSError as exc:
        print(f"Could not read {path}: {exc}", file=sys.stderr)
        return 2
    with handle:
        return _check_lines(handle, settings)


def _check_lines(lines: Iterable[str], settings: Settings) -> int:
    """Check one line at a time, so a large batch is never held in memory."""
    detector = None
    failed = False
    for number, raw in enumerate(lines, start=1):
        line = raw.strip()
        if not line:
            continue
        row, text, error = parse_line(line, number)
        if error is None and len(text) < MIN_ARTICLE_CHARS:
            error = "Add at least a few sentences of news text to analyse."
        if error:
            row["error"] = error
            failed = True
        else:
            if detector is None:
                detector = build_detector(settings)
            verdict = detector.analyze(text)
            row.update(verdict.to_dict())
            failed = failed or verdict.is_error
        print(json.dumps(row, ensure_ascii=False), flush=True)
    return 1 if failed else 0


def _cmd_media(args: argparse.Namespace) -> int:
    path = Path(args.file)
    if not path.is_file():
        print(f"File not found: {path}", file=sys.stderr)
        return 2
    settings = Settings.from_env()
    try:
        size = path.stat().st_size
    except OSError as exc:
        print(f"Could not read {path}: {exc}", file=sys.stderr)
        return 2
    if size > settings.max_media_bytes:
        print(
            f"Media file is larger than the {settings.max_media_bytes} byte limit.",
            file=sys.stderr,
        )
        return 2
    try:
        data = path.read_bytes()
    except OSError as exc:
        print(f"Could not read {path}: {exc}", file=sys.stderr)
        return 2
    try:
        result = media.analyze_media(path.name, data, settings=settings)
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return 0
    print(f"File:       {result.get('filename', path.name)}")
    print(f"Type:       {result.get('media_type', 'unknown')}")
    print(f"SHA-256:    {result.get('sha256', '')}")
    print(f"Label:      {result.get('label', 'Unknown')}")
    if result.get("ai_probability") is not None:
        print(f"AI score:   {result['ai_probability']:.1f}")
    print(f"Method:     {result.get('method', '')}")
    reverse_lookup = result.get("reverse_lookup") or {}
    for match in reverse_lookup.get("matches", []):
        print(f"Match:      {match.get('score')} {match.get('source')} {match.get('url')}")
    if reverse_lookup and not reverse_lookup.get("available"):
        print(f"Lookup:     unavailable ({reverse_lookup.get('reason', 'unknown')})")
    for finding in result.get("findings", []):
        print(f"Finding:    {finding}")
    for note in result.get("notes", []):
        print(f"Note:       {note}")
    return 0


def _cmd_serve(args: argparse.Namespace) -> int:
    from .app import create_app  # noqa: PLC0415 - keep CLI start fast

    settings = Settings.from_env()
    if args.host:
        settings = replace(settings, host=args.host)
    if args.port:
        settings = replace(settings, port=args.port)
    app = create_app(settings)
    print(f"Starting Fake News Detection System on http://{settings.host}:{settings.port}")
    app.run(host=settings.host, port=settings.port, debug=settings.debug)
    return 0


def _cmd_version(_args: argparse.Namespace) -> int:
    print(f"fnd {__version__}")
    return 0


def _cmd_models_list(args: argparse.Namespace) -> int:
    from .model_assets import all_asset_status  # noqa: PLC0415

    settings = Settings.from_env()
    cache_dir = getattr(args, "cache_dir", "") or None
    rows = all_asset_status(settings, cache_dir=cache_dir)
    if getattr(args, "json", False):
        print(json.dumps(rows, indent=2, ensure_ascii=False))
        return 0
    for row in rows:
        status = row["status"]
        marker = {
            "ready": "[ready]  ",
            "cached": "[ready]  ",
            "missing": "[missing]",
            "missing-local": "[missing]",
            "optional": "[optional]",
            "not-configured": "[off]    ",
        }.get(status, "[?]      ")
        model_id = row["model_id"] or "(not configured)"
        size = f"~{row['approx_mb']} MB" if row["remote"] else "local"
        print(f"{marker} {row['key']:<21} {model_id}  ({size}, {row['license']})")
        print(f"          {row['purpose']} [{row['env_var'] or 'alternative, no env var'}]")
    print(
        "\nDownload with `fnd models prefetch` (--set core|english|all or --keys key1,key2). "
        "Local checkpoints (multilingual_verdict, satire_transformer) are not on the Hub."
    )
    return 0


def _cmd_models_prefetch(args: argparse.Namespace) -> int:
    from .model_assets import (  # noqa: PLC0415
        prefetch_assets,
        preset_size_mb,
        resolve_prefetch_keys,
    )

    settings = Settings.from_env()
    try:
        keys = resolve_prefetch_keys(args.set or "", args.keys or "")
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    if args.dry_run:
        rows = []
        from .model_assets import ASSETS_BY_KEY, configured_model_id, is_model_cached  # noqa: PLC0415

        for key in keys:
            asset = ASSETS_BY_KEY[key]
            model_id, _configured = configured_model_id(asset, settings)
            rows.append(
                {
                    "key": key,
                    "model_id": model_id,
                    "approx_mb": asset.approx_mb,
                    "cached": is_model_cached(model_id, args.cache_dir or None),
                    "status": "cached" if is_model_cached(model_id, args.cache_dir or None) else "to-download",
                }
            )
        if args.json:
            print(json.dumps(rows, indent=2, ensure_ascii=False))
        else:
            for row in rows:
                print(f"{row['status']:<12} {row['key']:<21} {row['model_id']} (~{row['approx_mb']} MB)")
            total = sum(row["approx_mb"] for row in rows if not row["cached"])
            print(f"Approximate download for missing models: {total} MB")
        return 0

    if not args.json:
        total = preset_size_mb(keys)
        print(f"Prefetching {len(keys)} model(s) (about {total} MB if nothing is cached) ...")
    results = prefetch_assets(
        settings,
        keys=keys,
        cache_dir=args.cache_dir or None,
        force=args.force,
    )
    if args.json:
        print(json.dumps(results, indent=2, ensure_ascii=False))
    else:
        for row in results:
            print(f"[{row['status']:<10}] {row['key']:<21} {row['model_id']} - {row.get('detail', '')}")
    failed = any(row["status"] in {"error", "missing-local", "missing"} for row in results)
    if not args.json:
        if failed:
            print("Some models could not be prefetched. Fix the errors above and retry.", file=sys.stderr)
        else:
            print("Done. All requested models are available offline.")
    return 1 if failed else 0


def _cmd_doctor(args: argparse.Namespace) -> int:
    from .doctor import format_checks, has_failures, run_checks  # noqa: PLC0415

    settings = Settings.from_env()
    checks = run_checks(settings, cache_dir=args.cache_dir or None)
    if args.json:
        print(json.dumps(checks, indent=2, ensure_ascii=False))
    else:
        print(format_checks(checks))
    return 1 if has_failures(checks) else 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m fnd",
        description="Check news text, URLs and media from the terminal.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    check = subparsers.add_parser("check", help="Check article text or a URL")
    check.add_argument("text", nargs="?", default="", help="Article text to check")
    check.add_argument("--url", default="", help="Public article URL to fetch and check")
    check.add_argument("--json", action="store_true", help="Print the full JSON result")
    check.add_argument("--offline", action="store_true", help="Block all network calls")
    check.add_argument(
        "--jsonl",
        default="",
        metavar="FILE",
        help="Check one article per line (plain text or JSON with a text field); "
        "use - for stdin. Prints one JSON result per line",
    )
    check.set_defaults(handler=_cmd_check)

    analyze = subparsers.add_parser("media", help="Check an image, video or audio file")
    analyze.add_argument("file", help="Path to the media file")
    analyze.add_argument("--json", action="store_true", help="Print the full JSON result")
    analyze.set_defaults(handler=_cmd_media)

    serve = subparsers.add_parser("serve", help="Start the web app and API")
    serve.add_argument("--host", default="", help="Bind address (default: FND_HOST or 127.0.0.1)")
    serve.add_argument("--port", type=int, default=0, help="Port (default: FND_PORT or 5000)")
    serve.set_defaults(handler=_cmd_serve)

    models = subparsers.add_parser(
        "models", help="Show model cache status and prefetch models for offline use"
    )
    models.set_defaults(handler=_cmd_models_list)
    model_commands = models.add_subparsers(dest="models_command")
    model_list = model_commands.add_parser("list", help="List models and whether they are cached")
    model_list.add_argument("--json", action="store_true", help="Print JSON")
    model_list.add_argument("--cache-dir", default="", help="Override the Hugging Face hub cache dir")
    model_list.set_defaults(handler=_cmd_models_list)
    prefetch = model_commands.add_parser(
        "prefetch", help="Download models before going offline or building an image"
    )
    prefetch.add_argument(
        "--set",
        default="",
        choices=["", *PRESET_NAMES],
        help="Preset: core (default, full default pipeline), english, or all",
    )
    prefetch.add_argument(
        "--keys", default="", help="Comma-separated model keys instead of a preset"
    )
    prefetch.add_argument("--cache-dir", default="", help="Override the Hugging Face hub cache dir")
    prefetch.add_argument("--force", action="store_true", help="Re-check/re-download even if cached")
    prefetch.add_argument("--dry-run", action="store_true", help="Show what would be downloaded")
    prefetch.add_argument("--json", action="store_true", help="Print JSON")
    prefetch.set_defaults(handler=_cmd_models_prefetch)

    doctor = subparsers.add_parser(
        "doctor", help="Check Python deps, cached models, offline readiness and the brain"
    )
    doctor.add_argument("--json", action="store_true", help="Print JSON")
    doctor.add_argument("--cache-dir", default="", help="Override the Hugging Face hub cache dir")
    doctor.set_defaults(handler=_cmd_doctor)

    version = subparsers.add_parser("version", help="Print the version")
    version.set_defaults(handler=_cmd_version)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "check":
        given = [bool(args.text), bool(args.url), bool(args.jsonl)]
        if not any(given):
            parser.error("give article text, --url or --jsonl")
        if sum(given) > 1:
            parser.error("give only one of article text, --url or --jsonl")
    return args.handler(args)


if __name__ == "__main__":
    raise SystemExit(main())
