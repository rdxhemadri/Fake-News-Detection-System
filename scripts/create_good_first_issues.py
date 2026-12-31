#!/usr/bin/env python3
"""Create the starter "good first issue" list with the GitHub API.

Usage::

    python scripts/create_good_first_issues.py
    python scripts/create_good_first_issues.py --dry-run

The script asks for your GitHub username and a token with the "repo" scope,
or reads ``GITHUB_USERNAME`` and ``GITHUB_TOKEN`` from the environment. It is
idempotent: an issue whose title already exists is skipped, so it is safe to
run again after new issues are added to this list.

Optional: ``GITHUB_REPO`` (default: ``<username>/Fake-News-Detection-System``).
"""

from __future__ import annotations

import os
import sys
import urllib.error

try:
    from set_github_about import _api_request, _credentials
except ImportError:  # loaded as scripts.create_good_first_issues in tests
    from scripts.set_github_about import _api_request, _credentials

LABELS = ("good first issue", "help wanted")
ISSUES: tuple[tuple[str, str], ...] = (
    (
        "Add 10 new benchmark items with source URLs and expected labels",
        "Add labelled rows to `benchmark/dataset.jsonl` with a source URL, a licence note and "
        "the expected label. Do not change `benchmark/heldout.jsonl`. See `CONTRIBUTING.md` and "
        "`benchmark/README.md` for the row format.",
    ),
    (
        "Add edge-case tests for fnd/clickbait.py",
        "Cover emoji, all-caps headlines, very short text and plain news prose. Tests must not "
        "use the network or a model. See `tests/test_new_features.py` for the existing style.",
    ),
    (
        "Add more fact-checker domains for India, Africa and Latin America",
        "Extend `DEFAULT_FACT_CHECKERS` in `fnd/config.py` with outlets that publish corrections. "
        "Add a short test or note in `CONTRIBUTING.md`.",
    ),
    (
        "Add a --format markdown option to benchmark/run_benchmark.py",
        "Write the per-item results table as Markdown so contributors can paste results into an "
        "issue. Keep the current JSON/console output as the default.",
    ),
    (
        "Add FTS5 full-text search over saved brain sessions",
        "Extend `fnd/brain/sessions.py` with a search method and a CLI subcommand. Use SQLite "
        "FTS5 (no extra dependency) and add tests in `tests/test_brain.py`.",
    ),
    (
        "Add a sample check_fn availability example for brain tools",
        "Show how a tool becomes unavailable when a dependency (for example an API key or local "
        "file) is missing. Update the docs in `fnd/brain/tools.py` and add a test in "
        "`tests/test_brain.py`.",
    ),
    (
        "Add a --jsonl batch mode to the fnd CLI",
        "Accept one article per line or a JSONL file in `fnd/__main__.py` and print one JSON "
        "result per row. Add tests with fake detectors in `tests/test_cli.py`.",
    ),
    (
        "Add a model card template under training/models/",
        "Create `training/models/TEMPLATE.md` with base model, data, licence, seed, "
        "hyperparameters, validation and held-out scores, known failures and author. Link it "
        "from `docs/MODELS.md`.",
    ),
    (
        "[tests] Add offline tests for fnd/scraper.py URL safety and charset handling",
        "Raise coverage for `fnd/scraper.py` (about 58%) with deterministic, offline tests: "
        "URL scheme/private-address/redirect validation and quoted, uppercase or unknown "
        "charset handling. No real network calls. See `tests/test_scraper.py` and "
        "`tests/test_scraper_security.py`.",
    ),
    (
        "[tests] Raise coverage for fnd/decision.py routing and evidence branches",
        "Raise coverage for `fnd/decision.py` (about 55%) with fakes and monkeypatching: "
        "heuristic satire/clickbait/check-worthiness boundaries, HTTP System 1 parsing errors, "
        "gatekeeper conflict/debunk branches and `quick_stance`.",
    ),
    (
        "[tests] Add offline tests for fnd/media.py media detection and error paths",
        "Raise coverage for `fnd/media.py` (about 72%) without FFmpeg or model downloads: "
        "media-type detection, label helpers, frame timestamp sampling, validation and size "
        "limits, detector normalization and keyframe failure paths. See "
        "`tests/test_media_detector.py`.",
    ),
    (
        "[docs] Add a model card for the local image and video keyframe detector",
        "Create `training/models/local-media-detector.md` from `TEMPLATE.md` for "
        "`Organika/sdxl-detector` (CC BY-NC 3.0, evaluation only) and "
        "`umm-maybe/AI-image-detector` (CC BY 4.0). Document keyframe sampling, what the smoke "
        "test does and does not measure, and limitations; link it from `MODEL_LICENSES.md`, "
        "`docs/MODELS.md` and `ROADMAP.md`.",
    ),
)


def _ensure_labels(repo: str, token: str) -> None:
    colors = {"good first issue": "7057ff", "help wanted": "008672"}
    descriptions = {
        "good first issue": "Good for newcomers",
        "help wanted": "Extra attention is needed",
    }
    for label in LABELS:
        try:
            _api_request(
                f"https://api.github.com/repos/{repo}/labels",
                token,
                method="POST",
                payload={
                    "name": label,
                    "color": colors[label],
                    "description": descriptions[label],
                },
            )
        except urllib.error.HTTPError as exc:
            if exc.code != 422:  # 422 means the label already exists
                raise


def _existing_titles(repo: str, token: str) -> set[str]:
    issues = _api_request(
        f"https://api.github.com/repos/{repo}/issues?state=all&per_page=100",
        token,
    )
    return {
        str(item.get("title", ""))
        for item in issues
        if isinstance(item, dict) and "pull_request" not in item
    }


def main(argv: list[str] | None = None) -> int:
    arguments = list(sys.argv[1:] if argv is None else argv)
    dry_run = "--dry-run" in arguments
    if dry_run:
        arguments.remove("--dry-run")
    if arguments:
        print(f"Unknown option: {arguments[0]}", file=sys.stderr)
        return 2

    if dry_run:
        for title, _body in ISSUES:
            print(f"Would create: {title}")
        return 0

    repo = os.environ.get("GITHUB_REPO", "").strip()
    username, token = _credentials(repo)
    if not token:
        print("A GitHub token with repo scope is required.", file=sys.stderr)
        return 1
    if not repo:
        repo = f"{username or 'rdxhemadri'}/Fake-News-Detection-System"

    try:
        _ensure_labels(repo, token)
        existing = _existing_titles(repo, token)
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        print(f"GitHub API error {exc.code}: {body}", file=sys.stderr)
        return 1
    except Exception as exc:  # noqa: BLE001
        print(f"Request failed: {exc}", file=sys.stderr)
        return 1

    created = 0
    skipped = 0
    for title, body in ISSUES:
        if title in existing:
            print(f"  skip (exists): {title}")
            skipped += 1
            continue
        try:
            issue = _api_request(
                f"https://api.github.com/repos/{repo}/issues",
                token,
                method="POST",
                payload={"title": title, "body": body, "labels": list(LABELS)},
            )
        except urllib.error.HTTPError as exc:
            error = exc.read().decode("utf-8", errors="replace")
            print(f"Could not create {title!r} ({exc.code}): {error}", file=sys.stderr)
            return 1
        except Exception as exc:  # noqa: BLE001
            print(f"Could not create {title!r}: {exc}", file=sys.stderr)
            return 1
        print(f"  created: {issue.get('html_url', title)}")
        created += 1
    print(f"Done on {repo}: {created} created, {skipped} skipped.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
