#!/usr/bin/env python3
"""Set the GitHub repository description, homepage, topics and Pages demo.

Usage::

    python scripts/set_github_about.py

The script asks for your GitHub username and a classic token with the "repo"
scope. The token input is hidden, like a password. You can also set
``GITHUB_USERNAME`` and ``GITHUB_TOKEN`` in the environment to skip the
prompts.

Optional: ``GITHUB_REPO`` (default: ``<username>/Fake-News-Detection-System``),
``DEMO_URL`` (default: the GitHub Pages URL) and ``ENABLE_PAGES`` (default:
``true``).
"""

from __future__ import annotations

import getpass
import json
import os
import sys
import time
import urllib.error
import urllib.request

DESCRIPTION = (
    "Open-source fake news and AI-media detector: claim-level fact-checking, "
    "satire, clickbait and AI-text signals, image/video/audio provenance checks, "
    "audit trail, API, CLI and Docker."
)
# GitHub allows up to 20 topics, lowercase with hyphens, max 50 characters.
# Keep this list in sync with docs/FLAGSHIP.md.
TOPICS = [
    "fake-news-detection",
    "misinformation",
    "disinformation",
    "fact-checking",
    "deepfake-detection",
    "ai-generated-text-detection",
    "ai-generated-images",
    "image-forensics",
    "media-forensics",
    "synthetic-media-detection",
    "aigc-detection",
    "audio-deepfake-detection",
    "content-provenance",
    "c2pa",
    "osint",
    "python",
    "flask",
    "huggingface",
    "machine-learning",
    "docker",
]
PAGES_URL = "https://rdxhemadri.github.io/Fake-News-Detection-System/"


def _prompt(label: str, default: str = "") -> str:
    suffix = f" [{default}]" if default else ""
    try:
        value = input(f"{label}{suffix}: ").strip()
    except EOFError:
        value = ""
    return value or default


def _credentials(repo: str) -> tuple[str, str]:
    token = os.environ.get("GITHUB_TOKEN", "").strip()
    username = os.environ.get("GITHUB_USERNAME", "").strip()
    default_user = repo.split("/", 1)[0] if "/" in repo else "rdxhemadri"
    if token:
        return username or default_user, token

    if not username:
        username = _prompt("GitHub username", default_user)
    token = getpass.getpass("GitHub token (access token, hidden): ").strip()
    return username, token


def _api_request(
    url: str,
    token: str,
    *,
    method: str = "GET",
    payload: dict | None = None,
    accept: str = "application/vnd.github+json",
) -> dict:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    request = urllib.request.Request(
        url,
        data=data,
        method=method,
        headers={
            "Authorization": f"token {token}",
            "Accept": accept,
            "Content-Type": "application/json",
            "User-Agent": "fnd-metadata-script",
        },
    )
    with urllib.request.urlopen(request, timeout=30) as response:
        body = response.read().decode("utf-8")
        return json.loads(body) if body else {}


def _set_topics(repo: str, token: str) -> list[str]:
    """Set About topics with the dedicated endpoint.

    A repository PATCH accepts ``topics`` but GitHub can ignore it. The
    dedicated topics endpoint always updates the About sidebar.
    """
    data = _api_request(
        f"https://api.github.com/repos/{repo}/topics",
        token,
        method="PUT",
        payload={"names": TOPICS},
        accept="application/vnd.github.mercy-preview+json",
    )
    return list(data.get("names", TOPICS))


def _url_status(url: str, timeout: float = 15.0) -> int | None:
    """Return the HTTP status for ``url``, or ``None`` if it is unreachable."""
    request = urllib.request.Request(
        url,
        method="GET",
        headers={"User-Agent": "fnd-metadata-script/1.0"},
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return int(response.status)
    except urllib.error.HTTPError as exc:
        return int(exc.code)
    except Exception:  # noqa: BLE001 - network errors are reported as unreachable
        return None


def _verify_demo_url(
    url: str, *, attempts: int = 6, delay: float = 5.0
) -> tuple[bool, int | None]:
    """Poll ``url`` until it returns 200 or attempts are exhausted."""
    attempts = max(1, attempts)
    status: int | None = None
    for attempt in range(attempts):
        status = _url_status(url)
        if status == 200:
            return True, status
        if attempt < attempts - 1:
            time.sleep(delay)
    return False, status


def _enable_pages(repo: str, token: str) -> bool:
    """Enable GitHub Pages from the ``docs/`` folder on ``main``."""
    url = f"https://api.github.com/repos/{repo}/pages"
    payload = {"source": {"branch": "main", "path": "/docs"}}
    try:
        data = _api_request(url, token, method="POST", payload=payload)
    except urllib.error.HTTPError as exc:
        if exc.code == 409:
            print("  pages:       already enabled (checking URL)")
            return True
        body = exc.read().decode("utf-8", errors="replace")
        print(
            f"  pages:       could not enable automatically ({exc.code}: {body})",
            file=sys.stderr,
        )
        print(
            "               In GitHub: Settings -> Pages -> GitHub Actions "
            "(or Deploy from a branch -> main / docs)",
            file=sys.stderr,
        )
        return False
    except Exception as exc:  # noqa: BLE001 - keep the metadata update useful
        print(f"  pages:       could not enable automatically ({exc})", file=sys.stderr)
        return False
    print(f"  pages:       enabled at {data.get('html_url', PAGES_URL)}")
    return True


def main() -> int:
    repo = os.environ.get("GITHUB_REPO", "").strip()
    username, token = _credentials(repo)
    if not token:
        print("A GitHub token with repo scope is required.", file=sys.stderr)
        return 1
    if not repo:
        repo = f"{username or 'rdxhemadri'}/Fake-News-Detection-System"

    demo_url = os.environ.get("DEMO_URL", PAGES_URL)
    payload = {
        "description": DESCRIPTION,
        "homepage": demo_url,
        "has_issues": True,
        "has_wiki": False,
        "has_discussions": True,
    }

    try:
        data = _api_request(
            f"https://api.github.com/repos/{repo}",
            token,
            method="PATCH",
            payload=payload,
        )
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        print(f"GitHub API error {exc.code}: {body}", file=sys.stderr)
        return 1
    except Exception as exc:  # noqa: BLE001
        print(f"Request failed: {exc}", file=sys.stderr)
        return 1

    print(f"Updated {data.get('full_name')}")
    print(f"  description: {data.get('description')}")
    print(f"  homepage:    {data.get('homepage')}")

    try:
        topics = _set_topics(repo, token)
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        print(f"Topics API error {exc.code}: {body}", file=sys.stderr)
        return 1
    except Exception as exc:  # noqa: BLE001
        print(f"Topics request failed: {exc}", file=sys.stderr)
        return 1
    print(f"  topics:      {', '.join(topics)}")

    enable_pages = os.environ.get("ENABLE_PAGES", "true").strip().lower()
    if enable_pages not in {"0", "false", "no", "off"}:
        if not _enable_pages(repo, token):
            return 1
        ok, status = _verify_demo_url(demo_url)
        if not ok:
            detail = status if status is not None else "unreachable"
            print(
                f"  demo URL:    {demo_url} did not return 200 (got {detail})",
                file=sys.stderr,
            )
            return 1
        print(f"  demo URL:    {demo_url} returned 200")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
