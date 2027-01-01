#!/usr/bin/env python3
"""Check links in the README and documentation.

Local relative links and anchors are checked offline. With ``--external`` the
script also requests public HTTP(S) links (and the critical public surfaces
listed below) with a browser user agent, retries transient failures, and exits
non-zero if any link is broken.

Usage::

    python scripts/check_links.py
    python scripts/check_links.py --external
"""

from __future__ import annotations

import argparse
import re
import sys
import time
import urllib.parse
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

ROOT_DOCS = [
    "README.md",
    "CONTRIBUTING.md",
    "SECURITY.md",
    "SUPPORT.md",
    "GOVERNANCE.md",
    "ROADMAP.md",
    "CHANGELOG.md",
    "MODEL_LICENSES.md",
]
CRITICAL_URLS = [
    "https://rdxhemadri.github.io/Fake-News-Detection-System/",
    "https://colab.research.google.com/github/rdxhemadri/Fake-News-Detection-System/blob/main/docs/demo.ipynb",
    "https://github.com/rdxhemadri/Fake-News-Detection-System/pkgs/container/fake-news-detection-system",
    "https://pypi.org/project/fake-news-detection-system/",
]
SKIP_HOSTS = {
    "127.0.0.1",
    "localhost",
    "0.0.0.0",
    "example.com",
    "example.org",
    "example.net",
    "api.provider.example",
    "provider.example",
    "hooks.slack.com",
}
# Hosts that return 401/403/429 to datacenter IPs or unauthenticated clients
# but work in a normal browser (Hugging Face account pages require login).
# Their links are still checked for non-blocked error codes (404, 500, ...).
BOT_BLOCKED_OK = {
    "datacommons.org",
    "huggingface.co",
    "liberapay.com",
    "www.buymeacoffee.com",
    "buymeacoffee.com",
    "www.patreon.com",
    "patreon.com",
}
PLACEHOLDER_RE = re.compile(r"(?:<[^>]*>|\{[^}]*\}|\.\.\.|your[-_]|YOUR_|change-me)")

INLINE_LINK_RE = re.compile(r"!?\[[^\]]*\]\(\s*<?([^)\s>]+)>?(?:\s+[\"'][^\"']*[\"'])?\s*\)")
REFERENCE_LINK_RE = re.compile(r"^\s*\[[^\]]+\]:\s*<?(\S+)>?(?:\s+.*)?$", re.MULTILINE)
AUTOLINK_RE = re.compile(r"<((?:https?://|mailto:)[^>\s]+)>")
HTML_LINK_RE = re.compile(r"""(?:href|src)\s*=\s*["']([^"']+)["']""", re.IGNORECASE)


def _doc_files() -> list[Path]:
    files = [ROOT / name for name in ROOT_DOCS if (ROOT / name).is_file()]
    docs = ROOT / "docs"
    if docs.is_dir():
        for path in sorted(docs.rglob("*")):
            if path.suffix.lower() not in {".md", ".html"}:
                continue
            files.append(path)
    return files


def _strip_code(text: str) -> str:
    text = re.sub(r"```.*?```", "", text, flags=re.DOTALL)
    text = re.sub(r"`[^`\n]*`", "", text)
    return text


def extract_links(path: Path) -> list[tuple[str, int]]:
    """Return ``(target, line)`` pairs from a Markdown or HTML document."""
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".html":
        pattern = HTML_LINK_RE
        cleaned = _strip_code(text)
    else:
        cleaned = _strip_code(text)
        pattern = None
    links: list[tuple[str, int]] = []
    if pattern is not None:
        for match in pattern.finditer(cleaned):
            line = cleaned.count("\n", 0, match.start()) + 1
            links.append((match.group(1).strip(), line))
    else:
        for regex in (INLINE_LINK_RE, REFERENCE_LINK_RE, AUTOLINK_RE):
            for match in regex.finditer(cleaned):
                line = cleaned.count("\n", 0, match.start()) + 1
                links.append((match.group(1).strip(), line))
    return links


def _is_skipped(target: str) -> bool:
    if not target or target.startswith(("#", "mailto:", "tel:", "javascript:")):
        return True
    if PLACEHOLDER_RE.search(target):
        return True
    if target.startswith(("http://", "https://")):
        host = urllib.parse.urlparse(target).hostname or ""
        return host.lower() in SKIP_HOSTS
    return False


def _target_path(source: Path, target: str) -> Path | None:
    parsed = urllib.parse.urlparse(target)
    if parsed.scheme or parsed.netloc:
        return None
    local = urllib.parse.unquote(parsed.path)
    if not local:
        return None
    if local.startswith("/"):
        return (ROOT / local.lstrip("/")).resolve()
    return (source.parent / local).resolve()


def check_local(files: list[Path]) -> list[tuple[Path, int, str]]:
    failures: list[tuple[Path, int, str]] = []
    for path in files:
        for target, line in extract_links(path):
            if _is_skipped(target):
                continue
            if target.startswith(("http://", "https://")):
                continue
            resolved = _target_path(path, target)
            if resolved is None:
                continue
            try:
                resolved.relative_to(ROOT.resolve())
            except ValueError:
                failures.append((path, line, f"link escapes repository: {target}"))
                continue
            if not resolved.exists():
                failures.append((path, line, f"missing local link target: {target}"))
    return failures


def external_urls(files: list[Path]) -> list[str]:
    urls = {url for url in CRITICAL_URLS}
    for path in files:
        for target, _line in extract_links(path):
            if target.startswith(("http://", "https://")) and not _is_skipped(target):
                urls.add(target)
    return sorted(urls)


def _status(url: str) -> int | None:
    try:
        import requests
    except ImportError:  # pragma: no cover - CLI guidance
        print("requests is required for --external; install requirements.txt", file=sys.stderr)
        return None
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
            "(KHTML, like Gecko) Chrome/124.0 Safari/537.36 fnd-link-check"
        ),
        "Accept": "text/html,application/xhtml+xml,application/json;q=0.9,*/*;q=0.8",
    }
    session = requests.Session()
    try:
        response = session.head(url, headers=headers, timeout=20, allow_redirects=True)
        if response.status_code in {400, 401, 403, 405, 406, 501}:
            response.close()
            response = session.get(
                url, headers=headers, timeout=20, allow_redirects=True, stream=True
            )
        status = response.status_code
        response.close()
        return status
    except Exception:  # noqa: BLE001 - report as unreachable
        return None
    finally:
        session.close()


def _acceptable(url: str, status: int | None) -> bool:
    """Return True for success responses and documented bot-block responses."""
    if status is None:
        return False
    if 200 <= status < 400:
        return True
    host = (urllib.parse.urlparse(url).hostname or "").lower()
    return host in BOT_BLOCKED_OK and status in {401, 403, 429}


def check_url(url: str, *, attempts: int = 3, delay: float = 1.0) -> tuple[str, int | None]:
    status: int | None = None
    for attempt in range(attempts):
        status = _status(url)
        if _acceptable(url, status):
            return url, status
        if attempt < attempts - 1:
            time.sleep(delay * (attempt + 1))
    return url, status


def check_external(urls: list[str], *, workers: int = 8) -> list[tuple[str, int | None]]:
    failures: list[tuple[str, int | None]] = []
    with ThreadPoolExecutor(max_workers=min(workers, max(1, len(urls)))) as pool:
        futures = [pool.submit(check_url, url) for url in urls]
        for future in as_completed(futures):
            url, status = future.result()
            if not _acceptable(url, status):
                failures.append((url, status))
    return sorted(failures)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--external",
        action="store_true",
        help="also check public HTTP(S) links and critical public URLs",
    )
    args = parser.parse_args(argv)

    files = _doc_files()
    local_failures = check_local(files)
    if local_failures:
        print("Broken local links:", file=sys.stderr)
        for path, line, message in local_failures:
            print(f"  {path.relative_to(ROOT)}:{line}: {message}", file=sys.stderr)
    else:
        print(f"Local links: OK ({len(files)} files checked)")

    external_failures: list[tuple[str, int | None]] = []
    if args.external:
        urls = external_urls(files)
        external_failures = check_external(urls)
        if external_failures:
            print("Broken external links:", file=sys.stderr)
            for url, status in external_failures:
                code = status if status is not None else "unreachable"
                print(f"  {url} -> {code}", file=sys.stderr)
        else:
            print(f"External links: OK ({len(urls)} URLs checked)")

    return 1 if local_failures or external_failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
