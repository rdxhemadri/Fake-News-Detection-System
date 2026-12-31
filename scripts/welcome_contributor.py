#!/usr/bin/env python3
"""Thank a first-time issue or pull request author exactly once.

The workflow runs on ``issues.opened`` and ``pull_request_target.opened`` and
checks out only the default branch. This script:

- ignores bots and maintainers/collaborators;
- checks whether this is the author's first issue or pull request in the repo
  (issues and pull requests are counted together, so nobody is thanked twice);
- skips the current item if our marker comment is already present (safe on
  workflow re-runs);
- checks whether the author has already starred the repository; the optional
  star invitation is only added for authors who have not starred it;
- posts one friendly thank-you comment.
"""

from __future__ import annotations

import json
import os
import sys
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

MARKER = "<!-- fnd-first-contribution-thanks:v1 -->"
API_ROOT = "https://api.github.com"
API_VERSION = "2022-11-28"
USER_AGENT = "fnd-welcome-bot"
SKIP_ASSOCIATIONS = frozenset({"OWNER", "MEMBER", "COLLABORATOR"})
MAX_STARRED_PAGES = 3


@dataclass
class Response:
    status: int
    data: Any = None


class Client(Protocol):
    def get(self, path: str) -> Response: ...

    def post(self, path: str, payload: dict[str, Any]) -> Response: ...


class GitHubClient:
    def __init__(
        self,
        token: str,
        api_root: str = API_ROOT,
        opener: Any = urllib.request.urlopen,
    ) -> None:
        self.token = token
        self.api_root = api_root.rstrip("/")
        self._opener = opener

    def _request(
        self, method: str, path: str, payload: dict[str, Any] | None = None
    ) -> Response:
        url = path if path.startswith("http") else f"{self.api_root}{path}"
        data = json.dumps(payload).encode("utf-8") if payload is not None else None
        headers = {
            "Accept": "application/vnd.github+json",
            "Authorization": f"Bearer {self.token}",
            "X-GitHub-Api-Version": API_VERSION,
            "User-Agent": USER_AGENT,
        }
        if data is not None:
            headers["Content-Type"] = "application/json"
        request = urllib.request.Request(url, data=data, method=method, headers=headers)
        try:
            with self._opener(request, timeout=30) as response:
                body = response.read().decode("utf-8")
                return Response(int(response.status), json.loads(body) if body else None)
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            try:
                parsed = json.loads(body) if body else None
            except json.JSONDecodeError:
                parsed = None
            return Response(int(exc.code), parsed)

    def get(self, path: str) -> Response:
        return self._request("GET", path)

    def post(self, path: str, payload: dict[str, Any]) -> Response:
        return self._request("POST", path, payload)


@dataclass(frozen=True)
class Target:
    kind: str
    number: int
    login: str
    user_type: str
    association: str


def event_target(event_name: str, payload: dict[str, Any]) -> Target | None:
    """Return the opened issue/PR target, or None for unrelated events."""
    if payload.get("action") != "opened":
        return None
    if event_name == "issues":
        key, kind = "issue", "issue"
    elif event_name == "pull_request_target":
        key, kind = "pull_request", "pull_request"
    else:
        return None
    item = payload.get(key)
    if not isinstance(item, dict):
        return None
    user = item.get("user") or {}
    return Target(
        kind=kind,
        number=int(item.get("number") or 0),
        login=str(user.get("login") or ""),
        user_type=str(user.get("type") or "User"),
        association=str(item.get("author_association") or ""),
    )


def is_eligible(target: Target) -> bool:
    """Only first-time community authors; never bots or maintainers."""
    if not target.login or target.number <= 0:
        return False
    if target.user_type.lower() == "bot" or target.login.lower().endswith("[bot]"):
        return False
    return target.association.upper() not in SKIP_ASSOCIATIONS


def is_first_contribution(
    client: Client, repo: str, login: str, number: int
) -> bool:
    """True when this item is the author's only issue/PR in the repo."""
    query = urllib.parse.urlencode(
        {
            "creator": login,
            "state": "all",
            "per_page": 10,
            "sort": "created",
            "direction": "desc",
        }
    )
    response = client.get(f"/repos/{repo}/issues?{query}")
    if response.status != 200 or not isinstance(response.data, list):
        return False
    if len(response.data) >= 10:
        return False
    owned = [
        item
        for item in response.data
        if isinstance(item, dict)
        and str((item.get("user") or {}).get("login") or "").lower() == login.lower()
    ]
    return len(owned) == 1 and int(owned[0].get("number") or 0) == number


def already_commented(client: Client, repo: str, number: int) -> bool:
    response = client.get(f"/repos/{repo}/issues/{number}/comments?per_page=100")
    if response.status != 200 or not isinstance(response.data, list):
        return False
    return any(
        MARKER in str(comment.get("body") or "")
        for comment in response.data
        if isinstance(comment, dict)
    )


def has_starred(client: Client, repo: str, login: str) -> bool | None:
    """Return True/False, or None when the starred list is too long/unavailable."""
    target = repo.lower()
    encoded = urllib.parse.quote(login, safe="")
    for page in range(1, MAX_STARRED_PAGES + 1):
        response = client.get(f"/users/{encoded}/starred?per_page=100&page={page}")
        if response.status == 404:
            return False
        if response.status != 200 or not isinstance(response.data, list):
            return None
        for item in response.data:
            if (
                isinstance(item, dict)
                and str(item.get("full_name") or "").lower() == target
            ):
                return True
        if len(response.data) < 100:
            return False
    return None


def build_comment(login: str, repo: str, kind: str, starred: bool | None) -> str:
    if kind == "issue":
        thanks = (
            f"Thanks for opening your first issue here, @{login}! "
            "We appreciate you taking the time to write it up — a maintainer will "
            "take a look. To help us reproduce it, please include the input, "
            "expected result, actual result and version or commit "
            "(remove private text before posting logs)."
        )
    else:
        thanks = (
            f"Thanks for your first pull request here, @{login}! We really "
            "appreciate the contribution — a maintainer will review it soon. "
            "Please make sure `make check` (lint + tests) passes and read "
            f"[CONTRIBUTING.md](https://github.com/{repo}/blob/main/CONTRIBUTING.md) "
            "if you haven't yet."
        )
    parts = [thanks]
    if starred is False:
        parts.append(
            "If this project is useful to you and you haven't starred it yet, "
            "a star helps other people discover it: "
            f"https://github.com/{repo}"
        )
    parts.append(MARKER)
    return "\n\n".join(parts)


def process_event(
    client: Client,
    event_name: str,
    payload: dict[str, Any],
    repo: str,
    *,
    dry_run: bool = False,
) -> dict[str, Any]:
    target = event_target(event_name, payload)
    if target is None:
        return {"status": "skipped", "reason": "not an opened issue or pull request"}
    base = {
        "kind": target.kind,
        "number": target.number,
        "login": target.login,
    }
    if not is_eligible(target):
        return {**base, "status": "skipped", "reason": "author not eligible"}
    if not is_first_contribution(client, repo, target.login, target.number):
        return {**base, "status": "skipped", "reason": "not a first contribution"}
    if already_commented(client, repo, target.number):
        return {**base, "status": "skipped", "reason": "already welcomed"}
    starred = has_starred(client, repo, target.login)
    body = build_comment(target.login, repo, target.kind, starred)
    if dry_run:
        return {**base, "status": "dry_run", "starred": starred, "body": body}
    response = client.post(
        f"/repos/{repo}/issues/{target.number}/comments", {"body": body}
    )
    if response.status != 201:
        return {
            **base,
            "status": "error",
            "reason": f"comment API returned {response.status}",
        }
    url = response.data.get("html_url") if isinstance(response.data, dict) else None
    return {**base, "status": "commented", "starred": starred, "url": url}


def main() -> int:
    token = os.environ.get("GITHUB_TOKEN", "").strip()
    repo = os.environ.get("GITHUB_REPOSITORY", "").strip()
    event_name = os.environ.get("GITHUB_EVENT_NAME", "").strip()
    event_path = os.environ.get("GITHUB_EVENT_PATH", "").strip()
    dry_run = os.environ.get("WELCOME_DRY_RUN", "").strip().lower() in {
        "1",
        "true",
        "yes",
    }
    if not repo or not event_path:
        print("GITHUB_REPOSITORY and GITHUB_EVENT_PATH are required", file=sys.stderr)
        return 1
    if not token and not dry_run:
        print("GITHUB_TOKEN is required", file=sys.stderr)
        return 1
    try:
        payload = json.loads(Path(event_path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        print(f"Could not read event payload: {exc}", file=sys.stderr)
        return 1
    if not isinstance(payload, dict):
        print("Event payload must be a JSON object", file=sys.stderr)
        return 1
    result = process_event(
        GitHubClient(token), event_name, payload, repo, dry_run=dry_run
    )
    print(json.dumps(result, sort_keys=True))
    return 1 if result.get("status") == "error" else 0


if __name__ == "__main__":
    raise SystemExit(main())
