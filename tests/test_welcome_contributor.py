from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _load_script():
    path = ROOT / "scripts" / "welcome_contributor.py"
    spec = importlib.util.spec_from_file_location("welcome_contributor", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


welcome = _load_script()


class FakeClient:
    def __init__(self, responses):
        self.responses = responses
        self.calls = []

    def _match(self, method, path):
        for key, value in self.responses.items():
            if key[0] == method and path.startswith(key[1]):
                return value
        return welcome.Response(404, None)

    def get(self, path):
        self.calls.append(("GET", path, None))
        value = self._match("GET", path)
        if callable(value):
            value = value(path)
        if isinstance(value, welcome.Response):
            return value
        return welcome.Response(200, value)

    def post(self, path, payload):
        self.calls.append(("POST", path, payload))
        value = self._match("POST", path)
        if callable(value):
            value = value(payload)
        if isinstance(value, welcome.Response):
            return value
        return welcome.Response(201, value or {"html_url": "https://example.test/comment"})


def _issue_payload(login="newuser", association="NONE", user_type="User", number=10):
    return {
        "action": "opened",
        "issue": {
            "number": number,
            "user": {"login": login, "type": user_type},
            "author_association": association,
            "title": "A bug",
        },
    }


def _pr_payload(login="newuser", association="FIRST_TIME_CONTRIBUTOR", number=20):
    return {
        "action": "opened",
        "pull_request": {
            "number": number,
            "user": {"login": login, "type": "User"},
            "author_association": association,
            "title": "A fix",
        },
    }


def _repo_responses(login, number, starred, items=None):
    return {
        ("GET", "/repos/o/r/issues?"): items
        if items is not None
        else [{"number": number, "user": {"login": login}}],
        ("GET", f"/repos/o/r/issues/{number}/comments"): [],
        ("GET", f"/users/{login}/starred"): starred,
        ("POST", f"/repos/o/r/issues/{number}/comments"): {
            "html_url": "https://github.com/o/r/issues/1#issuecomment-1"
        },
    }


def test_event_target_and_eligibility():
    assert welcome.event_target("issues", _issue_payload()) is not None
    assert welcome.event_target("pull_request_target", _pr_payload()) is not None
    assert welcome.event_target("issues", {"action": "closed"}) is None
    assert welcome.event_target("push", {}) is None
    eligible = welcome.Target("issue", 10, "newuser", "User", "NONE")
    assert welcome.is_eligible(eligible)
    assert not welcome.is_eligible(
        welcome.Target("issue", 10, "newuser", "User", "COLLABORATOR")
    )
    assert not welcome.is_eligible(
        welcome.Target("issue", 10, "newuser", "User", "OWNER")
    )
    assert not welcome.is_eligible(
        welcome.Target("issue", 10, "dependabot[bot]", "Bot", "NONE")
    )


def test_first_issue_by_non_stargazer_gets_thank_you_and_star_invite():
    client = FakeClient(_repo_responses("newuser", 10, []))
    result = welcome.process_event(client, "issues", _issue_payload(), "o/r")
    assert result["status"] == "commented"
    assert result["starred"] is False
    post = [call for call in client.calls if call[0] == "POST"]
    assert len(post) == 1
    body = post[0][2]["body"]
    assert "Thanks for opening your first issue" in body
    assert "star helps other people discover it" in body
    assert welcome.MARKER in body


def test_stargazer_gets_thank_you_without_star_ask():
    client = FakeClient(
        _repo_responses("stargazer", 20, [{"full_name": "o/r"}])
    )
    result = welcome.process_event(client, "pull_request_target", _pr_payload("stargazer", number=20), "o/r")
    assert result["status"] == "commented"
    assert result["starred"] is True
    post = [call for call in client.calls if call[0] == "POST"]
    body = post[0][2]["body"]
    assert "Thanks for your first pull request" in body
    assert "star helps other people discover it" not in body
    assert welcome.MARKER in body


def test_repeat_contributor_is_skipped():
    items = [
        {"number": 20, "user": {"login": "repeat"}},
        {"number": 10, "user": {"login": "repeat"}},
    ]
    client = FakeClient(_repo_responses("repeat", 20, [], items=items))
    result = welcome.process_event(client, "pull_request_target", _pr_payload("repeat", number=20), "o/r")
    assert result["status"] == "skipped"
    assert result["reason"] == "not a first contribution"
    assert not [call for call in client.calls if call[0] == "POST"]


def test_existing_marker_prevents_duplicate_comment():
    responses = _repo_responses("newuser", 10, [])
    responses[("GET", "/repos/o/r/issues/10/comments")] = [
        {"body": f"Thanks!\n{welcome.MARKER}"}
    ]
    client = FakeClient(responses)
    result = welcome.process_event(client, "issues", _issue_payload(), "o/r")
    assert result["status"] == "skipped"
    assert result["reason"] == "already welcomed"
    assert not [call for call in client.calls if call[0] == "POST"]


def test_star_api_failure_still_thanks_without_star_ask():
    responses = _repo_responses("newuser", 10, [])
    responses[("GET", "/users/newuser/starred")] = welcome.Response(500, None)
    client = FakeClient(responses)
    result = welcome.process_event(client, "issues", _issue_payload(), "o/r")
    assert result["status"] == "commented"
    post = [call for call in client.calls if call[0] == "POST"]
    assert "star helps other people discover it" not in post[0][2]["body"]


def test_has_starred_handles_pagination_and_too_many_stars():
    repo = "o/r"
    page_full = [{"full_name": f"other/{i}"} for i in range(100)]
    responses = {
        ("GET", "/users/far/starred?per_page=100&page=1"): page_full,
        ("GET", "/users/far/starred?per_page=100&page=2"): page_full,
        ("GET", "/users/far/starred?per_page=100&page=3"): page_full,
    }
    assert welcome.has_starred(FakeClient(responses), repo, "far") is None
    responses2 = {
        ("GET", "/users/far/starred?per_page=100&page=1"): page_full,
        ("GET", "/users/far/starred?per_page=100&page=2"): [
            {"full_name": "o/r"}
        ],
    }
    assert welcome.has_starred(FakeClient(responses2), repo, "far") is True


def test_dry_run_never_posts():
    client = FakeClient(_repo_responses("newuser", 10, []))
    result = welcome.process_event(client, "issues", _issue_payload(), "o/r", dry_run=True)
    assert result["status"] == "dry_run"
    assert not [call for call in client.calls if call[0] == "POST"]


def test_workflow_checks_default_branch_and_lists_triggers():
    workflow = (ROOT / ".github" / "workflows" / "welcome.yml").read_text(encoding="utf-8")
    for expected in (
        "issues:",
        "types: [opened]",
        "pull_request_target:",
        "contents: read",
        "issues: write",
        "pull-requests: write",
        "ref: ${{ github.event.repository.default_branch }}",
        "persist-credentials: false",
        "welcome_contributor.py",
    ):
        assert expected in workflow, expected
    assert "first-interaction" not in workflow
    assert "${{ github.event.pull_request.head" not in workflow
