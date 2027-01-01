"""Snapshot tests for the brain system prompt and built-in tool schemas.

A change to ``fnd/brain/prompts.py`` or to a built-in tool definition can
silently change the model's behaviour. These snapshots make every such change
visible in the pull request diff and fail the test suite on accidental prompt
or tool drift.

The output is rendered from a fixed, offline fixture: no network, model
download, API key or torch is needed.

Regenerate the snapshots after an intentional change:

    UPDATE_SNAPSHOTS=1 pytest tests/test_prompt_snapshot.py

Review the diff in ``tests/snapshots/`` and commit it with the change.
"""

from __future__ import annotations

import difflib
import json
import os
from pathlib import Path

from fnd.brain.prompts import build_system_prompt
from fnd.brain.tools import build_default_tools

SNAPSHOT_DIR = Path(__file__).parent / "snapshots"
PROMPT_SNAPSHOT = SNAPSHOT_DIR / "system_prompt.txt"
TOOLS_SNAPSHOT = SNAPSHOT_DIR / "tool_schemas.json"

FIXED_NOW = "2027-01-01 00:00 UTC"
FIXTURE_CONTEXT = "\n".join(
    [
        "Claim: The city library will close every Sunday starting next month.",
        "Text: The city library will close every Sunday starting next month, "
        "according to a notice on its website.",
        "First-pass verdict: Unknown (confidence 30).",
    ]
)

UPDATE_COMMAND = "UPDATE_SNAPSHOTS=1 pytest tests/test_prompt_snapshot.py"


def render_system_prompt() -> str:
    """Render the default system prompt for the fixed fixture."""
    registry = build_default_tools()
    prompt = build_system_prompt(
        tools=registry.names(),
        context=FIXTURE_CONTEXT,
        now=FIXED_NOW,
    )
    return prompt + "\n"


def render_tool_schemas() -> str:
    """Render the JSON schemas of the built-in brain tools."""
    registry = build_default_tools()
    return json.dumps(registry.schemas(), indent=2, ensure_ascii=False) + "\n"


def assert_matches_snapshot(path: Path, actual: str, name: str) -> None:
    """Compare rendered output with a snapshot, or rewrite it on request."""
    if os.environ.get("UPDATE_SNAPSHOTS", "").strip().lower() in {"1", "true", "yes"}:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(actual, encoding="utf-8")
        return
    assert path.is_file(), (
        f"Missing snapshot {path}. Create it with: {UPDATE_COMMAND}"
    )
    expected = path.read_text(encoding="utf-8")
    if actual == expected:
        return
    diff = "".join(
        difflib.unified_diff(
            expected.splitlines(keepends=True),
            actual.splitlines(keepends=True),
            fromfile=f"{name} snapshot",
            tofile=f"{name} current",
        )
    )
    raise AssertionError(
        f"{name} changed.\n{diff}\n"
        f"If the change is intentional, update the snapshot with: {UPDATE_COMMAND}"
    )


def test_system_prompt_snapshot() -> None:
    assert_matches_snapshot(PROMPT_SNAPSHOT, render_system_prompt(), "system prompt")


def test_tool_schemas_snapshot() -> None:
    assert_matches_snapshot(TOOLS_SNAPSHOT, render_tool_schemas(), "tool schemas")
