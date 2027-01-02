"""Command line tools for the model brain.

Examples::

    python -m fnd.brain providers
    python -m fnd.brain status
    python -m fnd.brain test
    python -m fnd.brain chat "Is this claim true? ..."
    python -m fnd.brain sessions
"""

from __future__ import annotations

import argparse
import json
import sys

from ..config import Settings
from .auxiliary import AuxiliaryClient
from .client import BrainClient, ProviderError
from .loop import BrainAgent
from .prompts import build_system_prompt
from .providers import list_providers
from .runtime import resolve_runtime
from .sessions import SessionStore
from .tools import build_default_tools


def _store(settings) -> SessionStore | None:
    path = (settings.brain_session_db or "").strip()
    if not path:
        return None
    try:
        return SessionStore(path)
    except Exception as exc:  # noqa: BLE001
        print(f"Session store unavailable: {exc}", file=sys.stderr)
        return None


def cmd_providers(_args) -> int:
    for profile in list_providers():
        kind = "local" if profile.local else "hosted"
        key = ", ".join(profile.env_vars) or "no key"
        line = f"{profile.id:<14} {kind:<6} {profile.base_url or '(set base URL)':<58} {key}"
        print(line)
        if profile.note:
            print(f"{'':<14} {profile.note}")
    return 0


def cmd_status(args) -> int:
    settings = Settings.from_env()
    if settings.offline:
        print(json.dumps(brain_status(settings), indent=2))
        return 0
    runtime = resolve_runtime(settings, probe=not args.no_probe)
    tools = build_default_tools(settings)
    payload = runtime.public()
    payload["tools"] = tools.names()
    payload["settings"] = {
        "enable_agent": settings.enable_agent,
        "brain_provider": settings.brain_provider or "auto",
        "brain_model": settings.brain_model or "auto",
        "brain_fallback": settings.brain_fallback,
        "brain_max_turns": settings.brain_max_turns,
        "brain_max_retries": settings.brain_max_retries,
        "brain_user_agent": settings.brain_user_agent or "(default)",
        "session_db": bool(settings.brain_session_db),
    }
    print(json.dumps(payload, indent=2))
    return 0


def cmd_test(args) -> int:
    settings = Settings.from_env()
    runtime = resolve_runtime(settings, probe=True)
    client = BrainClient(
        runtime,
        max_retries=settings.brain_max_retries,
        timeout=float(args.timeout or settings.brain_timeout),
        user_agent=settings.brain_user_agent,
    )
    try:
        # Reasoning models spend completion tokens on hidden reasoning before
        # the visible answer, so a 16-token budget can return an empty answer.
        response = client.chat(
            [
                {"role": "system", "content": "Reply with one word: OK"},
                {"role": "user", "content": "Connection test."},
            ],
            max_tokens=512,
        )
    except ProviderError as exc:
        print(f"FAILED: {exc}", file=sys.stderr)
        return 1
    print(f"OK {response.provider}/{response.model} ({response.api_mode}): {response.text.strip()[:120]}")
    return 0


def cmd_chat(args) -> int:
    settings = Settings.from_env()
    runtime = resolve_runtime(settings, probe=True)
    client = BrainClient(
        runtime,
        max_retries=settings.brain_max_retries,
        timeout=float(args.timeout or settings.brain_timeout),
        user_agent=settings.brain_user_agent,
    )
    tools = build_default_tools(settings)
    store = _store(settings)
    agent = BrainAgent(
        client,
        tools,
        max_turns=settings.brain_max_turns,
        session_store=store,
        context=f"Workspace tools: {', '.join(tools.names())}",
    )
    result = agent.run(args.message, session_id=args.session)
    if result.stopped == "error":
        print(f"FAILED: {result.error}", file=sys.stderr)
        return 1
    print(result.final_response)
    if args.verbose:
        print(json.dumps(result.to_dict(), indent=2), file=sys.stderr)
    return 0


def cmd_aux(args) -> int:
    settings = Settings.from_env()
    text = AuxiliaryClient(settings).complete(args.prompt)
    if text is None:
        print("No auxiliary model is available.", file=sys.stderr)
        return 1
    print(text)
    return 0


def cmd_sessions(args) -> int:
    settings = Settings.from_env()
    store = _store(settings)
    if store is None:
        print("Set FND_BRAIN_SESSION_DB to keep sessions.", file=sys.stderr)
        return 1
    rows = store.list_sessions() if args.search is None else store.search(args.search)
    print(json.dumps(rows, indent=2, ensure_ascii=False))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m fnd.brain")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("providers", help="List local and hosted providers").set_defaults(
        func=cmd_providers
    )
    status = sub.add_parser("status", help="Show the resolved model target")
    status.add_argument("--no-probe", action="store_true", help="Do not probe local servers")
    status.set_defaults(func=cmd_status)
    check = sub.add_parser("test", help="Send a small request to the resolved model")
    check.add_argument("--timeout", type=float, default=0.0)
    check.set_defaults(func=cmd_test)
    chat = sub.add_parser("chat", help="Chat with the model and its tools")
    chat.add_argument("message")
    chat.add_argument("--session", default="")
    chat.add_argument("--timeout", type=float, default=0.0)
    chat.add_argument("--verbose", action="store_true")
    chat.set_defaults(func=cmd_chat)
    aux = sub.add_parser("aux", help="Run one auxiliary text task")
    aux.add_argument("prompt")
    aux.set_defaults(func=cmd_aux)
    sessions = sub.add_parser("sessions", help="List or search saved brain sessions")
    sessions.add_argument("--search", metavar="PHRASE", help="Find a phrase in saved messages")
    sessions.set_defaults(func=cmd_sessions)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command in {"chat", "test", "aux"} and Settings.from_env().offline:
        print("Model calls are disabled in offline mode.", file=sys.stderr)
        return 1
    return int(args.func(args) or 0)


def brain_status(settings) -> dict:
    """Status payload for ``GET /api/brain``."""
    tools = build_default_tools(settings)
    if settings.offline:
        return {"primary": None, "fallback": [], "tools": tools.names(), "enable_agent": False}
    payload = resolve_runtime(settings, probe=False).public()
    payload["tools"] = tools.names()
    payload["enable_agent"] = bool(settings.enable_agent)
    payload["prompt_preview"] = build_system_prompt(tools=tools.names())[:400]
    return payload
