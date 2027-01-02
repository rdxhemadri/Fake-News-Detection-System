"""Tool-calling agent loop.

The loop keeps the conversation in OpenAI message format, asks the model for a
reply, runs any tool calls, appends the tool results and repeats until the
model gives a final text answer or the turn budget runs out.
"""

from __future__ import annotations

import json
import logging
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from .client import BrainClient, ProviderError
from .prompts import build_system_prompt
from .tools import ToolRegistry

logger = logging.getLogger(__name__)

EventCallback = Callable[[dict[str, Any]], None]


@dataclass
class BrainResult:
    final_response: str
    messages: list[dict[str, Any]] = field(default_factory=list)
    iterations: int = 0
    provider: str = ""
    model: str = ""
    api_mode: str = ""
    stopped: str = "final"  # final | max_turns | error
    error: str = ""
    trail: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self, *, include_messages: bool = False) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "final_response": self.final_response,
            "iterations": self.iterations,
            "provider": self.provider,
            "model": self.model,
            "api_mode": self.api_mode,
            "stopped": self.stopped,
            "error": self.error,
            "trail": list(self.trail),
        }
        if include_messages:
            payload["messages"] = list(self.messages)
        return payload


def prune_tool_messages(
    messages: list[dict[str, Any]],
    *,
    max_chars: int = 2000,
    keep_last: int = 4,
) -> list[dict[str, Any]]:
    """Shorten old, large tool results before they are sent to the model.

    This is the no-LLM first phase of context compaction used by Hermes Agent.
    The full transcript is kept for sessions and audit; only the request copy
    is shortened. Recent messages and the system/user messages are untouched.
    """
    if max_chars <= 0 or not messages:
        return list(messages)
    cutoff = max(0, len(messages) - max(0, keep_last))
    pruned: list[dict[str, Any]] = []
    for index, message in enumerate(messages):
        if (
            index < cutoff
            and message.get("role") == "tool"
            and len(str(message.get("content") or "")) > max_chars
        ):
            original = str(message.get("content") or "")
            shortened = dict(message)
            shortened["content"] = (
                original[:max_chars]
                + f"... [pruned {len(original) - max_chars} chars; full result kept in session]"
            )
            pruned.append(shortened)
        else:
            pruned.append(message)
    return pruned


class BrainAgent:
    """Run a model with tools until it gives a final answer."""

    def __init__(
        self,
        client: BrainClient,
        tools: ToolRegistry | None = None,
        *,
        max_turns: int = 4,
        system_prompt: str | None = None,
        context: str = "",
        session_store=None,
        on_event: EventCallback | None = None,
    ) -> None:
        self.client = client
        self.tools = tools or ToolRegistry()
        self.max_turns = max(1, int(max_turns))
        self.system_prompt = system_prompt
        self.context = context
        self.session_store = session_store
        self.on_event = on_event

    def _emit(self, event: dict[str, Any]) -> None:
        if self.on_event is not None:
            try:
                self.on_event(event)
            except Exception as exc:  # noqa: BLE001 - a callback must not stop the loop
                logger.info("Brain event callback failed: %s", exc)

    def _save(self, session_id: str | None, message: dict[str, Any]) -> None:
        if not session_id or self.session_store is None:
            return
        try:
            extra = {
                key: message[key]
                for key in ("tool_calls", "tool_call_id", "name", "reasoning")
                if key in message
            }
            self.session_store.save_message(
                session_id,
                str(message.get("role", "")),
                str(message.get("content") or ""),
                extra,
            )
        except Exception as exc:  # noqa: BLE001 - storage must not stop the loop
            logger.info("Brain session save failed: %s", exc)

    def _load_history(self, session_id: str | None) -> list[dict[str, Any]]:
        if not session_id or self.session_store is None:
            return []
        try:
            history = self.session_store.load(session_id)
        except Exception as exc:  # noqa: BLE001
            logger.info("Brain session load failed: %s", exc)
            return []
        return [item for item in history if item.get("role") != "system"]

    def run(
        self,
        user_message: str,
        *,
        history: list[dict[str, Any]] | None = None,
        session_id: str | None = None,
        system: str | None = None,
    ) -> BrainResult:
        """Run the loop for one user message."""
        session_id = session_id or f"brain-{uuid.uuid4().hex[:12]}"
        prior = list(history) if history is not None else self._load_history(session_id)
        if self.session_store is not None and session_id:
            try:
                self.session_store.ensure_session(session_id, title=user_message[:120])
            except Exception as exc:  # noqa: BLE001
                logger.info("Brain session create failed: %s", exc)

        system_text = system or self.system_prompt or build_system_prompt(
            tools=self.tools.names(),
            context=self.context,
        )
        messages: list[dict[str, Any]] = [{"role": "system", "content": system_text}]
        messages.extend(prior)
        messages.append({"role": "user", "content": user_message})
        self._save(session_id, {"role": "user", "content": user_message})

        trail: list[dict[str, Any]] = []
        schemas = self.tools.schemas() if self.tools.names() else None
        iterations = 0
        final_text = ""
        stopped = "max_turns"
        error = ""
        provider = ""
        model = ""
        api_mode = ""

        while iterations < self.max_turns:
            iterations += 1
            self._emit({"type": "turn", "iteration": iterations})
            try:
                response = self.client.chat(prune_tool_messages(messages), tools=schemas)
            except ProviderError as exc:
                error = str(exc)
                stopped = "error"
                trail.append({"stage": "brain", "status": "error", "detail": error[:300]})
                self._emit({"type": "error", "error": error})
                break
            provider = response.provider or provider
            model = response.model or model
            api_mode = response.api_mode or api_mode

            assistant_message = response.to_message()
            messages.append(assistant_message)
            self._save(session_id, assistant_message)

            if not response.tool_calls:
                final_text = response.text
                stopped = "final"
                trail.append(
                    {
                        "stage": "brain",
                        "status": "hit",
                        "detail": f"{provider}/{model} after {iterations} turn(s)",
                    }
                )
                break

            for call in response.tool_calls:
                self._emit({"type": "tool_start", "name": call.name, "arguments": call.arguments})
                result_text = self.tools.execute(call.name, call.arguments)
                trail.append(
                    {
                        "stage": f"tool:{call.name}",
                        "status": "info",
                        "detail": result_text[:300],
                    }
                )
                self._emit(
                    {
                        "type": "tool_end",
                        "name": call.name,
                        "ok": not result_text.startswith('{"error"'),
                        "detail": result_text[:300],
                    }
                )
                tool_message = {
                    "role": "tool",
                    "tool_call_id": call.id,
                    "name": call.name,
                    "content": result_text,
                }
                messages.append(tool_message)
                self._save(session_id, tool_message)

        if stopped == "max_turns":
            trail.append(
                {
                    "stage": "brain",
                    "status": "miss",
                    "detail": f"turn budget of {self.max_turns} reached",
                }
            )
            # Ask once more for a final answer without tools. Some models keep
            # emitting tool-call markup in their prose when tools are removed,
            # so the extra user turn makes the expected format explicit.
            messages.append(
                {
                    "role": "user",
                    "content": (
                        "Tool budget is exhausted. Do not call any tools or emit "
                        "tool-call markup. Reply now with your final answer only"
                        " (for a verdict request, one JSON object)."
                    ),
                }
            )
            self._save(session_id, messages[-1])
            try:
                response = self.client.chat(prune_tool_messages(messages), tools=None)
                provider = response.provider or provider
                model = response.model or model
                api_mode = response.api_mode or api_mode
                final_text = response.text
                stopped = "final"
                messages.append(response.to_message())
                self._save(session_id, response.to_message())
            except ProviderError as exc:
                error = str(exc)
                stopped = "error"
                trail.append({"stage": "brain", "status": "error", "detail": error[:300]})

        result = BrainResult(
            final_response=final_text,
            messages=messages,
            iterations=iterations,
            provider=provider,
            model=model,
            api_mode=api_mode,
            stopped=stopped,
            error=error,
            trail=trail,
        )
        self._emit({"type": "final", "stopped": stopped, "iterations": iterations})
        return result


def parse_json_object(text: str) -> dict[str, Any] | None:
    """Find the first JSON object in a model answer."""
    if not text:
        return None
    start = text.find("{")
    while start != -1:
        depth = 0
        in_string = False
        escape = False
        for index in range(start, len(text)):
            char = text[index]
            if in_string:
                if escape:
                    escape = False
                elif char == "\\":
                    escape = True
                elif char == '"':
                    in_string = False
                continue
            if char == '"':
                in_string = True
            elif char == "{":
                depth += 1
            elif char == "}":
                depth -= 1
                if depth == 0:
                    try:
                        parsed = json.loads(text[start : index + 1])
                    except json.JSONDecodeError:
                        break
                    if isinstance(parsed, dict):
                        return parsed
                    break
        start = text.find("{", start + 1)
    return None
