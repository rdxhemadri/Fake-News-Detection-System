"""Chat client with retries, key rotation, fallback and API modes.

Two API modes are supported, both with plain ``requests`` (no SDK needed):

``chat_completions``     OpenAI-compatible ``/chat/completions`` (Ollama, vLLM,
                         llama.cpp, LM Studio, OpenRouter, OpenAI, Groq, ...)
``anthropic_messages``   Native Anthropic ``/v1/messages`` with tool use

Behavior from Hermes Agent that is kept here:

- retries on transient errors (429, 408, 5xx, connection drops, bad response)
- immediate failover on auth errors (401, 403) or not found (404)
- a credential pool: several keys in one env var are tried in order
- a fallback chain of provider:model targets tried after the primary fails
- reasoning text is kept separate from the visible answer
- tool calls and tool results use one OpenAI-style message format internally
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

logger = logging.getLogger(__name__)

API_ANTHROPIC = "anthropic_messages"
ANTHROPIC_VERSION = "2023-06-01"
TRANSIENT_STATUS = {408, 409, 425, 429, 500, 502, 503, 504, 520, 522, 524}
AUTH_STATUS = {401, 403}


class ProviderError(Exception):
    """A failed model call, with enough detail to pick the next action."""

    def __init__(
        self,
        message: str,
        *,
        status: int | None = None,
        retryable: bool = False,
        auth: bool = False,
        not_found: bool = False,
    ) -> None:
        super().__init__(message)
        self.status = status
        self.retryable = retryable
        self.auth = auth
        self.not_found = not_found


@dataclass(frozen=True)
class ModelTarget:
    """One resolved provider + model + credential."""

    provider: str
    model: str
    api_mode: str
    base_url: str
    api_key: str = ""
    key_pool: tuple[str, ...] = ()
    local: bool = False
    source: str = "config"

    @property
    def has_key(self) -> bool:
        return bool(self.api_key or self.key_pool)

    def keys(self) -> tuple[str, ...]:
        if self.key_pool:
            return self.key_pool
        return (self.api_key,) if self.api_key else ()

    def public(self) -> dict:
        return {
            "provider": self.provider,
            "model": self.model,
            "api_mode": self.api_mode,
            "base_url": self.base_url,
            "local": self.local,
            "has_key": self.has_key,
            "key_count": len(self.keys()),
            "source": self.source,
        }


@dataclass(frozen=True)
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any] = field(default_factory=dict)

    def to_openai(self) -> dict:
        return {
            "id": self.id,
            "type": "function",
            "function": {
                "name": self.name,
                "arguments": json.dumps(self.arguments, ensure_ascii=False),
            },
        }


@dataclass
class LLMResponse:
    text: str
    tool_calls: tuple[ToolCall, ...] = ()
    reasoning: str = ""
    provider: str = ""
    model: str = ""
    api_mode: str = ""
    usage: dict[str, Any] = field(default_factory=dict)
    raw: dict[str, Any] = field(default_factory=dict)
    attempts: int = 1

    def to_message(self) -> dict[str, Any]:
        message: dict[str, Any] = {"role": "assistant", "content": self.text}
        if self.tool_calls:
            message["tool_calls"] = [call.to_openai() for call in self.tool_calls]
        if self.reasoning:
            message["reasoning"] = self.reasoning
        return message


def _flatten_text(value: Any) -> str:
    """Flatten string / list-of-parts reasoning or content fields."""
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        parts: list[str] = []
        for item in value:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                text = item.get("text") or item.get("content") or ""
                if isinstance(text, str):
                    parts.append(text)
        return "".join(parts)
    if isinstance(value, dict):
        text = value.get("text") or value.get("content") or ""
        return text if isinstance(text, str) else ""
    return str(value)


def _parse_arguments(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str):
        text = raw.strip()
        if not text:
            return {}
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            return {"_raw": text}
        return parsed if isinstance(parsed, dict) else {"_value": parsed}
    return {}


def _parse_chat_completions(data: dict[str, Any]) -> LLMResponse:
    choices = data.get("choices") if isinstance(data, dict) else None
    if not isinstance(choices, list) or not choices:
        raise ProviderError("Provider returned no choices", retryable=True)
    choice = choices[0] if isinstance(choices[0], dict) else {}
    message = choice.get("message")
    if not isinstance(message, dict):
        raise ProviderError("Provider returned no message", retryable=True)
    text = _flatten_text(message.get("content"))
    reasoning = _flatten_text(
        message.get("reasoning_content") or message.get("reasoning")
    )
    tool_calls: list[ToolCall] = []
    raw_calls = message.get("tool_calls")
    if isinstance(raw_calls, list):
        for index, call in enumerate(raw_calls):
            if not isinstance(call, dict):
                continue
            function = call.get("function") if isinstance(call.get("function"), dict) else {}
            name = str(function.get("name") or call.get("name") or "")
            if not name:
                continue
            tool_calls.append(
                ToolCall(
                    id=str(call.get("id") or f"call_{index}"),
                    name=name,
                    arguments=_parse_arguments(function.get("arguments", call.get("arguments"))),
                )
            )
    if not text and not tool_calls:
        finish = str(choice.get("finish_reason") or "")
        if reasoning and finish == "length":
            raise ProviderError(
                "Provider used the whole token budget on reasoning before answering "
                "(raise max_tokens or lower reasoning effort)",
                retryable=True,
            )
        raise ProviderError("Provider returned an empty response", retryable=True)
    return LLMResponse(
        text=text,
        tool_calls=tuple(tool_calls),
        reasoning=reasoning,
        usage=data.get("usage") if isinstance(data.get("usage"), dict) else {},
        raw=data,
    )


def _parse_anthropic(data: dict[str, Any]) -> LLMResponse:
    content = data.get("content") if isinstance(data, dict) else None
    if not isinstance(content, list):
        raise ProviderError("Anthropic returned no content", retryable=True)
    texts: list[str] = []
    thinking: list[str] = []
    tool_calls: list[ToolCall] = []
    for block in content:
        if not isinstance(block, dict):
            continue
        block_type = block.get("type")
        if block_type == "text":
            texts.append(str(block.get("text") or ""))
        elif block_type == "thinking":
            thinking.append(str(block.get("thinking") or ""))
        elif block_type == "tool_use":
            name = str(block.get("name") or "")
            if not name:
                continue
            tool_calls.append(
                ToolCall(
                    id=str(block.get("id") or f"toolu_{len(tool_calls)}"),
                    name=name,
                    arguments=_parse_arguments(block.get("input")),
                )
            )
    text = "".join(texts)
    if not text and not tool_calls:
        raise ProviderError("Anthropic returned an empty response", retryable=True)
    usage = {}
    if isinstance(data.get("usage"), dict):
        usage = {
            "prompt_tokens": data["usage"].get("input_tokens"),
            "completion_tokens": data["usage"].get("output_tokens"),
        }
    return LLMResponse(
        text=text,
        tool_calls=tuple(tool_calls),
        reasoning="".join(thinking),
        usage=usage,
        raw=data,
    )


def to_anthropic_messages(
    messages: list[dict[str, Any]],
) -> tuple[str, list[dict[str, Any]]]:
    """Convert OpenAI-style messages to Anthropic system + messages."""
    system_parts: list[str] = []
    converted: list[dict[str, Any]] = []
    for message in messages:
        role = message.get("role")
        content = message.get("content")
        if role == "system":
            text = _flatten_text(content)
            if text:
                system_parts.append(text)
            continue
        if role == "tool":
            block = {
                "type": "tool_result",
                "tool_use_id": str(message.get("tool_call_id") or ""),
                "content": _flatten_text(content),
            }
            if (
                converted
                and converted[-1]["role"] == "user"
                and isinstance(converted[-1]["content"], list)
                and converted[-1]["content"]
                and all(
                    isinstance(item, dict) and item.get("type") == "tool_result"
                    for item in converted[-1]["content"]
                )
            ):
                converted[-1]["content"].append(block)
            else:
                converted.append({"role": "user", "content": [block]})
            continue
        if role == "assistant":
            blocks: list[dict[str, Any]] = []
            text = _flatten_text(content)
            if text:
                blocks.append({"type": "text", "text": text})
            for call in message.get("tool_calls") or []:
                if not isinstance(call, dict):
                    continue
                function = call.get("function") if isinstance(call.get("function"), dict) else {}
                blocks.append(
                    {
                        "type": "tool_use",
                        "id": str(call.get("id") or "call_0"),
                        "name": str(function.get("name") or call.get("name") or ""),
                        "input": _parse_arguments(function.get("arguments")),
                    }
                )
            if not blocks:
                continue
            converted.append({"role": "assistant", "content": blocks})
            continue
        # user
        converted.append({"role": "user", "content": _flatten_text(content)})

    # Merge consecutive same-role messages, as the Anthropic API expects.
    merged: list[dict[str, Any]] = []
    for message in converted:
        if merged and merged[-1]["role"] == message["role"]:
            previous = merged[-1]["content"]
            previous_blocks = (
                previous
                if isinstance(previous, list)
                else ([{"type": "text", "text": previous}] if previous else [])
            )
            current = message["content"]
            current_blocks = (
                current
                if isinstance(current, list)
                else ([{"type": "text", "text": current}] if current else [])
            )
            merged[-1]["content"] = previous_blocks + current_blocks
        else:
            merged.append(message)
    return "\n\n".join(system_parts), merged


def _anthropic_tools(tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    for tool in tools:
        function = tool.get("function") if isinstance(tool.get("function"), dict) else {}
        name = function.get("name") or tool.get("name")
        if not name:
            continue
        result.append(
            {
                "name": str(name),
                "description": str(function.get("description") or tool.get("description") or ""),
                "input_schema": function.get("parameters")
                or tool.get("input_schema")
                or {"type": "object", "properties": {}},
            }
        )
    return result


class BrainClient:
    """Send chat messages to a resolved runtime with retries and fallback."""

    def __init__(
        self,
        runtime,
        *,
        http_post: Callable[..., Any] | None = None,
        sleep: Callable[[float], None] = time.sleep,
        max_retries: int = 2,
        backoff: float = 0.5,
        timeout: float = 60.0,
        max_tokens: int = 4096,
        user_agent: str = "",
    ) -> None:
        self.runtime = runtime
        self._http_post = http_post
        self._sleep = sleep
        self.max_retries = max(0, int(max_retries))
        self.backoff = max(0.0, float(backoff))
        self.timeout = timeout
        self.max_tokens = max_tokens
        self.user_agent = user_agent.strip()
        self.last_error: str = ""

    @property
    def targets(self):
        return self.runtime.chain()

    def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.0,
        max_tokens: int | None = None,
        model: str | None = None,
    ) -> LLMResponse:
        """Call the first working target in the chain. Raises ProviderError."""
        errors: list[str] = []
        attempts_total = 0
        for target in self.targets:
            keys = target.keys()
            key_options: list[str] = list(keys) if keys else [""]
            if not target.base_url:
                errors.append(f"{target.provider}: no base URL")
                continue
            if not target.model:
                errors.append(f"{target.provider}: no model set")
                continue
            key_index = 0
            retry = 0
            while True:
                key = key_options[key_index]
                attempts_total += 1
                try:
                    response = self._call(
                        target,
                        key,
                        messages,
                        tools=tools,
                        temperature=temperature,
                        max_tokens=max_tokens,
                        model=model,
                    )
                    response.attempts = attempts_total
                    self.last_error = ""
                    return response
                except ProviderError as exc:
                    message = f"{target.provider}/{target.model}: {exc}"
                    errors.append(message)
                    logger.info("Brain call failed: %s", message)
                    self.last_error = message
                    if exc.auth and key_index < len(key_options) - 1:
                        # Rotate to the next key for the same provider.
                        key_index += 1
                        continue
                    if exc.auth or exc.not_found or not exc.retryable:
                        break
                    if retry >= self.max_retries:
                        break
                    delay = self.backoff * (2**retry)
                    retry += 1
                    if delay:
                        self._sleep(delay)
            # Next fallback target.
        raise ProviderError(
            "All model targets failed: " + "; ".join(errors[-4:] or ["no target"]),
            retryable=False,
        )

    def _post(self, url: str, payload: dict, headers: dict, timeout: float):
        if self._http_post is not None:
            return self._http_post(url, json=payload, headers=headers, timeout=timeout)
        import requests  # noqa: PLC0415 - optional network call

        return requests.post(url, json=payload, headers=headers, timeout=timeout)

    def _call(
        self,
        target: ModelTarget,
        api_key: str,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None,
        temperature: float,
        max_tokens: int | None,
        model: str | None,
    ) -> LLMResponse:
        model_name = model or target.model
        if target.api_mode == API_ANTHROPIC:
            url = target.base_url.rstrip("/")
            if not url.endswith("/v1/messages"):
                url = url + "/messages" if url.endswith("/v1") else url + "/v1/messages"
            headers = {
                "Content-Type": "application/json",
                "anthropic-version": ANTHROPIC_VERSION,
            }
            if self.user_agent:
                headers["User-Agent"] = self.user_agent
            if api_key:
                headers["x-api-key"] = api_key
            system, converted = to_anthropic_messages(messages)
            payload: dict[str, Any] = {
                "model": model_name,
                "max_tokens": max_tokens or self.max_tokens,
                "temperature": temperature,
                "messages": converted,
            }
            if system:
                payload["system"] = system
            if tools:
                payload["tools"] = _anthropic_tools(tools)
            parser = _parse_anthropic
        else:
            url = target.base_url.rstrip("/") + "/chat/completions"
            headers = {"Content-Type": "application/json"}
            if self.user_agent:
                headers["User-Agent"] = self.user_agent
            if api_key:
                headers["Authorization"] = f"Bearer {api_key}"
            payload = {
                "model": model_name,
                "max_tokens": max_tokens or self.max_tokens,
                "messages": messages,
                "temperature": temperature,
            }
            if tools:
                payload["tools"] = tools
            parser = _parse_chat_completions

        try:
            response = self._post(url, payload, headers, self.timeout)
        except Exception as exc:  # noqa: BLE001 - network error is retryable
            raise ProviderError(f"connection failed: {exc}", retryable=True) from exc

        status = int(getattr(response, "status_code", 0) or 0)
        if status in AUTH_STATUS:
            raise ProviderError(f"auth failed (HTTP {status})", status=status, auth=True)
        if status == 404:
            raise ProviderError("endpoint or model not found (HTTP 404)", status=status, not_found=True)
        if status >= 400:
            detail = ""
            try:
                detail = str(response.text)[:300]
            except Exception:  # noqa: BLE001
                detail = ""
            raise ProviderError(
                f"HTTP {status}: {detail}",
                status=status,
                retryable=status in TRANSIENT_STATUS or status >= 500,
            )
        try:
            data = response.json()
        except Exception as exc:  # noqa: BLE001 - malformed body is retryable
            raise ProviderError("provider returned invalid JSON", retryable=True) from exc
        if not isinstance(data, dict):
            raise ProviderError("provider returned a non-object JSON body", retryable=True)
        parsed = parser(data)
        parsed.provider = target.provider
        parsed.model = model_name
        parsed.api_mode = target.api_mode
        return parsed
