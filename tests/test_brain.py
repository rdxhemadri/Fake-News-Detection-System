from __future__ import annotations

import json
from pathlib import Path

import pytest

from fnd.agent import System2Agent, needs_escalation
from fnd.brain import (
    BrainAgent,
    BrainClient,
    Tool,
    ToolCall,
    ToolRegistry,
    get_provider,
    list_providers,
    resolve_runtime,
)
from fnd.brain.auxiliary import AuxiliaryClient
from fnd.brain.cli import brain_status
from fnd.brain.cli import main as brain_main
from fnd.brain.client import (
    LLMResponse,
    ModelTarget,
    ProviderError,
    to_anthropic_messages,
)
from fnd.brain.loop import parse_json_object
from fnd.brain.prompts import build_system_prompt
from fnd.brain.runtime import (
    ResolvedRuntime,
    normalize_base_url,
    parse_fallback_chain,
)
from fnd.brain.sessions import SessionStore
from fnd.config import Settings

CLEAN_ENV = (
    "FND_BRAIN_PROVIDER",
    "FND_BRAIN_MODEL",
    "FND_BRAIN_BASE_URL",
    "FND_BRAIN_API_KEY",
    "FND_BRAIN_FALLBACK",
    "FND_AGENT_ENDPOINT",
    "FND_AGENT_MODEL",
    "FND_AGENT_API_KEY",
    "FND_AUX_PROVIDER",
    "FND_AUX_MODEL",
)


@pytest.fixture
def clean_env(monkeypatch):
    for name in CLEAN_ENV:
        monkeypatch.delenv(name, raising=False)
    for profile in list_providers():
        for env_var in (*profile.env_vars, *profile.base_url_env):
            monkeypatch.delenv(env_var, raising=False)
    return monkeypatch


class FakeResponse:
    def __init__(self, status_code=200, payload=None, text=""):
        self.status_code = status_code
        self._payload = payload if payload is not None else {}
        self.text = text or json.dumps(self._payload)

    def json(self):
        return self._payload


def make_target(**overrides) -> ModelTarget:
    values = {
        "provider": "ollama",
        "model": "qwen3",
        "api_mode": "chat_completions",
        "base_url": "http://127.0.0.1:11434/v1",
        "local": True,
        "source": "config",
    }
    values.update(overrides)
    return ModelTarget(**values)


def make_runtime(target=None, fallback=()) -> ResolvedRuntime:
    return ResolvedRuntime(target=target or make_target(), fallback=tuple(fallback))


class FakeCenter:
    """Queue of responses or exceptions for the injected http_post."""

    def __init__(self, *items):
        self.items = list(items)
        self.calls: list[dict] = []

    def __call__(self, url, json=None, headers=None, timeout=None):
        self.calls.append({"url": url, "json": json, "headers": headers, "timeout": timeout})
        item = self.items.pop(0)
        if isinstance(item, Exception):
            raise item
        if callable(item):
            return item(url, json, headers)
        return item


# -- provider registry and runtime ------------------------------------


def test_provider_registry_has_local_first_and_hosted_profiles():
    providers = list_providers()
    assert providers[0].local is True
    ids = {profile.id for profile in providers}
    for expected in {
        "ollama",
        "vllm",
        "llamacpp",
        "lmstudio",
        "custom",
        "openai",
        "openrouter",
        "anthropic",
        "gemini",
        "deepseek",
        "groq",
    }:
        assert expected in ids
    assert get_provider("Claude").id == "anthropic"
    assert get_provider("llama.cpp").id == "llamacpp"
    assert get_provider("missing-provider") is None


def test_explicit_provider_resolves_key_and_base_url(clean_env):
    clean_env.setenv("OPENROUTER_API_KEY", "sk-or-test")
    settings = Settings(brain_provider="openrouter", brain_model="qwen/qwen3:free")
    runtime = resolve_runtime(settings, probe=False)
    target = runtime.target
    assert target.provider == "openrouter"
    assert target.model == "qwen/qwen3:free"
    assert target.base_url == "https://openrouter.ai/api/v1"
    assert target.api_key == "sk-or-test"
    assert target.api_mode == "chat_completions"
    assert target.source == "config"


def test_brain_api_key_overrides_provider_key_and_supports_pool(clean_env):
    clean_env.setenv("OPENAI_API_KEY", "from-env")
    settings = Settings(brain_provider="openai", brain_api_key="key-1, key-2")
    runtime = resolve_runtime(settings, probe=False)
    assert runtime.target.keys() == ("key-1", "key-2", "from-env")


def test_provider_keys_are_scoped_and_never_leak(clean_env):
    clean_env.setenv("OPENAI_API_KEY", "sk-openai")
    clean_env.setenv("OPENROUTER_API_KEY", "sk-or")
    settings = Settings(brain_provider="gemini", brain_model="gemini-2.5-flash")
    runtime = resolve_runtime(settings, probe=False)
    # Gemini has no key of its own, so it must not pick up another provider's key.
    assert runtime.target.api_key == ""


def test_base_url_normalisation():
    assert normalize_base_url("127.0.0.1:11434") == "http://127.0.0.1:11434/v1"
    assert normalize_base_url("http://localhost:11434/v1/") == "http://localhost:11434/v1"
    assert normalize_base_url("http://localhost:11434/v1/chat/completions") == (
        "http://localhost:11434/v1"
    )
    # Gemini uses an OpenAI-compatible path that already has a version.
    gemini = "https://generativelanguage.googleapis.com/v1beta/openai"
    assert normalize_base_url(gemini) == gemini
    assert normalize_base_url(gemini + "/") == gemini
    assert normalize_base_url(gemini + "/chat/completions") == gemini


def test_gemini_provider_keeps_v1beta_openai_base_url(clean_env):
    clean_env.setenv("GEMINI_API_KEY", "gem-key")
    settings = Settings(brain_provider="gemini")
    runtime = resolve_runtime(settings, probe=False)
    expected = "https://generativelanguage.googleapis.com/v1beta/openai"
    assert runtime.target.base_url == expected
    center = FakeCenter(
        FakeResponse(200, {"choices": [{"message": {"content": "ok"}}]})
    )
    client = BrainClient(runtime, http_post=center, sleep=lambda _s: None)
    client.chat([{"role": "user", "content": "hi"}])
    assert center.calls[0]["url"] == expected + "/chat/completions"


def test_auto_resolution_uses_base_url_without_provider(clean_env):
    clean_env.setenv("FND_BRAIN_BASE_URL", "http://127.0.0.1:8000")
    clean_env.setenv("FND_BRAIN_API_KEY", "local-key")
    runtime = resolve_runtime(Settings(), probe=True, probe_fn=lambda _url: [])
    target = runtime.target
    assert target.provider == "custom"
    assert target.source == "auto-base-url"
    assert target.base_url == "http://127.0.0.1:8000/v1"
    assert target.model == "qwen3"
    assert target.api_key == "local-key"
    assert target.local is True


def test_auto_resolution_uses_settings_base_url_without_model(clean_env):
    settings = Settings(brain_base_url="https://example.test/v1beta/openai")
    runtime = resolve_runtime(settings, probe=False)
    target = runtime.target
    assert target.provider == "custom"
    assert target.source == "auto-base-url"
    assert target.base_url == "https://example.test/v1beta/openai"
    assert target.local is False
    assert target.api_key == ""


def test_auto_resolution_prefers_reachable_local_server(clean_env):
    clean_env.setenv("OPENAI_API_KEY", "sk-openai")
    seen = []

    def probe(url):
        seen.append(url)
        if url.startswith("http://127.0.0.1:11434"):
            return ["llama3.2:latest", "qwen3:latest"]
        return []

    settings = Settings()
    runtime = resolve_runtime(settings, probe=True, probe_fn=probe)
    assert runtime.target.provider == "ollama"
    assert runtime.target.source == "auto-local"
    assert runtime.target.model in {"qwen3", "llama3.2:latest"}
    assert runtime.target.local is True
    assert seen[0].startswith("http://127.0.0.1:11434")


def test_auto_resolution_uses_hosted_key_when_no_local_server(clean_env):
    clean_env.setenv("GROQ_API_KEY", "gsk-test")
    runtime = resolve_runtime(Settings(), probe=True, probe_fn=lambda _url: [])
    assert runtime.target.provider == "groq"
    assert runtime.target.source == "auto-env"
    assert runtime.target.api_key == "gsk-test"


def test_auto_resolution_defaults_to_local_ollama_without_any_key(clean_env):
    runtime = resolve_runtime(Settings(), probe=False)
    assert runtime.target.provider == "ollama"
    assert runtime.target.local is True
    assert runtime.target.model == "qwen3"
    assert runtime.target.source == "default-local"
    assert runtime.target.api_key == ""


def test_legacy_agent_endpoint_is_still_supported(clean_env):
    settings = Settings(
        agent_endpoint="http://127.0.0.1:8000",
        agent_model="my-model",
        agent_api_key="legacy-key",
    )
    runtime = resolve_runtime(settings, probe=False)
    target = runtime.target
    assert target.provider == "custom"
    assert target.base_url == "http://127.0.0.1:8000/v1"
    assert target.model == "my-model"
    assert target.api_key == "legacy-key"
    assert target.source == "legacy_agent_endpoint"


def test_anthropic_base_url_keeps_native_api_mode(clean_env):
    settings = Settings(brain_provider="anthropic", brain_api_key="sk-ant")
    runtime = resolve_runtime(settings, probe=False)
    assert runtime.target.api_mode == "anthropic_messages"
    assert runtime.target.base_url == "https://api.anthropic.com"


def test_fallback_chain_parsing_and_resolution(clean_env):
    clean_env.setenv("OPENROUTER_API_KEY", "sk-or")
    clean_env.setenv("OPENAI_API_KEY", "sk-openai")
    entries = parse_fallback_chain(
        "ollama:qwen3,openrouter:meta-llama/llama-3.3-70b-instruct:free,openai"
    )
    assert entries == [
        ("ollama", "qwen3"),
        ("openrouter", "meta-llama/llama-3.3-70b-instruct:free"),
        ("openai", ""),
    ]
    settings = Settings(
        brain_provider="openrouter",
        brain_fallback="ollama:qwen3,openai:gpt-4o-mini,missing:x",
    )
    runtime = resolve_runtime(settings, probe=False)
    assert [target.provider for target in runtime.chain()] == [
        "openrouter",
        "ollama",
        "openai",
    ]
    assert runtime.fallback[0].api_key == ""
    assert runtime.fallback[1].api_key == "sk-openai"
    assert runtime.fallback[1].model == "gpt-4o-mini"


def test_fallback_skips_hosted_provider_without_key(clean_env):
    settings = Settings(brain_provider="ollama", brain_fallback="deepseek:deepseek-chat")
    runtime = resolve_runtime(settings, probe=False)
    assert runtime.fallback == ()


def test_runtime_public_hides_secrets(clean_env):
    clean_env.setenv("OPENAI_API_KEY", "sk-secret")
    settings = Settings(brain_provider="openai")
    payload = resolve_runtime(settings, probe=False).public()
    text = json.dumps(payload)
    assert "sk-secret" not in text
    assert payload["primary"]["has_key"] is True


# -- client: retries, fallback, key rotation, API modes ---------------


def test_client_retries_transient_error_then_succeeds(clean_env):
    center = FakeCenter(
        FakeResponse(503, text="busy"),
        FakeResponse(429, text="slow down"),
        FakeResponse(200, {"choices": [{"message": {"content": "final answer"}}]}),
    )
    client = BrainClient(make_runtime(), http_post=center, sleep=lambda _s: None, max_retries=2)
    response = client.chat([{"role": "user", "content": "hi"}])
    assert response.text == "final answer"
    assert response.attempts == 3
    assert len(center.calls) == 3
    assert center.calls[0]["url"] == "http://127.0.0.1:11434/v1/chat/completions"


def test_client_falls_back_on_auth_error_without_retry(clean_env):
    center = FakeCenter(
        FakeResponse(401, text="bad key"),
        FakeResponse(200, {"choices": [{"message": {"content": "from fallback"}}]}),
    )
    primary = make_target(provider="openai", base_url="https://api.openai.com/v1", api_key="bad")
    fallback = make_target(provider="ollama", model="qwen3")
    client = BrainClient(
        make_runtime(primary, [fallback]),
        http_post=center,
        sleep=lambda _s: None,
        max_retries=2,
    )
    response = client.chat([{"role": "user", "content": "hi"}])
    assert response.text == "from fallback"
    assert response.provider == "ollama"
    assert len(center.calls) == 2


def test_client_rotates_keys_in_pool_before_fallback(clean_env):
    center = FakeCenter(
        FakeResponse(401, text="key one expired"),
        FakeResponse(200, {"choices": [{"message": {"content": "key two works"}}]}),
    )
    target = make_target(
        provider="openrouter",
        base_url="https://openrouter.ai/api/v1",
        api_key="key-1",
        key_pool=("key-1", "key-2"),
    )
    client = BrainClient(make_runtime(target), http_post=center, sleep=lambda _s: None)
    response = client.chat([{"role": "user", "content": "hi"}])
    assert response.text == "key two works"
    assert center.calls[0]["headers"]["Authorization"] == "Bearer key-1"
    assert center.calls[1]["headers"]["Authorization"] == "Bearer key-2"


def test_client_raises_after_all_targets_fail(clean_env):
    center = FakeCenter(FakeResponse(500, text="down"))
    client = BrainClient(
        make_runtime(),
        http_post=center,
        sleep=lambda _s: None,
        max_retries=0,
    )
    with pytest.raises(ProviderError):
        client.chat([{"role": "user", "content": "hi"}])


def test_client_parses_tool_calls_and_reasoning(clean_env):
    payload = {
        "choices": [
            {
                "message": {
                    "content": None,
                    "reasoning_content": [{"text": "thinking "}, "more"],
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {
                                "name": "web_search",
                                "arguments": json.dumps({"query": "free laptops"}),
                            },
                        }
                    ],
                }
            }
        ],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5},
    }
    center = FakeCenter(FakeResponse(200, payload))
    client = BrainClient(make_runtime(), http_post=center, sleep=lambda _s: None)
    response = client.chat(
        [{"role": "user", "content": "hi"}],
        tools=[{"type": "function", "function": {"name": "web_search", "parameters": {}}}],
    )
    assert response.text == ""
    assert response.reasoning == "thinking more"
    assert response.tool_calls[0].name == "web_search"
    assert response.tool_calls[0].arguments == {"query": "free laptops"}
    assert response.usage["prompt_tokens"] == 10
    message = response.to_message()
    assert message["tool_calls"][0]["function"]["name"] == "web_search"


def test_client_retries_invalid_json_body(clean_env):
    class Broken:
        status_code = 200
        text = "oops"

        def json(self):
            raise ValueError("bad json")

    center = FakeCenter(
        Broken(),
        FakeResponse(200, {"choices": [{"message": {"content": "ok"}}]}),
    )
    client = BrainClient(
        make_runtime(), http_post=center, sleep=lambda _s: None, max_retries=1
    )
    response = client.chat([{"role": "user", "content": "hi"}])
    assert response.text == "ok"
    assert response.attempts == 2


def test_client_anthropic_messages_request_and_response(clean_env):
    payload = {
        "content": [
            {"type": "thinking", "thinking": "check first"},
            {"type": "text", "text": "I will search."},
            {
                "type": "tool_use",
                "id": "toolu_1",
                "name": "web_search",
                "input": {"query": "laptops"},
            },
        ],
        "usage": {"input_tokens": 20, "output_tokens": 8},
    }
    center = FakeCenter(FakeResponse(200, payload))
    target = make_target(
        provider="anthropic",
        model="claude-sonnet-4-5",
        api_mode="anthropic_messages",
        base_url="https://api.anthropic.com",
        api_key="sk-ant",
        local=False,
    )
    client = BrainClient(make_runtime(target), http_post=center, sleep=lambda _s: None)
    response = client.chat(
        [
            {"role": "system", "content": "Be careful."},
            {"role": "user", "content": "Check this."},
        ],
        tools=[{"type": "function", "function": {"name": "web_search", "parameters": {}}}],
    )
    call = center.calls[0]
    assert call["url"] == "https://api.anthropic.com/v1/messages"
    assert call["headers"]["x-api-key"] == "sk-ant"
    assert call["json"]["system"] == "Be careful."
    assert call["json"]["tools"][0]["input_schema"] == {"type": "object", "properties": {}}
    assert response.text == "I will search."
    assert response.reasoning == "check first"
    assert response.tool_calls[0].id == "toolu_1"
    assert response.tool_calls[0].arguments == {"query": "laptops"}
    assert response.usage["completion_tokens"] == 8


def test_anthropic_message_conversion_groups_tool_results():
    system, messages = to_anthropic_messages(
        [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "question"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "c1",
                        "type": "function",
                        "function": {"name": "web_search", "arguments": '{"query": "a"}'},
                    },
                    {
                        "id": "c2",
                        "type": "function",
                        "function": {"name": "web_search", "arguments": '{"query": "b"}'},
                    },
                ],
            },
            {"role": "tool", "tool_call_id": "c1", "content": "r1"},
            {"role": "tool", "tool_call_id": "c2", "content": "r2"},
        ]
    )
    assert system == "sys"
    assert messages[0] == {"role": "user", "content": "question"}
    assert messages[1]["role"] == "assistant"
    assert messages[1]["content"][0]["type"] == "tool_use"
    assert messages[2]["role"] == "user"
    assert [block["tool_use_id"] for block in messages[2]["content"]] == ["c1", "c2"]


# -- tools, loop, sessions, prompts -----------------------------------


def test_tool_registry_executes_and_never_raises():
    registry = ToolRegistry(
        [
            Tool(
                name="echo",
                description="Echo text.",
                parameters={"type": "object", "properties": {"text": {"type": "string"}}},
                handler=lambda text: {"echo": text},
            ),
            Tool(
                name="boom",
                description="Always fails.",
                parameters={"type": "object", "properties": {}},
                handler=lambda: (_ for _ in ()).throw(RuntimeError("tool down")),
            ),
        ]
    )
    assert registry.names() == ["boom", "echo"]
    assert json.loads(registry.execute("echo", {"text": "hi"})) == {"echo": "hi"}
    assert "error" in json.loads(registry.execute("echo", {"wrong": 1}))
    assert json.loads(registry.execute("boom", {})) == {"error": "tool down"}
    assert json.loads(registry.execute("missing", {})) == {"error": "unknown tool: missing"}
    assert registry.schemas()[0]["type"] == "function"


def test_default_tools_include_free_fact_check_tools(clean_env):
    from fnd.brain.tools import build_default_tools

    tools = build_default_tools(Settings())
    for name in {
        "web_search",
        "reference_lookup",
        "fetch_url",
        "check_domain",
        "extract_claim_terms",
        "evidence_stance",
    }:
        assert name in tools.names()
    claims = json.loads(tools.execute("extract_claim_terms", {"text": "The council approved the budget."}))
    assert "claims" in claims


def test_brain_agent_runs_tool_then_final_answer(clean_env):
    registry = ToolRegistry(
        [
            Tool(
                name="lookup",
                description="Look up a fact.",
                parameters={"type": "object", "properties": {"query": {"type": "string"}}},
                handler=lambda query: {"found": query, "rating": "false"},
            )
        ]
    )
    responses = [
        LLMResponse(
            text="",
            tool_calls=(ToolCall(id="call_1", name="lookup", arguments={"query": "laptops"}),),
            provider="ollama",
            model="qwen3",
            api_mode="chat_completions",
        ),
        LLMResponse(
            text='{"label": "Fake", "confidence": 92, "reason": "debunked", "citations": []}',
            provider="ollama",
            model="qwen3",
            api_mode="chat_completions",
        ),
    ]

    class FakeClient:
        def __init__(self):
            self.calls = []

        def chat(self, messages, **kwargs):
            self.calls.append((list(messages), kwargs))
            return responses.pop(0)

    client = FakeClient()
    events = []
    agent = BrainAgent(client, registry, max_turns=4, on_event=events.append)
    result = agent.run("Check the laptop claim.")
    assert result.stopped == "final"
    assert result.iterations == 2
    assert json.loads(result.final_response)["label"] == "Fake"
    roles = [message["role"] for message in result.messages]
    assert roles == ["system", "user", "assistant", "tool", "assistant"]
    tool_message = result.messages[3]
    assert tool_message["tool_call_id"] == "call_1"
    assert json.loads(tool_message["content"])["rating"] == "false"
    assert any(event["type"] == "tool_start" for event in events)
    assert any(event["type"] == "tool_end" and event["ok"] for event in events)
    assert any(step["stage"] == "tool:lookup" for step in result.trail)
    # Tools are offered on the first turn only in this fake; schemas passed.
    assert client.calls[0][1]["tools"][0]["function"]["name"] == "lookup"


def test_brain_agent_reports_error_when_provider_fails(clean_env):
    class FailingClient:
        def chat(self, messages, **kwargs):
            raise ProviderError("all targets failed")

    result = BrainAgent(FailingClient(), ToolRegistry(), max_turns=2).run("Hello")
    assert result.stopped == "error"
    assert "all targets failed" in result.error
    assert result.final_response == ""


def test_brain_agent_respects_turn_budget(clean_env):
    call_count = {"n": 0}

    final_messages = []

    class LoopClient:
        def chat(self, messages, **kwargs):
            call_count["n"] += 1
            # Always ask for a tool until the final no-tools call.
            if kwargs.get("tools"):
                return LLMResponse(
                    text="",
                    tool_calls=(ToolCall(id=f"c{call_count['n']}", name="ping"),),
                )
            final_messages.extend(messages)
            return LLMResponse(text="final after budget")

    registry = ToolRegistry(
        [Tool(name="ping", description="Ping.", parameters={}, handler=lambda: {"ok": True})]
    )
    result = BrainAgent(LoopClient(), registry, max_turns=2).run("Hi")
    assert result.iterations == 2
    assert result.stopped == "final"
    assert result.final_response == "final after budget"
    assert call_count["n"] == 3
    # The final no-tools call reminds the model to answer instead of emitting
    # tool-call markup (some models, e.g. DeepSeek, otherwise return XML prose).
    assert final_messages[-1]["role"] == "user"
    assert "Do not call any tools" in final_messages[-1]["content"]


def test_brain_agent_persists_session_to_sqlite(tmp_path):
    store = SessionStore(str(tmp_path / "brain.db"))
    calls = {"n": 0}

    class FakeClient:
        def chat(self, messages, **kwargs):
            calls["n"] += 1
            return LLMResponse(text="A clear answer.")

    agent = BrainAgent(FakeClient(), ToolRegistry(), session_store=store)
    result = agent.run("First question", session_id="sess-1")
    assert result.final_response == "A clear answer."
    saved = store.load("sess-1")
    assert [message["role"] for message in saved] == ["user", "assistant"]
    assert saved[0]["content"] == "First question"
    sessions = store.list_sessions()
    assert sessions[0]["id"] == "sess-1"
    assert sessions[0]["title"] == "First question"
    store.delete("sess-1")
    assert store.list_sessions() == []


def test_system_prompt_has_three_tiers_and_rules():
    prompt = build_system_prompt(tools=["web_search"], context="Evidence count: 2", now="2026-01-01")
    assert "[stable]" in prompt and "[/stable]" in prompt
    assert "[context]" in prompt and "Evidence count: 2" in prompt
    assert "[volatile]" in prompt and "2026-01-01" in prompt
    assert "Satire" in prompt
    assert "web_search" in prompt
    assert prompt.index("[stable]") < prompt.index("[context]") < prompt.index("[volatile]")


def test_parse_json_object_handles_fenced_text():
    text = 'Here is the result:\n```json\n{"label": "Real", "confidence": 80}\n```'
    assert parse_json_object(text) == {"label": "Real", "confidence": 80}
    assert parse_json_object("no json here") is None
    assert parse_json_object('{"broken": ') is None


# -- auxiliary client, System2Agent and routes ------------------------


def test_auxiliary_client_uses_main_runtime_by_default(clean_env, monkeypatch):
    sent = {}

    class FakeResponse:
        status_code = 200

        def json(self):
            return {"choices": [{"message": {"content": " short summary "}}]}

    def fake_post(url, json=None, headers=None, timeout=None):
        sent.update(url=url, json=json)
        return FakeResponse()

    monkeypatch.setattr("requests.post", fake_post)
    settings = Settings(brain_provider="ollama", brain_model="qwen3")
    text = AuxiliaryClient(settings).complete("Summarize this.")
    assert text == "short summary"
    assert sent["url"] == "http://127.0.0.1:11434/v1/chat/completions"


def test_auxiliary_client_uses_own_provider(clean_env):
    clean_env.setenv("OPENAI_API_KEY", "sk-openai")
    settings = Settings(aux_provider="openai", aux_model="gpt-4o-mini")
    client = AuxiliaryClient(settings)
    assert client.client.runtime.target.provider == "openai"
    assert client.client.runtime.target.model == "gpt-4o-mini"


def test_system2_agent_parses_json_from_brain_loop(clean_env):
    registry = ToolRegistry(
        [
            Tool(
                name="web_search",
                description="Search.",
                parameters={"type": "object", "properties": {"query": {"type": "string"}}},
                handler=lambda query, max_results=5: {"results": [{"rating": "false"}]},
            )
        ]
    )
    responses = [
        LLMResponse(
            text="",
            tool_calls=(ToolCall(id="c1", name="web_search", arguments={"query": "claim"}),),
            provider="ollama",
            model="qwen3",
            api_mode="chat_completions",
        ),
        LLMResponse(
            text='{"label": "Fake", "confidence": 88, "reason": "Fact-checker says false", '
            '"citations": ["https://snopes.com/x"]}',
            provider="ollama",
            model="qwen3",
            api_mode="chat_completions",
        ),
    ]

    class FakeClient:
        def chat(self, messages, **kwargs):
            return responses.pop(0)

    target = make_target()
    agent = System2Agent(
        runtime=make_runtime(target),
        client=FakeClient(),
        tools=registry,
        settings=Settings(enable_agent=True),
    )
    result = agent.analyze(
        "Free laptops for all students.",
        {"label": "Unknown", "confidence": 40.0, "reason": "uncertain"},
        claims=[{"text": "Free laptops"}],
    )
    assert result["label"] == "Fake"
    assert result["confidence"] == 88.0
    assert result["citations"] == ["https://snopes.com/x"]
    assert "qwen3" in result["method"]


def test_system2_agent_without_settings_uses_legacy_endpoint(clean_env):
    agent = System2Agent("http://127.0.0.1:9999", model="my-model", api_key="k")
    runtime = agent._resolve()
    assert runtime.target.base_url == "http://127.0.0.1:9999/v1"
    assert runtime.target.model == "my-model"
    assert agent.endpoint == "http://127.0.0.1:9999/v1"


def test_needs_escalation_band_and_conflict():
    settings = Settings(enable_agent=True)
    assert needs_escalation({"label": "Real", "confidence": 90.0}, settings) is False
    assert needs_escalation({"label": "Real", "confidence": 50.0}, settings) is True
    assert needs_escalation({"label": "Unknown", "confidence": 0.0}, settings) is True
    assert needs_escalation({"label": "Satire", "confidence": 80.0}, settings) is False
    # A model-only verdict (empty evidence) is a hint, not proof: escalate even
    # when the raw softmax score is high.
    assert (
        needs_escalation(
            {"label": "Fake", "confidence": 99.9, "evidence": []}, settings
        )
        is True
    )
    assert (
        needs_escalation(
            {"label": "Real", "confidence": 99.0, "evidence": [{"url": "https://example.org"}]},
            settings,
        )
        is False
    )
    assert (
        needs_escalation(
            {"label": "Real", "confidence": 99.0, "evidence": []},
            Settings(enable_agent=True, agent_escalate_without_evidence=False),
        )
        is False
    )
    assert (
        needs_escalation(
            {"label": "Real", "confidence": 95.0}, settings, conflict=True
        )
        is True
    )
    assert needs_escalation({"label": "Real", "confidence": 50.0}, Settings()) is False


def test_offline_keeps_only_local_heuristics(clean_env, capsys):
    from fnd.detector import Detector

    clean_env.setenv("FND_OFFLINE", "true")
    settings = Settings(
        offline=True,
        enable_agent=True,
        enable_nli=True,
        decision_provider="http",
        decision_endpoint="https://example.invalid/decide",
    )
    detector = Detector(settings)
    assert detector.gatekeeper.provider is None
    # Local NLI stays available offline because the core preset prefetches it
    # and Hugging Face offline flags block any download.
    assert detector.gatekeeper.nli is not None
    assert detector.gatekeeper.nli.model_name == settings.nli_model
    assert detector.gatekeeper.checkworthy("The population increased by 30%.")[2]
    assert detector.agent is None
    assert brain_status(settings)["tools"] == ["evidence_stance", "extract_claim_terms"]
    clean_env.setattr("fnd.brain.cli.resolve_runtime", lambda *a, **kw: pytest.fail("probe"))
    assert brain_main(["status"]) == 0
    assert json.loads(capsys.readouterr().out)["enable_agent"] is False
    assert brain_main(["chat", "hello"]) == 1


def test_brain_status_and_route(clean_env):
    from helpers import FakeModel

    from fnd.app import create_app
    from fnd.detector import Detector

    settings = Settings(enable_web_check=False, enable_ai_check=False)
    payload = brain_status(settings)
    assert payload["primary"]["provider"] == "ollama"
    assert "web_search" in payload["tools"]
    assert "sk-" not in json.dumps(payload)

    app = create_app(settings, detector=Detector(settings, transformer=FakeModel()))
    app.config.update(TESTING=True)
    response = app.test_client().get("/api/brain")
    assert response.status_code == 200
    body = response.get_json()
    assert body["primary"]["provider"] == "ollama"


def test_tool_availability_follows_local_index(tmp_path):
    from fnd.brain.tools import Tool, ToolRegistry

    index_path = tmp_path / "index.txt"
    registry = ToolRegistry([
        Tool(
            name="read_index",
            description="Read the local index",
            parameters={"type": "object", "properties": {}},
            handler=lambda: index_path.read_text(encoding="utf-8"),
            available=index_path.is_file,
        )
    ])

    assert registry.schemas() == []
    index_path.write_text("local result", encoding="utf-8")
    assert [schema["function"]["name"] for schema in registry.schemas()] == ["read_index"]
    assert json.loads(registry.execute("read_index")) == "local result"

    index_path.unlink()
    assert json.loads(registry.execute("read_index")) == {"error": "tool unavailable: read_index"}


def test_cli_providers_and_status(clean_env, capsys):
    assert brain_main(["providers"]) == 0
    out = capsys.readouterr().out
    assert "ollama" in out and "openrouter" in out
    assert brain_main(["status", "--no-probe"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["primary"]["provider"] == "ollama"
    assert "web_search" in payload["tools"]


def test_cli_test_reports_failure_without_server(clean_env, monkeypatch, capsys):
    import requests

    def fail(*_args, **_kwargs):
        raise requests.ConnectionError("refused")

    monkeypatch.setattr("requests.post", fail)
    assert brain_main(["test", "--timeout", "1"]) == 1
    assert "FAILED" in capsys.readouterr().err


def test_saved_message_search_indexes_existing_and_new_messages(tmp_path, clean_env, monkeypatch, capsys):
    from fnd.brain.cli import main
    from fnd.brain.sessions import SessionStore

    db = str(tmp_path / "sessions.sqlite")
    monkeypatch.setenv("FND_BRAIN_SESSION_DB", db)
    store = SessionStore(db)
    store.ensure_session("first")
    store.save_message("first", "user", "The local index contains published claims.")
    assert main(["sessions", "--search", "local index"]) == 0
    assert [row["session_id"] for row in json.loads(capsys.readouterr().out)] == ["first"]

    store.ensure_session("second")
    store.save_message("second", "assistant", "The local index is available.")
    assert len(store.search("local index")) == 2
    assert len(store.search('"local index"')) == 2
    assert len(store.search("local index", limit=1)) == 1
    assert store.search("index OR published") == []

    store.delete("first")
    assert [row["session_id"] for row in store.search("local index")] == ["second"]


def test_session_store_roundtrip_extra_fields(tmp_path: Path):
    store = SessionStore(str(tmp_path / "nested" / "sessions.db"))
    store.ensure_session("s1", title="My check")
    store.save_message("s1", "assistant", "", {"tool_calls": [{"id": "c1"}], "reasoning": "why"})
    messages = store.load("s1")
    assert messages[0]["tool_calls"] == [{"id": "c1"}]
    assert messages[0]["reasoning"] == "why"


def test_agent_status_is_offline_when_the_local_server_does_not_answer(clean_env):
    from helpers import FakeModel

    from fnd.app import create_app
    from fnd.detector import Detector

    settings = Settings(
        enable_agent=True,
        enable_web_check=False,
        enable_ai_check=False,
        brain_provider="ollama",
        brain_base_url="http://127.0.0.1:9/v1",
    )
    detector = Detector(settings, transformer=FakeModel())
    assert detector.engine_status()["agent"] == "offline"

    app = create_app(settings, detector=detector)
    app.config.update(TESTING=True)
    body = app.test_client().get("/health").get_json()
    assert body["engines"]["agent"] == "offline"


def test_agent_status_is_ready_when_the_local_server_answers(clean_env):
    settings = Settings(enable_agent=True, brain_provider="ollama")
    agent = System2Agent.from_settings(settings)
    assert agent.status(probe_fn=lambda url: ["qwen3"]) == "ready"


def test_agent_status_reuses_a_recent_probe(clean_env):
    calls = []

    def probe(url):
        calls.append(url)
        return []

    times = iter([0.0, 10.0, 40.0])
    agent = System2Agent.from_settings(Settings(enable_agent=True, brain_provider="ollama"))
    for _ in range(3):
        assert agent.status(probe_fn=probe, clock=lambda: next(times)) == "offline"
    assert len(calls) == 2  # probed at 0 s, reused at 10 s, probed again at 40 s


def test_agent_status_for_hosted_providers(clean_env):
    no_key = System2Agent.from_settings(Settings(enable_agent=True, brain_provider="openai"))
    assert no_key.status() == "off"

    with_key = System2Agent.from_settings(
        Settings(enable_agent=True, brain_provider="openai", brain_api_key="sk-test")
    )
    assert with_key.status() == "unverified"

    custom = System2Agent.from_settings(
        Settings(enable_agent=True, brain_base_url="https://llm.example.com/v1")
    )
    assert custom.status() == "unverified"


def test_agent_status_never_calls_a_hosted_model(clean_env, monkeypatch):
    def fail(*args, **kwargs):
        raise AssertionError("status must not make a network call")

    monkeypatch.setattr("requests.get", fail)
    monkeypatch.setattr("requests.post", fail)
    agent = System2Agent.from_settings(
        Settings(enable_agent=True, brain_provider="openai", brain_api_key="sk-test")
    )
    assert agent.status() == "unverified"


def test_client_sends_max_tokens_for_chat_completions_and_anthropic(clean_env):
    for api_mode, base_url in (
        ("chat_completions", "http://127.0.0.1:11434/v1"),
        ("anthropic_messages", "https://api.anthropic.com"),
    ):
        target = ModelTarget(
            provider="test",
            model="test-model",
            api_mode=api_mode,
            base_url=base_url,
            api_key="sk-test",
        )
        body = (
            {"choices": [{"message": {"content": "ok"}}]}
            if api_mode == "chat_completions"
            else {"content": [{"type": "text", "text": "ok"}]}
        )
        center = FakeCenter(FakeResponse(200, body))
        client = BrainClient(make_runtime(target), http_post=center, sleep=lambda _s: None)
        client.chat([{"role": "user", "content": "hi"}], max_tokens=16)
        assert center.calls[0]["json"]["max_tokens"] == 16


def test_auxiliary_provider_does_not_receive_main_brain_key(clean_env):
    from fnd.brain.auxiliary import resolve_auxiliary_runtime

    clean_env.setenv("OPENROUTER_API_KEY", "sk-openrouter-real")
    settings = Settings(
        brain_provider="openai",
        brain_api_key="sk-main-secret",
        aux_provider="openrouter",
    )
    runtime = resolve_auxiliary_runtime(settings)
    assert runtime is not None
    assert runtime.target.key_pool == ("sk-openrouter-real",)
    assert "sk-main-secret" not in runtime.target.key_pool


def test_client_sends_configured_user_agent_only_when_set(clean_env):
    for user_agent, expected in (
        ("opencode/latest/2.7.0/cli", "opencode/latest/2.7.0/cli"),
        ("", None),
    ):
        center = FakeCenter(
            FakeResponse(200, {"choices": [{"message": {"content": "ok"}}]})
        )
        client = BrainClient(
            make_runtime(),
            http_post=center,
            sleep=lambda _s: None,
            user_agent=user_agent,
        )
        client.chat([{"role": "user", "content": "hi"}])
        headers = center.calls[0]["headers"]
        assert headers.get("User-Agent") == expected
        assert ("User-Agent" in headers) is bool(expected)


def test_settings_read_brain_user_agent(clean_env):
    clean_env.setenv("FND_BRAIN_USER_AGENT", "custom-gateway/1.0")
    assert Settings.from_env().brain_user_agent == "custom-gateway/1.0"
