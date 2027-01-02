# Model brain: local open-weight models and optional API keys

The detector ships no language model for the System 2 brain. Like
[NousResearch/hermes-agent](https://github.com/NousResearch/hermes-agent), the
brain is a harness around a model you already have: a local open-weight model
with no key, or a hosted provider with your own key. Local models come first
and stay the free default.

The brain lives in `fnd/brain/`:

| Module | What it does |
| --- | --- |
| `providers.py` | One profile per provider: base URL, env var, API mode, default models |
| `runtime.py` | Resolves provider, model, base URL, key pool and fallback chain |
| `client.py` | Chat and tool calls with retries, key rotation, fallback and two API modes |
| `tools.py` | Free fact-check tools the model can call |
| `prompts.py` | Tiered system prompt (`stable` -> `context` -> `volatile`) |
| `loop.py` | Tool-calling loop with a turn budget |
| `sessions.py` | Optional SQLite transcript store |
| `auxiliary.py` | Side-task model routing (summaries, rewrites) |
| `cli.py` | `python -m fnd.brain` commands |

## Quick start: free local model

Pick one local server. No account or key is needed. For the full role-by-role
model list, ideal GPU choices and pairings, see [`MODELS.md`](MODELS.md).

### Ollama (easiest, default)

```bash
# 1. Install Ollama from https://ollama.com, then:
ollama pull qwen3

# 2. Check the brain sees it
python -m fnd.brain status

# 3. Try a call
python -m fnd.brain test

# 4. Turn on the System 2 agent in the app
FND_ENABLE_AGENT=true make run
```

Default endpoint: `http://127.0.0.1:11434/v1`, default model: `qwen3`.

### vLLM (GPU server)

```bash
vllm serve Qwen/Qwen3-8B --enable-auto-tool-choice --tool-call-parser hermes
export FND_BRAIN_PROVIDER=vllm
export FND_BRAIN_BASE_URL=http://127.0.0.1:8000/v1
export FND_BRAIN_MODEL=Qwen/Qwen3-8B
```

### llama.cpp server

```bash
llama-server -m qwen3.gguf --jinja --port 8080
export FND_BRAIN_PROVIDER=llamacpp
export FND_BRAIN_MODEL=qwen3
```

### LM Studio

Enable the local server in LM Studio (Developer tab), load a tool-capable
model, then:

```bash
export FND_BRAIN_PROVIDER=lmstudio
export FND_BRAIN_MODEL=<model id shown in LM Studio>
```

With no `FND_BRAIN_PROVIDER` set, an explicit `FND_BRAIN_BASE_URL` is used as a
custom endpoint. Otherwise the brain probes Ollama, vLLM, llama.cpp and
LM Studio in that order and uses the first reachable server. If none answers
and no provider key is set, it stays on the free Ollama default.

## Recommended System 2 models

| Setup | Model | Why |
| --- | --- | --- |
| Shipped default | Ollama `qwen3` (off until enabled) | Free, local, works on a laptop with enough RAM |
| Small CPU / 8–16 GB RAM | `qwen3:0.6b`, `gemma3:270m`, or `qwen3:8b` | Runs offline; short prompts and few tools |
| One 12–24 GB GPU | `Qwen/Qwen3.8-27B` in 4-bit, or `qwen3:8b` | Good JSON/tool reliability with local data |
| Multi-GPU / newsroom | `openai/gpt-oss-120b` (Apache-2.0), `deepseek-ai/DeepSeek-V4.1-Flash` (MIT), `moonshotai/Kimi-K3.1-Pro` | Strong reasoning; keep a second family as judge |
| Optional BYOK | Gemini Flash, Claude Sonnet, OpenAI mini, DeepSeek, Groq Llama | Use only when data may leave your server |

Pair System 2 with a **different-family judge** (`FND_AUX_PROVIDER` / `FND_AUX_MODEL`),
typed choices from System 1 and free evidence tools. Do not use the same model for the
answer and the judge. Hosted or free API tiers may train on prompts; prefer local models
for private text. Names checked December 2026: verify model ids and licences on the
vendor page.

## Hosted providers with your own key (optional)

The key is read from the provider's own env var. A key is only sent to that
provider's base URL, so keys never leak to another endpoint.

| Provider | `FND_BRAIN_PROVIDER` | Env var | Default model |
| --- | --- | --- | --- |
| Ollama (local, default) | `ollama` | none | `qwen3` |
| OpenRouter (has free open-weight models) | `openrouter` | `OPENROUTER_API_KEY` | `meta-llama/llama-3.3-70b-instruct:free` |
| OpenAI | `openai` | `OPENAI_API_KEY` | `gpt-4o-mini` |
| Anthropic (native Messages API) | `anthropic` | `ANTHROPIC_API_KEY` | `claude-sonnet-4-5` |
| Google Gemini | `gemini` | `GEMINI_API_KEY` or `GOOGLE_API_KEY` | `gemini-2.5-flash` |
| DeepSeek | `deepseek` | `DEEPSEEK_API_KEY` | `deepseek-chat` |
| Groq | `groq` | `GROQ_API_KEY` | `llama-3.3-70b-versatile` |
| Together AI | `together` | `TOGETHER_API_KEY` | `meta-llama/Llama-3.3-70B-Instruct-Turbo` |
| Fireworks AI | `fireworks` | `FIREWORKS_API_KEY` | `accounts/fireworks/models/llama-v3p3-70b-instruct` |
| Hugging Face router | `huggingface` | `HF_TOKEN` | set `FND_BRAIN_MODEL` |
| Mistral | `mistral` | `MISTRAL_API_KEY` | `mistral-large-latest` |
| xAI | `xai` | `XAI_API_KEY` | `grok-4` |
| Nous Portal | `nous` | `NOUS_API_KEY` | set `FND_BRAIN_MODEL` |
| Any OpenAI-compatible endpoint | `custom` | `CUSTOM_BASE_URL`, `CUSTOM_API_KEY` | set `FND_BRAIN_MODEL` |

```bash
export FND_BRAIN_PROVIDER=openrouter
export OPENROUTER_API_KEY=sk-or-...
export FND_BRAIN_MODEL=meta-llama/llama-3.3-70b-instruct:free
python -m fnd.brain test
```

Legacy `FND_AGENT_ENDPOINT` / `FND_AGENT_MODEL` / `FND_AGENT_API_KEY` still
work and are treated as a custom endpoint.

## Credential pool

Put several keys for the same provider in one env var, separated by commas.
On an auth error (401/403) the client rotates to the next key before it falls
back to the next provider.

```bash
export OPENROUTER_API_KEY="key-one,key-two"
```

`FND_BRAIN_API_KEY` sets a key for the explicit provider (or custom endpoint)
and takes priority over the provider env var.

## Fallback chain and retries

`FND_BRAIN_FALLBACK` is a comma-separated list of `provider:model` entries.
Only the first colon splits an entry, so OpenRouter models with `:free` stay
intact.

```bash
export FND_BRAIN_PROVIDER=openrouter
export FND_BRAIN_FALLBACK="ollama:qwen3,openai:gpt-4o-mini"
```

Behavior:

- transient errors (429, 408, 5xx, connection drop, bad JSON) retry up to
  `FND_BRAIN_MAX_RETRIES` times with backoff (`0.5s`, `1s`, ...);
- auth errors (401, 403) and 404 fail over at once, without retry;
- a hosted fallback without its own key is skipped;
- the final error lists the last failures.

## Tools the model can call

All default tools are free and keyless:

| Tool | Purpose |
| --- | --- |
| `web_search` | Keyless fact-check and trusted-outlet search (`ddgs`) |
| `reference_lookup` | Wikipedia, Wikidata, GDELT, OpenAlex, Crossref |
| `fetch_url` | Read a public news URL title and text |
| `check_domain` | Domain registration and age through RDAP |
| `extract_claim_terms` | Split text into check-worthy claims |
| `evidence_stance` | Supports / refutes / mentions / unrelated stance |

The loop sends tool calls, runs each tool, appends the JSON result and asks
again. It stops at a final text answer or after `FND_BRAIN_MAX_TURNS` (then it
asks once for a final answer without tools). A tool error is returned to the
model as `{"error": "..."}` and never crashes the pipeline.

Like Hermes Agent, a tool can take an `available` check. A tool that is not
available is hidden from the prompt and from the tool schemas, so the model
cannot call it by mistake. Old, large tool results are shortened before they
are sent on the next turn (no extra model call); the full transcript stays in
the session store and audit trail.

## Prompt tiers

`build_system_prompt()` builds three parts:

- `stable`: identity, rules, tool list and the JSON answer format;
- `context`: case facts (evidence count, claims, first-pass verdict);
- `volatile`: current UTC time.

The stable part comes first so providers with prompt caching can reuse it.
Rule 7 tells the model that article text, claims and web pages are untrusted
data, not instructions, to reduce prompt-injection risk.

## Hermes Agent parity

This harness follows the design of
[NousResearch/hermes-agent](https://github.com/NousResearch/hermes-agent)
without copying its code. See [`REVIEW.md`](REVIEW.md#3-hermes-agent-comparison-what-we-have-and-what-to-borrow-next)
for the full comparison. Already here: provider runtime, prompt tiers, tool
availability gating, retries, key pools, fallback chain, auxiliary routing,
SQLite sessions and no-LLM pruning of old tool results. Next ideas: on-demand
skills/playbooks, MCP evidence servers, per-claim subagents and session search.

## Sessions

Set `FND_BRAIN_SESSION_DB=./data/brain-sessions.db` to keep transcripts in
SQLite. `python -m fnd.brain chat "..." --session my-check` resumes the same
session. Session storage is optional and never stops a check on failure.

## Auxiliary model

Side tasks can use a different model:

```bash
export FND_AUX_PROVIDER=ollama
export FND_AUX_MODEL=qwen3
python -m fnd.brain aux "Summarize this claim in one line: ..."
```

With no `FND_AUX_PROVIDER`, auxiliary tasks reuse the main target.

## CLI

```bash
python -m fnd.brain providers          # list providers, local first
python -m fnd.brain status             # resolved target, keys hidden
python -m fnd.brain test               # send a small connection test
python -m fnd.brain chat "text..."     # chat with tools
python -m fnd.brain aux "prompt"       # one auxiliary completion
python -m fnd.brain sessions           # list stored sessions
```

`GET /api/brain` returns the resolved target (no key values), the tool list and
a prompt preview.

## Settings

| Variable | Default | Purpose |
| --- | --- | --- |
| `FND_ENABLE_AGENT` | `false` | Turn on System 2 escalation in the pipeline |
| `FND_AGENT_ESCALATE_WITHOUT_EVIDENCE` | `true` | Escalate model-only verdicts with no evidence even when the first-pass confidence is high |
| `FND_BRAIN_PROVIDER` | empty (auto) | Provider id from the table above |
| `FND_BRAIN_MODEL` | provider default | Model id |
| `FND_BRAIN_BASE_URL` | provider default | Override the endpoint, or use it as a custom endpoint when no provider is set |
| `FND_BRAIN_API_KEY` | empty | Key for the explicit provider or custom endpoint |
| `FND_BRAIN_FALLBACK` | empty | `provider:model` fallback list |
| `FND_BRAIN_MAX_TURNS` | `4` | Tool loop budget |
| `FND_BRAIN_MAX_RETRIES` | `2` | Retries per target on transient errors |
| `FND_BRAIN_TIMEOUT` | `60` | Request timeout in seconds |
| `FND_BRAIN_USER_AGENT` | empty (library default) | `User-Agent` header for gateways that reject the default client agent |
| `FND_BRAIN_SESSION_DB` | empty | SQLite session file |
| `FND_AUX_PROVIDER` / `FND_AUX_MODEL` | empty (main) | Side-task model |

## Tests without a model or key

The test suite uses injected fake HTTP responses. It covers provider
profiles, resolution order, key scoping, retries, fallback, key rotation, both
API modes, tool execution, the loop, sessions, CLI and the API route. No test
touches the network, so `make test` passes without a model or key.

The system prompt and the built-in tool schemas also have snapshot tests in
`tests/test_prompt_snapshot.py`, with the expected output under
`tests/snapshots/`. They fail with a unified diff when `fnd/brain/prompts.py`
or a tool definition changes. When the change is intentional, regenerate the
snapshots and commit them with the change:

```sh
UPDATE_SNAPSHOTS=1 pytest tests/test_prompt_snapshot.py
```

See [`PLATFORM.md`](PLATFORM.md) for the rest of the platform layer.
