# Deep review: gaps, priorities and how to reach newsroom scale

Review date: 2026-12-20. Scope: repository at version `0.2.0`, the scaling
goal in the attached plan (`Fake news transformation.md`), and comparisons
with NousResearch/hermes-agent, OpenFactVerification (Loki), FactCircuit and
open model tooling.

This is an honest engineering review, not marketing. It separates what the
repo already does well from what is still missing. See
[`FLAGSHIP.md`](FLAGSHIP.md) for the 2026-12-21 comparison with flagship open
source projects, out-of-the-box readiness, GitHub topics and contributor growth.

> **Update 2026-12-20:** The P0 evaluation items below are now addressed: the
> benchmark was rerun and published in `benchmark/REPORT.md` (2026-12-20),
> benchmark-specific satire regex cues were replaced by a trained classifier
> (`fnd/satire.py`, `models/satire_model.json.gz`) with generic cues only as a
> fallback, a frozen 24-item held-out satire set was added
> (`benchmark/heldout.jsonl`, results in `benchmark/SATIRE.md`), and production
> hardening (security headers, request IDs, probes, OpenAPI, deployment guide)
> was added. Remaining gaps are listed after each section.

## 1. What is already strong

- **Free-first architecture.** Every feature has a keyless default: heuristic
  stance, `ddgs` fact-check search, RDAP, OpenAlex/Crossref/Wikidata/GDELT,
  Ollama-first brain runtime, deterministic media provenance.
- **Claim-level pipeline with a debunk-aware stance.** `fnd/claims.py` scores
  check-worthiness, `fnd/web_check.py` searches per claim, and a correction
  from a fact-checker flips the result to `Fake` instead of counting as support.
- **Satire is not forced into Real/Fake.** `fnd/decision.py` routes satire to
  its own `Satire` label before any truth search, using a trained pure-Python
  classifier plus a small set of generic cues as a fallback. A separate
  held-out set is published in `benchmark/SATIRE.md`.
- **Audit bundles.** `fnd/audit.py` hashes and optionally HMAC-signs every
  verdict, stores it in SQLite or PostgreSQL, and now exports JSON or Markdown.
- **Model brain harness.** `fnd/brain/` has provider profiles, local-first
  auto-detection, key pools, fallback chains, retries, tool calling, SQLite
  sessions, auxiliary model routing and three-tier prompts. It follows the same
  design ideas as Hermes Agent without copying its code.
- **Test suite stays free.** 140+ tests run with injected fakes, no key, no
  model download, no network. CI runs on Python 3.11 and 3.12, with smoke tests on 3.13 and 3.14.

## 2. Gaps that still limit accuracy and newsroom trust

### 2.1 Benchmark and evaluation

1. **The benchmark was stale; it is now rerun (2026-12-20).** The fresh
   report uses the current pipeline and prints the exact numbers, including
   failure cases. Live web results still vary by day; the report is a failure
   analysis, not a stable score.
2. **The benchmark is small and single-day.** 50 items (20 real, 20 hoax,
   10 satire) from one day of RSS feeds. It cannot support claims about
   general accuracy.
3. **Satire tuning risk is reduced, not gone.** The specific benchmark idioms
   were removed from the generic cue list, and a trained TF-IDF logistic
   regression classifier now handles satire (`fnd/satire.py`). It is trained
   on open Onion/HuffPost headlines plus 285 curated examples. On the frozen
   held-out set it now reaches 0.958 accuracy, 1.000 precision, 0.917 recall
   and 0.957 F1 with 0 false positives (11 of 12 satire caught). The real
   benchmark item R09 is no longer flagged as satire (score 0.33) and no real
   benchmark item is flagged by the gate. More in-domain training data and a
   multilingual model are still needed for other domains.
4. **Held-out split added.** `benchmark/heldout.jsonl` (24 items: 12 satire,
   6 news-style, 6 hoax-style) is not used in training and is evaluated in
   `benchmark/SATIRE.md`. It is still small; grow it with independent
   contributors and keep it frozen.
5. **No calibration.** Confidence numbers are raw model scores or fixed
   formula outputs. Add a reliability diagram / expected calibration error on
   the benchmark before showing percentages to journalists. The full model
   choice, pairing and training roadmap is in `docs/MODELS.md`.

### 2.2 Detection coverage

6. **Only two claims are checked.** `WebChecker._targets()` uses
   `min(2, max_claims)`. Long articles have more check-worthy claims.
   Allow 3-5 with a search budget.
7. **Stance is heuristic by default.** The optional local NLI model is off by
   default and works with English small checkpoints. Turn on multilingual
   mDeBERTa for non-English text and default to NLI when transformers exists.
8. **No language detection.** Hindi, Marathi, Tamil, Bengali and other
   scripts need a language hint for search and model routing. The English
   regex cues are weak there.
9. **Clickbait is a style signal, not a verdict.** It is now returned as
   `clickbait` and shown in the audit. It must stay separate from Real/Fake.
10. **AI-text detection is still weak.** The heuristic is rule-based; the
    RoBERTa classifier is trained on one dataset. Span coverage is heuristic
    even when the transformer is loaded. Keep the label separate and never
    treat it as proof.
11. **Media ML models are not bundled.** Deterministic hashes, metadata and
    C2PA are included, and optional image models/remote detectors work. Video
    and audio deepfake models (AASIST, keyframe models) are missing.
12. **No reverse-image search.** A self-hostable perceptual-hash index (PDQ
    or dHash) is a realistic next step; there is no stable free keyless API.
13. **No region-level inpainting localisation.** The detector contract
    supports `regions`, `timestamps` and `segments`, but no built-in model
    produces them.
14. **No synonym or claim-normalisation layer.** Search queries are the raw
    top claim words, so paraphrases can miss.

### 2.3 Platform and newsroom readiness

15. **Domain reputation now added, but it is a negative-signal list.** CRED-1
    covers about 2.7K domains; not listed means unknown, not reliable. Show
    it as context only.
16. **ClaimReview feed is integrated as an offline index, not live.** The
    Data Commons feed is about 200 MB. `scripts/build_factcheck_db.py` makes a
    local SQLite FTS5 index; the Google Fact Check API stays optional BYOK.
17. **HTML routes are not rate-limited.** The `/api/*` middleware is
    protected; the public form routes are not. Add rate limiting for a public
    deployment.
18. **Default storage is in memory.** Audit bundles and rate limits need
    SQLite/Redis/PostgreSQL env vars before multi-worker production.
19. **Webhook delivery has no retry queue.** A failed notification is logged
    and lost. Newsroom workflows need durable retries.
20. **No batch processing.** Newsrooms check many articles and claims. A batch
    endpoint with a queue and per-item audit bundles is missing.
21. **No Slack/Mattermost slash command or UI for audit reports.** The
    webhook and Markdown export exist; a small bot would make it usable.
22. **Browser extension is unpacked only.** No Chrome Web Store or Edge
    Add-ons listing, no Firefox build.
23. **UI does not show all signals.** The API returns `clickbait`,
    `ai_span_ratio`, `claims`, `decision` and `provenance`; the result page
    should show them clearly with plain-language warnings.
24. **Accessibility and i18n are not tested.** No translation files, no
    screen-reader/keyboard checks.

## 3. Hermes Agent comparison: what we have and what to borrow next

| Hermes idea | In this repo now | Next step |
| --- | --- | --- |
| Platform-agnostic loop with provider runtime | `fnd/brain/runtime.py`, `client.py`, `loop.py` | Add an MCP client and a gateway-style webhook worker |
| Prompt tiers (`stable -> context -> volatile`) | `fnd/brain/prompts.py` | Add a prompt-surface snapshot test in CI |
| Tool registry with availability checks | `Tool.available` + schema pruning in `fnd/brain/tools.py` | Add dependency-based `check_fn` examples for optional tools |
| Context compaction without an LLM call | `prune_tool_messages()` in `loop.py` | Protect tool-call/result pairs and add a budgeted tail |
| Prompt-injection guard on context files | Rule 7 in `BASE_RULES` | Scan fetched web pages and strip instruction-like lines |
| Credential pools, fallback chain, retries | `client.py` + `runtime.py` | Detect stalled/empty responses as a failover trigger |
| SQLite sessions | `sessions.py` | Add FTS5 session search and trajectory export |
| Skills (`SKILL.md`) and playbooks | Not yet | Add `skills/` with on-demand verification playbooks |
| Subagent delegation per claim | Not yet | Fan out one isolated subagent per claim with its own evidence ledger |
| Auxiliary model routing | `auxiliary.py` | Add a separate judge model independent of the generator |
| Approval gate for risky actions | Not applicable yet (no write tools) | Keep it before adding any publish/post tool |
| Codebase ownership map and PR rules | `ROADMAP.md`, `CONTRIBUTING.md`, `.github/labeler.yml` | Keep the map current; add a changelog check in CI |

The key lesson from Hermes: **the harness is valuable on its own.** Tools,
prompt tiers, fallback, budgets, sessions and audit work the same whether the
model is a 0.6B local model, a free hosted API or a paid frontier model. Our
brain follows that model, and the new gating/pruning/prompt rules close two
real gaps.

## 4. Open-source comparison lessons

- **Loki (OpenFactVerification)**: five stages (decompose, checkworthy, query
  generation, retrieval, verify) with swappable retrievers and prompts. We
  already have the equivalent in `claims.py`, `decision.py`, `web_check.py`.
  Borrow: an async fan-out and YAML-overridable prompts. Loki needs API keys
  by default; we keep the keyless default.
- **FactCircuit**: immutable audit contract, frozen inputs, evidence
  snapshots with timestamps and hashes, explicit "unknown" state, fail-closed
  invalid states. We have hashes and signatures; next add archived evidence
  snapshots (URL + timestamp + content hash) inside the audit bundle.
- **factcircuit/FactCircuit also warns**: audit structure is not accuracy.
  Do not claim accuracy from trace structure alone.
- **Hermes / OpenHands / Goose**: contributor-friendly patterns include a
  codebase ownership map, small scoped issues, "one logical change per PR",
  and data/benchmark contributions as first-class PRs. We added labels,
  welcome workflow and an explicit good-first-issue list.

## 5. Free way to test and fine-tune without hardware

Full details and links are in [`FREE_MODELS.md`](FREE_MODELS.md) and
[`../training/README.md`](../training/README.md). Short version:

- **Test the brain:** Gemini free tier, Groq free plan, OpenRouter `:free`
  models, Cloudflare Workers AI daily allowance, or Ollama small CPU models
  (`qwen3:0.6b`, `gemma3:270m`). No card needed for the first four (account
  only).
- **Free GPU:** Kaggle Notebooks (~30 h/week, T4 x2) is the best recurring
  option; Colab free T4 is good for short runs; Modal has $30/month but needs
  a card; Lightning Free has CPU only.
- **Fine-tune:** `training/finetune_encoder.py` for small encoders,
  Unsloth/TRL/PEFT for LoRA on small LLMs, SetFit for few-shot on CPU,
  `training/systemone_server.py` to serve a local System 1 endpoint.
- **Datasets:** FEVER, LIAR, ISOT, M4, RAID, CommunityForensics and the
  ClaimReview feed. Check licenses; avoid non-commercial weights if you need
  commercial use.
- **Model list and pairing:** `docs/MODELS.md` gives the free default, free
  upgrade and ideal option for every role (verdict, NLI, satire, clickbait,
  AI-text, System 1, System 2, judge, media), with training phases and
  model-card requirements.
- **Retired:** GitHub Models (July 2026), Mistral free API without billing,
  Together free tier, HF free inference credits, SageMaker Studio Lab.

## 6. Contributor growth plan

Implemented now:

- `.github/labeler.yml` + workflow label PRs by area (pipeline, brain, media,
  web, benchmark, tests, ci, documentation).
- `welcome.yml` welcomes first issues and PRs with setup tips.
- `ROADMAP.md` with a good-first-issue table and an ownership map.
- `CONTRIBUTING.md` updated with where to start and area owners.
- Issue templates, `SUPPORT.md`, `SECURITY.md`, `CITATION.cff` already exist.

Next actions for the maintainer (needs repo admin, not code):

1. Pin 3-5 good-first issues from `ROADMAP.md` and label them
   `good first issue` and `help wanted`.
2. Ask 5 fact-checkers and 5 researchers for one labelled dataset row or one
   failure case each. Credit them in `CHANGELOG.md` and the README.
3. Publish a short public demo video (the repo already has a demo recorder
   script) and link it in the README and GitHub About.
4. Add a monthly "benchmark run" issue where contributors post new results.
5. Add a `docs/case-studies/` folder and invite newsrooms to add a short
   write-up.
6. Keep `release-please` or a release checklist in mind; today releases are
   manual via tag and the Release workflow.

## 7. Priority backlog

### P0 (do next, high value, free)

- [done] Rerun and publish a fresh benchmark; add a held-out split.
- [done] Replace benchmark-specific satire regex idioms with a trained model.
- [done] Show clickbait and AI-span signals in the HTML result page.
- Rerun with 3-5 claims per article and NLI stance enabled in the benchmark.
- Add a prompt-surface snapshot test.
- Add confidence calibration (reliability diagram / ECE) on the benchmark.

### P1 (newsroom features)

- Evidence snapshots in audit bundles (URL, time, SHA-256 of page text).
- Batch API and durable webhook retry queue.
- MCP client and skills/playbooks in the brain.
- Audio (AASIST) and video keyframe detector wrappers.
- Reverse-image self-hosted hash index contract.
- Multilingual detection and UI translations.

### P2 (scale and ecosystem)

- Hosted demo with the free stack; Chrome/Edge/Firefox extension listings.
- Usage dashboard and per-key quotas.
- Model cards and reproducible training notebooks.
- Case studies, benchmark leaderboard and community benchmark runs.

## 8. Known limits after this review (unchanged, stated plainly)

- No built-in Laya/Kev/Jev weights; only the HTTP contract.
- No built-in video/audio deepfake model.
- Free hosted model tiers can train on prompts and change limits.
- The 50-item benchmark is for finding failure modes, not a general accuracy
  claim.
- The output is a hint for human reviewers, not a final truth verdict.
