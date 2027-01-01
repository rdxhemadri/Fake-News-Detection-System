# Roadmap and good first issues

This file is the public plan for the project. The aim is simple: **free, local
and open-source verification that a newsroom can run on one server**, with
paid hosted services kept optional. For the comparison with flagship open
source projects, out-of-the-box steps and contributor growth plan, read
[`docs/FLAGSHIP.md`](docs/FLAGSHIP.md) and [`GOVERNANCE.md`](GOVERNANCE.md).

Active milestones:

- **v0.4.0 — Newsroom beta** (next): brain playbooks, MCP evidence servers,
  extension distribution, the multilingual verdict encoder v0.1, a community
  benchmark run and the good-first queue (#4, #76, #174–#179).
- **v1.0 — Newsroom readiness** (later): the independent held-out evaluation
  set (#138), calibration on it and a public full-pipeline demo (#143).

## Done

- [x] Separate AI-generated text check (classifier + offline heuristic)
- [x] 50-item public benchmark with a report of misses and confident errors
- [x] Claim extraction and claim-level search queries
- [x] Debunk-aware evidence stance and satire routing via System 1 gatekeeper
- [x] Partial AI-text span coverage (`ai_span_ratio`, `flagged_spans`)
- [x] Provenance hashes, metadata, C2PA hook, domain/TLS and keyless fact-check search
- [x] Media upload with deterministic provenance and optional detector output
- [x] Signed audit bundles, SQLite/PostgreSQL storage, `/api/audit/<id>` and JSON/Markdown export
- [x] API keys, rate limiting and shared Redis cache
- [x] Manifest V3 browser extension scaffold and generic webhook (Slack compatible)
- [x] Hermes-style model brain: providers, key pool, fallback chain, tool loop, sessions, prompt tiers
- [x] Free local NLI stance option, keyless RDAP domain lookup and claim-level web check
- [x] Free domain reputation lookup with CRED-1 (negative-signal list, keyless)
- [x] Separate clickbait / sensationalism signal (heuristic + optional local classifier)
- [x] Local SQLite index builder for the open ClaimReview feed
- [x] Brain tool availability gating and no-LLM pruning of old tool results
- [x] Trained satire/parody classifier with a frozen 24-item held-out evaluation
- [x] Retrained satire model with 285 curated examples: held-out recall 0.917 with 0 false positives; R09 no longer flagged as satire
- [x] Fresh 50-item benchmark rerun with the current pipeline
- [x] Clickbait, AI-span and satire signals in the clean no-CDN HTML result page
- [x] Production hardening: security headers, request IDs, probes, OpenAPI, Compose, deployment guide
- [x] Ideal model list, pairing rules and phased training/fine-tuning roadmap in `docs/MODELS.md`
- [x] Terminal CLI (`python -m fnd check|media|version`) and one-command `scripts/quickstart.sh`
- [x] Automatic `.env` loading; local image model for images and video keyframes (FFmpeg)
- [x] GitHub About/topics helper, `CODEOWNERS`, `GOVERNANCE.md` and flagship readiness review (`docs/FLAGSHIP.md`)
- [x] GitHub About topics and 8 good-first issues applied through the API; the helper scripts need no `gh`
- [x] Installable package: `pip install .` adds the `fnd` command and includes templates, static files, models and `fnd.brain` in the wheel
- [x] Lossless PNG video keyframes (no JPEG false positives) and tested local image model guidance
- [x] Bounded evidence snapshots in audit bundles, with inline/local/S3/Postgres stores and redaction/retention
- [x] Pre-registered v1.0 evaluation gate, protocol, freeze and run scripts (`docs/EVALUATION_GATE.md`, #130)
- [x] Annotation guidelines and Krippendorff's alpha tool for the v1.0 held-out set (#162)
- [x] Hardened extension: `activeTab`, optional per-host API permission, safe rendering, icons and checks (#131)
- [x] Locked dependencies, coverage floor, Python 3.13/3.14 smoke, pip-audit, OpenSSF Scorecard, signed release artifacts and SBOM (#132)
- [x] `POST /api/predict/batch` for 1–50 articles (#126) and FTS5 brain session search
- [x] PyPI Trusted Publishing workflow so Releases publish through GitHub OIDC with no API token (#136)
- [x] PyPI `0.3.0` published through Trusted Publishing on 2026-12-31 with Homepage, Repository, Issues and Changelog links in the metadata (#116)
- [x] `v0.3.0` GitHub Release with signed sdist/wheel, Sigstore bundles, build attestation and CycloneDX SBOM
- [x] CI supply-chain hardening: SHA-pinned actions, hash-locked tool/container installs, read-only default tokens, GHCR SBOM and provenance attestations (#148)
- [x] Resolved open CodeQL alerts with host-spoof, ReDoS, TLS, temp-path and error-disclosure fixes (#150)
- [x] docs/RELEASING.md and docs/DEPENDENCY_POLICY.md release and dependency gates
- [x] Calibration diagnostic (ECE, Brier, reliability bins) on the saved 50-item benchmark run, explicitly marked as not the v1.0 held-out gate (#39)
- [x] Spanish, Hindi and Marathi quick-start guides (`docs/i18n/README.{es,hi,mr}.md`, #139)
- [x] Model card for the local image and video-keyframe detector (`training/models/local-media-detector.md`, #154)
- [x] Provenance reuses web-stage fact-check evidence, caches standalone lookups, and runs RDAP/WHOIS only with external OSINT and a bounded WHOIS timeout (#30)
- [x] Offline tests for `fnd/transformer.py` (#149), `fnd/scraper.py` (#159), `fnd/decision.py` (#160), `fnd/media.py` (#165) and `fnd/provenance.py` (#172)
- [x] Async webhook delivery with retries (#157) and per-key usage counters, quotas and `/api/usage` (#156)
- [x] Windows and macOS CI smoke jobs (#142) and host-tool-independent tests (#173)
- [x] Script/Latin-script language detection and multilingual routing (phase 1 #171, phase 2 #194): non-English input skips English-only stages and takes the multilingual route (multilingual NLI stance, original-language claim search, optional v0.1 Real/Fake encoder, [`training/models/multilingual-verdict.md`](training/models/multilingual-verdict.md)) or abstains with an explicit reason; translated queries and broader language coverage remain open (#40)
- [x] Optional local audio deepfake adapter (`FND_MEDIA_AUDIO_MODEL`, [`training/models/local-audio-detector.md`](training/models/local-audio-detector.md)) and opt-in self-hosted reverse-image lookup (`FND_MEDIA_REVERSE_LOOKUP_ENDPOINT`, `docs/REVERSE_IMAGE.md`) (#37, #41)
- [x] Flagship README with real-data visuals (hero, architecture, benchmark, calibration and satire charts) generated by `scripts/make_docs_assets.py` and `scripts/make_brand_assets.py`

## Next: model quality and training (see `docs/MODELS.md`)

- [ ] **Expand the held-out satire set and retrain a multilingual satire encoder.** Current default is TF-IDF logistic regression (held-out recall 0.917, precision 1.000, 0 false positives on 24 items). Target: >0.90 recall on a larger independent set with no new false positives on real news. Base: `mDeBERTa-v3-base` / `xlm-roberta-base`.
- [ ] **Turn on the local NLI stance model in a benchmark run.** Compare `nli-deberta-v3-xsmall`, `DeBERTa-v3-base-mnli-fever-anli` and `mDeBERTa-v3-base-mnli-xnli` on the same set.
- [ ] **Fine-tune a ModernBERT verdict model.** Data: FEVER + LIAR + ISOT + Indian news, deduplicated; report fresh held-out precision, recall and calibration, not one accuracy number.
- [ ] **Run a System 1 decision model run.** Serve a local 4B/9B typed-decision model, measure latency, invalid outputs and false satire flags on the benchmark.
- [ ] **System 2 verifier and judge pairing.** Qwen3.8-27B (or local qwen3:8b) answers with tools; a different-family model judges citations and JSON.
- [ ] **Confidence calibration on the held-out set.** Fit on validation only; report ECE/Brier on the frozen 500+ item set (#138) before calling confidence a probability.
- [ ] **Add model cards under `training/models/`** for every fine-tuned checkpoint (data, licence, seed, held-out scores). Cards exist for the satire classifier, local image/video-keyframe detector and local audio detector.
- [ ] **Local full-video and stronger audio models** (`DefakerOne2`, `pellav2` / AASIST4) behind the detector contract.

## Next: detection quality

- [ ] **Expand the benchmark and split it.** Add at least 100 new items across English and Indian languages, with a dev set and a frozen held-out test set. Never tune on the held-out set. The first held-out satire set (24 items) is in `benchmark/heldout.jsonl`.
- [ ] **Build and freeze the independent v1.0 held-out set (500+ items).** Follow `docs/EVALUATION_GATE.md`, `benchmark/evaluation/protocol.json` and `benchmark/annotation/GUIDELINES.md` (#138). This is the release blocker for v1.0; it needs human annotators and licensing.
- [ ] **Cross-encoder re-ranking of evidence by default.** Rerank search snippets with a local DeBERTa/NLI model or a System 1 server before stance scoring.
- [ ] **Check more claims per article.** `WebChecker` currently checks at most 2 claims. Benchmark 3-5 claims with a rate-limit budget.
- [ ] **Calibrated confidence in the UI.** Show the calibration diagnostic and uncertainty honestly; avoid confidence numbers that look more certain than the model is.

## Next: model brain (Hermes-style) and platform

- [ ] **Skills / verification playbooks.** Add `skills/*.md` loaded on demand with a short index in the prompt (#174).
- [ ] **MCP client.** Let users plug MCP evidence servers (Wikidata, archive, fact-check tools) without editing the loop (#175).
- [x] **Prompt-surface snapshot test.** Save the rendered system prompt and tool schemas so accidental rubric changes fail CI (#176, contributed by @Beehtrix in #198).
- [ ] **Slack / Mattermost slash command.** Small bot that calls `/api/predict` and posts the signed audit link (#178).
- [x] **Firefox build, store checklist and release packages.** Deterministic Chromium/Firefox zip packages, store metadata and screenshots (#177/#193); Release workflow verifies the extension version, signs the zips and attaches them to the GitHub Release. Store submission remains owner-blocked on Chrome Web Store / Edge Add-ons / AMO accounts.
- [ ] **Per-claim subagent fan-out.** One isolated subagent per claim, each returning an evidence summary that the parent merges.
- [ ] **Trajectory export.** Export tool-call traces as ShareGPT-style JSONL for evaluation and fine-tuning.
- [ ] **Usage dashboard UI.** Build a small view on top of the `/api/usage` counters and quotas shipped in #156.
- [ ] **Hosted full-pipeline demo.** Deploy kit is ready: demo-mode guardrails, `scripts/deploy_hf_space.py` and the manual Hugging Face Space workflow; pending the maintainer creating the free Space and adding `HF_TOKEN` / `HF_SPACE_ID` ([docs/DEPLOYMENT.md](docs/DEPLOYMENT.md#10-hosted-research-demo-hugging-face-space)) (#143).

## Next: open research and contribution

- [ ] **Grow reviewers and maintainers.** Follow [GOVERNANCE.md](GOVERNANCE.md) and its continuity checklist, and invite regular contributors to review one area (CODEOWNERS still lists one maintainer; a second reviewer/owner is still needed).
- [ ] **Monthly community benchmark run.** Post one real run, one labelled row or one failure case each month (#179, see also #4).
- [ ] **Evaluation set as data.** Accept PRs that add labelled items to `benchmark/dataset.jsonl` with source URLs and a license note.
- [ ] **Model card folder.** Add cards for every fine-tuned model under `training/models/` with data, license and held-out scores.
- [ ] **Colab/Kaggle training notebooks.** Keep `training/colab_quickstart.ipynb` current and add a small System 1 server notebook.
- [ ] **More free fact-check feeds and curated domain lists.** Add connectors for more open ClaimReview sources and Iffy.news.
- [ ] **Multilingual route follow-ups.** Translated search queries, broader language coverage and out-of-distribution evaluation for the v0.1 encoder (#40).
- [ ] **Multilingual interface.** Extract UI strings and add Hindi/Marathi translations.
- [ ] **Browser store listings.** Publish the release Chromium/Firefox zips to Chrome Web Store, Edge Add-ons and AMO once the maintainer's store accounts are ready (#177).
- [ ] **Newsroom case studies.** Collect short public write-ups from fact-checkers and classrooms that use the project.

## Good first issues and help wanted

Pick one and comment on the issue, or open a PR. These need no paid API and no
model download; tests use fakes. Open tasks are labelled `good first issue` and
`help wanted` on GitHub.

| Issue | Where to start | Size |
| --- | --- | --- |
| [#4](https://github.com/rdxhemadri/Fake-News-Detection-System/issues/4) Add 10 benchmark items with source URLs and expected labels | `benchmark/dataset.jsonl` | Small |
| [#179](https://github.com/rdxhemadri/Fake-News-Detection-System/issues/179) January 2027 benchmark run: post one real run, one labelled row or one failure case | `benchmark/` | Small |
| [#174](https://github.com/rdxhemadri/Fake-News-Detection-System/issues/174) Brain skills: verification playbooks loaded on demand | `skills/`, `fnd/brain/` | Medium |
| [#175](https://github.com/rdxhemadri/Fake-News-Detection-System/issues/175) Add an MCP client for evidence servers | `fnd/brain/` | Medium |
| [#178](https://github.com/rdxhemadri/Fake-News-Detection-System/issues/178) Slack / Mattermost slash-command bot example | `scripts/`, `docs/PLATFORM.md` | Medium |
| [#40](https://github.com/rdxhemadri/Fake-News-Detection-System/issues/40) Multilingual route follow-ups: translated search queries and broader language coverage (v0.1 encoder and routing are merged) | `fnd/language.py`, `fnd/` | Large |
| [#138](https://github.com/rdxhemadri/Fake-News-Detection-System/issues/138) Independent 500+ item held-out evaluation set (human annotators) | `benchmark/evaluation/` | Large |
| [#143](https://github.com/rdxhemadri/Fake-News-Detection-System/issues/143) Hosted full-pipeline demo (deploy kit merged; needs owner Space credentials) | deployment | Large |

Completed good-first issues: #139, #140, #141, #142, #151, #152, #153, #154, #176 and #177
(PRs #149, #159, #160, #165, #168, #169, #172, #193 and #198). `bash scripts/create_good_first_issues.sh`
creates the starter queue idempotently (it skips titles that already exist).

## Ownership map

| Area | Folder | First file to read |
| --- | --- | --- |
| Pipeline and decision | `fnd/detector.py`, `fnd/web_check.py`, `fnd/decision.py` | `docs/PLATFORM.md` |
| Model brain | `fnd/brain/`, `fnd/agent.py` | `docs/BRAIN.md` |
| Provenance, domain and media | `fnd/provenance.py`, `fnd/media.py`, `fnd/reputation.py` | `docs/PLATFORM.md` |
| API and UI | `fnd/app.py`, `templates/`, `static/` | `README.md` |
| Training and datasets | `training/` | `training/README.md` |
| Tests and benchmark | `tests/`, `benchmark/` | `CONTRIBUTING.md` |
| Free models and compute | docs only | `docs/FREE_MODELS.md` |
