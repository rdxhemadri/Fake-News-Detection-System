# Changelog

All notable changes are listed here. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses [semantic versioning](https://semver.org/).

## [Unreleased]

### Added

- Offline model workflow for air-gapped installs and Docker builds: `python -m fnd models list` (cache status, size, license and env var per model), `python -m fnd models prefetch` with `--set core|english|all`, `--keys`, `--dry-run` and `--json`, and `python -m fnd doctor` (dependencies, cached models, offline readiness, disk and brain); `FND_OFFLINE=true` now also forces Hugging Face libraries offline and skips uncached media models with an explicit note; Docker builds accept `--build-arg PREFETCH_MODELS=1 --build-arg PREFETCH_PRESET=core|english|all`; `scripts/quickstart.sh --ml --prefetch` downloads models for later offline use. Defaults and online behaviour are unchanged.
- Claim-safe satire transformer and calibrated multilingual verdict route (#40): optional `TransformerSatireClassifier` (`FND_SATIRE_TRANSFORMER_MODEL`, trained by `training/finetune_satire_transformer.py` on CC BY 4.0 satire headlines, curated examples and English LIAR2 claims as non-satire hard negatives; validation-selected threshold `0.34`) with the bundled TF-IDF model kept as the zero-dependency default; validation-fitted temperature scaling in `TransformerClassifier` (reads `calibration.json` next to a local model folder or `FND_MULTILINGUAL_TRANSFORMER_TEMPERATURE`, `T = 1.555`, validation ECE 0.057 → 0.007); opt-in `FND_MULTILINGUAL_TRANSFORMER_ENGLISH` route; `training/calibrate_multilingual_verdict.py`; new [satire transformer model card](training/models/satire-transformer.md), license manifest entries and the supplementary `2027-01-01-calibrated-claim-safe` external benchmark run (overall accuracy 0.835, answered accuracy 0.844, ECE 0.016, English 0.792 with 0 false `Satire` labels vs 45; Portuguese/Hindi/Tamil remain in-distribution, Bengali unseen, 6 short Indic items still abstain; not the v1.0 gate). Weights are not bundled.
- Optional local audio deepfake detector (`FND_MEDIA_AUDIO_MODEL`): lazily loads a Hugging Face audio-classification pipeline (`MelodyMachine/Deepfake-audio-detection-V2` documented, Apache-2.0), decodes at most 120 s via FFmpeg to 16 kHz mono PCM, scores 4 s windows with a 2 s hop (max 30), and reports peak `ai_probability`, `segments` and `timestamps`; failures stay non-fatal (#37). Adds the [audio detector model card](training/models/local-audio-detector.md), license inventory entry and docs.
- Opt-in reverse-image lookup adapter (`FND_MEDIA_REVERSE_LOOKUP_ENDPOINT`, optional key and timeout): sends only the image dHash (or PDQ hash) to a self-hosted index, validates/normalizes matches, surfaces them in the media JSON, HTML page, CLI and audit provenance, and skips silently when offline or unconfigured (#41). Adds [`docs/REVERSE_IMAGE.md`](docs/REVERSE_IMAGE.md) with the contract and a SQLite self-hosting recipe.
- Spanish, Hindi and Marathi quick-start guides in `docs/i18n/` with measured results, local/PyPI/Docker setup, CLI examples and limitations (#139).
- Model card for the local image/video-keyframe detector documenting the tested `Organika/sdxl-detector` (CC BY-NC 3.0, evaluation only) and `umm-maybe/AI-image-detector` (CC BY 4.0) pipelines, label mapping, lossless keyframe behavior, smoke-only numbers and limits (#154).
- Supplementary frozen external benchmark (`benchmark/external/`, 550 items from LIAR2, Portuguese Fake.br/COVID19.BR and X-Fact across five languages) with a reproducible builder, a runner reusing `fnd/evaluation.py` metrics/bootstrap CIs/subgroups, and results for the first local cached run (`2027-01-01-local-cached`: 45.1% coverage, 0.460 answered accuracy, 0.207 overall accuracy). It is explicitly not the v1.0 release gate (#138), which still needs its double-annotated held-out set.
- Calibration diagnostic for the saved 50-item benchmark run: `benchmark/calibrate.py` computes top-label ECE, Brier score and reliability bins per stage and category, and `benchmark/CALIBRATION.md` publishes the numbers with explicit small-sample and non-held-out caveats (#39).
- Offline unit tests for `fnd/transformer.py` covering label mapping, rounding, pipeline reuse, truncation and failure modes (contributed by @0xDemigod in #149).
- Generated README visuals: `scripts/make_brand_assets.py` composites `docs/assets/hero.png` and the 1280×640 `docs/assets/social-preview.png` from the real UI screenshots, and `scripts/make_docs_assets.py` now also writes `docs/assets/calibration.svg` (reliability diagram and ECE/Brier table) from `benchmark/calibrate.py` alongside the architecture, benchmark-stage and satire charts.
- Public research-demo guardrails (`FND_DEMO_MODE`, `FND_MAX_CONCURRENT_ANALYSES`, `FND_ANALYSIS_QUEUE_TIMEOUT`): every page shows a research-demo banner with measured error rates and a no-sensitive-text warning, audits and evidence snapshots stay in memory only, defaults drop to 10 requests/min per IP, 2 simultaneous analyses and a 3-item batch cap, and a `ConcurrencyGate` queues extra requests for at most 20 s before returning 503 with `Retry-After`. `GET /health` reports `platform.demo_mode` and `platform.analysis_gate`; non-demo deployments keep the existing defaults (#143).
- Hugging Face Space deployment kit: `scripts/deploy_hf_space.py` stages a minimal Docker Space (runtime files only, Space README with honest limits and API example, demo env block in the Dockerfile) and the manual `deploy-hf-space.yml` workflow pushes it using the `HF_TOKEN` secret and `HF_SPACE_ID` variable. `docs/DEPLOYMENT.md` §10 documents the owner checklist, 0 USD free-CPU cost cap and teardown steps (#143).
- Script and Latin-script language detection (`fnd/language.py`) reports script/language in the trail and `decision.language`; English keeps the existing route, while non-English input skips English-only stages and takes the multilingual route (#40): compact Latin-script stopword profiles, multilingual NLI stance (`MoritzLaurer/mDeBERTa-v3-base-mnli-xnli` via `[ml]`), original-language claim search, and an explicit trail-reason abstention when neither evidence nor a verdict encoder answers.
- Optional local multilingual Real/Fake verdict encoder v0.1 for the non-English route (#40): reproducible data builder (`training/build_multilingual_verdict_data.py`: LIAR2 train/valid, Portuguese Fake.br/COVID19.BR rows excluding frozen benchmark items, X-Fact train/dev; 33,527 train / 4,195 validation rows with a frozen-overlap guard), fine-tune script (`training/finetune_multilingual_verdict.py`: length-bucketed batches, class-weighted loss, validation macro-F1 checkpoint selection, explicit `REAL`/`FAKE` `id2label`), [model card](training/models/multilingual-verdict.md), license manifest entries and the supplementary `2027-01-01-multilingual-verdict` external benchmark run (coverage 45.1% → 98.9%, overall accuracy 0.207 → 0.684, binary macro F1 0.308 → 0.703; Portuguese/Hindi/Tamil are in-distribution with training, Bengali is unseen, English stays on RoBERTa at 0.460, confidence is uncalibrated, and this is not the v1.0 gate). Weights are not bundled; set `FND_MULTILINGUAL_TRANSFORMER_MODEL` to a trained checkpoint.
- Firefox 140+ Manifest V3 build, Chrome/Edge/Firefox store metadata and deterministic Chromium/Firefox extension zips (`scripts/build_extension.py`, #177/#193). The Release workflow verifies `extension/manifest.json` matches the release tag, builds the zips, signs them with Sigstore, attests provenance and attaches them to the GitHub Release (store submission still needs owner accounts).
- System-prompt and tool-schema snapshot tests for the brain (`tests/`, #176; contributed by @Beehtrix in #198).

### Changed

- `GOVERNANCE.md` now documents the bus-factor continuity checklist: where each external system (GitHub, PyPI Trusted Publishing, GHCR, optional Hugging Face Space, browser stores) lives, how a co-maintainer takes over, and what is already reproducible from the repository.
- Flagship README rewrite: real-screenshot hero and curated badges, architecture and results sections built around charts from repo data, deep configuration/model tables trimmed with links to `docs/PLATFORM.md`, `docs/MODELS.md` and `benchmark/REPORT.md`, and an updated roadmap/contributing section pointing at the new `v0.4.0 — Newsroom beta` issues (#174–#179). `ROADMAP.md` and `docs/FLAGSHIP.md` were refreshed to close out the shipped audio, reverse-image, language-phase-1, webhook-retry and usage-quota work.
- Tests hide optional host binaries (`ffmpeg`, `ffprobe`, `node`) by default in `tests/conftest.py`, so the suite takes the same code path on every runner and tests that need a tool must stub it explicitly. This prevents host-dependent CI failures like the ffprobe fallback test fixed in #172.
- CI now runs a Windows and macOS smoke job on Python 3.12 (CLI, package import and a stable cross-platform test subset) so path, encoding and temp-file assumptions are caught on pull requests (#142).
- Dependency range lower bounds now match the tested, patched versions in the lock files (`requirements*.txt`, `pyproject.toml` extras), so OSV/Scorecard dependency scans no longer report 152 already-fixed vulnerabilities from stale minimums. `SECURITY.md` now links the private advisory form directly (OpenSSF Scorecard Security-Policy).
- Provenance checks reuse the live web stage's fact-checker evidence instead of repeating the `ddgs` search, cache standalone fact-check lookups for `FND_CACHE_TTL`, gate RDAP/WHOIS registration lookups behind `FND_ENABLE_EXTERNAL_OSINT`, and bound `python-whois` with `FND_OSINT_TIMEOUT` (#30).
- Minimum Python is now 3.11 (Python 3.10 reached end of life and current secure Pillow, soupsieve, filelock and cssselect releases require 3.11+). CI runs full tests on 3.11 and 3.12 and smoke tests on 3.13 and 3.14. Runtime dependencies are hash-locked in `requirements.lock`, Docker/Redis images are digest-pinned, and `pip-audit`, OpenSSF Scorecard, coverage floor, clean-wheel and Docker Compose smoke checks run in CI.
- All GitHub Actions are pinned to full commit SHAs, top-level workflow tokens are read-only with per-job write scopes, and CI, release and Docker installs use hash-locked requirement files (`requirements.lock`, `requirements-tools.lock`, `requirements-container.lock`). GHCR images publish an SBOM and build provenance; CodeQL runs through the repository default setup (#148).
- PyPI Trusted Publishing is configured and version `0.3.0` was published on 2026-12-31 through `publish-pypi.yml`; the live PyPI metadata includes Homepage, Repository, Issues and Changelog links (#116).
- `ROADMAP.md`, `docs/FLAGSHIP.md`, `docs/LAUNCH.md`, `docs/RELEASING.md` and `README.md` reflect the live PyPI release, CI hardening and the refreshed good-first-issue queue (#151–#154).

### Fixed

- Models saved by `training/finetune_encoder.py` now carry explicit `id2label`/`label2id` names inferred from the dataset labels (`REAL`/`FAKE`, `HUMAN`/`AI`, `not_clickbait`/`clickbait`; override with `--label-names`). Previously a fake/real fine-tune saved `LABEL_0`/`LABEL_1` while the runtime map assumed index 0 = Fake, so a model trained with 0 = real, 1 = fake returned inverted Real/Fake verdicts (and clickbait scores) through `FND_TRANSFORMER_MODEL` / `FND_CLICKBAIT_MODEL`.
- External link checking tolerates bot-blocked donation hosts (403/429) and unauthenticated Hugging Face account pages (401) while still failing real errors (#147).
- Resolved open CodeQL Python alerts: exact-host URL checks for Anthropic and local endpoints (`is_anthropic_url`, `is_local_url`), linear-time sentence splitting and span scoring in `fnd/ai_detect.py`, TLS 1.2 minimum for outbound TLS contexts, fixed temp-file suffixes for FFmpeg/ffprobe, sanitized user-facing error messages, and API-key rate-limit buckets that never hash the secret (#150).

## [0.3.0] - 2026-12-29

### Added

- `fnd check --jsonl FILE` checks one article per line (plain text or JSON with a `text` field, `-` for stdin) and prints one JSON result per line.
- Terminal CLI (`python -m fnd check "text"`, `python -m fnd check --url ... --json`, `python -m fnd media photo.jpg --json`, `python -m fnd version`). The text form prints label, confidence, separate AI-text and clickbait lines, evidence and the stage trail.
- One-command setup script `scripts/quickstart.sh` (virtual environment, dependencies, `.env` creation, optional `--ml`, start the server) and `make factcheck-index` for the local ClaimReview index.
- `.env` file support in `fnd/config.py`: `Settings.from_env()` loads the project `.env` automatically, real environment variables win, and `FND_DISABLE_DOTENV=true` disables the loader. Tests disable the loader so a local `.env` cannot change results.
- Local AI-generated media scoring for video: when `FND_MEDIA_IMAGE_MODEL` is set and FFmpeg is installed, up to six keyframes are sampled and scored with the image model; the report returns the peak AI score and flagged `timestamps`. The Docker image now includes FFmpeg, and `Pillow` moved into `requirements-ml.txt`. Image label matching is token-aware (for example `portrait` is no longer treated as an `ai` label).
- Flagship readiness review and growth plan in `docs/FLAGSHIP.md` (comparison with Omarchy, Hermes Agent, open-weight model releases, Linux kernel and agent harnesses; gap table; out-of-box checklist; topics; contributor plan).
- `GOVERNANCE.md` (roles, decisions, releases, recognition) and `.github/CODEOWNERS`.
- GitHub discovery helper: `scripts/set_github_about.py` now sets an updated description, 20 search topics (fake news detection, deepfake detection, media forensics, C2PA, AI-generated text/images, OSINT and more) and enables Discussions. `scripts/create_good_first_issues.sh` opens 8 labelled good-first issues with `gh`.
- README: welcome and good-first-issue badges, terminal CLI examples, one-command quick start, local media model setup and links to the new governance and flagship docs. Keywords updated in `pyproject.toml` and `CITATION.cff`.
- Ideal model list, pairing rules and phased training/fine-tuning roadmap in `docs/MODELS.md`, summarised in the README and linked from `docs/PLATFORM.md`, `docs/BRAIN.md`, `docs/FREE_MODELS.md`, `training/README.md` and `.env.example`. Covers default, best free and ideal options for verdict, NLI, satire, clickbait, AI-text, System 1, System 2, judge and media models.
- Expanded curated satire training data (`data/satire_train_extra.jsonl`, 285 rows: 149 satire, 136 not satire). `training/train_satire.py` now uses a stratified curated validation split and validation-selected regularization (`--alpha`, default `0.1`) and curated weight (`15`).
- Trained satire / parody classifier (`fnd/satire.py`, `models/satire_model.json.gz`) with a pure-Python runtime scorer. It replaces benchmark-specific regex cues; only generic cues remain as a fallback. Settings: `FND_ENABLE_SATIRE_CLASSIFIER`, `FND_SATIRE_MODEL_PATH`. Training script: `training/train_satire.py` (scikit-learn at training time only).
- Frozen held-out satire set (`benchmark/heldout.jsonl`, 24 items) and evaluator (`benchmark/eval_satire.py`, `benchmark/SATIRE.md`). Not used in training or threshold selection.
- Production HTTP hardening: security headers (CSP, frame, referrer, permissions, HSTS on HTTPS), `X-Request-ID` + structured request log, `/livez` and `/readyz` probes, `ProxyFix` when `FND_TRUST_PROXY=true`. Settings: `FND_SECURITY_HEADERS`, `FND_REQUEST_LOGGING`.
- OpenAPI 3.1 spec (`docs/openapi.yaml`), production deployment guide (`docs/DEPLOYMENT.md`) and `docker-compose.yml` with Redis and persistent audit/model volumes.
- Clean, accessible no-CDN web UI with inline SVG icons, example inputs, clickbait panel, audit copy button and refreshed screenshots/demo GIF. New architecture diagram and benchmark charts under `docs/assets/`.
- Free, keyless domain reputation lookup with the open CRED-1 dataset (`fnd/reputation.py`). The report now includes the category and score for known domains; a missing domain is reported as unknown, not reliable. Settings: `FND_ENABLE_DOMAIN_REPUTATION`, `FND_DOMAIN_REPUTATION_URL`, `FND_DOMAIN_REPUTATION_FILE`.
- Separate clickbait / sensationalism signal (`fnd/clickbait.py`): offline heuristic by default, optional local classifier with `FND_CLICKBAIT_MODEL`. Returned as `clickbait` and recorded in the audit bundle; it never changes Real/Fake.
- Local SQLite FTS5 index for the open Data Commons ClaimReview feed (`fnd/factcheck_index.py`) with `scripts/build_factcheck_db.py`. Set `FND_FACTCHECK_INDEX` to search fact-checks offline with no API key.
- Audit bundle export route `GET /api/audit/<id>/export` (JSON, or `?format=md` for a Markdown newsroom report) with an `X-Audit-Valid` header.
- Hermes-inspired brain hardening: tool availability checks (`Tool.available`), schema pruning for unavailable tools, no-LLM pruning of old tool results before each model turn, and rule 7 in the system prompt that treats article text and web pages as untrusted data.
- Free models, GPU and dataset guide (`docs/FREE_MODELS.md`), training recipes (`training/README.md`), encoder fine-tuning script (`training/finetune_encoder.py`), reference System 1 HTTP server (`training/systemone_server.py`) and Colab/Kaggle notebook (`training/colab_quickstart.ipynb`).
- Deep review report (`docs/REVIEW.md`) with gaps, priorities, Hermes comparison and a newsroom-scale backlog.
- Contributor onboarding: `ROADMAP.md` with good first issues and an ownership map, PR area labeler (`.github/labeler.yml`, `.github/workflows/labeler.yml`) and first-contributor welcome workflow (`.github/workflows/welcome.yml`).

- Installable package: `pip install .` installs the `fnd` console command, adds `fnd serve`, ships `fnd.brain`, templates, static files and the satire model in the wheel, and uses `fnd/resources.py` to find assets in a checkout or an installed wheel. `gunicorn` and `Pillow` are in the package metadata.
- `docs/LAUNCH.md` launch and growth kit (ready-to-paste Show HN, Reddit, Product Hunt and DEV posts, awesome-list guidance, cadence) and `docs/assets/social-preview.png` (1280×640) for the GitHub social preview.
- `scripts/create_good_first_issues.py` (called by `scripts/create_good_first_issues.sh`) creates the 8 good-first issues through the GitHub API without `gh`, skips existing titles, and supports `--dry-run`. Tests cover the issue list, the topics endpoint and package metadata.
- `fnd serve [--host HOST] [--port PORT]` starts the web app and API from the CLI.
- `scripts/media_smoke.py` (and `make media-smoke`): reproducible real-file smoke test. It downloads a real photo and an AI image, builds a 6-second video from each with FFmpeg, and checks that `python -m fnd media` scores all four files with a local model.
- CLI additions from the community batch: `python -m fnd.brain sessions --search PHRASE` searches saved brain messages with SQLite FTS5 (the index backfills existing messages); `python benchmark/run_benchmark.py --format markdown` prints a paste-ready per-item table (progress goes to stderr).
- Simplified Chinese quick-start guide `docs/i18n/README.zh-CN.md` (linked from the README header) and a model card template at `training/models/TEMPLATE.md`.
- `POST /api/predict/batch` accepts 1–50 article texts as JSON, JSONL or CSV, returns per-row verdicts or errors in input order, and reserves one rate-limit unit per row. The CLI and batch endpoint share the row parser (`fnd/batch.py`), documented in `docs/PLATFORM.md` and `docs/openapi.yaml` (#126).
- `SUPPORT.md` documents free-tier limits, paid provider costs and the data sent by each check; `docs/BRAIN.md` documents tool-availability checks and schema pruning.

### Changed

- `pyproject.toml` now declares `[project.urls]` (Homepage, Repository, Issues, Changelog) so the next PyPI release shows project links. The live 0.2.0 metadata was uploaded before this change.
- Satire model retrained: held-out accuracy 0.958, precision 1.000, recall 0.917 and F1 0.957 with 0 false positives (was 0.875 accuracy, 1.000 precision, 0.750 recall, 0.857 F1 with 0 false positives). On the 2,862-item headline test split: 0.849 accuracy, 0.847 precision, 0.834 recall, 0.841 F1, ROC AUC 0.929. Threshold is 0.510 (validation only). The real benchmark item R09 is no longer flagged as satire (score 0.33) and no real benchmark item is flagged as satire by the gate.
- Dockerfile installs the `redis` Python client so the Compose Redis service is used for shared rate limits and cache; added static and app-startup tests for the Docker stack (`tests/test_docker_stack.py`).
- The 50-item benchmark was rerun on 2026-12-20 with the retrained satire model; README, `benchmark/REPORT.md` and `docs/REVIEW.md` use the fresh numbers.
- The result page shows clickbait and AI-span signals in the HTML UI; the home page no longer loads Font Awesome or Google Fonts CDNs.
- Dockerfile now uses Python 3.12, runs as a non-root user, logs Gunicorn access/error output to stdout and checks `/livez`.
- `provenance.fact_check_lookup` now accepts a local ClaimReview index path and uses the index first. The brain `web_search` tool and `check_domain` tool use the local index and CRED-1 reputation too.
- README, `.env.example`, `CONTRIBUTING.md`, `docs/PLATFORM.md` and `docs/BRAIN.md` document the new signals, routes and free training options.

- `scripts/set_github_about.py` now sets About topics with the dedicated `PUT /repos/{repo}/topics` endpoint. A repository PATCH accepted `topics` but GitHub ignored it, so the About sidebar stayed empty.
- Video keyframes are now lossless PNG files (downscaled only above 1280 px) instead of JPEG q3. A real-photo video scored 86.8% AI with JPEG frames and 21.6% (Human) with PNG frames using `Organika/sdxl-detector`.
- Image model guidance now points to models that load with the transformers `image-classification` pipeline: `Organika/sdxl-detector` (CC BY-NC 3.0) and `umm-maybe/AI-image-detector` (CC BY 4.0). `OwensLab/commfor-model-384` is a custom PyTorch model, so docs now list it behind `FND_MEDIA_DETECTOR_ENDPOINT` instead of `FND_MEDIA_IMAGE_MODEL`.
- `.dockerignore` now also excludes `.env.*` (while keeping `.env.example`), build output, caches and audit data.
- README, `.env.example`, `ROADMAP.md`, `docs/PLATFORM.md`, `docs/MODELS.md`, `docs/FREE_MODELS.md`, `docs/FLAGSHIP.md` and `training/README.md` use the tested model names and link the launch kit.
- Docker publish workflow lowercases the GHCR image name for mixed-case repository owners, and `fnd/ai_detect.py` reuses its marker regexes and stops at the first match.
- `fnd/scraper.py` handles quoted or uppercase charset declarations and unknown encodings instead of failing or mis-decoding the page.
- `SECURITY.md` now lists the supported `0.x` release line and documents the current pinned-IP SSRF defense, media limits and audit-signing caveats (#123).

### Fixed

- `/health` no longer reports the System 2 agent as `ready` just because it is enabled. A local model server is probed (at most every 30 seconds) and shows `ready` or `offline`; a hosted provider shows `unverified` with a key and `off` without one.
- The JSON API answers "JSON body must be an object." for a `null` body and for malformed JSON, whatever the content type, instead of treating them as an empty body. A blank body or a form post still counts as no JSON body.
- `fnd check --jsonl` reads its input line by line instead of loading the whole file, and prints each result as soon as it is ready. A line that starts with `{` but is not valid JSON, a JSON array, or a non-string `text` now gets an error row instead of being scored as article text.
- The legacy TF-IDF fallback no longer downloads NLTK corpora in offline mode (`FND_OFFLINE=true` or `fnd check --offline`); it uses the built-in stopword list when the corpora are missing.
- The in-memory audit store now keeps only the newest 1,000 bundles, so a long-running server without `FND_AUDIT_SQLITE_PATH` or `FND_DATABASE_URL` no longer grows without limit.
- API responses rejected with 401 or 429 now have a valid `X-Request-ID`, and their log line shows the same ID.

- `SECURITY.md` no longer says the app has no authentication; it now documents optional `FND_API_KEYS` and open HTML form routes.
- The image classifier label check matched `ai` inside words such as `portrait`; it now compares whole tokens and known phrases.
- The Gemini OpenAI-compatible base URL (`/v1beta/openai`) is kept as is. It no longer gets an extra `/v1` path.
- Auto-detection now uses `FND_BRAIN_BASE_URL` (or `brain_base_url`) as a custom endpoint when no provider is set. This also works when no model is set.
- The brain modules use `datetime.timezone.utc` instead of `datetime.UTC`, so the test suite passes on Python 3.10 again.
- `.env.example` had a stray `[TEMPLATE]` first line, which broke the first setting when copied to `.env`. Removed.
- `fnd` package metadata listed only `fnd`, so a built wheel omitted `fnd.brain`, templates, static files and the satire model. The wheel is now complete and tested by installing it in a clean virtual environment.
- Local image scoring no longer treats JPEG recompression artifacts as strong AI evidence for video keyframes.
- `scripts/create_good_first_issues.sh` needed the GitHub CLI and created duplicates on every run; it now uses the API, needs only Python 3 and skips existing issues.
- **Security:** the SSRF guard rejects all non-global addresses, pins each validated IP for the connection and re-validates every redirect hop, with redirect and response-size caps (#90). Redis cache values are stored as JSON instead of pickle (#89). Invalid API-key attempts and HTML prediction/media forms are rate-limited, and the leftmost `X-Forwarded-For` value is no longer trusted (#86, #87, #88). The transport helper sanitizes IP, port and path (#104), and System 1 decisions and brain model calls honor offline mode (#105).
- **Brain:** `brain_api_key` is scoped to the matching provider in `resolve_target` (#109); `max_tokens` is sent in OpenAI-compatible chat-completion requests (#106); setting `enable_claims` to false skips claim extraction (#107); URL checks are rejected in offline mode before scraping (#108). SQLite connections in the audit store, ClaimReview index and brain sessions close after each operation (#91).
- **Media and cache:** media uploads and CLI media files are bounded by read size before decoding, and image decoding rejects images over 40,000,000 pixels or 16,384 px per side without mutating Pillow's global limit (#110). `TTLCache` validates `max_entries` and evicts expired entries first (#111). MP4 audio containers are classified as audio (#96).
- **Evidence and decisions:** the ClaimReview index streams feed rows into SQLite in one transaction, keeps the previous index if the feed fails, and flattens list-shaped `ijson` items (#99). Satire cue regexes are anchored to explicit labels and disclaimers so debunks and fiction are not labeled satire (#94). `/readyz` checks that search works before reporting the web engine ready (#95). Malformed URLs are handled before the reputation dataset loads (#114).
- **Rate limits and reporting:** the Redis limiter is atomic via Lua (#55) and repairs missing key expiry without extending an active window (#103). The benchmark report uses actual totals, explains unanswered-stage scoring, escapes cells in Markdown tables and can print a Markdown table (#58, #80, #56). Clickbait scoring handles single-line articles, and audit listing order matches across storage backends (#78, #79). Third-party search loggers are silenced (#82).

Thanks to everyone who contributed code, docs, tests and reviews to this release: @AbuSufian777, @AndresBarriosProgramacion26, @Ash1-gif, @AshishBytes, @ccsdsg2001, @CraftCamp1, @dantebo3010, @feige7007, @ganesk1298, @kadnaoui, @pranaykhodade1922-dot, @Rainyyyyyyy111, @Siddardha-CH, @Song-d-s and @sws168.

## [0.2.0] - 2026-12-19

### Added

- Hermes-style model brain (`fnd/brain/`): provider registry for local open-weight servers (Ollama, vLLM, llama.cpp, LM Studio) and hosted providers (OpenRouter, OpenAI, Anthropic, Gemini, DeepSeek, Groq, Together, Fireworks, Hugging Face, Mistral, xAI, Nous, custom), runtime resolution with local-first auto-detection, key scoping, credential pools, retry and fallback chains.
- Brain client with two API modes (`chat_completions` and native Anthropic `messages`), reasoning capture, tool calls, turn-budgeted agent loop, tiered system prompt, free fact-check tools (`web_search`, `reference_lookup`, `fetch_url`, `check_domain`, `extract_claim_terms`, `evidence_stance`), optional SQLite sessions, auxiliary model routing and `python -m fnd.brain` CLI.
- `GET /api/brain` status route, `FND_BRAIN_*` and `FND_AUX_*` settings, and `docs/BRAIN.md` setup guide for local models and optional API keys.
- System 2 escalation (`fnd/agent.py`) now runs on the brain runtime with tools, fallback and retries; legacy `FND_AGENT_ENDPOINT` settings still work.

- Claim extraction and check-worthiness scoring (`fnd/claims.py`). The web check now searches individual claims instead of only the first two sentences.
- System 1 gatekeeper (`fnd/decision.py`): content type (`news_report`, `satire_parody`, `opinion`, `rumor_forward`, `press_release`), check-worthiness and evidence stance (`supports`, `refutes_debunks`, `mentions_only`, `unrelated`). Default local heuristic; optional Laya, Kev, Jev or compatible HTTP provider.
- Satire routing: satire pieces return `Satire` instead of being forced into `Real` or `Fake`.
- Debunk-aware web verification: corrections and debunks from fact-checkers or trusted outlets now count as contradiction, not support.
- Partial AI-text scoring with `ai_span_ratio` and `flagged_spans` in `fnd/ai_detect.py`.
- Provenance and OSINT layer (`fnd/provenance.py`): SHA-256, EXIF/XMP, perceptual hash, C2PA Content Credentials, domain/TLS, keyless fact-check search via `ddgs`, and optional OpenAlex/Crossref/Wikidata/Wikipedia/GDELT/Wayback lookups. Google Fact Check Tools API is now optional BYOK only.
- Free and open-source first defaults: keyless fact-check lookup, generic webhook (self-hosted Mattermost/Rocket.Chat compatible), and Ollama as the default System 2 agent endpoint. Paid or hosted models are optional bring-your-own-key.
- Optional local NLI evidence stance (`fnd/nli.py`, `FND_ENABLE_NLI`): uses a small open model such as `cross-encoder/nli-deberta-v3-xsmall` on CPU, with automatic fallback to the heuristic.
- Keyless RDAP domain registration lookup in `fnd/provenance.py` (works without extra packages; `python-whois` remains optional).
- Multimodal media analysis (`fnd/media.py`) and routes `/analyze-media` and `/api/analyze-media` for image, video and audio files, with optional local image classifier or remote detector regions/timestamps.
- Signed audit bundles (`fnd/audit.py`) with record hash, optional HMAC-SHA256 signature, SQLite/PostgreSQL storage, JSON export and `GET /api/audit/<id>`.
- API keys (`FND_API_KEYS`), rate limiting (`FND_RATE_LIMIT_PER_MINUTE`) and shared Redis cache/limiter (`FND_REDIS_URL`).
- Optional System 2 agent escalation (`fnd/agent.py`) for uncertain results or conflicting evidence.
- Optional webhook summary (`fnd/webhooks.py`), with `FND_WEBHOOK_URL` for any JSON webhook and `FND_SLACK_WEBHOOK_URL` as an alias.
- Manifest V3 browser extension scaffold in `extension/`.
- `requirements-platform.txt`, `make install-platform`, `docs/PLATFORM.md` and expanded configuration/API docs.
- Release workflow (`.github/workflows/release.yml`) that creates a GitHub Release on `v*` tags or on manual run, including a `v0.2.0` default tag.
- Published on PyPI: [`fake-news-detection-system`](https://pypi.org/project/fake-news-detection-system/) 0.2.0 (wheel + sdist). README has the PyPI badge, light and `[ml]` install commands, and a "Help wanted: test with real models" section.
- Community outreach: 15 deep-review issues opened (#62–#75) plus the call for real-model testers (#76); start-here Discussion #77 created. Contributors were thanked on merged and open PRs, and #17 was closed as fixed by #55.
- GitHub Codespaces dev container (`.devcontainer/devcontainer.json`) with test dependencies and port 5000 forwarded.
- Dependabot configuration for pip, GitHub Actions and Docker updates.
- Issue template chooser (`.github/ISSUE_TEMPLATE/config.yml`), question issue form, `SUPPORT.md`, `CITATION.cff`, `.editorconfig`, optional pre-commit configuration and `AGENTS.md`.
- Makefile targets `check` (lint and tests) and `hooks` (install pre-commit).

### Fixed

- The version is now `0.2.0` in `pyproject.toml`, `fnd/__init__.py`, `CITATION.cff`, `extension/manifest.json`, the README example, the issue templates and the release workflow default. The old `[2.1.0]`, `[2.0.0]` and `[1.0.0]` changelog sections were removed.
- CI now installs `requirements.txt` before pytest, so tests that use `requests` pass on every matrix version.
- The Docker publish workflow now sets up Docker Buildx before the build step, so the GitHub Actions cache works on the first run. It also tags the image with the branch or release tag name.
