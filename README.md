# Fake News Detection System

[English](README.md) · [简体中文快速入门](docs/i18n/README.zh-CN.md) · [Español](docs/i18n/README.es.md) · [हिन्दी](docs/i18n/README.hi.md) · [मराठी](docs/i18n/README.mr.md)

**Local-first, evidence-first claim verification with measured error rates, separate AI-text and clickbait signals, and a verifiable audit trail.**

[![Try the browser demo](https://img.shields.io/badge/try%20it-GitHub%20Pages-222?logo=githubpages)](https://rdxhemadri.github.io/Fake-News-Detection-System/)
[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/rdxhemadri/Fake-News-Detection-System/blob/main/docs/demo.ipynb)
[![Open in GitHub Codespaces](https://github.com/codespaces/badge.svg)](https://codespaces.new/rdxhemadri/Fake-News-Detection-System)
[![PRs welcome](https://img.shields.io/badge/PRs-welcome-brightgreen.svg)](CONTRIBUTING.md)
[![Support the project](https://img.shields.io/badge/support-star%20%26%20sponsor-ea4aaa?logo=githubsponsors&logoColor=white)](docs/SPONSORSHIP.md)
[![Good first issues](https://img.shields.io/github/issues/rdxhemadri/Fake-News-Detection-System/good%20first%20issue?label=good%20first%20issues&color=blue)](https://github.com/rdxhemadri/Fake-News-Detection-System/issues?q=is%3Aissue+is%3Aopen+label%3A%22good+first+issue%22)
[![GitHub release](https://img.shields.io/github/v/release/rdxhemadri/Fake-News-Detection-System?include_prereleases)](https://github.com/rdxhemadri/Fake-News-Detection-System/releases)
[![PyPI version](https://img.shields.io/pypi/v/fake-news-detection-system.svg)](https://pypi.org/project/fake-news-detection-system/)
[![Docker image](https://img.shields.io/badge/ghcr.io-fake--news--detection--system-2496ED?logo=docker&logoColor=white)](https://github.com/rdxhemadri/Fake-News-Detection-System/pkgs/container/fake-news-detection-system)
[![CI](https://github.com/rdxhemadri/Fake-News-Detection-System/actions/workflows/ci.yml/badge.svg)](https://github.com/rdxhemadri/Fake-News-Detection-System/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/downloads/)

![Fake News Detection System — local-first verification pipeline](docs/assets/hero.jpg)

Fake News Detection System checks an article URL or pasted text in layers: it gates
satire and clickbait first, extracts claims, looks for evidence from trusted outlets and
fact-checkers, reads the wording with local models, and writes a tamper-evident audit
record. Every default runs locally or keyless. Paid and hosted services are optional and
use your own key.

> **Measured results (50-item benchmark, 2026-12-20):** 36/50 total — 16/20 real news,
> 11/20 viral hoaxes and 9/10 satire not flagged `Fake`. RoBERTa was 100% confident and
> wrong on five hoaxes. This is a failure analysis on 50 items, not a general accuracy
> claim; see [Benchmark and evaluation](#benchmark-and-evaluation) for per-item results
> and limitations.

> **A verdict is a hint, not the truth.** The app always shows the method, confidence,
> evidence and stage trail so a human can check the result. Confidence is a model or
> formula score, not a calibrated probability of truth. Read [Limitations](#limitations)
> before using it for decisions. Nothing here replaces a professional fact-checker,
> editor or legal review.

## Contents

- [Why this project](#why-this-project)
- [Architecture](#architecture)
- [Demo and screenshots](#demo-and-screenshots)
- [Feature overview](#feature-overview)
- [Quick start](#quick-start)
- [Production deployment](#production-deployment)
- [HTTP API](#http-api)
- [Benchmark and evaluation](#benchmark-and-evaluation)
- [Satire classifier](#satire-classifier)
- [Configuration](#configuration)
- [Model brain and optional systems](#model-brain-and-optional-systems)
- [Model choices and training roadmap](#model-choices-and-training-roadmap)
- [Training](#training)
- [Project layout](#project-layout)
- [Tests and checks](#tests-and-checks)
- [Documentation](#documentation)
- [Limitations](#limitations)
- [Roadmap](#roadmap)
- [Contributing](#contributing)
- [Help wanted: test with real models](#help-wanted-test-with-real-models)
- [Sponsor](#sponsor)
- [License](#license)

## Why this project

Most "fake news detector" demos are one classifier and one accuracy number. This project
keeps independent checks and tells you which one answered:

- **Evidence before opinion.** Claims are matched against trusted outlets and fact-checkers
  first. A correction or debunk counts as contradiction, not support.
- **Satire has its own label.** A trained satire classifier and a small set of generic cues
  route parody to `Satire`. Satire is never forced into `Real` or `Fake`.
- **Signals stay separate.** The AI-text estimate and the clickbait style score are
  reported beside the verdict and never change it.
- **Local and free by default.** RoBERTa, the TF-IDF fallback, the satire scorer, CRED-1
  domain reputation, keyless fact-check search and the open ClaimReview index need no API
  key. BYOK and hosted providers are opt-in.
- **Every check is auditable.** Results include a stage trail, evidence links, input hash,
  optional HMAC signature, and JSON/Markdown export.
- **Production HTTP layer.** Security headers, request IDs, structured logs, API keys,
  Redis-backed rate limits, `/livez` and `/readyz` probes, OpenAPI and a Docker Compose
  deployment.

## Architecture

![Architecture diagram: inputs, System 1 gate, claim evidence, local models, separate signals and audit outputs](docs/assets/architecture.svg)

```
Browser / Extension / API client
              │
              ▼
        fnd.app  ──►  fnd.scraper (SSRF guard + article text)
              │
              ▼
        fnd.detector
          ├─ System 1 gatekeeper        satire classifier + check-worthiness + clickbait
          ├─ Claim extraction           fnd.claims
          ├─ Evidence search            fnd.web_check + fnd.nli + fnd.factcheck_index
          ├─ Local verdict              fnd.transformer (RoBERTa) → fnd.legacy (TF-IDF)
          ├─ Separate signals           fnd.ai_detect + fnd.provenance + fnd.reputation + fnd.media
          └─ Trust layer                fnd.audit + fnd.security + fnd.webhooks
              │
              ▼
   Verdict + confidence + method + evidence + trail + audit record
```

Rules that keep output honest:

- Only a clear stage answer wins; unclear search evidence passes to the next stage.
- A stage that cannot answer falls through, and no stage answer becomes `Unknown`,
  never a made-up label.
- Confidence is the model or formula score, not a claim of tested accuracy.

## Demo and screenshots

![Demo: a viral hoax and a satire sample checked through the real pipeline](docs/demo.gif)

*15-second demo recorded from a real offline run (`FND_OFFLINE=true`,
`FND_ENABLE_WEB_CHECK=false`): pick a viral hoax sample, see the clickbait panel and
verdict, then check a satire sample and see the System 1 satire gate.*

| Home | Result |
| --- | --- |
| ![Home page with clean checker UI](docs/screenshot-home.png) | ![Result page with fake verdict, clickbait panel and claims](docs/screenshot-result.png) |

More ways to try it:

- **Browser demo (static, offline AI-text heuristic only):** <https://rdxhemadri.github.io/Fake-News-Detection-System/>
  runs only the stylometric AI-text check in your browser. It does not check claims,
  search evidence, run the verdict model or provenance, or produce a Real/Fake verdict;
  use Colab or the local quick start for the full pipeline. Text stays in the browser.
- **Colab (full local pipeline, free CPU):** [docs/demo.ipynb](docs/demo.ipynb).
- **Docker image:** `docker run --rm -p 5000:5000 ghcr.io/rdxhemadri/fake-news-detection-system:latest`
  (or use Compose below for production settings).

> The demo and local pipeline are research tools: they do not replace professional
> fact-checking, editorial review or legal advice.

The static demo is served from [`docs/index.html`](docs/index.html) and [`docs/demo.js`](docs/demo.js)
by the **Deploy GitHub Pages** workflow (`.github/workflows/pages.yml`) on pushes that change
`docs/`. On a fork, enable **Settings → Pages → GitHub Actions**. `python scripts/set_github_about.py`
sets the About metadata, enables Pages and verifies that the demo URL returns HTTP 200. A [link
checker](scripts/check_links.py) runs on docs changes and weekly to catch broken README/docs links.

## Feature overview

| Layer | What it does | Default |
| --- | --- | --- |
| 1. Live web check (`fnd/web_check.py`) | Searches claims against trusted outlets and fact-checkers; debunks count as contradiction | On (needs internet) |
| 2. RoBERTa model (`fnd/transformer.py`) | Classifies wording with `hamzab/roberta-fake-news-classification` | On, loads on first use |
| 3. TF-IDF fallback (`fnd/legacy.py`) | Small scikit-learn model trained on your CSV | On when model files exist |
| System 1 gatekeeper (`fnd/decision.py`, `fnd/satire.py`) | Trained satire classifier, generic cues fallback, check-worthiness, claim extraction, stance | On |
| Claim-level search | Searches individual claims, supports local NLI cross-encoder | On; NLI off by default |
| Language/script routing (`fnd/language.py`) | Dependency-free Unicode script heuristic; reports script/language in trail and decision; skips English-only stages for non-Latin scripts | On |
| Separate AI-text check (`fnd/ai_detect.py`) | `Hello-SimpleAI/chatgpt-detector-roberta` + offline heuristic; outputs label, probability, span coverage | On, separate from verdict |
| Separate clickbait signal (`fnd/clickbait.py`) | Headline style heuristic; optional local classifier | On, separate from verdict |
| Provenance (`fnd/provenance.py`) | SHA-256, EXIF/XMP, perceptual hash, C2PA, RDAP, keyless fact-check search, open OSINT, Wayback | On |
| Domain reputation (`fnd/reputation.py`) | Free keyless CRED-1 lookup: fake, unreliable, mixed, conspiracy, satire, rumor | On (does not block checks) |
| Local ClaimReview index (`fnd/factcheck_index.py`) | Offline SQLite FTS5 search over the open ClaimReview feed | Optional path |
| Media analysis (`fnd/media.py`) | Hashes, metadata, C2PA, local image model and video keyframe scoring, optional local audio model, opt-in reverse-image hash lookup, or remote detector regions/timestamps for image, video and audio | On; ML detector optional |
| Audit bundles (`fnd/audit.py`) | Hash + optional HMAC signature, SQLite or PostgreSQL storage, JSON/Markdown export | On |
| Evidence snapshots (`fnd/evidence.py`) | Bounded, redacted snapshots of retrieved evidence (URL, source, time, HTTP metadata, SHA-256, excerpt, optional archive link), inline or local/S3/Postgres storage with retention | On; page fetching off by default |
| API protection (`fnd/security.py`) | API keys and fixed-window rate limits in memory or Redis | Open by default |
| System 2 escalation (`fnd/agent.py`) | Second opinion only when confidence is uncertain or sources conflict | Off |
| Model brain (`fnd/brain/`) | Local-first provider runtime (Ollama, vLLM, llama.cpp, LM Studio) and BYOK hosted providers, tools, retries, key pools, fallback chain, sessions, CLI | Local Ollama when agent is on |
| Browser extension (`extension/`) | Manifest V3 popup that sends the current page text to `/api/predict`; activeTab only, optional per-host API permission, safe http/https evidence links, clearable API key | Load unpacked (Chrome/Edge) |

## Quick start

You need Python 3.11 or newer. Python 3.11–3.12 is the smoothest range for PyTorch wheels.

```bash
git clone https://github.com/rdxhemadri/Fake-News-Detection-System.git
cd Fake-News-Detection-System
./scripts/quickstart.sh --ml       # one command: venv + deps + .env + start the app
```

Or do it by hand:

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements-ml.txt # adds the local language models
cp .env.example .env               # optional: edit settings; .env is read automatically
python app.py                      # or: make run
```

Open <http://127.0.0.1:5000>.

Check articles or media from the terminal too:

```bash
python -m fnd check "The central bank left interest rates unchanged on Thursday and said inflation remained in range."
python -m fnd check --url https://example.com/news/story --json
python -m fnd check --jsonl articles.jsonl   # one article per line, one JSON result per line
python -m fnd media photo.jpg --json
python -m fnd version
```

With `--jsonl`, each line is plain article text or a JSON object with a string `text` field and an optional `id`; `-` reads stdin. Lines are read one at a time and each result is printed as soon as it is ready. A line that is too short or is broken JSON gets an `error` row, the rest still run, and the exit code is 1.

Or install the published package from PyPI:

```bash
pip install fake-news-detection-system         # light: web app, CLI, media provenance
pip install "fake-news-detection-system[ml]"   # adds local language and media models
fnd serve                                      # start the web app on 127.0.0.1:5000
fnd check "The central bank left interest rates unchanged on Thursday and said inflation remained in range."
```

For a local checkout, `pip install .` still installs the same `fnd` command.

- The first analysis downloads `hamzab/roberta-fake-news-classification` (~500 MB) and the
  optional AI-text model, then caches them under `HF_HOME`.
- The base PyPI package and `pip install -r requirements.txt` start the app, run the web
  check when online, and use the offline AI-text and clickbait heuristics. They have no
  local Real/Fake model, so `fnd check --offline` returns `Unknown`; install
  `fake-news-detection-system[ml]` or `requirements-ml.txt` for local verdict models.
  `/health` reports missing language stages.
- To score AI-generated images and video keyframes locally, set
  `FND_MEDIA_IMAGE_MODEL=Organika/sdxl-detector` (needs `requirements-ml.txt`;
  video also needs FFmpeg: `apt install ffmpeg` or `brew install ffmpeg`). The model
  must work as a Hugging Face `image-classification` pipeline with AI/human labels.
  `Organika/sdxl-detector` is CC BY-NC 3.0, **evaluation/non-commercial only**;
  for commercial use set `FND_MEDIA_IMAGE_MODEL=umm-maybe/AI-image-detector` (CC BY 4.0).
  Custom models such as `OwensLab/commfor-model-384` need `FND_MEDIA_DETECTOR_ENDPOINT`.
  See the [model and dataset license inventory](MODEL_LICENSES.md).
- To score audio locally, set `FND_MEDIA_AUDIO_MODEL=MelodyMachine/Deepfake-audio-detection-V2` (Apache-2.0; needs FFmpeg and `requirements-ml.txt`; decodes at most the first 120 seconds into 4-second windows with 2-second hops, capped at 30 windows). See the [audio detector model card](training/models/local-audio-detector.md) for hardware and limits. An opt-in self-hosted reverse-image index can be enabled with `FND_MEDIA_REVERSE_LOOKUP_ENDPOINT`; only the image pHash is sent ([contract and self-hosting](docs/REVERSE_IMAGE.md)).
- No token or cloud account is needed for the full local default path.

Useful checks:

```bash
make run      # start the app
make test     # pytest
make lint     # ruff
make docker   # build the image
```

## Production deployment

`docker-compose.yml` runs the app behind a local port with Redis for shared rate limits,
persistent audit storage and a model-cache volume:

```bash
# Put secrets in .env (never commit it)
FND_API_KEYS=change-me-long-random
FND_AUDIT_SECRET=another-long-random-secret
docker compose up -d --build
curl -s http://127.0.0.1:5000/livez
curl -s http://127.0.0.1:5000/readyz
```

The container runs as a non-root user with one Gunicorn worker (models live in memory
once per process), four threads, access/error logs to stdout and a graceful shutdown
timeout. Put Caddy, Nginx or a load balancer in front for TLS, bind only to
`127.0.0.1`, and set `FND_TRUST_PROXY=true` when one trusted proxy is in front.

Production features built in:

- **Security headers:** `Content-Security-Policy` (self-hosted assets, no CDN),
  `X-Content-Type-Options`, `X-Frame-Options`, `Referrer-Policy`, `Permissions-Policy`,
  `Cross-Origin-Opener-Policy`, HSTS on HTTPS.
- **Request tracing:** `X-Request-ID` on every response and one structured request log
  line. Article text and request bodies are not logged.
- **Probes:** `/livez` (alive), `/readyz` (a Real/Fake engine is ready), `/health`
  (detailed engine state).
- **OpenAPI 3.1:** [`docs/openapi.yaml`](docs/openapi.yaml) documents every JSON route,
  schemas and error responses.
- **Checklist and runbook:** [`docs/DEPLOYMENT.md`](docs/DEPLOYMENT.md) covers reverse
  proxy, secrets, volumes, backups, sizing, scaling, warm-up, upgrades and rollback.

## HTTP API

```bash
curl -s http://127.0.0.1:5000/api/predict \
  -H 'Content-Type: application/json' \
  -d '{"text": "The central bank left interest rates unchanged on Thursday and said inflation remained within its target range."}'
```

Response fields: `label` (`Real`, `Fake`, `Satire` or `Unknown`), `confidence`, `reason`,
`method`, `evidence`, `trail`, `ai_generated`, `clickbait`, `content_type`, `claims`,
`decision`, `conflict`, `provenance`, `audit`. Send `{"url": "https://..."}` instead of
`text` to scrape a public page.

```bash
# Analyse a media file
curl -s -X POST http://127.0.0.1:5000/api/analyze-media -F "file=@photo.jpg"

# Fetch and verify an audit record, or export it
curl -s http://127.0.0.1:5000/api/audit/<id>
curl -s "http://127.0.0.1:5000/api/audit/<id>/export?format=md" -o audit.md
```

When `FND_API_KEYS` is set, `/api/*` requires `X-API-Key: <key>` or
`Authorization: Bearer <key>`. Rate-limited responses return `429` with `X-RateLimit-*`
and `Retry-After` headers. Status codes: `200`, `401`, `404`, `413`, `422`, `429`, `503`,
`500`. Full schema: [`docs/openapi.yaml`](docs/openapi.yaml) and
[`docs/PLATFORM.md`](docs/PLATFORM.md).

## Benchmark and evaluation

We rerun the 50-item benchmark on **2026-12-20** with the current pipeline: 20 real news
items (RSS titles and summaries collected 2026-12-18 from BBC, NPR, The Guardian, Al
Jazeera, The Hindu and NDTV), 20 viral hoaxes and 10 satire pieces. Every result is
published, including misses.

| Stage | Real hits / 20 | Hoax hits / 20 | Satire not flagged Fake / 10 | Total / 50 |
| --- | ---: | ---: | ---: | ---: |
| 1. Live web check | 6/20 | 2/20 | 1/10 | 9/50 |
| 2. RoBERTa | 17/20 | 10/20 | 10/10 | 37/50 |
| 3. TF-IDF fallback | 7/20 | 0/20 | 8/10 | 15/50 |
| Full pipeline | 16/20 | 11/20 | 9/10 | 36/50 |

Scoring: a real item is a hit when the stage says `Real`, a hoax is a hit when it says `Fake`,
and a satire piece is a hit when it is **not** flagged `Fake` (it is not a factual claim).
No answer counts as a miss for Real and Hoax.

What this run shows:

- **The full pipeline scored 36/50**: 16/20 real, 11/20 hoax and 9/10 satire. The System 1
  gate caught 8 of the 10 satire pieces; S09 fell through to `Real` (a hit under the rule),
  and S10 was flagged `Fake` by the live web stage (a miss).
- **The previous classifier version flagged one real item (R09) as satire** in that run.
  The current model no longer flags it or any other real benchmark item as satire. Three
  real items (R15, R17, R19) were called `Fake` by RoBERTa. This is the main cost of a
  style-based gate and the reason the classifier threshold favours precision.
- **RoBERTa was 100% confident and wrong on 5 hoaxes**: H04 (free TATA laptops), H09 (NASA
  26 hours of darkness), H14 (Virat Kohli quits cricket), H16 (Chinese plastic rice) and H18
  (Google deleting Gmail). Exact text and the full table: [`benchmark/REPORT.md`](benchmark/REPORT.md).
- **The live web stage is unreliable on its own** (9/50 in this run). Trusted-outlet overlap
  can look like support: in the full pipeline, H12, H14 and H15 stopped at live web
  verification with `Real`, while 4 other hoaxes were correctly caught there. The standalone
  web-stage column in the table scored 2/20 on hoaxes because it runs a different direct
  check; live search results also vary by day.
- **The TF-IDF fallback remains weak on new data** (7/20 Real, 0/20 Hoax). It is a last
  resort trained on 6,000 rows of a public dataset, not a primary detector.

![Benchmark hits by stage and category](docs/assets/benchmark-stages.svg)

**Read this as failure analysis, not an accuracy claim.** The live web stage depends on
search results on the day of the run, Real news comes from one day of feeds, and 50 items
is a small sample. Full per-item table and the 100%-confident mistakes:
[`benchmark/REPORT.md`](benchmark/REPORT.md). Method and dataset notes:
[`benchmark/README.md`](benchmark/README.md).

## Satire classifier

Satire is not a factual claim. Earlier releases used regex cues tailored to the benchmark;
those specific cues are removed. `fnd/satire.py` now loads a small trained TF-IDF
unigram+bigram logistic regression model from `models/satire_model.json.gz`. Scoring is
plain Python, so runtime needs no scikit-learn or torch. Only generic cues remain as a
fallback when the model is missing.

- **Training data:** open CC BY 4.0 News Headlines Dataset for Sarcasm Detection (The
  Onion vs HuffPost) plus 285 curated examples in `data/satire_train_extra.jsonl`
  (149 satire, 136 non-satire). A stratified slice of the curated set is used for
  validation only.
- **Held-out set:** `benchmark/heldout.jsonl` (12 satire, 6 news-style, 6 hoax-style) was
  written separately and is never used in training or threshold selection.
- **Threshold:** chosen on validation data only (`0.510` in the current model), with a
  precision floor so real news is not easily labelled satire.

![Satire classifier evaluation: precision, recall and F1 on held-out and headline test sets](docs/assets/satire-eval.svg)

On the held-out set, the combined gate reached **0.958 accuracy, 1.000 precision, 0.917
recall and 0.957 F1**: it caught 11 of 12 satire items with 0 false positives. Generic cues
alone caught 0 satire items. Compared with the earlier model (5 of 12 with 1 false
positive), recall increased and the false positive is gone. On the larger Onion/HuffPost
headline test split (2,862 items), the same model reaches **0.849 accuracy, 0.847
precision, 0.834 recall and 0.841 F1** (ROC AUC 0.929). Recall on held-out in-domain satire
is higher, but the held-out set is small and the threshold still favours precision; that is
an honest limitation, not a general accuracy claim. In the 50-item benchmark, the earlier
model flagged the real item R09 as satire; the current model no longer flags it (score
0.33), and no real benchmark item is flagged as satire by the gate.

The v1.0 release gate is defined in [`docs/EVALUATION_GATE.md`](docs/EVALUATION_GATE.md)
and [`benchmark/evaluation/protocol.json`](benchmark/evaluation/protocol.json). It is
**blocked** until a 500+ item independent held-out set is collected, licensed,
labelled and frozen; the 50-item benchmark and the 24-item satire set are
excluded by hash. The protocol fixes metrics (accuracy with abstentions as
misses, per-class precision/recall/F1, ECE/Brier, bootstrap 95% CIs, subgroup
breakdowns, latency/cost), release thresholds and the rule to publish raw
per-item outputs with model/provider versions. Model scores remain
**uncalibrated** and are not probabilities that a claim is true.

Per-item held-out results and limits: [`benchmark/SATIRE.md`](benchmark/SATIRE.md). Raw
metrics: [`models/satire_metrics.json`](models/satire_metrics.json). Reproduce:

```bash
curl -sL https://raw.githubusercontent.com/rishabhmisra/News-Headlines-Dataset-For-Sarcasm-Detection/master/Sarcasm_Headlines_Dataset.json \
  -o data/sarcasm_headlines.jsonl
python training/train_satire.py --dataset data/sarcasm_headlines.jsonl \
  --extra data/satire_train_extra.jsonl --heldout benchmark/heldout.jsonl
python benchmark/eval_satire.py
```

## Configuration

Every setting is an environment variable with a safe default. Copy
[`.env.example`](.env.example) to `.env` and edit it. The app loads `.env`
automatically; real environment variables win. Set `FND_DISABLE_DOTENV=true` to
ignore the file. Common settings:

| Variable | Default | Meaning |
| --- | --- | --- |
| `FND_TRANSFORMER_MODEL` | `hamzab/roberta-fake-news-classification` | Local RoBERTa model id |
| `FND_AI_MODEL` | `Hello-SimpleAI/chatgpt-detector-roberta` | Separate AI-text model id |
| `FND_ENABLE_WEB_CHECK` / `FND_OFFLINE` | `true` / `false` | Live claim check; offline blocks all network calls |
| `FND_ENABLE_SATIRE_CLASSIFIER` / `FND_SATIRE_MODEL_PATH` | `true` / bundled model | Trained satire scorer |
| `FND_ENABLE_CLICKBAIT` / `FND_CLICKBAIT_MODEL` | `true` / heuristic | Separate clickbait signal |
| `FND_ENABLE_NLI` / `FND_NLI_MODEL` | `false` / `cross-encoder/nli-deberta-v3-xsmall` | Optional local NLI stance model |
| `FND_ENABLE_DOMAIN_REPUTATION` | `true` | Free keyless CRED-1 lookup |
| `FND_ENABLE_EXTERNAL_OSINT` / `FND_OSINT_TIMEOUT` | `false` / `5` | Opt-in RDAP/WHOIS and reference lookups, bounded timeout |
| `FND_FACTCHECK_INDEX` | empty | Offline SQLite ClaimReview index |
| `FND_MEDIA_IMAGE_MODEL` / `FND_MEDIA_AUDIO_MODEL` / `FND_MEDIA_DETECTOR_ENDPOINT` | empty | Local image model (also video keyframes), local audio model, or external media detector |
| `FND_MEDIA_REVERSE_LOOKUP_ENDPOINT` / `FND_MEDIA_REVERSE_LOOKUP_API_KEY` | empty | Opt-in self-hosted pHash lookup (hash only, skipped offline) |
| `FND_MAX_CONTENT_CHARS` / `FND_MAX_MODEL_CHARS` | `20000` / `1500` | Input and model text limits |
| `FND_MAX_UPLOAD_BYTES` / `FND_MAX_MEDIA_BYTES` | `2000000` / `50000000` | Request and media limits |
| `FND_API_KEYS` | empty (open API) | Comma-separated API keys for `/api/*` |
| `FND_RATE_LIMIT_PER_MINUTE` / `FND_REDIS_URL` | `60` / empty | Shared rate limiting |
| `FND_AUDIT_SECRET` / `FND_AUDIT_SQLITE_PATH` | empty | Signed audit bundles and persistent store |
| `FND_ENABLE_EVIDENCE_SNAPSHOTS` / `FND_EVIDENCE_SNAPSHOT_FETCH` | `true` / `false` | Bounded snapshots in audits; optional page fetch |
| `FND_EVIDENCE_SNAPSHOT_STORE` / `FND_EVIDENCE_SNAPSHOT_DIR` | `inline` / empty | `inline`, `local`, `postgres` or `s3` snapshot storage |
| `FND_EVIDENCE_SNAPSHOT_REDACT` / `FND_EVIDENCE_SNAPSHOT_RETENTION_DAYS` | `true` / `365` | Redact emails/secrets in snapshots and prune old stored payloads |
| `FND_SECURITY_HEADERS` / `FND_REQUEST_LOGGING` | `true` / `true` | Production HTTP hardening |
| `FND_TRUST_PROXY` | `false` | Trust one reverse-proxy hop |
| `FND_DECISION_PROVIDER` / `FND_DECISION_ENDPOINT` | `heuristic` / empty | System 1 heuristic, local open-source server or BYOK HTTP |
| `FND_BRAIN_PROVIDER` / `FND_BRAIN_MODEL` / `FND_BRAIN_FALLBACK` | auto | Model brain providers and fallback chain; see [`docs/BRAIN.md`](docs/BRAIN.md) |
| `FND_WEBHOOK_URL` / `FND_SLACK_WEBHOOK_URL` | empty | Optional verdict notifications |

The complete table with provider and model-brain variables is in the repository's
`.env.example` and [`docs/PLATFORM.md`](docs/PLATFORM.md).

## Model brain and optional systems

- **Model brain (`fnd/brain/`):** local-first provider runtime with Ollama, vLLM,
  llama.cpp and LM Studio profiles, BYOK hosted providers, tool calling, retries, key
  pools, fallback chains, SQLite sessions and a small CLI (`python -m fnd.brain status`).
  See [`docs/BRAIN.md`](docs/BRAIN.md).
- **Ideal model list:** every layer has a free default, a stronger free option and a
  GPU/research target. See the summary table below and the full pairing, training and
  fine-tuning roadmap in [`docs/MODELS.md`](docs/MODELS.md).
- **System 2 agent:** optional second opinion only when confidence is uncertain or sources
  conflict. Off by default; use a local model through the brain.
- **Media checks:** hashes, metadata, C2PA, an optional local image model that also scores video keyframes when FFmpeg is installed, an optional local audio model, an opt-in reverse-image hash lookup, and a remote detector contract. No media model is bundled.
- **Browser extension:** Manifest V3 popup in [`extension/`](extension/); load unpacked.
- **Free models and GPUs:** [`docs/FREE_MODELS.md`](docs/FREE_MODELS.md) lists free
  training and model options. [`training/README.md`](training/README.md) has recipes for
  TF-IDF, satire, encoder fine-tuning and running a local System 1 server.

## Model choices and training roadmap

Every layer keeps a free local default. Use the table to choose a better model only when
you have the hardware, then check it on a held-out set. Full details, pairings, training
recipes, datasets, hardware notes and a phased plan for contributors and maintainers are
in [`docs/MODELS.md`](docs/MODELS.md).

| Layer | Default (free, CPU) | Best free upgrade | Ideal with GPU / resources |
| --- | --- | --- | --- |
| Real/Fake verdict | `hamzab/roberta-fake-news-classification` | Enable local NLI stance + claim search | Fine-tuned `ModernBERT-base` / `DeBERTa-v3-base`, or `Daxlia/Verite` / `roe-ai/difraud-deception-ensemble` |
| Evidence stance | Heuristic | `cross-encoder/nli-deberta-v3-xsmall` | `DeBERTa-v3-base-mnli-fever-anli` (English), `mDeBERTa-v3-base-mnli-xnli` (multilingual), `FineCat` NLI |
| Satire gate | Trained TF-IDF logistic regression + generic cues | Same model | Fine-tuned `mDeBERTa-v3-base` / `xlm-roberta-base` satire model |
| Clickbait signal | Heuristic | `ENTUM-AI/distilbert-clickbait-classifier` | Fine-tuned DistilBERT / mDeBERTa clickbait model |
| AI-text check | `Hello-SimpleAI/chatgpt-detector-roberta` + heuristic | Same model + span coverage | Apollo RoBERTa + MAGE + local perplexity detector |
| System 1 decisions | Local heuristic | Small local NLI zero-shot server | `Perplexity Decider v1.3` / `mammoth-1` / `Decision Hard` (typed choices) |
| System 2 verifier | Off; local Ollama `qwen3` when on | `qwen3:8b` local | `Qwen3.8-27B` (1 GPU), `gpt-oss-120b` or `DeepSeek V4.1 Flash` (multi-GPU) |
| Media detectors | Hashes, metadata, C2PA | `umm-maybe/AI-image-detector` (CC BY 4.0; image + video keyframes), `MelodyMachine/Deepfake-audio-detection-V2` (Apache-2.0; audio), self-hosted pHash index | `DefakerOne2` (image + video), `AASIST4` (audio) |

How to pair them:

- Search claims, rerank evidence with NLI, then let the wording model support the evidence.
  Never let RoBERTa or an LLM decide alone.
- System 1 returns typed choices. System 2 uses them, cites evidence and uses a judge model
  from a different family.
- Satire, AI-text and clickbait stay separate labels. They never force Real/Fake.
- Calibrate confidence on validation and report ECE/Brier on held-out data.

Training and fine-tuning plan (free CPU → recovered GPU → multi-GPU):

1. **Now, no GPU:** expand curated satire and multilingual rows, enable small NLI, add
   calibration on the benchmark.
2. **Free Kaggle/Colab T4:** fine-tune NLI stance, clickbait and a ModernBERT verdict
   model; publish a model card for each.
3. **Single 24 GB GPU:** serve a small System 1 decision model and a 27B 4-bit System 2
   verifier; test the full pipeline.
4. **Multi-GPU / newsroom:** train the deception ensemble, multilingual models, video and
   audio detectors, and a LoRA verifier on audit trajectories.

Never train on the benchmark or held-out items. Keep a fallback for every model. Full
steps, base-model pairings, datasets, eval metrics and env vars: [`docs/MODELS.md`](docs/MODELS.md).

## Training

Train the TF-IDF fallback from a CSV with `text` and `label` (`1` fake, `0` real):

```bash
pip install -r requirements-ml.txt
python train.py --data data/news.csv --download-nltk
```

The script writes `model.pkl`, `vector.pkl` and `metrics.json` (gitignored), prints
accuracy and F1, and reloads the files through the app code path. For the satire model,
see [Satire classifier](#satire-classifier). Training and inference share preprocessing,
so results match at runtime.

## Project layout

```
app.py                  entry point for `python app.py` and Gunicorn
train.py                TF-IDF fallback training
fnd/
  config.py             environment settings and .env loader
  resources.py          finds templates, static files and models in a checkout or wheel
  app.py                Flask routes, probes, security headers, request IDs
  __main__.py           terminal CLI: python -m fnd check|media|version
  detector.py           pipeline, verdict, engine status
  decision.py           System 1 gatekeeper, generic satire cues
  satire.py             pure-Python trained satire scorer
  claims.py             claim extraction and check-worthiness
  web_check.py          claim-level trusted sources, fact-checkers, stance, cache
  nli.py                optional local NLI stance model
  factcheck_index.py    local SQLite ClaimReview FTS index
  transformer.py        RoBERTa stage (lazy load)
  legacy.py             TF-IDF fallback
  ai_detect.py          separate AI-text check with span coverage
  clickbait.py          separate clickbait signal
  provenance.py         hashes, metadata, C2PA, OSINT, fact-check lookups
  reputation.py         free CRED-1 domain reputation
  media.py              image, video, audio analysis
  audit.py              signed audit bundles and storage
  security.py           API keys and rate limiting
  cache.py              memory or Redis TTL cache
  agent.py              optional System 2 escalation
  brain/                model brain providers, tools, loop, sessions, CLI
  webhooks.py           generic/Slack notifications
models/                 satire model + metrics
templates/ static/      clean no-CDN UI (base, macros, CSS, JS, SVG sprite)
benchmark/              50-item dataset, runner, held-out satire set, satirical eval gate, REPORT.md, SATIRE.md
data/                   curated satire training examples (other data is gitignored)
training/               satire and encoder training scripts, System 1 server, recipes
scripts/                quickstart, good-first-issue creator, demo recorder, docs assets, GitHub About/topics
docs/                   deployment, OpenAPI, model choices, flagship review, platform/brain/review docs, assets, demos
extension/              Manifest V3 browser extension
GOVERNANCE.md           roles, decisions, releases and contributor recognition
tests/                  pytest suite with fakes (no key, no network, no torch)
.github/workflows/      CI, release and GHCR publish workflows
```

## Tests and checks

```bash
pip install -r requirements-dev.txt
pytest                      # fast suite: injected fakes, no network, no torch needed
ruff check .                # style
pytest --cov=fnd            # coverage
```

Real media smoke test (needs FFmpeg, FFprobe, `requirements-ml.txt` and internet):

```bash
python scripts/media_smoke.py  # or: make media-smoke
```

It downloads a real photo and an AI-generated image, makes a short video from
each with FFmpeg, and checks that `python -m fnd media` scores all four files
with the local model (`Organika/sdxl-detector` by default for evaluation only;
it is CC BY-NC 3.0, so use `--model umm-maybe/AI-image-detector` for the CC BY 4.0
option; first run downloads about 330 MB).

The suite covers the URL guard, claim extraction, search scoring, satire gate and model
fallback, stage order, production headers/probes, audit verification, media hashing and
detector scoring, the terminal CLI, `.env` loading, the brain tool loop and every route.
CI runs full tests on Python 3.11 and 3.12, with smoke tests on Python 3.13 and 3.14.

## Documentation

- [Architecture diagram](docs/assets/architecture.svg) · [Benchmark report](benchmark/REPORT.md)
  · [Satire held-out evaluation](benchmark/SATIRE.md)
- [Production deployment guide](docs/DEPLOYMENT.md) · [OpenAPI spec](docs/openapi.yaml)
  · [Platform reference](docs/PLATFORM.md)
- [Model brain](docs/BRAIN.md) · [Deep review](docs/REVIEW.md)
  · [Free models, GPUs and datasets](docs/FREE_MODELS.md)
- [Model choices and training roadmap](docs/MODELS.md) · [Flagship review and growth plan](docs/FLAGSHIP.md)
  · [Launch and growth kit](docs/LAUNCH.md)
  · [Training recipes](training/README.md) · [Roadmap](ROADMAP.md) · [Changelog](CHANGELOG.md)
  · [Release process](docs/RELEASING.md) · [Model and dataset licenses](MODEL_LICENSES.md)
  · [Contributing](CONTRIBUTING.md) · [Governance](GOVERNANCE.md) · [Support](SUPPORT.md)
  · [Sponsorship options and status](docs/SPONSORSHIP.md)

## Dependency and supply-chain policy

See [`docs/DEPENDENCY_POLICY.md`](docs/DEPENDENCY_POLICY.md) for the locked requirements, CI matrix, coverage floor, pip-audit, Scorecard, Dependabot review policy and signed release artifacts/SBOM.

## Limitations

- **Domain, not truth.** RoBERTa was trained on one English dataset
  (`clmentbisaillon/fake-and-real-news-dataset`). It captures style, not facts. Its score
  is not a calibrated probability.
- **The benchmark is small and single-day.** The 50-item run, the 24-item held-out set
  and the headline test split are sanity checks and failure analyses, not general accuracy
  claims. Live search results vary by day.
- **Satire recall depends on the domain.** The classifier keeps precision high; in the
  held-out set it caught 11 of 12 satire items with 0 false positives. A missed satire
  still goes through the normal check. More in-domain data and multilingual models are
  needed.
- **Stance detection is heuristic by default.** Claim-level search and debunk cues reduce
  false support. Enable the local NLI model or connect a local System 1 provider and read
  the evidence links.
- **Provenance is partial.** C2PA needs `c2pa-python`; domain age needs `python-whois`. A
  missing C2PA manifest is common and is not proof of manipulation. CRED-1 is a
  negative-signal list: not listed means unknown, not reliable.
- **Media ML detection needs a model choice.** Deterministic hashes, metadata and C2PA ship
  by default. A local Hugging Face image model can score images and video keyframes,
  a local audio model can score audio clips, and an opt-in reverse-image lookup matches
  image hashes against a self-hosted index. Finer-grained deepfake models and region
  localisation need a self-hosted detector endpoint. See
  [`docs/PLATFORM.md`](docs/PLATFORM.md) and [`training/README.md`](training/README.md).
- **Non-Latin scripts currently abstain.** `fnd/language.py` detects the script from Unicode ranges and records it in the trail and `decision.language`. Because the default models, cue lists and claim extractor are English-only, dominant non-Latin scripts (Hindi/Marathi Devanagari, Tamil, Bengali and others) skip those stages with explicit trail reasons and return `Unknown` rather than a misleading score. Latin-script non-English languages are not distinguished yet; multilingual NLI/model routing is tracked in #40.
- **AI-text detection is a weak signal.** Classifiers and heuristics make false-positive
  and false-negative mistakes; polished human writing can look generated. The label never
  changes the Real/Fake verdict and is not proof of cheating or fraud.
- **Audit bundles are tamper-evident only with a secret.** Without `FND_AUDIT_SECRET`,
  anyone can recompute the hash. Keep the secret on the server.
- **Snapshots show what was retrieved, not whether it is true.** They preserve the
  query/claim, final URL, source, retrieval time, HTTP metadata if fetched, SHA-256 and
  a bounded excerpt (redacted by default) so a reviewer can inspect what the system saw.
  Search snippets can change or disappear; full page fetching is off by default and
  stored payloads need their own retention/backup plan.
- **Single process by default.** The result cache and rate limiter live in memory unless
  `FND_REDIS_URL` is set. Audit bundles live in memory, newest 1,000 only, unless
  `FND_AUDIT_SQLITE_PATH` or `FND_DATABASE_URL` is set.
- **Not a verdict.** Nothing here replaces a human fact-checker, editor or legal review.

## Roadmap

See [ROADMAP.md](ROADMAP.md) for the full plan, ownership map and good first issues.
Priorities now:

- [x] Rerun the benchmark after claim-level verification and add a held-out split
- [x] Train a satire classifier instead of benchmark-specific regex cues
- [x] Show clickbait and AI-span signals in the HTML result page
- [ ] More in-domain and multilingual satire/evidence data (expand the held-out set)
- [ ] Cross-encoder/NLI re-ranking of search evidence enabled by default
- [x] Optional local audio deepfake adapter and opt-in self-hosted reverse-image lookup (full video models remain self-hosted)
- [x] Batch API (`POST /api/predict/batch`, 1–50 articles as JSON, JSONL or CSV)
- [ ] Durable webhook retries and chat/slash-command integrations
- [ ] Confidence calibration (reliability diagrams / ECE) on a frozen held-out set (see [docs/EVALUATION_GATE.md](docs/EVALUATION_GATE.md))

## Contributing

Issues and pull requests are welcome. Read [CONTRIBUTING.md](CONTRIBUTING.md) first. For a
security problem, follow [SECURITY.md](SECURITY.md) and do not open a public issue. Need
help? Read [SUPPORT.md](SUPPORT.md).

Good first issues are in [ROADMAP.md](ROADMAP.md#good-first-issues-small-scoped-no-gpu-needed)
and on the [GitHub issues page](https://github.com/rdxhemadri/Fake-News-Detection-System/issues?q=is%3Aissue+is%3Aopen+label%3A%22good+first+issue%22).
Pull requests get automatic area labels. First-time issue and pull-request authors get
one thank-you message; it includes a one-time, optional star invitation only when that
author has not starred the repository, and it is not repeated on later contributions.
Start in GitHub Codespaces from the badge above, or locally with `make check`
(lint + tests) and `make hooks` (optional pre-commit hook). Read
[GOVERNANCE.md](GOVERNANCE.md) for roles, decisions and how to become a reviewer.
Maintainers publish releases with the **Release** workflow by `v*` tag or manual run,
and set the About text and 20 repository topics with `python scripts/set_github_about.py`.
The full discovery, contributor and release plan is in
[docs/FLAGSHIP.md](docs/FLAGSHIP.md).

## Help wanted: test with real models

The default path is free and local, and CI uses fakes. To get the detector ready for
real-world use, we need people with real models, compute and real articles to run the
pipeline and report what breaks.

- Start with issue [#76](https://github.com/rdxhemadri/Fake-News-Detection-System/issues/76)
  (call for real-model testers) and Discussion
  [#77](https://github.com/rdxhemadri/Fake-News-Detection-System/discussions/77) for
  good-first issues.
- Pick an open `good first issue` or `help wanted` issue from the
  [issues page](https://github.com/rdxhemadri/Fake-News-Detection-System/issues).
- Run one test with a local LLM (Ollama, vLLM, llama.cpp, LM Studio), a hosted key, a
  media model or labelled data, then share the model, hardware, settings (never API keys)
  and stage trail in issue #76 or a new issue.
- Add a benchmark row (#4), a translation (#139), tests for `fnd/provenance.py` (#140),
  `fnd/scraper.py` (#151), `fnd/decision.py` (#152) or `fnd/media.py` (#153), a local
  media-detector model card (#154), or a Windows/macOS CI smoke job (#142).

If you have spare compute or model access, one small report helps shape the defaults,
model cards and roadmap.

## Sponsor

Fake News Detection System is free and open source under the MIT License, with no paid
tier or locked features. If it saves your team time, or you want to support open
misinformation research, evaluation datasets and multilingual support, you can:

- **Star and share** the repository if it is useful to you.
- Use the **Sponsor** button at the top of the repository. It is wired to
  [`.github/FUNDING.yml`](.github/FUNDING.yml) (`github: [rdxhemadri]`) and becomes
  active once the GitHub Sponsors listing is published.
- Read [`docs/SPONSORSHIP.md`](docs/SPONSORSHIP.md) for the current funding status,
  alternative platforms (Ko-fi, Buy Me a Coffee, Patreon, Open Collective, Polar and
  others), and the GitHub Sponsors activation checklist. Only live, owned accounts are
  added; we do not publish placeholder payment links.

Organizations that need an invoice or fiscal-host receipt can open an issue to coordinate.

## License

MIT, see [LICENSE](LICENSE).

Models and datasets have their own licenses. The full inventory, commercial-use
notes and safe permissive options are in
[`MODEL_LICENSES.md`](MODEL_LICENSES.md) and the machine-readable
[`models/manifest.json`](models/manifest.json):

- `hamzab/roberta-fake-news-classification` is MIT.
- `Hello-SimpleAI/chatgpt-detector-roberta` (the default AI-text model) has **no
  declared license** as of 2026-12-31; treat it as unverified for commercial use.
  Set `FND_AI_MODEL=fakespot-ai/roberta-base-ai-text-detection-v1` (Apache-2.0)
  for a verified permissive AI-text model.
- The bundled satire classifier is MIT; its training data includes the CC BY 4.0
  News Headlines Dataset for Sarcasm Detection (The Onion vs HuffPost). See its
  [model card](training/models/satire-classifier.md).
- `Organika/sdxl-detector` is CC BY-NC 3.0 (evaluation/non-commercial only);
  `umm-maybe/AI-image-detector` is CC BY 4.0.
- CRED-1 is CC BY 4.0. The Data Commons ClaimReview feed and the TF-IDF fallback
  dataset (`clmentbisaillon/fake-and-real-news-dataset`) have unverified terms;
  check them before commercial use.

Check every model and dataset license before commercial use.
