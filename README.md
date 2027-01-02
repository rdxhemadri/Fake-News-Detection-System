# Fake News Detection System

[English](README.md) · [简体中文快速入门](docs/i18n/README.zh-CN.md) · [Español](docs/i18n/README.es.md) · [हिन्दी](docs/i18n/README.hi.md) · [मराठी](docs/i18n/README.mr.md)

**Local-first, evidence-first claim verification for articles, images, audio and video — with measured error rates, separate AI-text and clickbait signals, and a tamper-evident audit trail.**

[![CI](https://github.com/rdxhemadri/Fake-News-Detection-System/actions/workflows/ci.yml/badge.svg)](https://github.com/rdxhemadri/Fake-News-Detection-System/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/fake-news-detection-system.svg)](https://pypi.org/project/fake-news-detection-system/)
[![GitHub release](https://img.shields.io/github/v/release/rdxhemadri/Fake-News-Detection-System)](https://github.com/rdxhemadri/Fake-News-Detection-System/releases)
[![Docker image](https://img.shields.io/badge/ghcr.io-fake--news--detection--system-2496ED?logo=docker&logoColor=white)](https://github.com/rdxhemadri/Fake-News-Detection-System/pkgs/container/fake-news-detection-system)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/downloads/)
[![PRs welcome](https://img.shields.io/badge/PRs-welcome-brightgreen.svg)](CONTRIBUTING.md)
[![Good first issues](https://img.shields.io/github/issues/rdxhemadri/Fake-News-Detection-System/good%20first%20issue?label=good%20first%20issues&color=blue)](https://github.com/rdxhemadri/Fake-News-Detection-System/issues?q=is%3Aissue+is%3Aopen+label%3A%22good+first+issue%22)
[![GitHub Discussions](https://img.shields.io/badge/discussions-join-1f883d.svg)](https://github.com/rdxhemadri/Fake-News-Detection-System/discussions)

![Fake News Detection System — evidence-first verification with real UI screenshots](docs/assets/hero.png)

**Try it:** [Browser demo](https://rdxhemadri.github.io/Fake-News-Detection-System/) · [Colab notebook](https://colab.research.google.com/github/rdxhemadri/Fake-News-Detection-System/blob/main/docs/demo.ipynb) · [Quick start](#quick-start) · [API](#http-api) · [Documentation](#documentation) · [Community](#community) · [Contributing](#contributing)

> **Measured results (50-item benchmark, 2026-12-20):** 36/50 total — 16/20 real news, 11/20 viral hoaxes and 9/10 satire not flagged `Fake`. RoBERTa was 100% confident and wrong on five hoaxes. This is a failure analysis on 50 items, not a general accuracy claim; see [Benchmark and evaluation](#benchmark-and-evaluation).
>
> **Published error-rate probe (180 RSS items, 2027-01-02):** on the default cached offline pipeline, 36.4% (51/140) of legitimate news and opinion were labelled `Fake` and 47.5% (19/40) of satire was labelled `Fake`; with the live web check the Fake false-positive rate was 26.4% (37/140). Per-item outputs, Wilson intervals and limits: [`benchmark/error_rates/`](benchmark/error_rates/README.md). It is a section-labelled diagnostic on short RSS text, not the v1.0 held-out gate.
>
> **A verdict is a hint, not the truth.** Every result shows the method, confidence, evidence and stage trail so a human can check it. Confidence is a model or formula score, not a calibrated probability of truth. Read [Limitations](#limitations) before using it for decisions. Nothing here replaces a professional fact-checker, editor or legal review.

## Why this project

Most "fake news detector" demos are one classifier and one accuracy number. This project keeps independent checks and tells you which one answered:

- **Evidence before opinion.** Claims are matched against trusted outlets and fact-checkers first; a correction or debunk counts as contradiction, not support.
- **Satire has its own label.** A trained satire classifier and a small set of generic cues route parody to `Satire`. Satire is never forced into `Real` or `Fake`.
- **Signals stay separate.** The AI-text estimate, clickbait style score, provenance and media scores are reported beside the verdict and never change it.
- **Local and free by default.** RoBERTa, the TF-IDF fallback, the satire scorer, CRED-1 domain reputation, keyless fact-check search and the open ClaimReview index need no API key. BYOK and hosted providers are opt-in.
- **Every check is auditable.** Results include a stage trail, evidence links, bounded evidence snapshots, input hash, optional HMAC signature, and JSON/Markdown export.
- **Production HTTP layer.** Security headers, request IDs, structured logs, API keys, Redis-backed rate limits, `/livez` and `/readyz` probes, OpenAPI and a Docker Compose deployment.

## Architecture

![Architecture diagram: inputs, System 1 gate, claim evidence, local models, separate signals and audit outputs](docs/assets/architecture.svg)

Rules that keep output honest:

- Only a clear stage answer wins; unclear search evidence passes to the next stage.
- A stage that cannot answer falls through, and no stage answer becomes `Unknown`, never a made-up label.
- Confidence is the model or formula score, not a claim of tested accuracy.

## Quick start

You need Python 3.11 or newer (3.11–3.12 is the smoothest range for PyTorch wheels). No token or cloud account is needed for the full local default path.

**One command** — venv, dependencies, `.env` and the app:

```bash
git clone https://github.com/rdxhemadri/Fake-News-Detection-System.git
cd Fake-News-Detection-System
./scripts/quickstart.sh --ml
```

Open <http://127.0.0.1:5000>. Or do it by hand:

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements-ml.txt # adds the local language models
cp .env.example .env               # optional: edit settings; .env is read automatically
python app.py                      # or: make run
```

**PyPI:**

```bash
pip install fake-news-detection-system         # light: web app, CLI, media provenance
pip install "fake-news-detection-system[ml]"   # adds local language and media models
fnd serve                                      # start the web app on 127.0.0.1:5000
```

**Docker:**

```bash
docker run --rm -p 5000:5000 ghcr.io/rdxhemadri/fake-news-detection-system:latest

# Fully offline image: bake the default models in at build time (~1.8 GB core preset)
docker build --build-arg PREFETCH_MODELS=1 -t fnd-offline .
docker run --rm -p 5000:5000 -e FND_OFFLINE=true -e FND_ENABLE_WEB_CHECK=false fnd-offline
```

**Offline from day one** (prefetch the models while online, then check with no network):

```bash
python -m fnd models list        # every model, license, size and cache status
python -m fnd models prefetch    # download the core pipeline now (~1.8 GB); --set all adds media/optional
python -m fnd doctor             # check deps, offline readiness, disk and brain
FND_OFFLINE=true python -m fnd check "The ministry confirmed the campaign starts in April."
```

`fnd models prefetch` accepts `--set core|english|all`, `--keys verdict,ai_text,...`, `--dry-run` and `--json`. `--set core` downloads the four models the default pipeline uses (English verdict, AI-text, English NLI and multilingual NLI); `--set all` also fetches the optional media, clickbait and permissive AI-text models. Offline mode sets `HF_HUB_OFFLINE`/`TRANSFORMERS_OFFLINE` as well, so a missing model fails fast instead of reaching out to the network.

**CLI** (`python -m fnd` works the same as `fnd`):

```bash
fnd check "The central bank left interest rates unchanged on Thursday and said inflation remained in range."
fnd check --url https://example.com/news/story --json
fnd check --jsonl articles.jsonl   # one result per line; `-` reads stdin
fnd media photo.jpg --json
fnd models list                    # or: fnd models prefetch --set core
fnd doctor
python -m fnd version
```

With `--jsonl`, each line is plain article text or a JSON object with a string `text` field and an optional `id`. Results stream one line at a time; a line that is too short or broken JSON gets an `error` row, the rest still run, and the exit code is 1. A single `fnd check` exits 0 for a verdict, 1 when the pipeline abstains (`Unknown`), and 2 for usage or input errors.

Good to know:

- The first analysis downloads `hamzab/roberta-fake-news-classification` (~500 MB), the AI-text model and the NLI stance models, then caches them under `HF_HOME` (`~/.cache/huggingface` by default). To download everything ahead of time and run fully offline from day one, run `fnd models prefetch` while online (or build the Docker image with `--build-arg PREFETCH_MODELS=1`), then set `FND_OFFLINE=true`; `fnd doctor` verifies offline readiness. Already-cached models are skipped, and `--dry-run` shows what would be downloaded.
- The base PyPI package and `requirements.txt` start the app, run the live web check when online, and use the offline AI-text and clickbait heuristics. They have no local Real/Fake model, so `fnd check --offline` returns `Unknown`; install `fake-news-detection-system[ml]` or `requirements-ml.txt` for local verdict models. `/health` reports missing language stages.
- Media ML models are never bundled. Images and video keyframes: set `FND_MEDIA_IMAGE_MODEL=umm-maybe/AI-image-detector` (CC BY 4.0) or `Organika/sdxl-detector` (CC BY-NC 3.0, evaluation only); video also needs FFmpeg. Audio: set `FND_MEDIA_AUDIO_MODEL=MelodyMachine/Deepfake-audio-detection-V2` (Apache-2.0; needs FFmpeg and `[ml]`), which decodes at most the first 120 seconds into 4-second windows. An opt-in self-hosted reverse-image index can be enabled with `FND_MEDIA_REVERSE_LOOKUP_ENDPOINT`; only the image pHash is sent ([contract and self-hosting](docs/REVERSE_IMAGE.md)). See the [license inventory](MODEL_LICENSES.md).
- Useful checks: `make run`, `make test`, `make lint`, `make docker`.

## Demo and screenshots

![Demo: a viral hoax and a satire sample checked through the real pipeline](docs/demo.gif)

*15-second demo recorded from a real offline run (`FND_OFFLINE=true`, `FND_ENABLE_WEB_CHECK=false`): pick a viral hoax sample, see the clickbait panel and verdict, then check a satire sample and see the System 1 satire gate.*

| Home | Result |
| --- | --- |
| ![Home page with clean checker UI](docs/screenshot-home.png) | ![Result page with fake verdict, clickbait panel and claims](docs/screenshot-result.png) |

More ways to try it:

- **Browser demo (static, offline AI-text heuristic only):** <https://rdxhemadri.github.io/Fake-News-Detection-System/> runs only the stylometric AI-text check in your browser. It does not check claims, search evidence, run the verdict model or provenance, or produce a Real/Fake verdict; use Colab or the local quick start for the full pipeline. Text stays in the browser.
- **Colab (full local pipeline, free CPU):** [docs/demo.ipynb](docs/demo.ipynb).
- **Hosted full-pipeline demo:** a rate-limited public instance can run the real pipeline on a free Hugging Face Space with `FND_DEMO_MODE=true`; stage and deploy it with [`scripts/deploy_hf_space.py`](scripts/deploy_hf_space.py) and the manual `deploy-hf-space.yml` workflow (owner checklist, 0 USD cost cap and teardown in [docs/DEPLOYMENT.md §10](docs/DEPLOYMENT.md#10-hosted-research-demo-hugging-face-space)).
- The static demo is served from [`docs/index.html`](docs/index.html) and [`docs/demo.js`](docs/demo.js) by the **Deploy GitHub Pages** workflow on pushes that change `docs/`. On a fork, enable **Settings → Pages → GitHub Actions**.

## Benchmark and evaluation

We rerun the 50-item benchmark on **2026-12-20** with the current pipeline: 20 real news items (RSS titles and summaries collected 2026-12-18 from BBC, NPR, The Guardian, Al Jazeera, The Hindu and NDTV), 20 viral hoaxes and 10 satire pieces. Every result is published, including misses.

Scoring: a real item is a hit when the stage says `Real`, a hoax is a hit when it says `Fake`, and a satire piece is a hit when it is **not** flagged `Fake` (it is not a factual claim). No answer counts as a miss for Real and Hoax.

![Benchmark hits by stage and category](docs/assets/benchmark-stages.svg)

| Stage | Real hits / 20 | Hoax hits / 20 | Satire not flagged Fake / 10 | Total / 50 |
| --- | ---: | ---: | ---: | ---: |
| 1. Live web check | 6/20 | 2/20 | 1/10 | 9/50 |
| 2. RoBERTa | 17/20 | 10/20 | 10/10 | 37/50 |
| 3. TF-IDF fallback | 7/20 | 0/20 | 8/10 | 15/50 |
| Full pipeline | 16/20 | 11/20 | 9/10 | 36/50 |

What this run shows:

- **The full pipeline scored 36/50**: 16/20 real, 11/20 hoax and 9/10 satire. The System 1 gate caught 8 of the 10 satire pieces; S09 fell through to `Real` (a hit under the rule), and S10 was flagged `Fake` by the live web stage (a miss).
- **RoBERTa was 100% confident and wrong on 5 hoaxes**: H04 (free TATA laptops), H09 (NASA 26 hours of darkness), H14 (Virat Kohli quits cricket), H16 (Chinese plastic rice) and H18 (Google deleting Gmail). Three real items (R15, R17, R19) were also called `Fake` by RoBERTa.
- **The live web stage is unreliable on its own** (9/50 in this run). Trusted-outlet overlap can look like support: in the full pipeline, H12, H14 and H15 stopped at live web verification with `Real`, while 4 other hoaxes were correctly caught there. Live search results also vary by day.
- **The TF-IDF fallback remains weak on new data** (7/20 Real, 0/20 Hoax). It is a last resort trained on 6,000 rows of a public dataset, not a primary detector.

**Read this as failure analysis, not an accuracy claim.** The live web stage depends on search results on the day of the run, Real news comes from one day of feeds, and 50 items is a small sample. Full per-item table, exact text and the 100%-confident mistakes: [`benchmark/REPORT.md`](benchmark/REPORT.md). Method and dataset notes: [`benchmark/README.md`](benchmark/README.md).

### Calibration diagnostic

![Calibration: reliability diagram and ECE/Brier scores by stage](docs/assets/calibration.svg)

`benchmark/calibrate.py` computes top-label ECE, Brier score and reliability bins from the saved run ([`benchmark/CALIBRATION.md`](benchmark/CALIBRATION.md)). The full pipeline reaches **ECE 0.236 / Brier 0.278** with 70.0% strict accuracy (label must equal the expected label, which is stricter for satire than the failure-analysis rule above); RoBERTa is **0.429 / 0.428**. Confidence is still the model's raw score, not a fitted probability, and 5 of 10 confidence bins contain no items at n=50. A calibration fit must be validated on the independent held-out set before any confidence is called a probability.

**Error-rate probe (supplementary diagnostic, not the gate):** [`benchmark/error_rates/`](benchmark/error_rates/README.md) measures false positives on legitimate content with a frozen 180-item RSS snapshot (80 news, 60 opinion, 40 satire; collected 2027-01-02, sha256 `657118b8b6f34dcb82c8d520c12c373b0ad0874ffe8da11fe2f55f2aac65fd1d`). On the default cached offline pipeline, 36.4% of legitimate news+opinion items were labelled `Fake` (51/140, Wilson 95% CI 28.9–44.7%), 8.6% were labelled `Satire` (12/140), and 47.5% of satire was labelled `Fake` (19/40); satire recall was 45.0% and satire precision 60.0%. Enabling the live web check reduced the Fake false-positive rate to 26.4% (37/140, 19.8–34.3%) without changing satire errors. The optional claim-safe multilingual route cut Satire false positives to 3.6% but raised Fake false positives to 60.0% (84/140), so it should not be enabled for English short text without revalidation. On a seeded 60-item subset (20 per category, seed 42), adding the optional System 2 agent (DeepSeek V4.1 Flash via an OpenAI-compatible gateway; 42 escalations, 17 with no usable answer) to the live web check lowered Fake false positives from 25.0% (10/40) to 20.0% (8/40) and raised satire recall from 50.0% (10/20) to 70.0% (14/20), while abstentions on news+opinion rose from 0.0% to 27.5% (11/40) and mean latency was 31.5 s per item. Agent results depend on the hosted model and search results and are not a default-pipeline property. Reproduction and independent replication steps are in [`benchmark/error_rates/README.md`](benchmark/error_rates/README.md#independent-replication). Every per-item prediction, metrics JSON and report is committed; labels come from publisher sections, not double annotation, and this probe cannot pass or fail the v1.0 gate. On the separate 550-item external benchmark, the calibrated claim-safe run reports Real precision/recall 0.827/0.787 and Fake precision/recall 0.855/0.868 (overall accuracy 0.835, coverage 98.9%).

The v1.0 release gate is defined in [`docs/EVALUATION_GATE.md`](docs/EVALUATION_GATE.md) and [`benchmark/evaluation/protocol.json`](benchmark/evaluation/protocol.json). It is **blocked** until a 500+ item independent held-out set is collected, licensed, labelled and frozen; the 50-item benchmark and the 24-item satire set are excluded by hash. The protocol fixes metrics (accuracy with abstentions as misses, per-class precision/recall/F1, ECE/Brier, bootstrap 95% CIs, subgroup breakdowns, latency/cost), release thresholds and the rule to publish raw per-item outputs with model/provider versions.

**Supplementary external benchmark (diagnostic, not the gate):** [`benchmark/external/`](benchmark/external/README.md) holds a frozen 550-item set built from public, permissively licensed datasets (LIAR2 English claims, Portuguese Fake.br/COVID19.BR articles and X-Fact Hindi/Tamil/Bengali claims). With cached local models and the live web check off, the first run (`2027-01-01-local-cached`, no multilingual verdict encoder) had 45.1% coverage (English only) and accuracy 0.460 on answered items / 0.207 treating abstentions as misses. The second run (`2027-01-01-multilingual-verdict`) adds the optional v0.1 multilingual Real/Fake encoder ([model card](training/models/multilingual-verdict.md)): coverage 98.9%, accuracy 0.691 on answered items / 0.684 overall, binary macro F1 0.703. The third run (`2027-01-01-calibrated-claim-safe`) adds validation-fitted temperature scaling (`T = 1.555`), the opt-in English route (`FND_MULTILINGUAL_TRANSFORMER_ENGLISH`) and the optional claim-safe satire transformer ([model card](training/models/satire-transformer.md), trained with claim hard negatives): coverage 98.9%, accuracy 0.844 on answered items / 0.835 overall, binary macro F1 0.834, answered-item ECE 0.016, English 0.792 with zero false `Satire` labels. Portuguese, Hindi and Tamil remain in-distribution with the encoder's training data, Bengali is the only unseen training language, six short Indic items still abstain, and the small unseen Bengali stratum got less calibrated (0.088 → 0.147). The set has no satire strata, no verified domain quotas and no double annotation, and calibration/thresholds were fitted on validation data only, so it is reported only as a supplementary diagnostic; the v1.0 gate stays open.

### Satire classifier

Satire is not a factual claim. Earlier releases used regex cues tailored to the benchmark; those specific cues are removed. `fnd/satire.py` loads a small trained TF-IDF unigram+bigram logistic regression model from `models/satire_model.json.gz`; scoring is plain Python, so runtime needs no scikit-learn or torch. Only generic cues remain as a fallback when the model is missing.

- **Training data:** open CC BY 4.0 News Headlines Dataset for Sarcasm Detection (The Onion vs HuffPost) plus 285 curated examples in `data/satire_train_extra.jsonl`. A stratified slice of the curated set is used for validation only.
- **Held-out set:** `benchmark/heldout.jsonl` (12 satire, 6 news-style, 6 hoax-style) was written separately and is never used in training or threshold selection.
- **Threshold:** chosen on validation data only (`0.510` in the current model), with a precision floor so real news is not easily labelled satire.

![Satire classifier evaluation: precision, recall and F1 on held-out and headline test sets](docs/assets/satire-eval.svg)

On the held-out set, the combined gate reached **0.958 accuracy, 1.000 precision, 0.917 recall and 0.957 F1**: it caught 11 of 12 satire items with 0 false positives (generic cues alone caught 0). On the larger Onion/HuffPost headline test split (2,862 items), the same model reaches **0.849 accuracy, 0.847 precision, 0.834 recall and 0.841 F1** (ROC AUC 0.929). Recall on held-out in-domain satire is higher, but the held-out set is small and the threshold still favours precision; that is an honest limitation, not a general accuracy claim. Per-item results and limits: [`benchmark/SATIRE.md`](benchmark/SATIRE.md); raw metrics: [`models/satire_metrics.json`](models/satire_metrics.json).

<details>
<summary>Reproduce the satire evaluation</summary>

```bash
curl -sL https://raw.githubusercontent.com/rishabhmisra/News-Headlines-Dataset-For-Sarcasm-Detection/master/Sarcasm_Headlines_Dataset.json \
  -o data/sarcasm_headlines.jsonl
python training/train_satire.py --dataset data/sarcasm_headlines.jsonl \
  --extra data/satire_train_extra.jsonl --heldout benchmark/heldout.jsonl
python benchmark/eval_satire.py
```

</details>

## Feature overview

| Layer | What it does | Default |
| --- | --- | --- |
| Live web check (`fnd/web_check.py`) | Searches claims against trusted outlets and fact-checkers; debunks count as contradiction | On (needs internet) |
| RoBERTa verdict (`fnd/transformer.py`) | Classifies wording with `hamzab/roberta-fake-news-classification` | On, loads on first use |
| TF-IDF fallback (`fnd/legacy.py`) | Small scikit-learn model trained on your CSV | On when model files exist |
| System 1 gatekeeper (`fnd/decision.py`, `fnd/satire.py`) | Trained satire classifier, generic cues fallback, check-worthiness, claim extraction, stance | On |
| Claim-level search & NLI (`fnd/claims.py`, `fnd/nli.py`, `fnd/factcheck_index.py`) | Per-claim queries; local NLI stance (`cross-encoder/nli-deberta-v3-xsmall`) that compares claim vs evidence and reranks evidence by confidence; falls back to rules when ML extras are absent; optional offline SQLite FTS5 ClaimReview index (`FND_FACTCHECK_INDEX`) | NLI on (requires `[ml]`), search on, index optional |
| Language routing (`fnd/language.py`) | Dependency-free Unicode script detection plus compact Latin-script stopword profiles in the trail and `decision.language`; non-English input skips English-only stages and takes the multilingual route (multilingual NLI stance, original-language claim search, optional v0.1 multilingual verdict encoder, [`training/models/multilingual-verdict.md`](training/models/multilingual-verdict.md)) or abstains with a reason | On; English route unchanged |
| Separate signals (`fnd/ai_detect.py`, `fnd/clickbait.py`, `fnd/provenance.py`, `fnd/reputation.py`) | AI-text check (`Hello-SimpleAI/chatgpt-detector-roberta` + offline heuristic, span coverage); clickbait headline score; hashes, EXIF/XMP, perceptual hash, C2PA, RDAP, keyless fact-check search, open OSINT, Wayback; CRED-1 domain reputation | On; never change the verdict |
| Media analysis (`fnd/media.py`) | Hashes, metadata, C2PA; optional local image model + video keyframes; optional local audio model; opt-in reverse-image pHash lookup; remote detector regions/timestamps | On; ML models optional |
| Audit, evidence & platform (`fnd/audit.py`, `fnd/evidence.py`, `fnd/security.py`, `fnd/cache.py`) | Hash + optional HMAC, SQLite or PostgreSQL storage, JSON/Markdown export; bounded redacted evidence snapshots (inline/local/S3/Postgres); API keys, rate limits in memory or Redis; batch API `POST /api/predict/batch` for 1–50 articles | Audit on; page fetching off by default |
| Model brain & System 2 (`fnd/brain/`, `fnd/agent.py`) | Local-first provider runtime (Ollama, vLLM, llama.cpp, LM Studio) and BYOK hosted providers, tools, retries, key pools, fallback chains, SQLite sessions, CLI; optional second opinion when confidence is uncertain or sources conflict | Brain local Ollama when agent is on; System 2 off |
| Browser extension (`extension/`) | Manifest V3 popup that sends the current page text to `/api/predict`; activeTab only, optional per-host API permission, safe http/https evidence links, clearable API key; deterministic Chromium and Firefox 140+ builds, with signed zips attached to GitHub Releases | Load unpacked (Chrome/Edge/Firefox) or use a release zip |

Generic/Slack webhooks and the terminal CLI are also built in. Complete module list and settings: [`docs/PLATFORM.md`](docs/PLATFORM.md).

## HTTP API

```bash
curl -s http://127.0.0.1:5000/api/predict \
  -H 'Content-Type: application/json' \
  -d '{"text": "The central bank left interest rates unchanged on Thursday and said inflation remained within its target range."}'

# Analyse a media file, fetch an audit record, or export it
curl -s -X POST http://127.0.0.1:5000/api/analyze-media -F "file=@photo.jpg"
curl -s http://127.0.0.1:5000/api/audit/<id>
curl -s "http://127.0.0.1:5000/api/audit/<id>/export?format=md" -o audit.md
```

Response fields: `label` (`Real`, `Fake`, `Satire` or `Unknown`), `confidence`, `reason`, `method`, `evidence`, `trail`, `ai_generated`, `clickbait`, `content_type`, `claims`, `decision`, `conflict`, `provenance`, `audit`. Send `{"url": "https://..."}` instead of `text` to scrape a public page.

When `FND_API_KEYS` is set, `/api/*` requires `X-API-Key: <key>` or `Authorization: Bearer <key>`. Rate-limited responses return `429` with `X-RateLimit-*` and `Retry-After` headers. Status codes: `200`, `401`, `404`, `413`, `422`, `429`, `503`, `500`. Full schema: [`docs/openapi.yaml`](docs/openapi.yaml) and [`docs/PLATFORM.md`](docs/PLATFORM.md).

## Configuration

Every setting is an environment variable with a safe default. Copy [`.env.example`](.env.example) to `.env` and edit it; the app loads `.env` automatically, real environment variables win, and `FND_DISABLE_DOTENV=true` ignores the file. Common settings:

| Variable | Default | Meaning |
| --- | --- | --- |
| `FND_TRANSFORMER_MODEL` | `hamzab/roberta-fake-news-classification` | Local RoBERTa model id |
| `FND_AI_MODEL` | `Hello-SimpleAI/chatgpt-detector-roberta` | Separate AI-text model id |
| `FND_ENABLE_WEB_CHECK` / `FND_OFFLINE` | `true` / `false` | Live claim check; offline blocks all network calls |
| `FND_ENABLE_SATIRE_CLASSIFIER` / `FND_SATIRE_MODEL_PATH` / `FND_SATIRE_TRANSFORMER_MODEL` | `true` / bundled model / empty | Trained satire scorer; optional claim-safe transformer ([model card](training/models/satire-transformer.md)) |
| `FND_ENABLE_NLI` / `FND_NLI_MODEL` | `true` / `cross-encoder/nli-deberta-v3-xsmall` | Local NLI stance model; enabled by default, falls back to heuristics without `[ml]` extras |
| `FND_ENABLE_MULTILINGUAL` / `FND_MULTILINGUAL_NLI_MODEL` / `FND_MULTILINGUAL_TRANSFORMER_MODEL` / `FND_MULTILINGUAL_TRANSFORMER_ENGLISH` / `FND_MULTILINGUAL_TRANSFORMER_TEMPERATURE` | `true` / `MoritzLaurer/mDeBERTa-v3-base-mnli-xnli` / empty / `false` / `0` | Non-English route: multilingual NLI stance, optional v0.1 multilingual verdict encoder ([model card](training/models/multilingual-verdict.md)) with validation-fitted temperature read from `calibration.json` (`0` = auto); opt-in English route |
| `FND_ENABLE_EXTERNAL_OSINT` / `FND_OSINT_TIMEOUT` | `false` / `5` | Opt-in RDAP/WHOIS and reference lookups, bounded timeout |
| `FND_MEDIA_IMAGE_MODEL` / `FND_MEDIA_AUDIO_MODEL` / `FND_MEDIA_DETECTOR_ENDPOINT` | empty | Local image model (also video keyframes), local audio model, or external media detector |
| `FND_MEDIA_REVERSE_LOOKUP_ENDPOINT` / `FND_MEDIA_REVERSE_LOOKUP_API_KEY` | empty | Opt-in self-hosted pHash lookup (hash only, skipped offline) |
| `FND_API_KEYS` / `FND_RATE_LIMIT_PER_MINUTE` / `FND_REDIS_URL` | empty / `60` / empty | API keys and shared rate limiting |
| `FND_AUDIT_SECRET` / `FND_AUDIT_SQLITE_PATH` | empty | Signed audit bundles and persistent store |
| `FND_ENABLE_EVIDENCE_SNAPSHOTS` / `FND_EVIDENCE_SNAPSHOT_STORE` | `true` / `inline` | Bounded, redacted evidence snapshots; page fetch off by default |
| `FND_DECISION_PROVIDER` / `FND_DECISION_ENDPOINT` | `heuristic` / empty | System 1 heuristic, local open-source server or BYOK HTTP |
| `FND_BRAIN_PROVIDER` / `FND_BRAIN_MODEL` / `FND_BRAIN_FALLBACK` | auto | Model brain providers and fallback chain; see [`docs/BRAIN.md`](docs/BRAIN.md) |
| `FND_WEBHOOK_URL` / `FND_SLACK_WEBHOOK_URL` | empty | Optional verdict notifications |

The complete table with provider and model-brain variables is in [`.env.example`](.env.example) and [`docs/PLATFORM.md`](docs/PLATFORM.md).

## Production deployment

`docker-compose.yml` runs the app behind a local port with Redis for shared rate limits, persistent audit storage and a model-cache volume:

```bash
# Put secrets in .env (never commit it)
export FND_API_KEYS=change-me-long-random
export FND_AUDIT_SECRET=another-long-random-secret
docker compose up -d --build
curl -s http://127.0.0.1:5000/livez
curl -s http://127.0.0.1:5000/readyz
```

The container runs as a non-root user with one Gunicorn worker (models live in memory once per process), four threads, access/error logs to stdout and a graceful shutdown timeout. Put Caddy, Nginx or a load balancer in front for TLS, bind only to `127.0.0.1`, and set `FND_TRUST_PROXY=true` when one trusted proxy is in front.

Built-in production features:

- **Security headers:** `Content-Security-Policy` (self-hosted assets, no CDN), `X-Content-Type-Options`, `X-Frame-Options`, `Referrer-Policy`, `Permissions-Policy`, `Cross-Origin-Opener-Policy`, HSTS on HTTPS.
- **Request tracing:** `X-Request-ID` on every response and one structured request log line. Article text and request bodies are not logged.
- **Probes:** `/livez` (alive), `/readyz` (a Real/Fake engine is ready), `/health` (detailed engine state).
- **OpenAPI 3.1:** [`docs/openapi.yaml`](docs/openapi.yaml) documents every JSON route, schemas and error responses.
- **Checklist and runbook:** [`docs/DEPLOYMENT.md`](docs/DEPLOYMENT.md) covers reverse proxy, secrets, volumes, backups, sizing, scaling, warm-up, upgrades and rollback.

## Models, brain and training

Every layer keeps a free local default. Use the table to pick a better model when you have the hardware, then check it on a held-out set. Full pairings, training recipes, datasets and hardware notes are in [`docs/MODELS.md`](docs/MODELS.md).

| Layer | Default (free, CPU) | Best free upgrade | Ideal with GPU / resources |
| --- | --- | --- | --- |
| Real/Fake verdict | `hamzab/roberta-fake-news-classification` | Enable local NLI stance + claim search | Fine-tuned `ModernBERT-base` / `DeBERTa-v3-base`, or `Daxlia/Verite` / `roe-ai/difraud-deception-ensemble` |
| Evidence stance | Heuristic | `cross-encoder/nli-deberta-v3-xsmall` | `DeBERTa-v3-base-mnli-fever-anli` (English), `mDeBERTa-v3-base-mnli-xnli` (multilingual) |
| Satire gate | Trained TF-IDF logistic regression + generic cues | Same model | Fine-tuned `mDeBERTa-v3-base` / `xlm-roberta-base` satire model |
| AI-text check | `Hello-SimpleAI/chatgpt-detector-roberta` + heuristic | Same model + span coverage | Apollo RoBERTa + MAGE + local perplexity detector |
| System 2 verifier | Off; local Ollama `qwen3` when on | `qwen3:8b` local | `Qwen3.8-27B` (1 GPU), `gpt-oss-120b` or `DeepSeek V4.1 Flash` (multi-GPU) |
| Media detectors | Hashes, metadata, C2PA | `umm-maybe/AI-image-detector` (image + video keyframes), `MelodyMachine/Deepfake-audio-detection-V2` (audio), self-hosted pHash index | `DefakerOne2` (image + video), `AASIST4` (audio) |

Rules for pairing them: search claims, rerank evidence with NLI, then let the wording model support the evidence — never let RoBERTa or an LLM decide alone. Satire, AI-text and clickbait stay separate labels and never force Real/Fake. Calibrate confidence on validation and report ECE/Brier on held-out data. Never train on benchmark or held-out items, and keep a fallback for every model.

- **Model brain (`fnd/brain/`):** local-first provider runtime with Ollama, vLLM, llama.cpp and LM Studio profiles, BYOK hosted providers, tool calling, retries, key pools, fallback chains, SQLite sessions and a small CLI (`python -m fnd.brain status`). See [`docs/BRAIN.md`](docs/BRAIN.md).
- **Offline / air-gapped installs:** `fnd models list`, `fnd models prefetch` and `fnd doctor` cover cache status, pre-downloading and readiness checks; `FND_OFFLINE=true` (or `fnd check --offline`) blocks all network use, including Hugging Face downloads. Docker builds accept `--build-arg PREFETCH_MODELS=1 PREFETCH_PRESET=core|english|all` to bake models into the image. Details in [`docs/DEPLOYMENT.md`](docs/DEPLOYMENT.md#2-quick-docker-compose-deployment).
- **System 2 agent:** optional second opinion only when confidence is uncertain or sources conflict. Off by default; use a local model through the brain.
- **Training:** train the TF-IDF fallback from a CSV with `text` and `label` (`1` fake, `0` real):

```bash
pip install -r requirements-ml.txt
python train.py --data data/news.csv --download-nltk
```

  The script writes `model.pkl`, `vector.pkl` and `metrics.json` (gitignored), prints accuracy and F1, and reloads through the app code path. Recipes for the satire model, encoder fine-tuning and a local System 1 server are in [`training/README.md`](training/README.md); free compute and datasets are in [`docs/FREE_MODELS.md`](docs/FREE_MODELS.md).

## Project layout

```text
app.py                  entry point for `python app.py` and Gunicorn
fnd/                    pipeline, API, CLI, brain, media, provenance, audit and security
templates/ static/      clean no-CDN UI (base, macros, CSS, JS, SVG sprite)
models/                 satire model + metrics, model license manifest
benchmark/              50-item dataset, runner, held-out satire set, calibration, eval gate
data/ training/         curated satire examples; training scripts, model cards and recipes
scripts/                quickstart, good-first-issue creator, link checker, docs/brand assets, GitHub About
docs/                   deployment, OpenAPI, platform/brain/model docs, i18n quick starts, screenshots
extension/              Manifest V3 browser extension
tests/                  pytest suite with fakes (no key, no network, no torch)
.github/workflows/      CI, link check, CodeQL, Scorecard, Pages, PyPI and GHCR publish
```

## Tests and checks

```bash
pip install -r requirements-dev.txt
pytest                      # fast suite: injected fakes, no network, no torch needed
ruff check .                # style
pytest --cov=fnd            # coverage (CI floor 75%)
```

Real media smoke test (needs FFmpeg, FFprobe, `requirements-ml.txt` and internet):

```bash
python scripts/media_smoke.py  # or: make media-smoke
```

It downloads a real photo and an AI-generated image, makes a short video from each with FFmpeg, and checks that `python -m fnd media` scores all four files with the local model (`Organika/sdxl-detector` by default for evaluation only; use `--model umm-maybe/AI-image-detector` for the CC BY 4.0 option; first run downloads about 330 MB). The permissive model is conservative: its AI smoke files display `Uncertain` rather than `AI-generated`, and the script accepts that while still requiring real files not to be flagged AI and AI scores to stay above real scores.

CI runs the full suite on Python 3.11 and 3.12, smoke jobs on Python 3.13 and 3.14, Windows and macOS smoke jobs, a wheel build and clean-venv smoke test, a Docker Compose stack smoke test, CodeQL, pip-audit and link checks. Supply-chain policy (locked requirements, coverage floor, Scorecard, SBOM, signed releases) is in [`docs/DEPENDENCY_POLICY.md`](docs/DEPENDENCY_POLICY.md).

## Documentation

| Topic | Guides |
| --- | --- |
| Deploy and operate | [Production deployment](docs/DEPLOYMENT.md) · [OpenAPI 3.1](docs/openapi.yaml) · [Platform reference](docs/PLATFORM.md) · [Release process](docs/RELEASING.md) |
| Evaluation | [Benchmark report](benchmark/REPORT.md) · [Satire held-out](benchmark/SATIRE.md) · [Calibration](benchmark/CALIBRATION.md) · [Evaluation gate](docs/EVALUATION_GATE.md) |
| Models and media | [Model choices](docs/MODELS.md) · [Model brain](docs/BRAIN.md) · [Free models & GPUs](docs/FREE_MODELS.md) · [Training recipes](training/README.md) · [Reverse-image contract](docs/REVERSE_IMAGE.md) · [Media model card](training/models/local-media-detector.md) · [Audio detector card](training/models/local-audio-detector.md) · [License inventory](MODEL_LICENSES.md) |
| Project and community | [Community map](docs/COMMUNITY.md) · [Roadmap](ROADMAP.md) · [Changelog](CHANGELOG.md) · [Contributing](CONTRIBUTING.md) · [Governance](GOVERNANCE.md) · [Flagship review](docs/FLAGSHIP.md) · [Launch kit](docs/LAUNCH.md) · [Dependency policy](docs/DEPENDENCY_POLICY.md) · [Security](SECURITY.md) · [Support](SUPPORT.md) · [Sponsorship](docs/SPONSORSHIP.md) |
| Translations | [简体中文](docs/i18n/README.zh-CN.md) · [Español](docs/i18n/README.es.md) · [हिन्दी](docs/i18n/README.hi.md) · [मराठी](docs/i18n/README.mr.md) |

## Limitations

- **Domain, not truth.** RoBERTa was trained on one English dataset (`clmentbisaillon/fake-and-real-news-dataset`). It captures style, not facts. Its score is not a calibrated probability.
- **The benchmark is small and single-day.** The 50-item run, the 24-item held-out set and the headline test split are sanity checks and failure analyses, not general accuracy claims. Live search results vary by day.
- **Satire recall depends on the domain.** The bundled TF-IDF classifier keeps precision high; in the held-out set it caught 11 of 12 satire items with 0 false positives. On the 250 English external claims it wrongly labelled 45 as `Satire`, which is why the optional claim-safe satire transformer exists: on the same frozen held-out set it catches 12/12 with 1 false positive, and on the external English claims it raises 0 false `Satire` labels (validation-selected threshold 0.34; weights not bundled). A missed satire still goes through the normal check. More in-domain data and multilingual models are needed.
- **Stance detection uses NLI when the ML extras are installed.** `FND_ENABLE_NLI` defaults to true; the gatekeeper loads `cross-encoder/nli-deberta-v3-xsmall` lazily, compares `(passage, claim)` as an NLI pair and reranks evidence by confidence. Without `torch`/`transformers` it logs once and falls back to the heuristic rules, and offline mode never loads it. Read the evidence links; NLI is not a fact oracle.
- **Multilingual support is partial.** `fnd/language.py` detects the script and uses compact stopword profiles for 16 Latin-script languages. Non-English input skips the English-only RoBERTa/TF-IDF, satire, AI-text, clickbait and claim extractor stages, then takes the multilingual route: evidence stance via `mDeBERTa-v3-base-mnli-xnli` (when `[ml]` is installed), original-language claim search, and an optional local multilingual verdict encoder (`FND_MULTILINGUAL_TRANSFORMER_MODEL`; [v0.1 model card](training/models/multilingual-verdict.md), weights not bundled). With no evidence and no verdict encoder configured it still returns `Unknown` instead of a misleading score. The Latin-script profile is a heuristic, not a statistical language ID (it misroutes a few short English claims as Czech), and the v0.1 encoder is only benchmarked on the supplementary set where Portuguese, Hindi and Tamil are in-distribution and Bengali is unseen. Temperature scaling fitted on validation data is applied when `calibration.json` sits next to a local model folder (ECE 0.057 → 0.007 on validation, 0.238 → 0.016 on the supplementary run's answered items); it is still a model score, not a probability of truth, and the small unseen Bengali stratum got less calibrated (see #40).
- **Provenance is partial.** C2PA needs `c2pa-python`; domain age needs `python-whois`. A missing C2PA manifest is common and is not proof of manipulation. CRED-1 is a negative-signal list: not listed means unknown, not reliable.
- **Media ML detection is a screen, not proof.** Deterministic hashes, metadata and C2PA ship by default. Optional local Hugging Face image, video-keyframe and audio models can be enabled per deployment; they have smoke tests, not a project accuracy or calibration benchmark. Finer-grained deepfake models, region localisation and full-video temporal models need a self-hosted detector endpoint. A reverse-image match only means the image was reposted elsewhere, not that it is true or false. See [`docs/PLATFORM.md`](docs/PLATFORM.md) and [`training/README.md`](training/README.md).
- **AI-text detection is a weak signal.** Classifiers and heuristics make false-positive and false-negative mistakes; polished human writing can look generated. The label never changes the Real/Fake verdict and is not proof of cheating or fraud.
- **Audit bundles are tamper-evident only with a secret.** Without `FND_AUDIT_SECRET`, anyone can recompute the hash. Keep the secret on the server. Snapshots show what was retrieved, not whether it is true; search snippets can change or disappear, full page fetching is off by default, and stored payloads need their own retention and backup plan.
- **Single process by default.** The result cache and rate limiter live in memory unless `FND_REDIS_URL` is set. Audit bundles live in memory, newest 1,000 only, unless `FND_AUDIT_SQLITE_PATH` or `FND_DATABASE_URL` is set.
- **Not a verdict.** Nothing here replaces a human fact-checker, editor or legal review.

## Roadmap

See [ROADMAP.md](ROADMAP.md) for the full plan, ownership map and good first issues. Priorities now:

- [x] Rerun the benchmark after claim-level verification and add a held-out split
- [x] Train a satire classifier instead of benchmark-specific regex cues
- [x] Batch API (`POST /api/predict/batch`, 1–50 articles as JSON, JSONL or CSV)
- [x] Script detection with explicit non-Latin abstention (phase 1 of #40)
- [x] Optional local audio deepfake adapter and opt-in reverse-image hash lookup
- [x] Claim-safe satire transformer (claim hard negatives) and validation-fitted temperature calibration for the multilingual verdict encoder
- [x] Language detection + multilingual routing/Latin-script profiles + optional local multilingual verdict encoder v0.1 and supplementary benchmark; translated search and broader language coverage still open (#40)
- [ ] Independent 500+ item held-out set and calibration on it (#138, see [docs/EVALUATION_GATE.md](docs/EVALUATION_GATE.md))
- [x] Cross-encoder/NLI re-ranking of search evidence enabled by default (lazy load, heuristic fallback)
- [ ] Brain skills, MCP evidence servers and a chat slash-command integration (#174, #175, #178)
- [ ] Hosted full-pipeline demo (#143; free Hugging Face Space deploy kit ready in [docs/DEPLOYMENT.md §10](docs/DEPLOYMENT.md#10-hosted-research-demo-hugging-face-space))

## Community

This project is built in public. The pinned [Start here discussion](https://github.com/rdxhemadri/Fake-News-Detection-System/discussions/57) is the community hub, and [Contributor hub #77](https://github.com/rdxhemadri/Fake-News-Detection-System/discussions/77) is the working queue for contributors. The full map, label meanings, cadence and moderation rules are in [docs/COMMUNITY.md](docs/COMMUNITY.md).

| Thread | Use it for |
| --- | --- |
| [The 2027 Verification Challenge](https://github.com/rdxhemadri/Fake-News-Detection-System/discussions/181) | Help build the independent evaluation set; 15-minute to weekend tasks |
| [Introduce yourself](https://github.com/rdxhemadri/Fake-News-Detection-System/discussions/182) | Say what you verify and what you want from the tool |
| [v0.4 roadmap vote](https://github.com/rdxhemadri/Fake-News-Detection-System/discussions/183) | Vote on which three newsroom-beta features ship first |
| [Ask a maintainer / Q&A](https://github.com/rdxhemadri/Fake-News-Detection-System/discussions/184) | Evaluation, licences, deployment and contributing questions |
| [Show and tell](https://github.com/rdxhemadri/Fake-News-Detection-System/discussions/185) | Post a real result or failure — failures are first-class here |
| [Failure files](https://github.com/rdxhemadri/Fake-News-Detection-System/discussions/186) | Hard claim and media types we should test next |

Discussion categories for General, Ideas, Q&A and Show and tell have templates, and discussions use the same labels as issues (`community`, `question`, `rfc`, `showcase`, `benchmark`, `help wanted`, `good first issue`), so filters work everywhere.

**Read and share (public gists):** [Why fake-news detectors fail](https://gist.github.com/rdxhemadri/6d35ad04f934ad5c04d30d57e0a570f0) (36/50, five confident mistakes and the evidence-first case) · [How to check a viral claim in 10 minutes](https://gist.github.com/rdxhemadri/a94ef659e687b47870a78824b3c0bfc2) (journalists, students, teachers) · [Run it locally: CLI, API and Docker](https://gist.github.com/rdxhemadri/f777299a98937ecdd4622d2ce297a26f) · [7 ways to contribute, no ML PhD needed](https://gist.github.com/rdxhemadri/24030014a1eb2ba7f86c47f15719f42f) · [A 2-week newsroom pilot plan](https://gist.github.com/rdxhemadri/49f2bd617a3f454f356b8366002635dc).

**House rules in one line:** evidence over tribe, no harassment or private data, no fake engagement (no star swaps, mass pings or vote-begging), label honestly, and report security issues privately through [SECURITY.md](SECURITY.md). This is not a truth oracle and does not replace a professional fact-checker, editor or legal review.

## Contributing

Issues and pull requests are welcome. Read [CONTRIBUTING.md](CONTRIBUTING.md) first. For a security problem, follow [SECURITY.md](SECURITY.md) and do not open a public issue. Need help? Read [SUPPORT.md](SUPPORT.md).

Good first issues are in [ROADMAP.md](ROADMAP.md#good-first-issues-small-scoped-no-gpu-needed) and on the [GitHub issues page](https://github.com/rdxhemadri/Fake-News-Detection-System/issues?q=is%3Aissue+is%3Aopen+label%3A%22good+first+issue%22). Pull requests get automatic area labels, and first-time issue and pull-request authors get one thank-you message. Start in GitHub Codespaces (badge below) or locally with `make check` (lint + tests) and `make hooks` (optional pre-commit hook). Read [GOVERNANCE.md](GOVERNANCE.md) for roles, decisions and how to become a reviewer.

[![Open in GitHub Codespaces](https://github.com/codespaces/badge.svg)](https://codespaces.new/rdxhemadri/Fake-News-Detection-System)

**Help wanted: test with real models.** The default path is free and local, and CI uses fakes. To get the detector ready for real-world use, we need people with real models, compute and real articles to run the pipeline and report what breaks. Start with issue [#76](https://github.com/rdxhemadri/Fake-News-Detection-System/issues/76) (call for real-model testers) and Discussion [#77](https://github.com/rdxhemadri/Fake-News-Detection-System/discussions/77). Run one test with a local LLM (Ollama, vLLM, llama.cpp, LM Studio), a hosted key, a media model or labelled data, then share the model, hardware, settings (never API keys) and stage trail in #76 or a new issue. Useful contributions right now: add a benchmark row (#4), build verification playbooks (#174), add an MCP client (#175), add a chat slash command (#178), or join the [January 2027 benchmark run](https://github.com/rdxhemadri/Fake-News-Detection-System/issues/179). Pick any open `good first issue` or `help wanted` issue. Maintainers publish releases with the **Release** workflow by `v*` tag or manual run, and set the About text and 20 repository topics with `python scripts/set_github_about.py`. The full discovery, contributor and release plan is in [docs/FLAGSHIP.md](docs/FLAGSHIP.md).

## Sponsor

Fake News Detection System is free and open source under the MIT License, with no paid tier or locked features. If it saves your team time, or you want to support open misinformation research, evaluation datasets and multilingual support, you can:

- **Star and share** the repository if it is useful to you.
- Use the **Sponsor** button at the top of the repository. It is wired to [`.github/FUNDING.yml`](.github/FUNDING.yml) (`github: [rdxhemadri]`) and becomes active once the GitHub Sponsors listing is published.
- Read [`docs/SPONSORSHIP.md`](docs/SPONSORSHIP.md) for the current funding status, alternative platforms, and the GitHub Sponsors activation checklist. Only live, owned accounts are added; we do not publish placeholder payment links.

Organizations that need an invoice or fiscal-host receipt can open an issue to coordinate.

## License

MIT, see [LICENSE](LICENSE).

Models and datasets have their own licenses. The full inventory, commercial-use notes and safe permissive options are in [`MODEL_LICENSES.md`](MODEL_LICENSES.md) and the machine-readable [`models/manifest.json`](models/manifest.json):

- `hamzab/roberta-fake-news-classification` is MIT.
- `Hello-SimpleAI/chatgpt-detector-roberta` (the default AI-text model) has **no declared license** as of 2026-12-31; treat it as unverified for commercial use. Set `FND_AI_MODEL=fakespot-ai/roberta-base-ai-text-detection-v1` (Apache-2.0) for a verified permissive AI-text model.
- The bundled satire classifier is MIT; its training data includes the CC BY 4.0 News Headlines Dataset for Sarcasm Detection (The Onion vs HuffPost). See its [model card](training/models/satire-classifier.md).
- `Organika/sdxl-detector` is CC BY-NC 3.0 (evaluation/non-commercial only); `umm-maybe/AI-image-detector` is CC BY 4.0; `MelodyMachine/Deepfake-audio-detection-V2` is Apache-2.0.
- CRED-1 is CC BY 4.0. The Data Commons ClaimReview feed and the TF-IDF fallback dataset (`clmentbisaillon/fake-and-real-news-dataset`) have unverified terms; check them before commercial use.

Check every model and dataset license before commercial use.
