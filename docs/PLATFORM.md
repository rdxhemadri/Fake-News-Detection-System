# Platform guide: free, open-source claim verification, provenance and multimodal checks

This guide covers the platform layer. The default install is free, open source and offline-safe. External models and services are optional.

**Rule for this project:** every feature has a free, keyless default. Paid or hosted services are bring-your-own-key (BYOK) only. If you have a paid subscription, you can plug it in. You do not need one to use the app.

## Paid or keyed item -> free open-source default

| Need | Free open-source default (no key) | Optional BYOK / paid path |
| --- | --- | --- |
| Fact-check lookup | Keyless search of fact-checker sites with `ddgs` (`fnd/provenance.py`), plus an optional offline index of the open ClaimReview feed (`fnd/factcheck_index.py`) | `FND_FACT_CHECK_API_KEY` (Google Fact Check Tools API) |
| Domain reputation | CRED-1 compact list (`fnd/reputation.py`, CC BY 4.0, keyless) | None needed |
| Clickbait / sensationalism | Local heuristic, optional local Hugging Face classifier | None needed |
| Science / reference context | OpenAlex, Crossref, Wikidata, Wikipedia and GDELT APIs | None needed |
| Archived page history | Internet Archive Wayback Machine API | None needed |
| System 1 content/stance gatekeeper | Local rule-based heuristic (`HeuristicSystemOne`) or local NLI (`cross-encoder/nli-deberta-v3-xsmall`) | Local open-source Laya/Kev, or hosted Jev/any HTTP endpoint |
| Domain age / registration | RDAP (`rdap.org`, keyless, with external OSINT on) | `python-whois` optional fallback |
| System 2 second opinion | Local open-source model with Ollama (`qwen3`, `llama3.1` and others) | Any OpenAI-compatible endpoint with `FND_AGENT_API_KEY` |
| Image/video/audio ML detector | Local open-source Hugging Face image and audio models, or a self-hosted detector | Any hosted detector endpoint with optional key |
| Auth, cache, queue, audit store | API keys you generate, in-memory cache, SQLite | Redis, PostgreSQL (both open source, self-hosted) |
| Notifications | Generic webhook to self-hosted Mattermost/Rocket.Chat, or any URL that accepts JSON | Slack/other hosted webhook URL |
| Media provenance | `c2pa-python`, Pillow, FFmpeg/ffprobe (all open source) | None needed |
| Search | `ddgs` (DuckDuckGo, no key) | None needed |

## What runs by default (no account, no token)

| Layer | Module | What it does |
| --- | --- | --- |
| Language routing | `fnd/language.py` | Dependency-free Unicode script heuristic; records script/language in trail and decision and skips English-only stages for non-Latin scripts |
| Claim extraction | `fnd/claims.py` | Splits text into sentences, scores check-worthiness, builds one search query per claim |
| System 1 gatekeeper | `fnd/decision.py`, `fnd/nli.py` | Content type (news, satire, opinion, rumour, press release), check-worthiness and evidence stance |
| Claim-level web check | `fnd/web_check.py` | Searches top claims with `ddgs`; debunks count as contradiction, not support |
| Partial AI-text scoring | `fnd/ai_detect.py` | Adds `ai_span_ratio` and `flagged_spans` for sentence windows |
| Clickbait signal | `fnd/clickbait.py` | Separate headline/style score; never changes Real/Fake |
| Provenance / OSINT | `fnd/provenance.py` | SHA-256, EXIF/XMP, perceptual hash, C2PA, domain/TLS/WHOIS, keyless fact-check search, open reference lookups, Wayback |
| Domain reputation | `fnd/reputation.py` | CRED-1 category and score for known domains; unknown is not reliable |
| Local ClaimReview index | `fnd/factcheck_index.py` | Offline SQLite FTS5 search over the open ClaimReview feed |
| Media analysis | `fnd/media.py` | Image, video and audio hashes, metadata, C2PA, optional local image/video-keyframe/audio models, opt-in reverse-image hash lookup and remote detector contract |
| Audit bundles | `fnd/audit.py` | Hash, optional HMAC signature, SQLite or PostgreSQL storage, JSON and Markdown export |
| API protection | `fnd/security.py` | API keys and rate limiting, memory or Redis |
| Browser extension | `extension/` | Manifest V3 popup that sends the current page text to `/api/predict` |

Install the optional open-source platform packages:

```bash
pip install -r requirements-platform.txt
```

All packages in `requirements-platform.txt` and `requirements.txt` are open source. None of them needs a paid account.

## Language detection and script routing (free, dependency-free)

`fnd/language.py` classifies the input by Unicode script with no model download and
no network call, using a small character-range heuristic. It reports the script,
probable language name/code (for example Devanagari -> Hindi/Marathi, Tamil, Bengali,
Gujarati, Telugu, Kannada, Malayalam, Odia, Arabic, Cyrillic, CJK, Japanese kana,
Hangul), share of letters and whether a second script is mixed in. Compact stopword
profiles identify 16 common Latin-script languages as a routing heuristic (not a
statistical language ID). The verdict trail gets a `language` step and
`decision.language` carries the structured report.

English input keeps the existing English-oriented pipeline unchanged. Non-English
input skips the English-only stages (gatekeeper/claims, web claim matching,
RoBERTa/TF-IDF classifiers, satire, AI-text heuristic and clickbait) with explicit
trail reasons and takes the multilingual route when `FND_ENABLE_MULTILINGUAL=true`
(the default): original-language claim search (when live web check is on),
multilingual NLI stance (`MoritzLaurer/mDeBERTa-v3-base-mnli-xnli`, when `[ml]` is
installed) and an optional local multilingual verdict encoder
(`FND_MULTILINGUAL_TRANSFORMER_MODEL`, see
[`training/models/multilingual-verdict.md`](../training/models/multilingual-verdict.md)).
When the route finds no evidence and no verdict encoder is configured it abstains
with `Unknown` and an explicit reason instead of passing degenerate text to
English-only models. Very short Latin-script text falls back to the English path
with `language="und"` and low confidence. Translated search queries and broader
language coverage remain open in #40.

## Fact-check lookup (free, keyless by default)

`provenance.fact_checks` searches known fact-checker domains with `ddgs` and reads the rating word (for example False, Hoax, Misleading) from the result title or snippet. No key is needed.

When the live web check already ran for a request (hit or miss), `provenance.fact_checks` reuses its fact-checker evidence (`source: "web_stage"`) instead of running the same search again. When the web check did not run, a successful standalone lookup is cached for `FND_CACHE_TTL` seconds (`FND_CACHE_TTL=0` disables caching); errors are not cached.

```bash
# Default: keyless search of fact-checker sites.
# No environment variable is needed.
```

If you already have a Google Fact Check Tools API key, you can use it instead. This is BYOK and stays optional:

```bash
export FND_FACT_CHECK_API_KEY="your-key"
```

You can change the fact-checker domains with `FND_FACT_CHECKERS` (comma separated).

### Offline ClaimReview index (free, keyless)

The [Data Commons fact-check feed](https://datacommons.org/factcheck/download)
is a free CC BY 4.0 stream of schema.org `ClaimReview` items. It is about
200 MB, so the app never downloads it during a normal check. Build a local
SQLite FTS5 index once:

```bash
python scripts/build_factcheck_db.py --download --db data/factcheck.db
# or from a downloaded file:
# python scripts/build_factcheck_db.py --feed data/claimreview.json --db data/factcheck.db
export FND_FACTCHECK_INDEX=./data/factcheck.db
```

When the index has a match, `fact_checks.source` is
`claimreview_local_index` and no network call is made. If there is no match,
the normal keyless `ddgs` search runs. Install `ijson` if you want lower
memory use while building the index. Attribution: Data Commons ClaimReview
feed, CC BY 4.0.

## Clickbait and sensationalism signal (separate, free)

`fnd/clickbait.py` scores the headline and first line for clickbait phrases,
all-caps words, exclamation marks and question style. The result is returned
as the top-level `clickbait` object (`label`, `score`, `signals`, `method`,
`reason`). It is recorded in the audit bundle and never changes the Real/Fake
label. The default is the offline heuristic. To use a local Hugging Face
text-classification model:

```bash
export FND_CLICKBAIT_MODEL="ENTUM-AI/distilbert-clickbait-classifier"
```

If the model cannot load, the heuristic runs.

## Domain reputation with CRED-1 (free, keyless)

`fnd/reputation.py` looks up the host in the open
[CRED-1 compact list](https://github.com/aloth/cred-1) (CC BY 4.0, about
170 KB) and adds `domain.reputation` to the provenance report. It reports the
category (`fake`, `unreliable`, `mixed`, `conspiracy`, `satire`, `rumor`) and
credibility score. It is cached in memory for a day.

**Important:** CRED-1 is a negative-signal list. A domain that is not listed
is unknown, not proven reliable. The lookup is on by default and never blocks
a check if the network is down. Turn it off with
`FND_ENABLE_DOMAIN_REPUTATION=false`. For offline use, download
`cred1_compact.json` and set `FND_DOMAIN_REPUTATION_FILE=./data/cred1_compact.json`.

## Free local NLI stance model (optional)

The default stance check is a fast local heuristic. For better accuracy, turn on the free local NLI model. No API key is needed.

```bash
pip install -r requirements-ml.txt
export FND_ENABLE_NLI=true
export FND_NLI_MODEL=cross-encoder/nli-deberta-v3-xsmall
```

The default model is small (about 70M parameters, Apache-2.0) and runs on CPU. For a GPU or more accuracy, try `MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli` (MIT) or `MoritzLaurer/mDeBERTa-v3-base-mnli-xnli` (multilingual, MIT). Newer options to test on your data include `dleemiller/finecat-nli-ultra-l` and `Horizon-Labs/hallucination-guard-base`; the full role-by-role list is in [`MODELS.md`](MODELS.md). The app maps entailment to support, contradiction to debunk/refute, and neutral to unrelated. If the model cannot load, the gatekeeper falls back to the heuristic.

NLI neutral does not mean "not enough evidence". Absence of evidence is handled by retrieval coverage, not by this score.

## Domain age with RDAP and WHOIS (free, keyless, opt-in)

When `FND_ENABLE_EXTERNAL_OSINT=true`, `provenance.domain` includes `rdap` with the registration date and registrar from `https://rdap.org/domain/<host>`, plus an optional `whois` record when the `python-whois` package is installed. Since 2025, RDAP is the current source for gTLD registration data. No key is needed.

Registration lookups are off by default: a normal URL check does DNS and TLS only, so it does not wait on RDAP/WHOIS registry latency. Both lookups use `FND_OSINT_TIMEOUT`; WHOIS runs in a bounded daemon thread so a slow registry cannot block a worker. If a lookup times out, the domain record carries `whois_error` instead of failing the check.

## Open OSINT lookups

These use free, keyless, open APIs:

- **RDAP** and optional **WHOIS** for domain registration age and registrar.
- **OpenAlex** and **Crossref** for science papers.
- **Wikidata** and **Wikipedia** for encyclopedia context.
- **GDELT** for recent news coverage.
- **Internet Archive Wayback Machine** for saved copies of a URL.

Turn on the slower lookups with:

```bash
export FND_ENABLE_EXTERNAL_OSINT=true
```

These calls are off by default because they add network delay. Results appear in `provenance.domain.rdap`/`provenance.domain.whois`, `provenance.references` and `provenance.wayback`.

## C2PA Content Credentials

```bash
pip install c2pa-python
```

`fnd/media.py` and `fnd/provenance.py` call `c2pa` when a file is uploaded. The report lists the active manifest, claim generator, signature info, `c2pa.actions`, `digitalSourceType` and `cawg.training-mining` assertions.

Rules to remember:

- A valid manifest shows who signed the file and what edits were recorded. It is not proof that the content is true.
- A missing manifest is common. It is not proof of manipulation.
- Signature trust depends on the certificate chain your verifier trusts.

Run a quick check:

```bash
python -c "from fnd.provenance import inspect_c2pa; print(inspect_c2pa(path='docs/screenshot-home.png'))"
```

If `c2pa-python` is not installed, the report says so and the rest of the analysis still runs.

## System 1 gatekeeper providers

The default is a fast local heuristic. It needs no model download and no key.

### Model choices for System 1

See [`MODELS.md`](MODELS.md) for the full list and pairing rules. Short version:

| Setup | Option |
| --- | --- |
| Shipped default | Heuristic + trained satire classifier |
| Free CPU upgrade | `training/systemone_server.py` with `cross-encoder/nli-deberta-v3-xsmall` |
| Local open-source servers | Laya (421M, Apache-2.0), Kev (Apache-2.0) |
| Small GPU decision models | `perplexity-ai/pplx-decider-v1.3` Flash (4B, Apache-2.0), `baselabs/elephant-1` (9B), AWS Strands Decider 2B |
| Ideal quality | `baselabs/mammoth-1` (27B, MIT base), `perplexity-ai/pplx-decider-v1.3` (27B, Apache-2.0), `minimodels-ai/decision-hard-candy-gold` (31B Gemma 4, Apache-2.0) |
| Optional hosted BYOK | Hosted Jev 1.16, Gemini Decision 2 or any compatible typed-choice endpoint |

System 1 models return typed choices and probabilities; they do not write free text.
Pair System 1 with System 2 from a different model family, and keep the local heuristic
as fallback.

To use a local open-source model, run **Laya** or **Kev** (both Apache-2.0) and point the app at the endpoint. The JSON contract is:

Request:

```json
{
  "model": "laya-typed-decisions",
  "question": "What type of content is this text?",
  "choices": ["news_report", "satire_parody", "opinion", "rumor_forward", "press_release"],
  "context": "The article text"
}
```

Response: one JSON object with `choice`, `score` (0..1) and optional `noul` (yes probability, 0..1).

Local open-source Laya example:

```bash
export FND_DECISION_PROVIDER=laya
export FND_DECISION_ENDPOINT=http://127.0.0.1:8010/decide
export FND_DECISION_MODEL=laya-typed-decisions
```

Local open-source Kev example (the client appends `/v1/systemone`):

```bash
export FND_DECISION_PROVIDER=kev
export FND_DECISION_ENDPOINT=http://127.0.0.1:8000
export FND_DECISION_MODEL=kev-small
```

Optional BYOK hosted provider example (only if you have a subscription):

```bash
export FND_DECISION_PROVIDER=jev
export FND_DECISION_ENDPOINT="https://provider.example/v1/systemone"
export FND_DECISION_MODEL=jev-1.14
export FND_DECISION_API_KEY="your-key"
```

If the provider is down, times out or returns an unknown choice, the app logs the error and uses the local heuristic.

To run Laya or Kev yourself, follow their own repository instructions. The app does not install them. Start the server or write a small FastAPI/Flask wrapper around the ONNX model that follows the JSON contract above. Non-Latin scripts need a multilingual checkpoint. The small English heuristic only checks English cues.

## System 2 agent escalation (free local Ollama default)

Since v0.2.0 the agent runs on the Hermes-style model brain (`fnd/brain/`).
It supports Ollama, vLLM, llama.cpp, LM Studio and hosted providers by key,
with tool calling, retries, key rotation, a fallback chain and SQLite
sessions. Full setup: [`BRAIN.md`](BRAIN.md).

### Legacy single-endpoint notes

The agent is off by default. It runs when the first-pass confidence is between `FND_AGENT_UNCERTAIN_LOW` and `FND_AGENT_UNCERTAIN_HIGH` (defaults 0.35 and 0.75), when no engine answered, when evidence conflicts, or when a model-only verdict has no evidence (`FND_AGENT_ESCALATE_WITHOUT_EVIDENCE=true`, the default). Raw model confidence is overconfident out of domain, so a model-only label is treated as a hint that the tool-using agent should verify.

The free default is a local open-source model through [Ollama](https://ollama.com). Install Ollama, pull a model, and turn the agent on:

```bash
ollama pull qwen3
export FND_ENABLE_AGENT=true
# Default endpoint is http://127.0.0.1:11434/v1 and default model is qwen3.
```

You can also serve any open-source model with vLLM or llama.cpp:

```bash
export FND_ENABLE_AGENT=true
export FND_AGENT_ENDPOINT=http://127.0.0.1:8000/v1
export FND_AGENT_MODEL=qwen3
```

Optional BYOK hosted endpoint (only if you have a subscription):

```bash
export FND_ENABLE_AGENT=true
export FND_AGENT_ENDPOINT="https://api.provider.example/v1"
export FND_AGENT_MODEL="provider-model"
export FND_AGENT_API_KEY="your-key"
```

The agent receives the text, first-pass verdict, claims and evidence links. It must return JSON with `label`, `confidence`, `reason` and `citations`. Bad JSON or network errors are ignored.

Do not treat the agent as a source of truth. It is a second opinion with citations.

## Media detectors (free and open source first)

The media route already returns deterministic data: SHA-256, perceptual hash for images, EXIF/XMP, ffprobe metadata if FFmpeg is installed, C2PA and findings.

For a machine-learning score, choose one free option:

### Local open-source image model (images and video keyframes)

```bash
pip install -r requirements-ml.txt          # includes Pillow
export FND_MEDIA_IMAGE_MODEL=umm-maybe/AI-image-detector  # CC BY 4.0, permissive
# evaluation only: export FND_MEDIA_IMAGE_MODEL=Organika/sdxl-detector  # CC BY-NC 3.0, non-commercial
```

Pick an open Hugging Face model that loads with the `transformers` **image-classification** pipeline and whose labels include AI/fake/synthetic and real/human classes. The app maps the labels to a 0..100 AI likelihood. It does not claim region-level localization unless the model returns it. Tested in December 2026: `Organika/sdxl-detector` (best scores, non-commercial licence, evaluation only) and `umm-maybe/AI-image-detector` (CC BY 4.0, more conservative, permissive). `OwensLab/commfor-model-384` is a custom PyTorch model, not a pipeline model; serve it (or `DefakerOne2`) behind the detector endpoint below. License details are in [`MODEL_LICENSES.md`](../MODEL_LICENSES.md).

For **video**, install FFmpeg (`apt install ffmpeg` or `brew install ffmpeg`) and set the same `FND_MEDIA_IMAGE_MODEL`. The app samples up to six lossless PNG keyframes with `ffmpeg -nostdin` (downscaled only when wider than 1280 px, because JPEG recompression can push some classifiers to false AI scores), scores each frame, reports the peak 0..100 AI likelihood and adds `manipulation.timestamps` for frames at or above 0.7. Frame sampling shares a 20-second total budget (10 seconds per frame), so a slow or malformed video stops early instead of blocking for up to a minute; a timed-out or failed frame is skipped and remaining frames are still tried. Without FFmpeg the report says so and the deterministic checks still run. This is a screen for suspicious clips, not proof of manipulation. The tested
models, label mapping, observed smoke numbers and limits are in the
[local media detector model card](../training/models/local-media-detector.md).

### Local open-source audio model (audio deepfakes)

For audio, install FFmpeg and set an audio-classification pipeline:

```bash
export FND_MEDIA_AUDIO_MODEL=MelodyMachine/Deepfake-audio-detection-V2  # Apache-2.0
```

This Wav2Vec2 model (~95M parameters, 378 MB download; verify the licence before
deployment) is loaded lazily and cached per process. FFmpeg decodes at most the
first 120 seconds into 16 kHz mono PCM; the adapter scores 4-second windows with
a 2-second hop, capped at 30 evenly spaced windows, and reports the peak window
score (0..100), `segments`, and `timestamps` for windows at or above 0.7. It
needs `requirements-ml.txt` (torch, transformers, numpy) and FFmpeg. CPU
inference works for occasional short clips; a GPU is faster for long clips, and
plan for roughly 0.5–2 GB of process memory with PyTorch loaded (measure on
your host). Without FFmpeg or the model, deterministic checks still run and the
report explains why. The upstream card reports 0.9973 accuracy on its own
split, but this project has no accuracy or calibration benchmark for the
adapter, so treat it as a screen, not proof. Details:
[audio detector model card](../training/models/local-audio-detector.md). Other
models with different licences (for example
`Sadanie/pellav2-audio-deepfake-detector`, check its Pella Community License
revenue terms, or AASIST4) can run behind the detector endpoint below.

### Self-hosted open-source media detector

Set an endpoint that accepts multipart `file` and returns JSON:

```json
{
  "ai_probability": 87.5,
  "label": "AI-generated",
  "method": "My detector",
  "regions": [{"x": 10, "y": 20, "width": 100, "height": 80, "score": 0.9}],
  "timestamps": [{"start": "00:14", "end": "00:29", "score": 0.8}],
  "segments": [{"start": 14.0, "end": 29.0, "label": "face swap"}]
}
```

```bash
export FND_MEDIA_DETECTOR_ENDPOINT=http://127.0.0.1:8020/detect
```

This is the path for open-source video, tamper-localisation and alternative audio deepfake models. It avoids making OpenCV, FFmpeg or large model downloads mandatory. A `FND_MEDIA_DETECTOR_API_KEY` is optional and only needed if your self-hosted or hosted detector asks for one.

### Optional reverse-image lookup (images only)

Set `FND_MEDIA_REVERSE_LOOKUP_ENDPOINT` (with optional
`FND_MEDIA_REVERSE_LOOKUP_API_KEY` and `FND_MEDIA_REVERSE_LOOKUP_TIMEOUT`) to
query a self-hosted similarity index. Only the 64-bit image `phash` is sent,
never the image; no index is bundled and offline mode skips it. Matches show
source, URL and similarity score, but a match only means the image (or a very
similar one) was reposted elsewhere, not that it is true or false. Contract,
self-hosting recipe and limits: [`REVERSE_IMAGE.md`](REVERSE_IMAGE.md).

Where to find open models: benchmark lists such as `ant-research/Awesome-AIGC-Image-Video-Detection` (Community Forensics, AIGVDBench, GenVidBench, AGIDefect-4K, ActivityForensics). Check each model's license before use. Current free options checked December 2026: `Organika/sdxl-detector` (CC BY-NC 3.0, evaluation only) or `umm-maybe/AI-image-detector` (CC BY 4.0, permissive) for the local pipeline, `OwensLab/commfor-model-384` (MIT, needs its own loader), `Sadanie/pellav2-audio-deepfake-detector` (audio, custom Pella Community License: free under $5M revenue, commercial license above), `inclusionAI/DefakerOne2` (image and video, 2B) and `AASIST4` (audio). See [`MODELS.md`](MODELS.md) for the full table and training roadmap and [`MODEL_LICENSES.md`](../MODEL_LICENSES.md) for verified terms.

What is not built in:

- Region-level inpainting localisation, full-video temporal models and models that are not Hugging Face image/audio-classification pipelines. Self-host them behind the detector contract above.
- A bundled reverse-image index or third-party reverse search. The opt-in hash-only adapter is described in [`REVERSE_IMAGE.md`](REVERSE_IMAGE.md).
- Exact "how much AI" percentages. Span coverage for text and region/timestamp lists for media come from the detector that produced them.

## Shared cache with Redis (open source, self-hosted)

```bash
docker run -d --name fnd-redis -p 6379:6379 redis:7
pip install redis
export FND_REDIS_URL=redis://127.0.0.1:6379/0
```

The web-check cache and API rate limiter use Redis when available. If Redis is missing or down, the app falls back to memory and logs a warning. SQLite or in-memory storage needs no server.

## Audit storage with SQLite or PostgreSQL (open source)

SQLite needs no extra package:

```bash
export FND_AUDIT_SQLITE_PATH=./data/audits.db
export FND_AUDIT_DIR=./data/audit-exports
export FND_AUDIT_SECRET="change-me-to-a-long-random-string"
```

PostgreSQL for several workers (self-hosted, open source):

```bash
docker run -d --name fnd-postgres -p 5432:5432 \
  -e POSTGRES_USER=fnd -e POSTGRES_PASSWORD=fnd -e POSTGRES_DB=fnd postgres:16
pip install "psycopg[binary]"
export FND_DATABASE_URL=postgresql://fnd:fnd@127.0.0.1:5432/fnd
```

Each check returns an `audit` object in the API response and is stored if a path or database is set. Retrieve a stored bundle with:

```bash
curl -H "X-API-Key: $FND_API_KEY" http://127.0.0.1:5000/api/audit/<audit-id>
```

The response includes `valid`, which checks the record hash and HMAC signature when `FND_AUDIT_SECRET` is set. Without a secret, the hash still detects edits but anyone can recompute it.

Verify an exported file yourself:

```bash
python -c "import json; from fnd.audit import verify_audit; r=json.load(open('data/audit-exports/<id>.json')); print(verify_audit(r, 'your-secret'))"
```

## Evidence snapshots in audit bundles

Every web-evidence item and fact-check match used in a verdict gets a bounded
snapshot descriptor in the audit bundle's additive `evidence_snapshots` field
(schema `fnd.audit.v2`; older v1 bundles still verify). Each snapshot records
the original query/claim, final URL, whether it came from search, a fact-checker,
the local ClaimReview index or the submitted URL, retrieval time, HTTP status and
content type when a page was fetched, the SHA-256 of the bounded content, a short
redacted excerpt, an optional archive URL, the retrieval method and any error.

Snapshots are optional and safe for offline/no-storage deployments:

```bash
export FND_ENABLE_EVIDENCE_SNAPSHOTS=true   # default
export FND_EVIDENCE_SNAPSHOT_FETCH=false    # only snapshot search snippets by default
export FND_EVIDENCE_SNAPSHOT_MAX_BYTES=256000
export FND_EVIDENCE_SNAPSHOT_EXCERPT_CHARS=2000
export FND_EVIDENCE_SNAPSHOT_REDACT=true    # emails, bearer tokens, key-like strings, secret query params
export FND_EVIDENCE_SNAPSHOT_RETENTION_DAYS=365

# Optional external payload store (payload JSON is kept out of the audit row):
export FND_EVIDENCE_SNAPSHOT_STORE=local
export FND_EVIDENCE_SNAPSHOT_DIR=./data/evidence-snapshots
# FND_EVIDENCE_SNAPSHOT_STORE=postgres  (uses FND_DATABASE_URL and psycopg)
# FND_EVIDENCE_SNAPSHOT_STORE=s3      (uses FND_EVIDENCE_SNAPSHOT_S3_BUCKET/PREFIX/ENDPOINT, boto3)
```

The default `inline` store embeds only the descriptor and bounded excerpt, so no
extra directory or database is required. If an external store is unavailable or a
write fails, the check still completes and the audit keeps the inline descriptor.
Retention prunes payloads older than `FND_EVIDENCE_SNAPSHOT_RETENTION_DAYS` when
the store is opened; audit DB/exports still need their own retention policy.

UI, Markdown and JSON exports put the snapshot ID and content SHA-256 next to
each evidence link. Verify a record's hash and its stored snapshot payloads with:

```bash
python -c "import json; from fnd.audit import verify_audit; from fnd.evidence import verify_audit_snapshots; r=json.load(open('data/audit-exports/<id>.json')); print(verify_audit(r, 'your-secret'), verify_audit_snapshots(r))"
```

A snapshot proves what was retrieved at that time, not that the claim is true.
Search snippets are what the system saw; a changed or deleted page does not make
the original verdict correct.

## Batch article checks

`POST /api/predict/batch` accepts 1 to 50 articles in one UTF-8 request. Send article text directly.
For an article URL, use `POST /api/predict`.

```bash
curl -H "X-API-Key: $FND_API_KEY" -H "Content-Type: application/json" \
  --data '{"items":[{"id":"a","text":"The city council approved two new bus routes after a public meeting on Tuesday."},{"id":"b","text":"Short"}]}' \
  http://127.0.0.1:5000/api/predict/batch
```

| Content type | Body | `line` in the response |
|---|---|---|
| `application/json` | An object with an `items` array of objects with `text` and optional `id` | Position from 1 |
| `application/x-ndjson`, `application/jsonl` or `application/ndjson` | The same input as `fnd check --jsonl`, one object or plain article per line | Physical line from 1, skipping blank lines |
| `text/csv` | A header with a `text` column and optional `id`, then one record per article | Record from 1 after the header |

Use `--data-binary @articles.jsonl` with curl to preserve line breaks. A `200` response contains a
`results` array in input order. Every row has `line` and echoes `id` when provided. In the example,
the first row gets the same verdict fields and `audit` as a single request. The second gets an
`error` because it is shorter than 40 characters. Inspect each row for `error`, including an
`Unknown` verdict with its audit. Text longer than `FND_MAX_CONTENT_CHARS` gets a row error.

The server rejects a request over `FND_MAX_UPLOAD_BYTES` or 50 rows with `413`, an unsupported
content type with `415` and an empty or malformed batch with `422`. It checks the same API key as
for single articles. Each submitted row counts towards the rate limit, including invalid rows.
A `429` means no article was processed. Wait for `Retry-After` and keep batches within the limit.

The server checks one row at a time and sends one response at the end. Start with small batches
when web checks are enabled. Allow time for all rows within the client, proxy and worker timeouts.
After a timeout, completed rows may already have audit records and have sent notifications.

## API keys and rate limits

These are keys you create for your own deployment. They are not a paid service.

```bash
export FND_API_KEYS="key-one,key-two"
export FND_RATE_LIMIT_PER_MINUTE=60
export FND_TRUST_PROXY=false
```

Clients send `X-API-Key: key-one` or `Authorization: Bearer key-one`. Requests to `/api/*` get `401` for a bad key and `429` when over the limit. Check routes (the HTML `POST /predict` and `POST /analyze-media` forms and `/api/*` endpoints) are rate-limited; plain HTML `GET` pages are not.

Set `FND_TRUST_PROXY=true` only behind a trusted reverse proxy that sets `X-Forwarded-For`.

### Per-key usage counters and quotas

When `FND_API_KEYS` is set, the app tracks accepted checks per key label
(`key:0`, `key:1`, ... in `FND_API_KEYS` order) for the current UTC day and
month, plus checks rejected by a quota. Raw keys are never stored, logged or
returned. Counters work with no extra dependency in memory; when
`FND_REDIS_URL` is reachable they are shared through Redis, and
`FND_USAGE_SQLITE_PATH` keeps them in a local SQLite file when Redis is not
used. A counter backend error is logged and falls back to memory; it never
blocks a verdict.

```bash
export FND_API_KEYS="key-one,key-two"
export FND_API_KEY_QUOTAS="key-one=500/day,key:1=2000/month"
export FND_USAGE_SQLITE_PATH=./data/usage.db
```

Quotas are unlimited by default. Each entry is `<api-key>=<limit>/<day|month>`.
You can use a safe label such as `key:1` instead of repeating the raw key. A
quota applies to the UTC day or month: an accepted check increments both day
and month counters; a check over the quota returns `429` with `Retry-After`
and `X-Quota-Limit`, `X-Quota-Remaining` and `X-Quota-Reset` headers, and
increments the period's `rejected` count. Batch checks count every submitted
row toward the quota before any row is analysed.

Inspect the counters with an API key (any valid configured key when auth is on):

```bash
curl -H "X-API-Key: key-one" http://127.0.0.1:5000/api/usage
```

The response contains `generated_at`, `backend` (`memory`, `redis` or
`sqlite`), `quotas_enabled`, and one entry per key label with `day` and
`month` objects: `period`, `used`, `limit` (or `null`), `remaining` (or
`null`), `rejected` and `resets_in_seconds`.

```json
{
  "backend": "memory",
  "quotas_enabled": true,
  "keys": [
    {
      "label": "key:0",
      "day": {
        "period": "2026-12-31",
        "used": 12,
        "limit": 500,
        "remaining": 488,
        "rejected": 0,
        "resets_in_seconds": 36000
      },
      "month": {
        "period": "2026-12",
        "used": 12,
        "limit": null,
        "remaining": null,
        "rejected": 0,
        "resets_in_seconds": 900000
      }
    }
  ]
}
```

## Webhook notifications (generic and self-hostable)

```bash
export FND_WEBHOOK_URL="http://127.0.0.1:8065/hooks/your-id"
```

Each completed check posts a short JSON summary with `text` and `content` keys. That works with self-hosted **Mattermost** or **Rocket.Chat**, and with any service that accepts a JSON webhook. Hosted Slack also works:

```bash
export FND_WEBHOOK_URL="https://hooks.slack.com/services/..."
# or the old name:
export FND_SLACK_WEBHOOK_URL="https://hooks.slack.com/services/..."
```

Notifications are queued and sent by a small bounded background worker, so a
slow or unreachable webhook never delays the check response. Transient failures
(network errors, timeouts, `5xx`, `408` and `429`) are retried with exponential
backoff; other `4xx` responses are treated as permanent and not retried. The
queue holds 100 notifications by default; if an endpoint stays down long enough
to fill it, new notifications are dropped with a warning. Failures are logged
and never change the verdict or HTTP status.

Tune the worker with environment variables:

```bash
export FND_WEBHOOK_TIMEOUT=4          # seconds per attempt
export FND_WEBHOOK_MAX_ATTEMPTS=3     # including the first attempt
export FND_WEBHOOK_RETRY_BACKOFF=0.5  # seconds before the second attempt, doubled after
export FND_WEBHOOK_QUEUE_SIZE=100     # bounded in-memory queue
```

The queue is in memory, not durable storage: notifications still pending when
the process exits are lost. Payloads keep the same `text`, `content` and
`title` keys.

### Slack / Mattermost slash-command bot example

`scripts/chat_slash_bot.py` is a stdlib-only example HTTP handler that verifies
incoming Slack signatures (`X-Slack-Signature` / `X-Slack-Request-Timestamp`
with HMAC-SHA256 and a replay window) or Mattermost slash-command tokens, calls
`POST /api/predict`, and replies with the verdict label, confidence, method and
audit link. It fails closed when neither auth secret is configured, enforces body
and text size limits plus an HTTP timeout, and never echoes secrets.

| Variable | Purpose | Default |
| --- | --- | --- |
| `FND_API_URL` | Base URL of the running server (`http://` or `https://`) | `http://127.0.0.1:5000` |
| `FND_API_KEY` | Optional API key sent as `X-API-Key` | empty |
| `FND_SLACK_SIGNING_SECRET` | Slack signing secret for `v0` HMAC verification | empty |
| `FND_MATTERMOST_TOKEN` | Shared Mattermost slash-command token | empty |
| `FND_BOT_TIMEOUT` | Upstream `/api/predict` timeout in seconds | `10` |
| `FND_BOT_MAX_BODY_BYTES` | Maximum incoming form body size | `65536` |
| `FND_BOT_MAX_TEXT_CHARS` | Maximum claim text length sent to `/api/predict` | `8000` |
| `FND_BOT_MAX_TIMESTAMP_SKEW` | Maximum Slack timestamp skew in seconds | `300` |
| `FND_BOT_HOST` / `FND_BOT_PORT` | Bind address and port | `127.0.0.1` / `8088` |

```bash
export FND_API_URL="http://127.0.0.1:5000"
export FND_MATTERMOST_TOKEN="replace-with-random-token"
python scripts/chat_slash_bot.py --check-config
python scripts/chat_slash_bot.py
```

Example Mattermost/Slack form payload (`POST /slack` or `POST /mattermost`):

```text
token=replace-with-random-token&text=Breaking%20claim%20headline
```

## Browser extension

Read [`extension/README.md`](../extension/README.md). Short version:

1. Open `chrome://extensions` (or `edge://extensions`).
2. Enable **Developer mode**.
3. Click **Load unpacked** and select `extension/`, or load the packaged
   Chromium/Firefox zip from a GitHub Release.
4. Set the API URL and optional API key in the popup.

Build deterministic Chromium and Firefox packages locally with
`python scripts/build_extension.py` (default output `dist/extension/`). The
Release workflow builds the same packages into `dist/`, verifies
`extension/manifest.json` matches the release tag, signs them with Sigstore,
attests provenance and attaches them to the GitHub Release. Store submission
(Chrome Web Store, Edge Add-ons, AMO) still requires the maintainer's store
accounts and review; store metadata and screenshots are in `extension/store/`.

## New API endpoints

### `GET /api/audit/<id>/export`

Download a stored audit bundle with `Content-Disposition: attachment` and an
`X-Audit-Valid: true|false` header. Add `?format=md` for a Markdown newsroom
report with the verdict, claims, evidence, fact-check matches, source
reputation and stage trail:

```bash
curl -s -H "X-API-Key: $FND_API_KEY" \
  "http://127.0.0.1:5000/api/audit/<id>/export?format=md" -o audit.md
```

### `POST /api/analyze-media`

Multipart form with field `file`:

```bash
curl -s -X POST http://127.0.0.1:5000/api/analyze-media \
  -F "file=@photo.jpg"
```

Or JSON with base64:

```bash
curl -s http://127.0.0.1:5000/api/analyze-media \
  -H 'Content-Type: application/json' \
  -d '{"filename":"photo.jpg","content_type":"image/jpeg","data_base64":"..."}'
```

### `POST /api/predict` new fields

The response keeps `label`, `confidence`, `reason`, `method`, `evidence`, `trail`, `truncated` and `ai_generated`, and adds:

- `content_type`, `content_confidence`
- `claims` (claim text, score and query)
- `decision` (gatekeeper details and signals)
- `conflict` (true when evidence has both support and contradiction)
- `provenance` (hashes, metadata, C2PA, domain, keyless fact-check search, open references)
- `audit` (full signed audit bundle)
- `ai_generated.ai_span_ratio` and `ai_generated.flagged_spans`

## What needs extra setup, and the free way to do it

| Item | Why it is not on by default | Free way to run it |
| --- | --- | --- |
| Laya / Kev System 1 models | Large model files; the app keeps the offline demo light | Start the open-source Laya or Kev server locally and set `FND_DECISION_ENDPOINT` |
| System 2 agent | Needs a model server and adds latency | Install Ollama, `ollama pull qwen3`, set `FND_ENABLE_AGENT=true` |
| Video/audio deepfake model | Large dependencies and models | Install FFmpeg and set `FND_MEDIA_IMAGE_MODEL` for video keyframes or `FND_MEDIA_AUDIO_MODEL` for audio; self-host other models behind `FND_MEDIA_DETECTOR_ENDPOINT` |
| Reverse-image lookup | No bundled index and no default network call | Run a small self-hosted index and set `FND_MEDIA_REVERSE_LOOKUP_ENDPOINT`; see [`REVERSE_IMAGE.md`](REVERSE_IMAGE.md) |
| WHOIS domain age | Optional package and registry rate limits | `pip install python-whois` |
| C2PA signatures | Optional package | `pip install c2pa-python` |
| Shared cache / multi-worker store | Needs a server | Self-host Redis or PostgreSQL with Docker |
| Browser extension store listing | Not published (needs owner store accounts) | Load `extension/` unpacked, or use the signed Chromium/Firefox zip from the latest GitHub Release; Firefox 140+ build is included |
| Fresh benchmark | Re-run on 2026-12-20 with the current pipeline | `python benchmark/run_benchmark.py` (live search varies by day) |
| GitHub Pages demo | Runs only the offline AI-text heuristic in JavaScript | Use the Flask app or the GHCR Docker image for the full platform |

## Research-backed options and current status

This table lists the main open-source tools found in the current research. "Done" means it is in this repo now. "Next" means it is a good free upgrade for later.

| Area | Status | Free open-source tool or source |
| --- | --- | --- |
| Claim extraction and search per claim | Done | `fnd/claims.py` + `ddgs` |
| Debunk-aware stance with local model | Done (optional) | `cross-encoder/nli-deberta-v3-xsmall`; DeBERTa-v3 FEVER/NLI models (MIT) |
| Keyless fact-check lookup | Done | `ddgs` search on fact-checker sites |
| ClaimReview open feed | Done (offline index) | Data Commons feed built with `scripts/build_factcheck_db.py` (no key; feed declares no license, check publisher terms) |
| Open OSINT APIs | Done | GDELT, Wayback/CDX, OpenAlex, Crossref, Wikidata, Wikipedia, RDAP |
| Domain reputation list | Done (CRED-1) | CRED-1 compact list (`fnd/reputation.py`, CC BY 4.0); Iffy.news Index is a possible extra source |
| Image AI detector | Done via generic model setting | `Organika/sdxl-detector` (CC BY-NC 3.0, evaluation only), `umm-maybe/AI-image-detector` (CC BY 4.0, permissive), `wiltodelta/ai-image-detector` (Apache-2.0); `OwensLab/commfor-model-384` (MIT) needs a custom loader |
| Audio deepfake detector | Done (local optional pipeline) | `MelodyMachine/Deepfake-audio-detection-V2` (Apache-2.0, ~95M, 378 MB) via `FND_MEDIA_AUDIO_MODEL`; `Sadanie/pellav2-audio-deepfake-detector` (Pella license) or AASIST / AASIST-L (`clovaai/aasist`, MIT) behind the detector contract |
| Video deepfake detector | Next | DeepfakeBench detectors (CC BY-NC 4.0, research only); AIGVDBench/GenVidBench are benchmarks |
| Inpainting localisation | Next | FUSED (MIT) on GPU; IML-ViT (MIT) |
| Perceptual hash | Done | Built-in dHash; PDQ (BSD) and `imagehash` (BSD) are stronger options |
| Reverse-image lookup | Optional self-hosted adapter | Hash-only contract via `FND_MEDIA_REVERSE_LOOKUP_ENDPOINT`; no bundled index; see [`REVERSE_IMAGE.md`](REVERSE_IMAGE.md) |
| C2PA and metadata | Done | `c2pa-python`, Pillow, FFmpeg/ffprobe, ExifTool (GPL-3.0) |
| Local System 1 model | Optional via HTTP | Laya (Apache-2.0), Kev (Apache-2.0), SemIf scoring harness (MIT code) |
| Satire / parody gate | Done (trained classifier + optional claim-safe transformer + fallback) | Local TF-IDF logistic regression (`fnd/satire.py`, open Onion/HuffPost headlines + curated set); held-out eval in `benchmark/SATIRE.md`; optional DistilBERT claim-hard-negative transformer (`FND_SATIRE_TRANSFORMER_MODEL`, `training/models/satire-transformer.md`) |
| Local System 2 model | Done | Ollama + Qwen3 (Apache-2.0) or Phi-4-mini (MIT) |
| Language/script detection | Done | `fnd/language.py` Unicode script heuristic plus Latin-script stopword profiles; non-English input skips English-only stages and takes the multilingual route or abstains |
| Multilingual stance | Done (optional) | `MoritzLaurer/mDeBERTa-v3-base-mnli-xnli` (MIT) when `[ml]` is installed; original-language claim search when web check is on |
| Multilingual verdict (v0.1) | Optional local model, evaluated | `google-bert/bert-base-multilingual-cased` fine-tuned on LIAR2 + Fake.br/COVID19.BR + X-Fact train/dev (`training/models/multilingual-verdict.md`); weights via `FND_MULTILINGUAL_TRANSFORMER_MODEL`; validation-fitted temperature calibration (`calibration.json`); opt-in English route (`FND_MULTILINGUAL_TRANSFORMER_ENGLISH`); supplementary benchmark runs in `benchmark/external/` (English stays on RoBERTa by default) |
| Clickbait/style flag | Done (heuristic + optional model) | `fnd/clickbait.py`; optional `ENTUM-AI/distilbert-clickbait-classifier` (Apache-2.0) |
| Open fake-news datasets | Reference | X-FACT (MIT), FEVER (CC BY-SA 3.0), AVeriTeC (CC BY-NC 4.0) |
| AI-text detectors | Done (separate flag) | Local classifier + heuristic; GLTR, Binoculars, Fast-DetectGPT are research tools |

Paid or keyed services kept secondary or avoided: Google Fact Check Tools API (optional BYOK), MBFC API, NewsGuard, Serper/Google Search keys, Hive, Reality Defender, Sensity, Resemble Detect, TinEye API, SynthID closed detector. Hosted Jev is BYOK only.

Datasets and checkpoints have their own licenses. Check them before commercial use. In particular, AVeriTeC, HerO, DeepfakeBench and Bespoke-MiniCheck-7B are non-commercial; Bespoke-MiniCheck-7B and openjev weights are CC BY-NC 4.0.

## Known limits

- **No built-in Laya/Kev/Jev model files.** Use the local open-source servers with the HTTP contract above.
- **Optional media models are screens, not production forensics.** The local audio model has no project benchmark and full-video/tamper-localisation models need a self-hosted detector endpoint (see `training/README.md` and `docs/FREE_MODELS.md`).
- **Domain reputation is a negative-signal list.** A missing domain means unknown, not reliable.
- **The ClaimReview index is a snapshot.** Rebuild it with `scripts/build_factcheck_db.py` to pick up new fact-checks; live search remains the default when no index is set.
- **System 1 is still a model (or a heuristic).** It removes format errors, not factual mistakes. Calibrate and test on your own data.
- **Benchmark is a 50-item failure analysis from one day.** `benchmark/REPORT.md` was rerun on 2026-12-20 with the current pipeline. Live web results vary by day; use it to study failures, not to claim general accuracy.
- **The browser extension is not on public store listings yet.** Load `extension/` unpacked or use the deterministic Chromium/Firefox zip attached to a release; store submission needs the maintainer's Chrome Web Store, Edge Add-ons and AMO accounts.
- **The GitHub Pages demo is still text-only.** It runs the offline AI-text heuristic in JavaScript. The full platform needs the Flask app or Docker image.
