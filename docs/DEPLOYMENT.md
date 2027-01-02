# Production deployment guide

This guide covers running Fake News Detector as a small production service: one
or a few CPU replicas behind a TLS reverse proxy, with local models, protected
API keys, shared rate limiting, persistent audit records and health probes.
Free and local defaults stay the same in production; paid services are optional.

## 1. What "production ready" means here

- [ ] The app is behind HTTPS (Caddy, Nginx or a cloud load balancer). The
      container binds to `127.0.0.1` and is never exposed directly to the internet.
- [ ] `FND_API_KEYS` is set for public API access. Browser pages stay open;
      `/api/*` requires `X-API-Key` (or `Authorization: Bearer`).
- [ ] `FND_AUDIT_SECRET` is a long random value, stored in a secret manager, not
      in Git. Audit records get an HMAC signature that can be verified later.
- [ ] `FND_REDIS_URL` points to a small Redis instance when more than one worker
      or replica must share rate limits.
- [ ] `FND_TRUST_PROXY=true` only when one trusted reverse proxy sits in front.
- [ ] `FND_DEBUG=false`, `FND_ALLOW_PRIVATE_URLS=false`.
- [ ] `/livez` and `/readyz` are wired to the container or orchestrator.
- [ ] Logs (stdout/stderr) are collected. Each request has an `X-Request-ID` header
      and one structured `request id=... method=... path=... status=... duration_ms=...`
      log line. Request bodies and article text are not logged.
- [ ] Audit storage is on a persistent volume (SQLite file or PostgreSQL), and
      backups are tested.
- [ ] CPU and memory limits are set. One process keeps the models in memory;
      scale with replicas, not with many Gunicorn workers.
- [ ] A smoke check after deploy runs `/livez`, `/readyz` and one `POST /api/predict`.
- [ ] Model and dataset licenses are reviewed against [MODEL_LICENSES.md](../MODEL_LICENSES.md)
      (and [`models/manifest.json`](../models/manifest.json)) for your
      organization's use. Note that the default AI-text model has no declared
      license, `Organika/sdxl-detector` is non-commercial, and the Data Commons
      ClaimReview feed and TF-IDF fallback dataset have unverified terms.

## 2. Quick Docker Compose deployment

```bash
# Put secrets in .env (never commit it)
FND_API_KEYS=change-me-long-random
FND_AUDIT_SECRET=another-long-random-secret
docker compose up -d --build
curl -s http://127.0.0.1:5000/livez
curl -s http://127.0.0.1:5000/readyz
```

The compose file starts the app and a 64 MB Redis for shared rate limits. It
mounts two volumes:

- `hf_cache` → `/home/app/.cache/huggingface` (downloaded models)
- `audit_data` → `/app/audit` (SQLite audit DB and JSON exports)

The image runs as a non-root user, drops privileges (`no-new-privileges`), uses
Gunicorn with 1 worker and 4 threads, access/error logs to stdout and a
graceful timeout of 30 seconds. The healthcheck uses `/livez` so a lazy model
does not mark the container dead.

### First request and model warm-up

Models are loaded on first use, so the first analysis is slower and needs
network access unless the model cache is already populated. For a network
restricted deployment, prefetch while online instead of warming up by hand:

```bash
# Option A: download into the shared hf_cache volume used by Compose
docker compose run --rm app python -m fnd models prefetch            # core, ~1.8 GB
docker compose run --rm app python -m fnd models prefetch --set all  # + media/clickbait
docker compose run --rm app python -m fnd models list                # verify status

# Option B: bake the models into a self-contained image
docker build --build-arg PREFETCH_MODELS=1 --build-arg PREFETCH_PRESET=core -t fnd-offline .
docker run --rm -p 5000:5000 -e FND_OFFLINE=true -e FND_ENABLE_WEB_CHECK=false fnd-offline
```

`PREFETCH_PRESET` accepts `core` (four default models: English verdict, AI-text,
English NLI, multilingual NLI), `english` (the first three) or `all` (also media,
clickbait and the permissive AI-text alternative). Offline mode keeps those cached
local NLI models available for stance scoring while Hugging Face's offline flags
block any download attempt for uncached models. On a host venv, run
`python -m fnd models prefetch` and `python -m fnd doctor` directly. Local
checkpoints configured with `FND_MULTILINGUAL_TRANSFORMER_MODEL` or
`FND_SATIRE_TRANSFORMER_MODEL` are not on the Hugging Face Hub; copy their
directories and mount or build them into the image.

Then:

1. Set `FND_OFFLINE=true` and `FND_ENABLE_WEB_CHECK=false` if the deployment must
   make no outbound calls. Offline mode also sets Hugging Face's own offline
   flags, so any uncached model fails fast rather than attempting a download.
2. Check `/readyz`; it returns `503` until a Real/Fake engine is ready. With
   `FND_ENABLE_WEB_CHECK=true` (default) the web engine is ready immediately; in
   offline mode run a warm-up analysis after start.
3. Run `python -m fnd doctor` (or `docker compose run --rm app python -m fnd doctor`)
   to verify cached models, offline readiness, disk space and the brain.

## 3. Reverse proxy example (Caddy)

```caddyfile
verify.example.org {
    encode zstd gzip
    reverse_proxy 127.0.0.1:5000
}
```

Caddy provides TLS automatically. Set `FND_TRUST_PROXY=true` in the app so
`X-Forwarded-For` / `X-Forwarded-Proto` are trusted for client identity, rate
limits and the HSTS header. If you use Nginx, forward headers with
`proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;` and
`proxy_set_header X-Forwarded-Proto $scheme;`.

Security headers are sent by the app by default:

- `Content-Security-Policy` (self-hosted scripts, styles, images; no CDN)
- `X-Content-Type-Options: nosniff`
- `X-Frame-Options: DENY`
- `Referrer-Policy: strict-origin-when-cross-origin`
- `Permissions-Policy` (camera, microphone and geolocation disabled)
- `Cross-Origin-Opener-Policy: same-origin`
- `Strict-Transport-Security` when the request is HTTPS and debug is off

Disable headers only for a specific integration with `FND_SECURITY_HEADERS=false`.

## 4. Configuration checklist

Copy `.env.example` and review at least these values:

| Variable | Production guidance |
| --- | --- |
| `FND_HOST`, `FND_PORT` | `0.0.0.0:5000` inside the container; publish only to `127.0.0.1` |
| `FND_API_KEYS` | Comma-separated strong keys for `/api/*` |
| `FND_API_KEY_QUOTAS` | Optional per-key limits, e.g. `key-one=500/day,key:1=2000/month`; unlimited by default |
| `FND_USAGE_SQLITE_PATH` | Optional SQLite file for per-key usage counters when Redis is not used |
| `FND_RATE_LIMIT_PER_MINUTE` | 30–120 per key/IP; shared with Redis |
| `FND_DEMO_MODE` | `true` only for a public research demo: banner, memory-only audits/snapshots and safe demo defaults (see §10) |
| `FND_MAX_CONCURRENT_ANALYSES` | Simultaneous analysis slots; `0` = unlimited, demo mode defaults to `2` |
| `FND_ANALYSIS_QUEUE_TIMEOUT` | Seconds a queued request waits for a slot before 503 + `Retry-After` (default `20`) |
| `FND_REDIS_URL` | `redis://redis:6379/0` with Compose, or your managed Redis |
| `FND_AUDIT_SECRET` | 32+ random bytes; changing it breaks old signatures |
| `FND_AUDIT_SQLITE_PATH` | `/app/audit/audits.db` on a persistent volume |
| `FND_AUDIT_DIR` | `/app/audit/exports` for JSON bundles |
| `FND_DATABASE_URL` | Optional PostgreSQL URL instead of SQLite for audits |
| `FND_EVIDENCE_SNAPSHOT_STORE` / `FND_EVIDENCE_SNAPSHOT_DIR` | `inline` (default) or `local`/`postgres`/`s3`; set a persistent path/bucket for external payloads |
| `FND_EVIDENCE_SNAPSHOT_REDACT` | Keep `true`; removes emails, bearer tokens and secret query params before storage |
| `FND_EVIDENCE_SNAPSHOT_RETENTION_DAYS` | Default `365`; external snapshot payloads older than this are pruned when the store opens |
| `FND_TRUST_PROXY` | `true` only behind one trusted reverse proxy |
| `FND_MAX_UPLOAD_BYTES` | Keep at or below the proxy body limit (default 2 MB) |
| `FND_MAX_MEDIA_BYTES` | Default 50 MB; check proxy and disk limits |
| `FND_SECURITY_HEADERS` | Keep `true` |
| `FND_REQUEST_LOGGING` | Keep `true`; logs contain no article text |
| `FND_OFFLINE` | `true` to block all outbound calls; see warm-up notes |
| `FND_ENABLE_WEB_CHECK` | `false` to disable live search |
| `FND_ENABLE_NLI` | Optional local NLI model; more RAM and first-use download |
| `FND_WEBHOOK_URL` / `FND_SLACK_WEBHOOK_URL` | Optional alerts sent asynchronously by a bounded worker |
| `FND_WEBHOOK_TIMEOUT` / `FND_WEBHOOK_MAX_ATTEMPTS` / `FND_WEBHOOK_RETRY_BACKOFF` | Per-attempt timeout, total attempts and exponential backoff for transient webhook failures |
| `FND_WEBHOOK_QUEUE_SIZE` | Bounded in-memory queue; overflow drops notifications with a warning |

Secrets: mount environment variables from your secret manager. Do not bake keys
into the image. The `X-API-Key` header is mapped to a non-secret key label
(`key:<index>`) for rate limits and usage counters, but avoid logging headers or
full URLs with tokens.

Third-party model terms: the app downloads models on first use. The default
Real/Fake model is MIT, but the default AI-text model has no declared license,
and the media smoke-test default `Organika/sdxl-detector` is CC BY-NC 3.0
(evaluation-only). For production, review
[MODEL_LICENSES.md](../MODEL_LICENSES.md) and prefer verified permissive options
such as `FND_AI_MODEL=fakespot-ai/roberta-base-ai-text-detection-v1` and
`FND_MEDIA_IMAGE_MODEL=umm-maybe/AI-image-detector`. The optional local audio
model `FND_MEDIA_AUDIO_MODEL=MelodyMachine/Deepfake-audio-detection-V2` is
Apache-2.0 (about 378 MB plus PyTorch/FFmpeg). License metadata can change;
re-check upstream model cards before upgrades.

## 5. Storage, backups and retention

- Audit records contain the verdict, trail, input summary and hashes. They are
  written to SQLite (`FND_AUDIT_SQLITE_PATH`) or PostgreSQL (`FND_DATABASE_URL`).
- Back up the audit DB and `/app/audit/exports` on a schedule. Test restore by
  fetching one `/api/audit/<id>` and checking `valid: true`.
- Evidence snapshots live in each audit record (`evidence_snapshots`) or, with
  `local`/`postgres`/`s3`, as separate payloads referenced by `storage_key`.
  External snapshot payloads are pruned on startup using
  `FND_EVIDENCE_SNAPSHOT_RETENTION_DAYS`; audit records themselves are not
  deleted automatically, so back up and apply a retention job to both stores.
  A snapshot proves what was retrieved at that time, not that the claim is true.
- Media files are analysed in memory and are not stored by the app. Local video
  keyframe sampling shares a 20-second total FFmpeg budget (10 seconds per
  frame) per request. Local audio decoding is bounded to the first 120 seconds
  (30 windows max) with a 20-second FFmpeg decode timeout. Reverse-image lookup
  sends only the image pHash to the configured self-hosted endpoint and is skipped
  offline. Large media files use more RAM; keep `FND_MAX_MEDIA_BYTES` within the
  container memory limit.

## 6. Sizing and scaling

- CPU-only inference is the default. The RoBERTa fake-news model and the optional
  AI-text model use several hundred MB to ~1.5 GB of RAM in total, plus room for
  request threads and media processing.
- Use **1 Gunicorn worker** per container because each worker loads its own copy
  of the models. Increase `--threads` first; scale out with replicas behind a load
  balancer.
- Use Redis for shared rate limits across replicas. Without Redis, limits are
  per process and reset on restart.
- Set sane timeouts: `FND_URL_TIMEOUT` (default 10 s), `--timeout 120` in
  Gunicorn, and a proxy timeout above that for `/predict`.
- Live web search calls an external search provider; latency and rate limits
  vary. Disable it with `FND_ENABLE_WEB_CHECK=false` for private or air-gapped
  deployments.

## 7. Observability

- `GET /livez` → process alive.
- `GET /readyz` → at least one Real/Fake engine ready (`web`, `transformer`, or
  `legacy`). Auxiliary signals (AI-text, decision, provenance) do not gate readiness.
- `GET /health` → detailed engine and platform state (503 while degraded).
- Every response has `X-Request-ID` (client-supplied values are accepted only if
  they are short and safe; otherwise a new ID is generated).
- Request logs go through the standard `fnd.app` logger. Configure your log
  collector on stdout/stderr; avoid writing logs into the container filesystem.
- Optional webhooks notify on each verdict. Point them at an endpoint you control
  and keep them off for indefinite offline deployments.

## 8. Upgrades and rollback

1. Pull the new image or commit and run the test suite:
   `python -m ruff check . && python -m pytest -q`
2. Check `/health` and run one `/api/predict` smoke test against staging.
3. Roll out one replica at a time. The API is stateless apart from Redis rate
   limit counters and the audit store; keep the audit schema compatible.
4. Model IDs and the satire model path are configuration. If you change
   `FND_TRANSFORMER_MODEL`, `FND_AI_MODEL` or `FND_SATIRE_MODEL_PATH`, warm the
   cache before sending traffic and review `benchmark/REPORT.md` / `SATIRE.md`.
5. To roll back, redeploy the previous image tag. Audit records already written
   remain readable; signatures verify only with the same `FND_AUDIT_SECRET`.

## 9. Known limitations

- Automated verdicts can be wrong, especially for satire in a new domain, local
  languages, images/video and breaking news where evidence is not indexed yet.
  The UI and API always show the method, confidence, evidence and trail.
- The live web stage depends on a keyless search provider and can be rate-limited
  or return different results on different days.
- The satire classifier is trained on English headlines plus a curated
  Indian-English set; recall on a held-out in-domain set is reported honestly in
  `benchmark/SATIRE.md` (it trades recall for precision). The current model is
  at 0.958 accuracy, 1.000 precision and 0.917 recall on the 24-item held-out
  set. More model options and training steps are in `docs/MODELS.md`.
- The app is not a substitute for professional fact-checking or legal advice.
  Keep a human review path for high-impact decisions.

## 10. Hosted research demo (Hugging Face Space)

A public, rate-limited demo can run the real local pipeline on a **free Hugging
Face Space** (Docker SDK, CPU Basic: 0 USD/month). Nothing is deployed
automatically: the maintainer creates the Space once, then the **Deploy Hugging
Face Space demo** workflow pushes each build.

### What demo mode changes (`FND_DEMO_MODE=true`)

| Guardrail | Behaviour |
| --- | --- |
| Banner | Every page, including error pages, shows "Research demo" with measured error rates, "do not paste private or sensitive text", and a link to the published results |
| Storage | Audits and evidence snapshots are memory-only; `FND_AUDIT_DIR`, SQLite/PostgreSQL audit stores and local snapshot paths are ignored |
| Rate limit | Default 10 requests/min per client IP; 429 with `Retry-After` |
| Concurrency | Default 2 simultaneous analyses; extra requests wait up to 20 s in a bounded queue, then get 503 with `Retry-After: 5` |
| Batch API | `POST /api/predict/batch` is capped at 3 items |
| Exposure | SSRF guard stays on (`FND_ALLOW_PRIVATE_URLS=false`); no API keys or secrets are sent to the browser |

Non-demo deployments are unchanged: `FND_DEMO_MODE` defaults to `false`, the
concurrency gate is off (`0`) and the rate limit default stays 60/min.
`GET /health` reports `platform.demo_mode` and `platform.analysis_gate`.

### Stage and deploy

`scripts/deploy_hf_space.py` stages a minimal Space repository: runtime files
only (`Dockerfile`, `app.py`, `requirements-container.lock`, `.dockerignore`,
`fnd/`, `templates/`, `static/`, `models/`) plus a Space README with the
required `sdk: docker`, `app_port: 5000`, MIT license front matter, honest
limits and API example, and the Dockerfile with the demo env block:

```bash
python scripts/deploy_hf_space.py --output /tmp/fnd-space
```

Owner checklist (one-time):

1. Create a public Space at <https://huggingface.co/new-space>: **Docker**,
   blank template, CPU Basic (free). Note its id, e.g.
   `rdxhemadri/fake-news-detection-demo`.
2. Create a Hugging Face **write** token at
   <https://huggingface.co/settings/tokens> and add it as the GitHub repository
   secret `HF_TOKEN` (`gh secret set HF_TOKEN`).
3. Add the repository variable `HF_SPACE_ID` with the Space id
   (`gh variable set HF_SPACE_ID --body rdxhemadri/fake-news-detection-demo`).
4. Run **Actions → Deploy Hugging Face Space demo → Run workflow** (or
   `gh workflow run deploy-hf-space.yml`). Manual alternative: push the staged
   directory as described at the top of `scripts/deploy_hf_space.py`.
5. After the Space builds, check the public URL:
   - `/` returns 200 and shows the research-demo banner;
   - one text check returns a verdict, and a second rapid request returns 429
     with `Retry-After`;
   - an oversized body returns 413;
   - `/health` reports `"demo_mode": true` and the analysis gate limit.
6. Add the public URL to `README.md`, `docs/LAUNCH.md` and the link checker
   (`scripts/check_links.py`), then close #143.

### Cost cap

- Target footprint is the **free CPU Basic** Space: 0 USD/month. Free Spaces
  sleep after inactivity, so the first request can take tens of seconds while
  the container and models start.
- Do not attach paid hardware or a paid inference endpoint to the demo. If you
  ever do, use a fixed small hardware tier and set a monthly spending limit in
  the Hugging Face billing settings. The guardrails above bound one request's
  work (10/min, 2 concurrent, 3-item batches, 2 MB text and 50 MB media caps),
  not the monthly total.

### Teardown

- Pause, make private or delete the Space in its Hugging Face settings.
- Delete the GitHub secret and variable (`gh secret delete HF_TOKEN`,
  `gh variable delete HF_SPACE_ID`). The deploy workflow is manual-only and
  exits without both.
- Remove the demo URL from `README.md`, `docs/LAUNCH.md` and the link checker.
