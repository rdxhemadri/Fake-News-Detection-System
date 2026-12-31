# Flagship readiness: gap review, discovery and contributor growth

Review date: **2026-12-21**. Scope: the whole repository at version `0.2.0`;
status updated **2026-12-31** after the `0.3.0` PyPI release and CI hardening.
This review compares the project with flagship open-source projects and
records what we have, what we shipped in this pass, and what is still missing.

Projects used for comparison:

- **Omarchy** (desktop setup): short README that links to a manual, one obvious
  install path, releases with clear notes.
- **Hermes Agent** (agent harness): first-screen install command, hosted docs,
  provider-agnostic runtime, tools, sessions, prompt tiers, welcome workflow.
- **Open-weight model releases** (Qwen, DeepSeek, Llama, SGLang/vLLM docs):
  copy-paste quick start, hardware/memory table, model cards, held-out
  evaluation, licence clarity, Docker one-liner.
- **Linux kernel and mature OSS projects**: `CONTRIBUTING`, `CODEOWNERS`,
  governance, maintainer roles, labels, security policy, release cadence.
- **Agent harness projects** (OpenHands, Goose): ownership map, small scoped
  issues, one logical change per PR, skills/playbooks, MCP.

## 1. Gap table

| Pattern | Flagship example | In this repo before | Gap | Done in this pass | Still next |
| --- | --- | --- | --- | --- | --- |
| First-screen install | Hermes, Qwen | venv + pip + `python app.py` | No single command | `scripts/quickstart.sh` (venv, deps, `.env`, start) | Signed installer if ever needed |
| Terminal use | Hermes CLI, `vllm serve` | Brain CLI only | No check/media CLI | `python -m fnd check\|media\|version` | Batch JSONL mode (good first issue) |
| Config just works | Most projects | `.env.example` says copy to `.env` | App never read `.env` | `load_dotenv()` in `fnd/config.py`; real env vars win; `FND_DISABLE_DOTENV` | — |
| AI media out of the box | Model repos | Hashes/metadata/C2PA only | No bundled ML score; Pillow missing from ML deps; video unsupported locally | Pillow in `requirements-ml.txt`; image model + video keyframe scoring with FFmpeg; Docker ships FFmpeg | Audio detector wrapper and a published model card |
| Demo | Omarchy, model cards | Browser heuristic demo, Colab, GIF | No hosted full-pipeline demo | — | Public full demo with free hosting |
| README shape | Omarchy | Long README with deep docs linked | Good; keep target commands on first screen | Quick start, CLI, topics, contributor links | Translations and case studies |
| Discovery (GitHub search) | Topics pages | — | Weak/outdated topics and description | 20 focused topics + better About text in `scripts/set_github_about.py`; keywords in `pyproject.toml` and `CITATION.cff`; Discussions enabled by script | Run the script once after push; ask for topic adds |
| Contributor ladder | Kernel, Hermes | `CONTRIBUTING`, roadmap, labeler, welcome bot | No governance or roles | `GOVERNANCE.md`, `.github/CODEOWNERS` | Add 2-3 reviewers over time |
| Good first issues | Hermes, Goose | Table in `ROADMAP.md` | Not opened as GitHub issues | `scripts/create_good_first_issues.sh` with 8 ready issues | Maintainer runs it and pins issues |
| Security and trust | Linux, OSSF | `SECURITY.md`, private advisories | One stale line said "no authentication" | Fixed to match API keys; `.env` guidance | OpenSSF Scorecard workflow if wanted |
| Releases and Docker | Qwen, SGLang | Release + GHCR workflows on `v*` tags | Manual changelog bumps | Makefile fact-check target; changelog updated | Tag a `v0.3.0` release after this pass |
| Evaluations and model cards | Model cards | Benchmark, satire held-out, `docs/MODELS.md` | No model-card folder yet | — | `training/models/TEMPLATE.md` and cards (good first issue) |
| Agent harness features | Hermes | Providers, tools, fallback, sessions, prompt tiers | Skills, MCP client, per-claim subagents, batch API | — | Follow the roadmap order |

**Honest note:** repository topics and a clear README improve discovery inside
GitHub search. GitHub does not document a ranking boost and no file or script
can guarantee stars. Usefulness, fresh releases, real benchmarks and helpful
maintainers bring users back.

## 2. What "usable out of the box" means now

```bash
git clone https://github.com/rdxhemadri/Fake-News-Detection-System.git
cd Fake-News-Detection-System
./scripts/quickstart.sh --ml
```

- Creates `.venv`, installs the web app and local language models, copies
  `.env.example` to `.env`, starts the server on `127.0.0.1:5000`.
- `.env` is now read automatically by `python app.py` and `python -m fnd`.
  Real environment variables win, so Docker, Compose and CI are unchanged.
- Terminal checks need no browser:

```bash
python -m fnd check "The central bank left interest rates unchanged on Thursday."
python -m fnd check --url https://example.com/news/story --json
python -m fnd media photo.jpg --json
```

- **AI-generated image and video check:** install `requirements-ml.txt` and
  set `FND_MEDIA_IMAGE_MODEL=Organika/sdxl-detector` (or the permissive
  `umm-maybe/AI-image-detector`). Images are scored directly. Videos sample up
  to six lossless PNG keyframes with FFmpeg and report the peak score plus
  flagged `timestamps`. Lossless frames matter: with JPEG frames the same real
  photo scored 86.8% AI, while PNG frames scored 21.6% (Human). Without FFmpeg
  the deterministic checks still run and the report says why.
- **Verified locally:** a real photo and an AI-generated image scored 0.1% and
  100.0% AI; videos made from them scored 22.0% (Human) and 100.0% with 6
  frames. This is a smoke test, not an accuracy claim.
- **Docker:** the image now includes FFmpeg, the Redis client and Pillow, so
  Compose and the GHCR image support the same media path.
- **Free, keyed and local defaults stay the same.** No key is required.

## 3. GitHub discovery: About text and topics

GitHub repository search matches **name, description and topics** by default.
README text is only searched with `in:readme`. Put the same intent words in the
About line, README and topics.

Topics set by the script (max 20, lowercase, hyphenated):

```text
fake-news-detection, misinformation, disinformation, fact-checking,
deepfake-detection, ai-generated-text-detection, ai-generated-images,
image-forensics, media-forensics, synthetic-media-detection, aigc-detection,
audio-deepfake-detection, content-provenance, c2pa, osint, python, flask,
huggingface, machine-learning, docker
```

Apply them with the script (also enables Pages and Discussions):

```bash
python scripts/set_github_about.py
# Needs GITHUB_USERNAME and a GITHUB_TOKEN with repo scope, or use the prompts.
```

**Applied on 2026-12-21:** the description, homepage, 20 topics and Discussions
are live on `rdxhemadri/Fake-News-Detection-System`. Topics need the dedicated
`PUT /repos/{repo}/topics` endpoint. The script now does this because a plain
repository PATCH returned success but left the topic list empty.

Or with the GitHub CLI:

```bash
gh repo edit rdxhemadri/Fake-News-Detection-System \
  --description "Open-source fake news and AI-media detector: claim-level fact-checking, satire, clickbait and AI-text signals, image/video/audio provenance checks, audit trail, API, CLI and Docker." \
  --add-topic fake-news-detection --add-topic misinformation \
  --add-topic disinformation --add-topic fact-checking \
  --add-topic deepfake-detection --add-topic ai-generated-text-detection \
  --add-topic ai-generated-images --add-topic image-forensics \
  --add-topic media-forensics --add-topic synthetic-media-detection \
  --add-topic aigc-detection --add-topic audio-deepfake-detection \
  --add-topic content-provenance --add-topic c2pa --add-topic osint \
  --add-topic python --add-topic flask --add-topic huggingface \
  --add-topic machine-learning --add-topic docker
```

## 4. Bringing in new and experienced contributors

In the repo now:

- [`GOVERNANCE.md`](../GOVERNANCE.md): roles, decisions, releases, recognition
  and how to become a reviewer or maintainer.
- [`.github/CODEOWNERS`](../.github/CODEOWNERS): review requests route to the
  owner for each area.
- Area labels on pull requests (`.github/labeler.yml`), a welcome bot for first
  issues and PRs, issue forms, `SUPPORT.md`, `SECURITY.md`, `CITATION.cff`,
  Codespaces dev container and `make check`.
- `ROADMAP.md` with an ownership map and a scoped good-first-issue table.
- `scripts/create_good_first_issues.sh` (wrapper for
  `scripts/create_good_first_issues.py`): creates 8 good-first issues with
  labels, bodies and file pointers through the GitHub API, needs no `gh`, skips
  existing titles and supports `--dry-run`.
- `docs/LAUNCH.md`: launch and growth kit with ready-to-paste posts, channels,
  rules and cadence. `docs/assets/social-preview.png` is the 1280×640 GitHub
  social preview image.
- Installable package (`pip install .`): adds the `fnd` command (`fnd serve`,
  `fnd check`, `fnd media`) and ships `fnd.brain`, templates, static files and
  the satire model in the wheel. **Latest GitHub Release:** `v0.3.0` with signed
  sdist/wheel, Sigstore bundles and a CycloneDX SBOM. **PyPI:** `0.3.0` is live
  (published 2026-12-31 through `publish-pypi.yml` using Trusted Publishing) and
  its metadata includes Homepage, Repository, Issues and Changelog links (#116).
  README has the PyPI badge, base/`[ml]` install commands and a "Help wanted:
  test with real models" section pointing to issue #76 and Discussion #77.
- Supply chain and security: all GitHub Actions are pinned to commit SHAs,
  default workflow tokens are read-only with per-job writes, CI/release/Docker
  installs use hash-locked requirement files (`requirements.lock`,
  `requirements-tools.lock`, `requirements-container.lock`), GHCR images carry
  an SBOM and build provenance, and the open CodeQL alerts were resolved
  (#148, #150). CodeQL uses the repository's default setup.

Maintainer checklist:

1. ~~Run the good-first-issue script.~~ **Done 2026-12-21:** issues #4–#11 were
   opened with `good first issue` and `help wanted`. Most are now closed; #141
   was completed by a community PR (#149). The current queue is #4, #139, #140,
   #142 and #151–#154. Pin the best three issues or add them to a GitHub
   Project.
2. ~~Run the topics/About script.~~ **Done 2026-12-21:** About, 20 topics, Pages
   and Discussions are live.
3. ~~Upload `docs/assets/social-preview.png`.~~ **Verified 2026-12-31:** the
   repository serves a custom Open Graph image.
4. ~~Publish the package to PyPI.~~ **Done:** `0.2.0` was uploaded manually on
   2026-12-21; the PyPI Trusted Publisher (`rdxhemadri` /
   `Fake-News-Detection-System` / `publish-pypi.yml` / environment `pypi`) is
   configured and `0.3.0` was published through the **Publish to PyPI** workflow
   on 2026-12-31 with project URLs in the metadata (#116). See
   `docs/RELEASING.md` for future releases.
5. ~~Tag a release.~~ **Done 2026-12-31:** `v0.3.0` is tagged, the GHCR image
   has a `v0.3.0` tag, and the GitHub Release now carries the signed
   sdist/wheel, `.sigstore.json` bundles, build attestation and SBOM (rebuilt
   from the tag through the fixed manual dispatch in #137).
6. Follow `docs/LAUNCH.md` for the day-one posts, then open a monthly
   "benchmark run" issue where contributors post one new result or one labelled
   row. Credit them in the release notes. **Not done yet.**
7. Ask 5 fact-checkers or researchers for one labelled row or one failure case
   each; add short write-ups under `docs/case-studies/`. **Not done yet.**
8. Label a second and third reviewer from regular contributors (see
   `GOVERNANCE.md`). **Not done yet** — CODEOWNERS still lists only the
   maintainer. Invite the most consistent contributors (`CraftCamp1`, `sws168`,
   `Siddardha-CH`, `AbuSufian777`) after a short private message.

Good places for experienced contributors:

- NLI stance default and multilingual routing (#40).
- Calibration (ECE/Brier) and the v1.0 held-out evaluation set (#39, #138).
- Audio detector wrapper (`pellav2` / AASIST) behind the media contract (#37).
- MCP client, skills/playbooks and per-claim subagents in the brain.
- Durable webhook retries (#31), per-key usage quotas (#144) and a full hosted
  demo (#143).

## 5. Priority gaps still open

### P0 — do next

- [x] Run the topics/About script and the good-first-issue script once.
- [x] Open 8 good-first issues (#4–#11) with labels and file pointers.
- [x] Publish `fake-news-detection-system` 0.2.0 to PyPI (2026-12-21).
- [x] Open deep-review issues #62–#75 and the call for real-model testers (#76);
  create start-here Discussion #77 (pin it in the UI).
- [x] Upload `docs/assets/social-preview.png` (verified custom Open Graph image, 2026-12-31).
- [x] Tag and publish a fresh release with the GHCR image (`v0.3.0`, 2026-12-31).
- [x] Publish `0.3.0` to PyPI through Trusted Publishing (2026-12-31, #116) and resolve the open CodeQL alerts (#150).
- [x] Pin CI actions and lock tool/container installs with SBOM and provenance attestations (#148).
- [ ] Hosted full-pipeline demo on free infrastructure (#143).
- [ ] Build and freeze the independent 500+ item v1.0 held-out set (#138) and publish calibration (ECE/Brier) on it (#39); gate and protocol in `docs/EVALUATION_GATE.md`.
- [x] Evidence snapshots (URL, time, SHA-256) in audit bundles (#129).

### P1 — newsroom features

- [ ] Audio deepfake detector wrapper (#37) and keyframe model card.
- [x] Batch API (`POST /api/predict/batch`, #126).
- [ ] Durable webhook retry queue (#31).
- [ ] Multilingual UI strings and language routing (#40).
- [ ] Chrome/Edge/Firefox extension listings.

### P2 — ecosystem and scale

- [ ] Model cards and reproducible notebooks for every fine-tuned checkpoint.
- [ ] Leaderboard / community benchmark runs and case studies.
- [ ] Usage dashboard and per-key quotas (#144).
- [x] OpenSSF Scorecard and signed releases (#132, attached to `v0.3.0`).

## 6. Related documents

- [`LAUNCH.md`](LAUNCH.md): launch checklist, ready-to-paste posts, communities and cadence.
- [`REVIEW.md`](REVIEW.md): technical gaps and newsroom readiness review.
- [`MODELS.md`](MODELS.md): default, free upgrade and ideal models, pairings and
  training phases.
- [`../ROADMAP.md`](../ROADMAP.md): public plan and good first issues.
- [`../GOVERNANCE.md`](../GOVERNANCE.md): roles, decisions and releases.
- [`../CONTRIBUTING.md`](../CONTRIBUTING.md): setup, rules and where to start.
