# Contributing

Thanks for helping. This guide keeps changes easy to review. For roles,
decisions and how to become a reviewer, read [GOVERNANCE.md](GOVERNANCE.md). For
the comparison with flagship projects and the growth plan, read
[docs/FLAGSHIP.md](docs/FLAGSHIP.md).

## Set up a dev environment

Zero setup: click **Open in GitHub Codespaces** in the README. The dev container installs the test dependencies and forwards port 5000.

Or set up locally:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt
make run    # or: python app.py
make check  # lint and tests together
```

Or run `./scripts/quickstart.sh --no-run` to create `.venv`, install the web
dependencies and create `.env` in one step.

`make hooks` installs an optional pre-commit hook that runs `ruff` before each commit.

You do not need PyTorch to work on the web layer, the pipeline or the tests: they use test doubles. Install `requirements-ml.txt` only when you change the model code.

## Before you open a pull request

1. Run `pytest`. All tests must pass.
2. Run `ruff check .`. Fix the warnings you introduced.
3. Describe what you changed and how you checked it.
4. Keep one pull request focused on one problem.

## Where to start

- Say hello in [Introduce yourself](https://github.com/rdxhemadri/Fake-News-Detection-System/discussions/182), ask setup or design questions in [Q&A](https://github.com/rdxhemadri/Fake-News-Detection-System/discussions/184) or the pinned [community hub](https://github.com/rdxhemadri/Fake-News-Detection-System/discussions/57), and read the [community map](docs/COMMUNITY.md) and [7 ways to contribute](https://gist.github.com/rdxhemadri/24030014a1eb2ba7f86c47f15719f42f) guide.
- Pick an idea from [ROADMAP.md](ROADMAP.md#good-first-issues-small-scoped-no-gpu-needed) or the [contributor hub #77](https://github.com/rdxhemadri/Fake-News-Detection-System/discussions/77). Most of them need no GPU and no API key.
- Help shape priorities: vote in the [v0.4 newsroom beta thread](https://github.com/rdxhemadri/Fake-News-Detection-System/discussions/183), propose a design in [Ideas](https://github.com/rdxhemadri/Fake-News-Detection-System/discussions/new?category=ideas), or share a real result or failure in [Show and tell](https://github.com/rdxhemadri/Fake-News-Detection-System/discussions/185).
- Data and benchmark PRs are welcome: add labelled items to `benchmark/dataset.jsonl` with a source URL, a license note and the expected label, or post one row in the monthly benchmark issue ([#179](https://github.com/rdxhemadri/Fake-News-Detection-System/issues/179)).
- For a first PR, read [docs/COMMUNITY.md](docs/COMMUNITY.md#ways-to-contribute) and the [7 ways guide](https://gist.github.com/rdxhemadri/24030014a1eb2ba7f86c47f15719f42f): one logical change, a test with fakes, and never tune on benchmark or held-out data.
- Docs fixes, translations and new free fact-check sources are valuable too.
- Pull requests get area labels automatically (`.github/labeler.yml`).
- Good first issues are created from `ROADMAP.md`; maintainers run
  `bash scripts/create_good_first_issues.sh` and label them `good first issue`
  and `help wanted`. Area labels are `pipeline`, `brain`, `media`, `web`,
  `benchmark`, `tests`, `ci` and `documentation`.
- You can also help without code: add labelled rows, fact-checker domains,
  translations, screenshots, error examples or newsroom case studies.

## Ownership map

| Area | Folder | First file to read |
| --- | --- | --- |
| Pipeline and decision | `fnd/detector.py`, `fnd/web_check.py`, `fnd/decision.py` | `docs/PLATFORM.md` |
| Model brain | `fnd/brain/`, `fnd/agent.py` | `docs/BRAIN.md` |
| Provenance, domain and media | `fnd/provenance.py`, `fnd/media.py`, `fnd/reputation.py` | `docs/PLATFORM.md` |
| API and UI | `fnd/app.py`, `templates/`, `static/` | `README.md` |
| Training and datasets | `training/` | `training/README.md` |
| Tests and benchmark | `tests/`, `benchmark/` | this guide |
| Free models and compute | docs only | `docs/FREE_MODELS.md` |

## Code rules

- Python 3.11 or newer. Add type hints on public functions.
- No heavy import at module level. `torch`, `transformers`, `nltk`, `ddgs` and `newspaper` load inside the function that uses them, so the app starts without them.
- A pipeline stage must never raise. Log it, record it in the trail, and let the next stage run.
- Do not invent a confidence number. Report the number the model gives you.
- New behaviour needs a test. Tests must not touch the network, load a model or need an API key. Use injected fakes, like `tests/test_brain.py` and `tests/test_new_features.py`.
- Never tune on the held-out benchmark set. Keep evaluation data separate from training data.
- Keep the free, keyless default: a paid or hosted service is always optional and BYOK.

## Review principles

- Prefer interfaces over special cases: a new detector, provider or source should use an existing contract.
- One logical change per pull request.
- Do not change a verdict stage or a prompt rule without a test that shows the new behaviour.
- Report what you checked, and what you could not check (for example a live model call).

## Adding a trusted source or a fact-checker

Edit `DEFAULT_TRUSTED_SOURCES` or `DEFAULT_FACT_CHECKERS` in `fnd/config.py`, or set `FND_TRUSTED_SOURCES` / `FND_FACT_CHECKERS` at runtime. Only add outlets with a public corrections policy.

## Recognition and growth

- Every merged contribution is credited in the release notes and changelog.
- First-time issue and pull-request authors receive one thank-you comment. The
  comment includes an optional star invitation only when that author has not
  starred the repository. It is sent once per contributor, never on later
  issues or pull requests and never repeated on the same item.
- After a few focused pull requests in one area you can ask to become a reviewer
  for that area. Maintainers are invited after sustained, reliable work; see
  [GOVERNANCE.md](GOVERNANCE.md).
- There is no Contributor License Agreement. Contributions are under the MIT
  License.
- Want to support the project without writing code? Star it, share a real use
  case, or read [docs/SPONSORSHIP.md](docs/SPONSORSHIP.md) for the optional
  funding channels and their current status.

## Reporting a bug or asking a question

Use the bug report or question form. Include the input, the expected result, the actual result and the log lines around the error. Remove private text from logs first. [SUPPORT.md](SUPPORT.md) lists the other help paths.

## Releases

Maintainers publish a release by pushing a `v*` tag or by running the **Release**
workflow with a tag such as `v0.3.0`. Update `CHANGELOG.md`, the version in
`pyproject.toml`, `fnd/__init__.py`, `CITATION.cff` and `extension/manifest.json`, then
follow [GOVERNANCE.md](GOVERNANCE.md#releases). `.github/workflows/release.yml` creates the GitHub Release with generated notes. `.github/workflows/docker-publish.yml` publishes the Docker image for the same tag.

## Commit messages

Short subject in the imperative, then the reason:

```
Add SSRF guard to the scraper

A public deployment could fetch localhost URLs and cloud metadata endpoints.
The guard resolves the host and rejects private, loopback and link-local IPs.
```
