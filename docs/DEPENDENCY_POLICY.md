# Dependency, supply-chain and CI policy

This document records how dependencies are pinned, scanned and updated, and
what the release artifacts contain. It backs the release-grade CI work in
issue #121 and the security posture in [`SECURITY.md`](../SECURITY.md).

## Locked runtime dependencies

`requirements.lock` is the hash-pinned transitive lock of `requirements.txt`,
generated with `pip-compile` from pip-tools:

```bash
pip install pip-tools
pip-compile --generate-hashes --strip-extras --output-file=requirements.lock requirements.txt
```

Python 3.10 is no longer supported: it reached end of life in October 2026 and
current releases of core transitive dependencies (Pillow 13, soupsieve 4,
filelock 4.2+, cssselect 1.6) require Python 3.11+. The project minimum is now
Python 3.11 (the lock's soupsieve requires 3.11.5+, and CI uses the latest 3.11
patch release). Old locked versions for 3.10 carried multiple unpatched Pillow
and soupsieve CVEs, so keeping 3.10 would have meant shipping known-vulnerable
pins.

CI installs core runtime dependencies with
`pip install --require-hashes -r requirements.lock`, then installs every build,
test and audit tool from the hash-pinned `requirements-tools.lock` (compiled
from `requirements-tools.txt` with `pip-compile --generate-hashes --strip-extras`
and constrained to the runtime lock versions). Workflows never run an
unhashed `pip install` and never upgrade pip in place.

The Docker image installs one hash-pinned lock,
`requirements-container.lock`, compiled from `requirements-container.txt`
(`requirements-ml.txt` plus `redis==8.2.1`) with `uv pip compile`, constrained
to `requirements.lock` and the PyTorch CPU wheel index so the CPU image installs
`torch==2.16.0+cpu` instead of pulling the CUDA/NVIDIA wheels:

```bash
uv pip compile --generate-hashes --strip-extras --constraint requirements.lock \
  --extra-index-url https://download.pytorch.org/whl/cpu --index-strategy unsafe-best-match \
  --output-file requirements-container.lock requirements-container.txt
```

`pip-compile` still maintains `requirements.lock` and
`requirements-tools.lock`; `uv` is only needed to regenerate the container lock
against the CPU index. The `Dockerfile` passes the same CPU index to
`pip install --require-hashes` explicitly because pip ignores the uv header
comment. `requirements-ml.txt` stays a range file for local installs because
Torch wheels vary by platform and accelerator; the container lock is the
reproducible build path.

Regenerate the relevant lock after changing its input and review the diff like
code. Do not hand-edit a lock.

Range files (`requirements*.txt` without pins and `pyproject.toml` extras)
declare the minimum versions that CI tests and that carry no known advisories
for that lower bound. Dependency scanners such as OSV-Scanner and OpenSSF
Scorecard evaluate a `>=` range at its lower bound, so stale bounds report
vulnerabilities the hash-pinned lock already fixes. Move a lower bound together
with the lock that resolves it, and keep the `pyproject.toml` extras aligned.

The Docker base image and the Compose Redis image are pinned by tag **and**
digest (`python:3.12-slim@sha256:...`, `redis:7-alpine@sha256:...`). Update the
digest deliberately when Dependabot or a maintainer opens a base-image update.

## CI matrix and coverage floor

- **Full tests:** Python 3.11 and 3.12 on the locked core requirements.
- **Smoke tests:** Python 3.13 and 3.14 (CLI + core route/config/batch/security tests).
- **Cross-platform smoke:** Windows and macOS on Python 3.12 install
  `requirements-dev.txt` and the package without using the Linux hash lock,
  then run the CLI, an import smoke check and a stable test subset (routes,
  batch, config, text utils, CLI and media paths).
- **Coverage floor:** `[tool.coverage.report] fail_under = 75` in
  `pyproject.toml`. The current baseline is about 76%. Raise the floor as tests
  are added to the weak spots (`provenance.py`, `transformer.py`,
  `decision.py`, `cache.py`, `scraper.py`, `audit.py`); never lower it to merge
  a change. Prefer focused tests for the security, decision and provenance
  modules.
- **Packaging:** `package-smoke` builds the sdist and wheel with `python -m
  build`, checks with `twine check`, installs the lock into a clean virtual
  environment, installs the wheel with `--no-deps`, then runs `fnd version` and
  a Flask `test_client` smoke through `/livez`, `/`, and `POST /api/predict`
  with saved evidence snapshots.
- **Docker:** CI builds the image and runs `docker compose up -d --build
  --wait` with Redis, checks `/livez` and `/readyz`, then tears the stack down.
- **Extension:** `scripts/check_extension.py` and `extension/popup_helpers.test.js`
  run on Python 3.12.

## Security scanning and Dependabot policy

Workflows:

- **CI** (`.github/workflows/ci.yml`): lint, coverage/tests, Python 3.13/3.14
  smoke, wheel/clean-venv smoke, Docker Compose smoke.
- **Dependency audit** (`.github/workflows/security.yml`): `pip-audit` against
  `requirements.lock` on pushes, PRs and weekly.
- **OpenSSF Scorecard** (`.github/workflows/scorecard.yml`): weekly/push/branch
  protection analysis, published to code scanning. Keep CodeQL default setup
  enabled as well: it analyzes Python, JavaScript/TypeScript and Actions on
  pushes and pull requests.
- **Action pinning:** every `uses:` entry in `.github/workflows/*.yml` is pinned
  to a full commit SHA with a version comment (enforced by
  `tests/test_release_ci.py`). Dependabot groups GitHub Actions updates so the
  pins stay current.
- **Dependabot** (`.github/dependabot.yml`): grouped weekly Python and GitHub
  Actions updates, monthly Docker updates. Dependency PRs need green CI and a
  review of the changelog/security notes; security updates are prioritized and
  merged ahead of routine bumps. A failing audit blocks release, not routine
  development: open a PR or pin a fixed version rather than ignoring a new
  advisory.

**Known exception:** `pip-audit` reports **CVE-2026-137940** for Pillow 13.0.0
(pulled in by `newspaper3k`). There is no fixed version available at the time of
writing, so the workflow passes `--ignore-vuln CVE-2026-137940`. Remove that
ignore as soon as a fixed Pillow is published and update `requirements.lock`.
Media decoding already enforces image dimension/pixel limits and the app does
not accept Pillow-processed uploads from untrusted internet clients without the
existing upload/size guards; keep the service patched and isolated.

## Release artifacts and SBOM

`.github/workflows/release.yml` builds the sdist and wheel, generates a
CycloneDX SBOM (`sbom.cdx.json`) with Syft/anchore-sbom-action, attests build
provenance for `dist/*`, signs the sdist and wheel with Sigstore keyless
signing (`.sigstore.json` bundles), and attaches the dist files, signature
bundles and SBOM to the GitHub Release. Release notes are generated from the
tag. The PyPI publish workflow builds from the same tag through Trusted
Publishing; it is still started manually so an unconfigured publisher cannot
fail a tag push. The GHCR publish workflow attaches BuildKit SBOM and
max-mode provenance attestations to the image.

All workflows declare read-only permissions at the top level and grant write
scopes per job only where required.

## Review checklist for dependency PRs

1. CI (all matrix jobs), Dependency audit, Scorecard and CodeQL are green.
2. Read the upstream changelog for breaking changes and security fixes; check
   whether a lock regeneration is included when `requirements.txt` changed.
3. For Docker base/Redis updates, confirm the pinned digest resolves to the
   intended tag and rebuild locally if possible.
4. Security advisories are merged promptly; routine version bumps can be batched
   through Dependabot groups and merged after release verification.
