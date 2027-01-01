# Governance

This is a small, open project. This file says who can do what and how decisions
are made, so new contributors know how to grow into reviewers and maintainers.

## Roles

| Role | What they do | How to get it |
| --- | --- | --- |
| User | Runs the app, reports bugs, asks questions | No requirements |
| Contributor | Opens issues, shares datasets or benchmark items, sends pull requests | One merged, focused pull request or accepted data/docs contribution |
| Reviewer | Reviews pull requests in an area, labels issues, helps newcomers | A few merged pull requests in that area and helpful reviews |
| Maintainer | Merges pull requests, cuts releases, manages repository settings and security reports | Invited by an existing maintainer after sustained, reliable work |

The current maintainer is [@rdxhemadri](https://github.com/rdxhemadri). Area
ownership is listed in [`CONTRIBUTING.md`](CONTRIBUTING.md) and
[`.github/CODEOWNERS`](.github/CODEOWNERS).

## Decisions

- Small changes (docs, tests, bug fixes, datasets, new sources) use lazy
  consensus: one maintainer or reviewer approval is enough.
- Changes to a verdict stage, a model default, a safety rule or a licence need a
  maintainer review plus a test or a held-out evaluation that shows the effect.
- Never tune on `benchmark/heldout.jsonl` or the 50-item benchmark. Evaluation
  changes must say what data was used for fitting and what was held out.
- The free, keyless, local-first default stays. A paid or hosted service is
  always optional and bring-your-own-key.
- When a decision is unclear, open an issue and write the trade-off down. A
  maintainer makes the final call and says why.
- Security reports go through the private process in [`SECURITY.md`](SECURITY.md),
  not a public issue.

## Releases

- The project follows [semantic versioning](https://semver.org/).
- Maintainers update [`CHANGELOG.md`](CHANGELOG.md), bump the version in
  `pyproject.toml`, `fnd/__init__.py`, `CITATION.cff` and `extension/manifest.json`,
  push a `v*` tag, and let the Release and Docker publish workflows run.
- Each release names contributors who sent code, data, docs or reviews.

## Bus factor and continuity

The project currently has **one maintainer** (`@rdxhemadri`), so the bus factor
is 1. Everything needed to build, test and release the software is in this
repository; only external account ownership cannot be copied from git. Use this
table when a co-maintainer joins or ownership has to move:

| System | Where it lives | Handover / recovery |
| --- | --- | --- |
| Source, issues, CI, releases | GitHub repository `rdxhemadri/Fake-News-Detection-System` | A repository owner adds the co-maintainer under Settings → Collaborators and teams, then updates `CODEOWNERS`. Rulesets and branch protection are GitHub settings, not files in git. |
| PyPI package | Trusted Publishing (GitHub OIDC); no stored PyPI token | Any repository maintainer who can dispatch `publish-pypi.yml` from `main` can publish an existing GitHub Release. Adding a PyPI maintainer requires the PyPI project owner at <https://pypi.org/manage/project/fake-news-detection-system/collaboration/>. |
| Container image | GHCR via the workflow `GITHUB_TOKEN` | Rebuilt from tags; no separate registry secret. |
| Optional hosted demo | Hugging Face Space + repository secret `HF_TOKEN` and variable `HF_SPACE_ID` | Use a project-owned Hugging Face account/token when available; see [`docs/DEPLOYMENT.md`](docs/DEPLOYMENT.md#10-hosted-research-demo-hugging-face-space). Self-hosting does not depend on it. |
| Browser extension stores | Chrome Web Store, Edge Add-ons and AMO developer accounts | Not published yet. A co-maintainer needs access to the store developer accounts (or the project submits under a shared project account). The signed zips come from the GitHub Release. |
| Sponsorship | GitHub Sponsors with `.github/FUNDING.yml` | Managed by the maintainer's GitHub account; GitHub's own process applies if a payout/account changes. No project infrastructure depends on it. |
| Evaluation sets and models | Training scripts, model cards and frozen sets in this repository | Rebuild checkpoints from the scripts/cards; public datasets are downloaded from their pinned sources. The v1.0 held-out set does not exist yet. |

Mitigations already in place:

- Release steps, evaluation protocol, licensing and data preparation live in
  [`docs/RELEASING.md`](docs/RELEASING.md), [`docs/EVALUATION_GATE.md`](docs/EVALUATION_GATE.md),
  [`MODEL_LICENSES.md`](MODEL_LICENSES.md) and `training/models/` instead of
  private notes.
- PyPI uses Trusted Publishing rather than a long-lived token, and releases are
  reproducible from a git tag through the Release and Docker workflows.
- The free, local default needs no paid service, proprietary model or domain
  owned by the project, so the software keeps working if any external account
  is lost.

Still needed to reduce the bus factor below 1:

1. Recruit two or three consistent contributors as area reviewers (see
   [`docs/FLAGSHIP.md`](docs/FLAGSHIP.md#4-bringing-in-new-and-experienced-contributors)
   for the current list). Add them to `CODEOWNERS` only after they accept.
2. Invite an accepted reviewer as a second repository maintainer. Before
   calling the bus factor greater than 1, confirm they can review/merge,
   dispatch a release, and access GitHub, PyPI and (if used) the Hugging Face
   Space and browser-store accounts.
3. Add a second person to the PyPI project and to the browser-store developer
   accounts once those store listings exist.

## Recognition and growth

- Every merged contribution is credited in the release notes and
  [`CHANGELOG.md`](CHANGELOG.md) where relevant.
- Good first issues are created from [`ROADMAP.md`](ROADMAP.md) and labelled
  `good first issue` and `help wanted`.
- Contributors who want more responsibility can ask a maintainer to review a
  pull request together or to be added as a reviewer for one area.
- There is no Contributor License Agreement. Contributions are accepted under
  the MIT License in [`LICENSE`](LICENSE).

## Amending this file

Open a pull request with the change and the reason. A maintainer reviews it like
any other project change.
