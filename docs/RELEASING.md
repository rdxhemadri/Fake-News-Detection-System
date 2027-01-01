# Release checklist

Dependency pinning, scanning, the coverage floor and release signing are defined
in [`DEPENDENCY_POLICY.md`](DEPENDENCY_POLICY.md). Releases align four published
artifacts on one commit and one version:

- the Git tag and GitHub Release (`vX.Y.Z`), including deterministic Chromium and
  Firefox extension zips,
- the PyPI package `fake-news-detection-system`,
- the GHCR image `ghcr.io/rdxhemadri/fake-news-detection-system`,
- the metadata and package versions in the repository.

## Before tagging

1. Confirm `main` is green (CI, CodeQL, all required checks).
2. Update the version in every file that carries it:
   - `pyproject.toml`
   - `fnd/__init__.py`
   - `CITATION.cff` (also update `date-released`)
   - `extension/manifest.json`
   - `docs/openapi.yaml`
3. Update `CHANGELOG.md`: move `Unreleased` entries under the new version heading, add the date, and credit contributors.
4. Run the checks locally:

   ```bash
   ruff check .
   pytest --cov=fnd --cov-report=term-missing
   python -m build
   twine check dist/*
   ```

5. Install the built wheel in a clean virtual environment and smoke-test it:

   ```bash
   python -m venv /tmp/fnd-release-venv
   /tmp/fnd-release-venv/bin/pip install dist/fake_news_detection_system-*.whl
   /tmp/fnd-release-venv/bin/fnd version
   /tmp/fnd-release-venv/bin/python -c "from fnd.resources import resource_root; assert (resource_root() / 'templates' / 'index.html').is_file()"
   /tmp/fnd-release-venv/bin/fnd serve --host 127.0.0.1 --port 5000 &
   curl -fsS http://127.0.0.1:5000/livez
   curl -fsS http://127.0.0.1:5000/readyz
   ```

   Also make one real `POST /api/predict` request and check the audit export.

6. Check `git diff vPREV..HEAD` and the release PR for anything that should not ship.

## Publish

1. Create and push the tag from the release commit:

   ```bash
   git tag -a vX.Y.Z -m "vX.Y.Z"
   git push origin vX.Y.Z
   ```

2. The **Release** workflow builds the sdist/wheel, verifies `extension/manifest.json` matches the release tag and builds the Chromium/Firefox extension zips (`scripts/build_extension.py --out dist`), generates a CycloneDX SBOM, attests build provenance, signs the Python and extension artifacts with Sigstore keyless signing and creates the GitHub Release with the artifacts, `.sigstore.json` bundles and `sbom.cdx.json` attached. If it was run manually, use the same tag as the version commit.
3. After the **Release** workflow creates the GitHub Release for a `v*` tag, its final step queues **Publish to PyPI** (`publish-pypi.yml`) with `workflow_dispatch`. That workflow downloads the exact wheel and sdist attached to the GitHub Release (it does not rebuild them), checks that their version matches the tag and `twine check`, publishes with Trusted Publishing, and verifies that the SHA-256 digests on PyPI match the downloaded release artifacts. To retry or publish an existing GitHub Release manually, run **Actions → Publish to PyPI → Run workflow** with the same `vX.Y.Z` tag. Trusted Publishing is configured, so no secret is needed; use the local `twine` fallback only if the workflow is unavailable (see below).
4. Confirm the GHCR image tag `vX.Y.Z` and `latest` point at the same commit; the Docker publish workflow runs on tag pushes, checks the tag against `pyproject.toml` before building, and attaches SBOM and provenance attestations.
5. Verify links:
   - <https://rdxhemadri.github.io/Fake-News-Detection-System/> returns 200;
   - the PyPI project page shows Homepage, Repository, Issues and Changelog links;
   - the GitHub Release, tag and GHCR package tags agree on the version;
   - the release assets include `fake-news-detection-chromium-X.Y.Z.zip` and
     `fake-news-detection-firefox-X.Y.Z.zip`, each with a `.sigstore.json`
     bundle. These are the files to upload to the Chrome Web Store, Edge
     Add-ons and AMO; store publication still needs the maintainer's store
     accounts.

## PyPI publishing

### Configured: Trusted Publishing (recommended)

The publisher was configured on PyPI and used to publish `0.3.0` on 2026-12-31.

The GitHub side is already prepared:

- the `pypi` GitHub Actions environment exists in the repository;
- `.github/workflows/release.yml` queues `.github/workflows/publish-pypi.yml`
  with `workflow_dispatch` after it creates the GitHub Release (using
  `actions: write` on the release job). Keeping Publish to PyPI on
  `workflow_dispatch` means a privileged OIDC workflow never checks out a ref
  from an untrusted `workflow_run` event. The workflow can also be dispatched
  manually with a tag. It requests `id-token: write` and `attestations: write`,
  uses `persist-credentials: false`, validates the tag format, checks out the
  tag and checks it against `pyproject.toml`, downloads the wheel and sdist
  attached to that GitHub Release instead of rebuilding, verifies their
  versions, runs `twine check`, publishes with
  `pypa/gh-action-pypi-publish@release/v1` using OIDC, then compares the PyPI
  SHA-256 digests with the downloaded release files. No PyPI token or
  repository secret is used.

The PyPI side has this publisher (`rdxhemadri` / `Fake-News-Detection-System` /
workflow `publish-pypi.yml` / environment `pypi`). For each future release,
pushing the `vX.Y.Z` tag runs Release, which creates the GitHub Release and then
queues Publish to PyPI for the same tag. If the automatic queue step is skipped
or fails, run **Actions → Publish to PyPI → Run workflow** with the new
`vX.Y.Z` tag after the GitHub Release has its wheel and sdist. The job must be
started from the workflow's default branch; it checks out the requested tag
itself and rejects a malformed tag, a tag that does not match `pyproject.toml`,
or a release with no GitHub Release artifacts.

If the publisher ever needs to be recreated, only the owner of the PyPI project
can change it on <https://pypi.org/manage/project/fake-news-detection-system/settings/publishing/>
(it cannot be configured from GitHub or through an API token in this repository):

1. Sign in to <https://pypi.org/manage/account/> and make sure 2FA is enabled.
2. Open the project's **Settings → Publishing** page.
3. Under **Add a new publisher**, choose **GitHub** and enter owner
   `rdxhemadri`, repository `Fake-News-Detection-System`, workflow
   `publish-pypi.yml` and environment `pypi`.
4. Save. No GitHub settings or secrets need to change.

### Manual upload fallback

Use this only if Trusted Publishing is unavailable. Publish from a clean checkout of the tag:

```bash
git clean -fdx
python -m build
twine check dist/*
twine upload dist/*
```

Use a PyPI API token scoped to the `fake-news-detection-system` project, stored in a password manager and never committed. Upload only the `dist/` files from the release commit, then verify the version and project URLs on PyPI.

## After publishing

- Announce the release with the changelog and contributor credits.
- Watch the issue tracker and discussions for packaging problems for a few days.
- If a bad artifact was published, yank it on PyPI and publish a patch release; do not reuse a version number.
