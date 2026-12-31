# Release checklist

Dependency pinning, scanning, the coverage floor and release signing are defined
in [`DEPENDENCY_POLICY.md`](DEPENDENCY_POLICY.md). Releases align four published
artifacts on one commit and one version:

- the Git tag and GitHub Release (`vX.Y.Z`),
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

2. The **Release** workflow builds the sdist/wheel, generates a CycloneDX SBOM, attests build provenance, signs the artifacts with Sigstore keyless signing and creates the GitHub Release with the artifacts, `.sigstore.json` bundles and `sbom.cdx.json` attached. If it was run manually, use the same tag as the version commit.
3. Publish the PyPI artifacts from the same commit: run the **Publish to PyPI** workflow (`publish-pypi.yml`) with the release tag. Trusted Publishing is configured, so no secret is needed; use the local `twine` fallback only if the workflow is unavailable (see below). The workflow is manual so an unconfigured publisher cannot fail a tag push.
4. Confirm the GHCR image tag `vX.Y.Z` and `latest` point at the same commit; the Docker publish workflow runs on tag pushes.
5. Verify links:
   - <https://rdxhemadri.github.io/Fake-News-Detection-System/> returns 200;
   - the PyPI project page shows Homepage, Repository, Issues and Changelog links;
   - the GitHub Release, tag and GHCR package tags agree on the version.

## PyPI publishing

### Configured: Trusted Publishing (recommended)

The publisher was configured on PyPI and used to publish `0.3.0` on 2026-12-31.

The GitHub side is already prepared:

- the `pypi` GitHub Actions environment exists in the repository;
- `.github/workflows/publish-pypi.yml` runs on `workflow_dispatch`, requests
  `id-token: write` and `attestations: write`, uses `persist-credentials: false`,
  checks that the input tag matches `pyproject.toml`, builds the sdist/wheel,
  checks them with `twine check`, and publishes with
  `pypa/gh-action-pypi-publish@release/v1` using OIDC. No PyPI token or
  repository secret is used.

The PyPI side has this publisher (`rdxhemadri` / `Fake-News-Detection-System` /
workflow `publish-pypi.yml` / environment `pypi`). For each future release,
trigger **Actions → Publish to PyPI → Run workflow** with the new `vX.Y.Z` tag.
The job must be started from the workflow's default branch; it checks out the
requested tag itself and rejects a tag that does not match `pyproject.toml`.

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
