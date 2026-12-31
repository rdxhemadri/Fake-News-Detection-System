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
3. Publish the PyPI artifacts from the same commit: run the **Publish to PyPI** workflow (`publish-pypi.yml`) with the release tag after Trusted Publishing is configured, or upload locally with `twine` (see below). The workflow is manual so an unconfigured publisher cannot fail a tag push.
4. Confirm the GHCR image tag `vX.Y.Z` and `latest` point at the same commit; the Docker publish workflow runs on tag pushes.
5. Verify links:
   - <https://rdxhemadri.github.io/Fake-News-Detection-System/> returns 200;
   - the PyPI project page shows Homepage, Repository, Issues and Changelog links;
   - the GitHub Release, tag and GHCR package tags agree on the version.

## PyPI publishing

### Configured once: Trusted Publishing (recommended)

In the PyPI project settings, add a GitHub Trusted Publisher:

- Owner: `rdxhemadri`
- Repository: `Fake-News-Detection-System`
- Workflow: `publish-pypi.yml`
- Environment: `pypi`

Then run **Actions → Publish to PyPI → Run workflow** with the release tag. The workflow checks out that tag, builds the sdist and wheel with `python -m build`, checks them with `twine check`, and publishes with `pypa/gh-action-pypi-publish` using OIDC (`id-token: write`). No long-lived PyPI token is needed.

### Manual upload fallback

If Trusted Publishing is not configured yet, publish from a clean checkout of the tag:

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
