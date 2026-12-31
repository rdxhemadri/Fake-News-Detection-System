from pathlib import Path


def test_ghcr_image_name_is_lowercased():
    workflow = Path(".github/workflows/docker-publish.yml").read_text()
    assert "tr '[:upper:]' '[:lower:]'" in workflow
    assert "github.repository_owner" not in workflow
    assert workflow.count("${{ steps.image.outputs.name }}") == 3


def test_ghcr_image_publishes_sbom_and_provenance_with_scoped_permissions():
    workflow = Path(".github/workflows/docker-publish.yml").read_text()
    assert "sbom: true" in workflow
    assert "provenance: mode=max" in workflow
    assert "packages: write" in workflow
    assert "attestations: write" in workflow
    assert "id-token: write" in workflow
