"""Tests for the Hugging Face Space staging script and demo-mode deployment."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "deploy_hf_space.py"


def _load_script():
    spec = importlib.util.spec_from_file_location("deploy_hf_space", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_space_readme_front_matter_is_valid():
    module = _load_script()
    text = module.SPACE_README
    assert text.startswith("---\n")
    front_matter = text.split("---", 2)[1]
    assert "sdk: docker" in front_matter
    assert "app_port: 5000" in front_matter
    assert "license: mit" in front_matter
    assert "pinned: false" in front_matter
    assert "short_description:" in front_matter
    assert "Research demo, not the v1.0 release gate" in text
    assert "10 analysis requests per minute" in text
    assert "kept in memory only" in text


def test_space_dockerfile_enables_demo_guardrails_before_cmd():
    module = _load_script()
    original = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    result = module.space_dockerfile(original)
    assert "ENV FND_DEMO_MODE=true" in result
    assert "FND_RATE_LIMIT_PER_MINUTE=10" in result
    assert "FND_MAX_CONCURRENT_ANALYSES=2" in result
    assert "FND_ANALYSIS_QUEUE_TIMEOUT=20" in result
    assert "FND_TRUST_PROXY=true" in result
    assert result.index("FND_DEMO_MODE=true") < result.index('CMD ["gunicorn"')
    assert module.space_dockerfile(result) == result


def test_space_dockerfile_requires_gunicorn_cmd():
    module = _load_script()
    with pytest.raises(ValueError, match="gunicorn"):
        module.space_dockerfile("FROM scratch\n")


def test_stage_space_copies_minimal_runtime_only(tmp_path):
    module = _load_script()
    output = module.stage_space(tmp_path / "space")
    for name in ("Dockerfile", "app.py", "requirements-container.lock", ".dockerignore"):
        assert (output / name).is_file()
    for name in ("fnd", "templates", "static", "models"):
        assert (output / name).is_dir()
    for absent in (".git", ".venv", ".env", "tests", "benchmark", "docs", "scripts"):
        assert not (output / absent).exists()
    assert (output / "README.md").read_text(encoding="utf-8").startswith("---\n")
    assert "FND_DEMO_MODE=true" in (output / "Dockerfile").read_text(encoding="utf-8")
    assert not list(output.rglob("__pycache__"))
    assert not list(output.rglob("*.pyc"))


def test_stage_space_refuses_non_empty_output(tmp_path):
    module = _load_script()
    output = tmp_path / "space"
    output.mkdir()
    (output / "existing.txt").write_text("keep me", encoding="utf-8")
    with pytest.raises(FileExistsError):
        module.stage_space(output)
    assert (output / "existing.txt").read_text(encoding="utf-8") == "keep me"


def test_hf_space_workflow_is_manual_and_pinned():
    workflow = (ROOT / ".github" / "workflows" / "deploy-hf-space.yml").read_text(
        encoding="utf-8"
    )
    assert "workflow_dispatch:" in workflow
    assert "secrets.HF_TOKEN" in workflow
    assert "vars.HF_SPACE_ID" in workflow
    assert "deploy_hf_space.py" in workflow
    assert "huggingface.co/spaces/" in workflow
    assert "permissions:\n  contents: read" in workflow
    checkout_line = next(
        line for line in workflow.splitlines() if "actions/checkout@" in line
    )
    ref = checkout_line.split("actions/checkout@", 1)[1].split()[0]
    assert len(ref) == 40
    assert all(ch in "0123456789abcdef" for ch in ref)
