"""Static checks and a non-Docker smoke test for the Docker deployment.

Docker is not required to run these tests. They check that the Dockerfile,
Compose file and .dockerignore stay consistent with the app, and that the app
starts and serves its probes and API with the same environment settings that
Compose provides.
"""

from __future__ import annotations

import re
from pathlib import Path

from helpers import FakeModel

from fnd.app import create_app
from fnd.config import Settings
from fnd.detector import Detector

ROOT = Path(__file__).resolve().parent.parent


def _read(name: str) -> str:
    return (ROOT / name).read_text(encoding="utf-8")


def _compose_env_keys(compose: str) -> set[str]:
    keys: set[str] = set()
    in_env = False
    for line in compose.splitlines():
        if re.match(r"^\s{4}environment:\s*$", line):
            in_env = True
            continue
        if in_env:
            if line.strip() and not line.startswith("      "):
                break
            match = re.match(r"^\s{6}([A-Z0-9_]+):", line)
            if match:
                keys.add(match.group(1))
    return keys


def test_dockerfile_runs_as_non_root_with_healthcheck():
    dockerfile = _read("Dockerfile")
    assert "FROM python:3.12-slim" in dockerfile
    assert "apt-get install" in dockerfile and "curl" in dockerfile
    assert "COPY requirements-container.lock ./" in dockerfile
    assert "pip install --no-cache-dir --require-hashes -r requirements-container.lock" in dockerfile
    assert "https://download.pytorch.org/whl/cpu" in dockerfile
    assert "useradd" in dockerfile and "USER app" in dockerfile
    assert "EXPOSE 5000" in dockerfile
    assert "HEALTHCHECK" in dockerfile and "/livez" in dockerfile
    assert 'CMD ["gunicorn"' in dockerfile
    assert '"app:app"' in dockerfile
    assert "mkdir -p /home/app/.cache/huggingface /app/audit" in dockerfile
    assert "chown -R app:app /app /home/app/.cache" in dockerfile


def test_dockerfile_supports_optional_build_time_model_prefetch():
    dockerfile = _read("Dockerfile")
    assert "ARG PREFETCH_MODELS=0" in dockerfile
    assert "ARG PREFETCH_PRESET=core" in dockerfile
    assert "python -m fnd models prefetch" in dockerfile
    assert "PREFETCH_MODELS" in dockerfile and "PREFETCH_PRESET" in dockerfile
    # Prefetch runs after the non-root user is set up and inside the HF_HOME cache.
    assert dockerfile.index("USER app") < dockerfile.index("models prefetch")
    assert "HF_HOME=/home/app/.cache/huggingface" in dockerfile
    # Default builds stay small and online: the step is gated on the build arg.
    assert 'if [ "$PREFETCH_MODELS" = "1" ]' in dockerfile


def test_quickstart_supports_prefetch_and_no_run():
    script = _read("scripts/quickstart.sh")
    assert "--prefetch" in script
    assert "--no-run" in script
    assert 'fnd models prefetch --set "$PREFETCH_SET"' in script or 'models prefetch --set' in script
    assert "fnd doctor" in script
    assert "FND_OFFLINE=true" in script


def test_dockerfile_installs_redis_client_for_compose():
    dockerfile = _read("Dockerfile")
    compose = _read("docker-compose.yml")
    assert "FND_REDIS_URL" in compose
    # The image must install the Python redis client, otherwise the app
    # silently falls back to per-process memory while Compose runs Redis.
    install_lines = "\n".join(
        line for line in dockerfile.splitlines() if "pip install" in line
    )
    assert "requirements-container.lock" in install_lines
    assert "redis==" in _read("requirements-container.txt")
    assert "redis==" in _read("requirements-container.lock")


def test_compose_services_ports_volumes_and_healthchecks():
    compose = _read("docker-compose.yml")
    assert "services:" in compose
    assert "app:" in compose and "redis:" in compose
    assert 'image: redis:7-alpine' in compose
    assert '"127.0.0.1:5000:5000"' in compose
    assert "FND_HOST: 0.0.0.0" in compose
    assert "FND_REDIS_URL: redis://redis:6379/0" in compose
    assert "FND_AUDIT_SQLITE_PATH: /app/audit/audits.db" in compose
    assert "FND_AUDIT_DIR: /app/audit/exports" in compose
    assert "hf_cache:/home/app/.cache/huggingface" in compose
    assert "audit_data:/app/audit" in compose
    assert "condition: service_healthy" in compose
    assert "http://127.0.0.1:5000/livez" in compose
    assert "redis-cli" in compose and "ping" in compose
    assert "no-new-privileges:true" in compose
    assert "volumes:\n  hf_cache:\n  audit_data:" in compose


def test_compose_environment_variables_are_read_by_settings():
    compose = _read("docker-compose.yml")
    config_source = _read("fnd/config.py")
    keys = _compose_env_keys(compose)
    assert "FND_REDIS_URL" in keys
    assert "FND_AUDIT_SQLITE_PATH" in keys
    for key in sorted(keys):
        assert f'"{key}"' in config_source, f"{key} is not read by Settings.from_env"


def test_dockerignore_keeps_runtime_files_and_excludes_secrets_and_cache():
    ignored = {
        line.strip()
        for line in _read(".dockerignore").splitlines()
        if line.strip() and not line.startswith("#")
    }
    for pattern in (".git", ".venv", "__pycache__", "*.pyc", ".pytest_cache",
                    ".ruff_cache", "tests", "*.pkl", ".env"):
        assert pattern in ignored
    for runtime_path in (
        "app.py",
        "fnd/app.py",
        "models/satire_model.json.gz",
        "templates/index.html",
        "static/js/app.js",
    ):
        assert (ROOT / runtime_path).exists()


def test_app_starts_with_compose_style_environment(monkeypatch, tmp_path):
    audit_db = tmp_path / "audit" / "audits.db"
    audit_exports = tmp_path / "audit" / "exports"
    monkeypatch.setenv("FND_HOST", "0.0.0.0")
    monkeypatch.setenv("FND_PORT", "5000")
    monkeypatch.setenv("FND_OFFLINE", "true")
    monkeypatch.setenv("FND_ENABLE_WEB_CHECK", "false")
    monkeypatch.setenv("FND_ENABLE_TRANSFORMER", "false")
    monkeypatch.setenv("FND_ENABLE_LEGACY", "false")
    monkeypatch.setenv("FND_ENABLE_AI_CHECK", "false")
    monkeypatch.setenv("FND_API_KEYS", "compose-smoke-key")
    monkeypatch.setenv("FND_AUDIT_SECRET", "compose-smoke-secret")
    monkeypatch.setenv("FND_AUDIT_SQLITE_PATH", str(audit_db))
    monkeypatch.setenv("FND_AUDIT_DIR", str(audit_exports))
    monkeypatch.setenv("FND_RATE_LIMIT_PER_MINUTE", "30")
    # No Redis server is needed for this test; the app falls back to memory
    # when the optional client or server is unavailable.
    monkeypatch.setenv("FND_REDIS_URL", "redis://127.0.0.1:1/0")

    settings = Settings.from_env()
    assert settings.offline is True
    assert settings.api_auth_enabled is True
    assert settings.rate_limit_per_minute == 30
    assert settings.audit_sqlite_path == str(audit_db)

    detector = Detector(settings, transformer=FakeModel("Real", 90.0), legacy=None, web_checker=None)
    app = create_app(settings, detector=detector)
    app.config.update(TESTING=True)
    client = app.test_client()

    live = client.get("/livez")
    assert live.status_code == 200
    assert live.get_json()["status"] == "alive"

    ready = client.get("/readyz")
    assert ready.status_code == 200
    assert ready.get_json()["engines"]["transformer"] == "ready"

    assert client.get("/health").status_code == 200

    headers = {"X-API-Key": "compose-smoke-key"}
    assert client.post("/api/predict", json={"text": "x" * 80}).status_code == 401
    response = client.post(
        "/api/predict",
        json={
            "text": (
                "The city council approved the new budget on Monday after a long "
                "debate. The plan includes funding for two new schools and a bus route."
            )
        },
        headers=headers,
    )
    assert response.status_code == 200
    payload = response.get_json()
    assert payload["label"] == "Real"
    assert payload["audit"]["record_hash"]
    assert audit_db.exists()
    assert any(audit_exports.iterdir())


def test_app_starts_without_any_ml_engine(monkeypatch):
    monkeypatch.setenv("FND_OFFLINE", "true")
    monkeypatch.setenv("FND_ENABLE_WEB_CHECK", "false")
    monkeypatch.setenv("FND_ENABLE_TRANSFORMER", "false")
    monkeypatch.setenv("FND_ENABLE_LEGACY", "false")
    monkeypatch.setenv("FND_ENABLE_AI_CHECK", "false")
    settings = Settings.from_env()
    app = create_app(settings)
    app.config.update(TESTING=True)
    client = app.test_client()
    assert client.get("/livez").status_code == 200
    assert client.get("/readyz").status_code == 503
    health = client.get("/health").get_json()
    assert health["status"] == "degraded"
