from __future__ import annotations

import json
from pathlib import Path

import pytest

from fnd import __main__ as cli
from fnd import doctor, model_assets
from fnd.config import Settings


def _fake_cached_model(cache_dir: Path, model_id: str) -> Path:
    folder = cache_dir / ("models--" + model_id.replace("/", "--")) / "snapshots" / "abc123"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "config.json").write_text("{}", encoding="utf-8")
    (folder / "model.safetensors").write_bytes(b"weights")
    return folder


def _fake_local_model(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    (path / "config.json").write_text("{}", encoding="utf-8")
    (path / "model.safetensors").write_bytes(b"weights")
    return path


def test_registry_has_core_presets_and_required_metadata():
    keys = {asset.key for asset in model_assets.MODEL_ASSETS}
    assert {"verdict", "ai_text", "nli", "multilingual_nli"} <= keys
    assert set(model_assets.PRESETS) == {"core", "english", "all"}
    assert set(model_assets.PRESETS["english"]) < set(model_assets.PRESETS["core"])
    assert set(model_assets.PRESETS["core"]) <= set(model_assets.PRESETS["all"])
    for asset in model_assets.MODEL_ASSETS:
        assert asset.purpose and asset.license
        assert asset.approx_mb > 0
        if asset.remote:
            assert asset.default_id and "/" in asset.default_id
        # Only the alternative AI-text row deliberately has no env var.
        if asset.key != "permissive_ai_text":
            assert asset.env_var


def test_resolve_prefetch_keys_validates_names():
    assert model_assets.resolve_prefetch_keys("", "") == list(model_assets.PRESETS["core"])
    assert model_assets.resolve_prefetch_keys("english", "") == list(
        model_assets.PRESETS["english"]
    )
    assert model_assets.resolve_prefetch_keys("", "verdict, ai_text") == ["verdict", "ai_text"]
    with pytest.raises(ValueError, match="unknown preset"):
        model_assets.resolve_prefetch_keys("everything", "")
    with pytest.raises(ValueError, match="unknown model key"):
        model_assets.resolve_prefetch_keys("", "nope")
    with pytest.raises(ValueError, match="local checkpoint"):
        model_assets.resolve_prefetch_keys("", "multilingual_verdict")


def test_is_model_cached_checks_snapshot_files_and_local_dirs(tmp_path):
    cache = tmp_path / "hub"
    model_id = "org/demo-model"
    assert not model_assets.is_model_cached(model_id, cache)
    folder = cache / "models--org--demo-model" / "snapshots" / "rev1"
    folder.mkdir(parents=True)
    (folder / "config.json").write_text("{}", encoding="utf-8")
    # Config only, no weights: still incomplete.
    assert not model_assets.is_model_cached(model_id, cache)
    (folder / "model.safetensors").write_bytes(b"weights")
    assert model_assets.is_model_cached(model_id, cache)

    local = _fake_local_model(tmp_path / "local-model")
    assert model_assets.is_model_cached(str(local))
    assert not model_assets.is_model_cached(str(tmp_path / "missing-local"))
    assert model_assets.local_checkpoint_ready(str(local))
    assert not model_assets.local_checkpoint_ready(str(folder.parent))


def test_hub_cache_dir_honours_environment(monkeypatch, tmp_path):
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "hubcache"))
    assert model_assets.hub_cache_dir() == tmp_path / "hubcache"
    monkeypatch.delenv("HF_HUB_CACHE")
    monkeypatch.setenv("HF_HOME", str(tmp_path / "hfhome"))
    assert model_assets.hub_cache_dir() == tmp_path / "hfhome" / "hub"


def test_prefetch_model_uses_downloader_only_when_missing(monkeypatch, tmp_path):
    monkeypatch.setattr(model_assets, "_ignore_patterns_for", lambda _mid: ["*.h5"])
    cache = tmp_path / "hub"
    calls = []

    def downloader(**kwargs):
        calls.append(kwargs)
        _fake_cached_model(cache, kwargs["repo_id"])
        # The real cache layout is under cache_dir.
        return str(cache)

    first = model_assets.prefetch_model(
        "org/demo", cache_dir=cache, downloader=downloader
    )
    assert first["status"] == "downloaded"
    assert len(calls) == 1
    assert calls[0]["repo_id"] == "org/demo"
    assert calls[0]["cache_dir"] == str(cache)
    assert "ignore_patterns" in calls[0]

    second = model_assets.prefetch_model(
        "org/demo", cache_dir=cache, downloader=downloader
    )
    assert second["status"] == "cached"
    assert len(calls) == 1

    forced = model_assets.prefetch_model(
        "org/demo", cache_dir=cache, force=True, downloader=downloader
    )
    assert forced["status"] == "downloaded"
    assert len(calls) == 2


def test_prefetch_model_reports_errors_and_local_paths(monkeypatch, tmp_path):
    monkeypatch.setattr(model_assets, "_ignore_patterns_for", lambda _mid: ["*.h5"])

    def broken(**_kwargs):
        raise RuntimeError("network down")

    result = model_assets.prefetch_model(
        "org/demo", cache_dir=tmp_path / "hub", downloader=broken
    )
    assert result["status"] == "error"
    assert "network down" in result["detail"]

    local = _fake_local_model(tmp_path / "checkpoint")
    assert model_assets.prefetch_model(str(local))["status"] == "local"
    assert model_assets.prefetch_model(str(tmp_path / "nope"))["status"] == "missing-local"
    assert model_assets.prefetch_model("")["status"] == "missing"


def test_asset_status_reflects_settings_and_cache(tmp_path):
    cache = tmp_path / "hub"
    _fake_cached_model(cache, "hamzab/roberta-fake-news-classification")
    local = _fake_local_model(tmp_path / "satire-transformer")
    settings = Settings(
        satire_transformer_model=str(local),
        media_image_model="",
        offline=True,
        enable_agent=False,
    )
    rows = {row["key"]: row for row in model_assets.all_asset_status(settings, cache)}
    assert rows["verdict"]["status"] == "ready"
    assert rows["ai_text"]["status"] == "missing"
    assert rows["satire_transformer"]["status"] == "ready"
    assert rows["satire_transformer"]["local"] is True
    assert rows["media_image"]["status"] == "optional"
    assert rows["multilingual_verdict"]["status"] == "not-configured"


def test_configure_hf_offline_sets_environment(monkeypatch):
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    monkeypatch.delenv("TRANSFORMERS_OFFLINE", raising=False)
    monkeypatch.delenv("HF_DATASETS_OFFLINE", raising=False)
    model_assets.configure_hf_offline(False)
    assert "HF_HUB_OFFLINE" not in __import__("os").environ
    model_assets.configure_hf_offline(True)
    assert __import__("os").environ["HF_HUB_OFFLINE"] == "1"
    assert __import__("os").environ["TRANSFORMERS_OFFLINE"] == "1"
    assert __import__("os").environ["HF_DATASETS_OFFLINE"] == "1"


def test_offline_detector_sets_hf_offline_and_does_not_network(monkeypatch, tmp_path):
    monkeypatch.setenv("HF_HOME", str(tmp_path / "fresh-hf-home"))
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    monkeypatch.delenv("TRANSFORMERS_OFFLINE", raising=False)
    settings = Settings(offline=True, enable_agent=False)
    assert not model_assets.is_model_cached(
        settings.transformer_model, model_assets.hub_cache_dir()
    )
    from fnd.detector import Detector

    Detector.from_settings(settings)
    assert __import__("os").environ["HF_HUB_OFFLINE"] == "1"


def _populate_core_cache(cache: Path) -> None:
    for key in model_assets.PRESETS["core"]:
        _fake_cached_model(cache, model_assets.ASSETS_BY_KEY[key].default_id)


def test_doctor_offline_readiness_passes_only_when_core_cached(tmp_path):
    cache = tmp_path / "hub"
    settings = Settings(offline=True, enable_agent=False)
    checks = {c["name"]: c for c in doctor.run_checks(settings, cache_dir=cache)}
    assert checks["offline readiness"]["status"] == "fail"
    assert doctor.has_failures(list(checks.values()))

    _populate_core_cache(cache)
    checks = {c["name"]: c for c in doctor.run_checks(settings, cache_dir=cache)}
    assert checks["offline readiness"]["status"] == "ok"
    assert checks["model verdict"]["status"] == "ok"
    assert checks["brain"]["status"] == "warn"


def test_doctor_reports_configured_brain_and_missing_local_checkpoint(tmp_path):
    cache = tmp_path / "hub"
    _populate_core_cache(cache)
    settings = Settings(
        offline=False,
        enable_agent=True,
        brain_provider="custom",
        brain_base_url="http://127.0.0.1:9999/v1",
        brain_model="demo-model",
        satire_transformer_model=str(tmp_path / "missing-checkpoint"),
    )
    checks = {c["name"]: c for c in doctor.run_checks(settings, cache_dir=cache)}
    assert checks["brain"]["status"] == "ok"
    assert "custom/demo-model" in checks["brain"]["detail"]
    assert checks["model satire_transformer"]["status"] == "fail"
    assert "[ok]" in doctor.format_checks(list(checks.values()))


def test_cli_models_list_and_dry_run(monkeypatch, tmp_path, capsys):
    cache = tmp_path / "hub"
    _populate_core_cache(cache)
    assert cli.main(["models", "list", "--json", "--cache-dir", str(cache)]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert {row["key"] for row in payload} >= {"verdict", "ai_text", "nli"}
    assert next(row for row in payload if row["key"] == "verdict")["cached"] is True

    assert cli.main(["models", "list", "--cache-dir", str(cache)]) == 0
    text = capsys.readouterr().out
    assert "[ready]" in text
    assert "verdict" in text

    assert (
        cli.main(
            [
                "models",
                "prefetch",
                "--set",
                "english",
                "--dry-run",
                "--json",
                "--cache-dir",
                str(cache),
            ]
        )
        == 0
    )
    rows = json.loads(capsys.readouterr().out)
    assert {row["key"] for row in rows} == set(model_assets.PRESETS["english"])
    assert all(row["status"] == "cached" for row in rows)


def test_cli_models_prefetch_reports_results_and_failures(monkeypatch, capsys):
    def fake_prefetch(settings, *, keys, cache_dir=None, force=False):
        return [
            {"key": "verdict", "model_id": "org/demo", "status": "cached", "detail": "ok"},
            {"key": "ai_text", "model_id": "org/other", "status": "error", "detail": "boom"},
        ]

    monkeypatch.setattr(model_assets, "prefetch_assets", fake_prefetch)
    code = cli.main(["models", "prefetch", "--keys", "verdict,ai_text", "--json"])
    assert code == 1
    rows = json.loads(capsys.readouterr().out)
    assert rows[1]["status"] == "error"

    code = cli.main(["models", "prefetch", "--keys", "verdict,ai_text"])
    assert code == 1
    captured = capsys.readouterr()
    assert "[error" in captured.out
    assert "ai_text" in captured.out
    assert "Some models could not be prefetched" in captured.err

    with pytest.raises(SystemExit) as excinfo:
        cli.main(["models", "prefetch", "--set", "bogus"])
    assert excinfo.value.code == 2


def test_cli_models_prefetch_unknown_key_exits_2(capsys):
    assert cli.main(["models", "prefetch", "--keys", "nope"]) == 2
    assert "unknown model key" in capsys.readouterr().err


def test_cli_doctor_json(monkeypatch, capsys, tmp_path):
    cache = tmp_path / "hub"
    _populate_core_cache(cache)
    monkeypatch.setenv("FND_OFFLINE", "true")
    monkeypatch.setenv("FND_ENABLE_AGENT", "false")
    code = cli.main(["doctor", "--json", "--cache-dir", str(cache)])
    rows = json.loads(capsys.readouterr().out)
    checks = {row["name"]: row for row in rows}
    assert checks["offline readiness"]["status"] == "ok"
    assert code == 0
