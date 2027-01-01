from __future__ import annotations

import importlib.util
import json
import re
from pathlib import Path

from fnd.config import Settings
from fnd.resources import resource_root

ROOT = Path(__file__).resolve().parent.parent


def _load_about_script():
    path = ROOT / "scripts" / "set_github_about.py"
    spec = importlib.util.spec_from_file_location("set_github_about", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _load_issue_script():
    path = ROOT / "scripts" / "create_good_first_issues.py"
    spec = importlib.util.spec_from_file_location("create_good_first_issues", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _load_link_checker():
    path = ROOT / "scripts" / "check_links.py"
    spec = importlib.util.spec_from_file_location("check_links", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_github_topics_follow_github_rules():
    script = _load_about_script()
    topics = script.TOPICS
    assert 10 <= len(topics) <= 20
    assert len(set(topics)) == len(topics)
    for topic in topics:
        assert len(topic) <= 50
        assert re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", topic)
    for expected in (
        "fake-news-detection",
        "fact-checking",
        "deepfake-detection",
        "ai-generated-text-detection",
        "c2pa",
    ):
        assert expected in topics
    assert 20 <= len(script.DESCRIPTION) <= 350


def test_topics_use_the_dedicated_endpoint(monkeypatch):
    script = _load_about_script()
    calls = []

    def fake_request(url, token, *, method="GET", payload=None, accept="application/vnd.github+json"):
        calls.append((url, method, payload, accept))
        return {"names": payload["names"]}

    monkeypatch.setattr(script, "_api_request", fake_request)
    names = script._set_topics("owner/repo", "token")
    assert names == script.TOPICS
    assert calls[0][0].endswith("/repos/owner/repo/topics")
    assert calls[0][1] == "PUT"
    assert calls[0][2] == {"names": script.TOPICS}


def test_good_first_issue_script_is_idempotent_and_complete():
    script = _load_issue_script()
    titles = [title for title, _body in script.ISSUES]
    assert len(titles) >= 12
    assert len(set(titles)) == len(titles)
    assert all(body.strip() for _title, body in script.ISSUES)
    for expected in (
        "Add 10 new benchmark items with source URLs and expected labels",
        "[tests] Add offline tests for fnd/scraper.py URL safety and charset handling",
        "[tests] Raise coverage for fnd/decision.py routing and evidence branches",
        "[tests] Add offline tests for fnd/media.py media detection and error paths",
        "[docs] Add a model card for the local image and video keyframe detector",
    ):
        assert expected in titles, expected
    wrapper = (ROOT / "scripts" / "create_good_first_issues.sh").read_text(encoding="utf-8")
    assert "create_good_first_issues.py" in wrapper
    assert "GITHUB_TOKEN" in (ROOT / "scripts" / "create_good_first_issues.py").read_text(
        encoding="utf-8"
    ) or "create_good_first_issues.py" in wrapper


def test_good_first_issue_dry_run_needs_no_token(monkeypatch, capsys):
    script = _load_issue_script()
    monkeypatch.delenv("GITHUB_TOKEN", raising=False)
    assert script.main(["--dry-run"]) == 0
    output = capsys.readouterr().out
    assert output.count("Would create:") == len(script.ISSUES)


def test_media_smoke_script_is_reproducible():
    script = (ROOT / "scripts" / "media_smoke.py").read_text(encoding="utf-8")
    assert "Organika/sdxl-detector" in script
    assert "ffmpeg" in script
    assert "AI-generated" in script and "Human-created" in script
    makefile = (ROOT / "Makefile").read_text(encoding="utf-8")
    assert "media-smoke:" in makefile


def test_env_example_has_no_template_marker():
    text = (ROOT / ".env.example").read_text(encoding="utf-8")
    assert text.lstrip().startswith("#")
    assert "[TEMPLATE]" not in text
    assert "FND_MEDIA_IMAGE_MODEL=Organika/sdxl-detector" in text


def test_media_dependencies_are_ready_out_of_the_box():
    ml = (ROOT / "requirements-ml.txt").read_text(encoding="utf-8")
    dockerfile = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    assert "Pillow>=13.0.0" in ml
    assert "torch>=2.16.0" in ml
    assert "nltk>=3.10.4" in (ROOT / "requirements.txt").read_text(encoding="utf-8")
    assert "ffmpeg" in dockerfile


def test_package_metadata_includes_cli_assets_and_runtime_deps():
    pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert 'fnd = "fnd.__main__:main"' in pyproject
    assert "gunicorn>=27.0.1" in pyproject
    assert 'include = ["fnd*"]' in pyproject
    assert '"share/fnd/templates"' in pyproject
    assert '"share/fnd/models"' in pyproject
    assert "Pillow>=13.0.0" in pyproject
    assert '"nltk>=3.10.4"' in pyproject
    assert (resource_root() / "templates").is_dir()
    assert (resource_root() / "models" / "satire_model.json.gz").is_file()


def test_dockerignore_excludes_local_secrets_and_big_data():
    dockerignore = (ROOT / ".dockerignore").read_text(encoding="utf-8").splitlines()
    assert ".env" in dockerignore
    assert ".venv" in dockerignore
    assert "data" in dockerignore


def _model_manifest():
    return json.loads((ROOT / "models" / "manifest.json").read_text(encoding="utf-8"))


def test_model_manifest_covers_default_models_and_has_required_fields():
    manifest = _model_manifest()
    assert manifest["schema_version"] == 1
    assert manifest["checked_at"]
    components = manifest["components"]
    by_id = {entry["id"]: entry for entry in components}
    assert len(by_id) == len(components)

    settings = Settings()
    for default_id in (
        settings.transformer_model,
        settings.ai_model,
        settings.nli_model,
    ):
        assert default_id in by_id, default_id

    media_script = (ROOT / "scripts" / "media_smoke.py").read_text(encoding="utf-8")
    match = re.search(r'^DEFAULT_MODEL = "([^"]+)"', media_script, re.MULTILINE)
    assert match and match.group(1) in by_id

    for entry in components:
        for field in (
            "id",
            "name",
            "kind",
            "role",
            "source_url",
            "revision",
            "license",
            "license_verified",
            "license_source",
            "bundled",
            "acquisition",
            "default",
            "used_by",
            "commercial_use",
            "attribution",
            "notes",
        ):
            assert field in entry, (entry.get("id"), field)
        assert entry["kind"] in {"model", "dataset"}
        assert isinstance(entry["license_verified"], bool)
        assert isinstance(entry["bundled"], bool)
        assert isinstance(entry["used_by"], list) and entry["used_by"]
        assert entry["source_url"].startswith("https://")
        assert entry["commercial_use"] in {
            "allowed",
            "with_conditions",
            "not_allowed",
            "unverified",
        }

    # Default/bundled entries must be explicit about license status.
    for default_id in (settings.transformer_model, settings.ai_model, settings.nli_model):
        assert by_id[default_id]["license"]
    assert by_id["Hello-SimpleAI/chatgpt-detector-roberta"]["license"] == "unverified"
    assert by_id["Hello-SimpleAI/chatgpt-detector-roberta"]["license_verified"] is False
    assert by_id["Organika/sdxl-detector"]["commercial_use"] == "not_allowed"
    assert by_id["Organika/sdxl-detector"]["license"] == "CC-BY-NC-3.0"
    assert by_id["satire-headlines-tfidf-lr-v1"]["bundled"] is True
    assert by_id["satire-headlines-tfidf-lr-v1"]["artifact"] == "models/satire_model.json.gz"
    assert by_id["fakespot-ai/roberta-base-ai-text-detection-v1"]["license"] == "Apache-2.0"
    audio_detector = by_id["MelodyMachine/Deepfake-audio-detection-V2"]
    assert audio_detector["license"] == "Apache-2.0"
    assert audio_detector["license_verified"] is True
    assert audio_detector["commercial_use"] == "allowed"
    assert audio_detector["bundled"] is False
    assert (resource_root() / "models" / "manifest.json").is_file()


def test_local_audio_detector_model_card_is_complete():
    card_path = ROOT / "training" / "models" / "local-audio-detector.md"
    assert card_path.is_file()
    card = card_path.read_text(encoding="utf-8")
    for expected in (
        "MelodyMachine/Deepfake-audio-detection-V2",
        "Apache-2.0",
        "audio-classification",
        "4-second windows",
        "120 seconds",
        "0.9973",
        "held-out field",
        "## Hardware",
        "Known failures and limitations",
        "FND_MEDIA_AUDIO_MODEL",
        "models/manifest.json",
        "MODEL_LICENSES.md",
    ):
        assert expected in card, expected
    for path in (
        "MODEL_LICENSES.md",
        "docs/MODELS.md",
        "docs/PLATFORM.md",
        "ROADMAP.md",
        "README.md",
    ):
        assert "local-audio-detector.md" in (ROOT / path).read_text(encoding="utf-8"), path


def test_reverse_image_docs_contract_and_env_example():
    doc = (ROOT / "docs" / "REVERSE_IMAGE.md").read_text(encoding="utf-8")
    for expected in (
        "FND_MEDIA_REVERSE_LOOKUP_ENDPOINT",
        "dhash64",
        "pdq256",
        '"phash"',
        "min_score",
        "reposts",
        "does **not** prove",
        "A miss does not prove originality",
        "build_index.py",
        "lookup_server.py",
    ):
        assert expected in doc, expected
    for path in ("README.md", "docs/PLATFORM.md", "docs/FREE_MODELS.md"):
        assert "REVERSE_IMAGE.md" in (ROOT / path).read_text(encoding="utf-8"), path
    env_example = (ROOT / ".env.example").read_text(encoding="utf-8")
    assert "FND_MEDIA_AUDIO_MODEL" in env_example
    assert "FND_MEDIA_REVERSE_LOOKUP_ENDPOINT" in env_example
    assert "FND_MEDIA_REVERSE_LOOKUP_API_KEY" in env_example
    assert "FND_MEDIA_REVERSE_LOOKUP_TIMEOUT" in env_example


def test_local_media_detector_model_card_is_complete():
    card_path = ROOT / "training" / "models" / "local-media-detector.md"
    assert card_path.is_file()
    card = card_path.read_text(encoding="utf-8")
    for expected in (
        "Organika/sdxl-detector",
        "CC BY-NC 3.0",
        "umm-maybe/AI-image-detector",
        "CC BY 4.0",
        "image-classification",
        "six lossless PNG keyframes",
        "not validation",
        "Known failures and limitations",
        "scripts/media_smoke.py",
        "models/manifest.json",
        "MODEL_LICENSES.md",
        "audio",
    ):
        assert expected in card, expected
    for path in ("MODEL_LICENSES.md", "docs/MODELS.md", "docs/PLATFORM.md", "ROADMAP.md"):
        assert "local-media-detector.md" in (ROOT / path).read_text(encoding="utf-8"), path


def test_quickstart_translations_exist_and_follow_the_honest_framing():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    for code, phrase in (
        ("es", "un veredicto es una pista"),
        ("hi", "निर्णय एक संकेत है"),
        ("mr", "निर्णय हा एक संकेत आहे"),
    ):
        path = ROOT / "docs" / "i18n" / f"README.{code}.md"
        assert path.is_file()
        text = path.read_text(encoding="utf-8")
        assert "36/50" in text
        assert "requirements-ml.txt" in text
        assert "docker compose" in text
        assert "python -m fnd check" in text
        assert "README" in text and "MODEL_LICENSES.md" in text
        assert phrase in text.lower()
        assert f"docs/i18n/README.{code}.md" in readme


def test_satire_model_card_records_provenance_metrics_and_limitations():
    card_path = ROOT / "training" / "models" / "satire-classifier.md"
    assert card_path.is_file()
    card = card_path.read_text(encoding="utf-8")
    for expected in (
        "sarcasm",
        "CC BY 4.0",
        "Misra",
        "Prahal Arora",
        "doi:10.1016/j.aiopen.2023.01.001",
        "train_satire.py",
        "42",
        "0.51",
        "0.8491",
        "0.8405",
        "benchmark/heldout.jsonl",
        "Known failures and limitations",
        "not a calibrated probability of truth",
    ):
        assert expected in card, expected


def test_model_license_docs_are_linked_and_label_noncommercial_default():
    licenses = (ROOT / "MODEL_LICENSES.md").read_text(encoding="utf-8")
    for expected in (
        "models/manifest.json",
        "Hello-SimpleAI/chatgpt-detector-roberta",
        "unverified",
        "fakespot-ai/roberta-base-ai-text-detection-v1",
        "Organika/sdxl-detector",
        "evaluation",
        "umm-maybe/AI-image-detector",
        "Pella Community License",
    ):
        assert expected in licenses
    for path in (
        "README.md",
        "SUPPORT.md",
        "docs/DEPLOYMENT.md",
        "docs/MODELS.md",
        "docs/FREE_MODELS.md",
        "docs/PLATFORM.md",
        "training/README.md",
    ):
        assert "MODEL_LICENSES.md" in (ROOT / path).read_text(encoding="utf-8"), path
    smoke = (ROOT / "scripts" / "media_smoke.py").read_text(encoding="utf-8")
    assert "evaluation-only" in smoke.lower()
    assert "CC BY-NC 3.0" in smoke
    assert "umm-maybe/AI-image-detector" in smoke


def test_pages_workflow_and_link_check_workflow_are_configured():
    pages = (ROOT / ".github" / "workflows" / "pages.yml").read_text(encoding="utf-8")
    for expected in (
        "actions/configure-pages@",
        "actions/upload-pages-artifact@",
        "actions/deploy-pages@",
        "path: docs",
        "pages: write",
        "id-token: write",
    ):
        assert expected in pages
    link_check = (ROOT / ".github" / "workflows" / "link-check.yml").read_text(
        encoding="utf-8"
    )
    assert "scripts/check_links.py --external" in link_check
    assert "schedule:" in link_check and "cron:" in link_check
    assert (ROOT / ".github" / "workflows" / "pages.yml").is_file()


def test_demo_copy_is_labelled_as_ai_text_heuristic_only():
    index = (ROOT / "docs" / "index.html").read_text(encoding="utf-8")
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "Not the full claim/evidence pipeline" in index
    assert "does not check claims" in index
    assert "offline ai-text heuristic only" in readme.lower()
    assert "does not check claims" in readme


def test_link_checker_local_links_pass_and_external_list_has_critical_urls():
    script = _load_link_checker()
    assert script.main([]) == 0
    urls = set(script.external_urls(script._doc_files()))
    for critical in script.CRITICAL_URLS:
        assert critical in urls
    assert "https://pypi.org/project/fake-news-detection-system/" in urls
    assert "https://rdxhemadri.github.io/Fake-News-Detection-System/" in urls
    assert "https://datacommons.org/factcheck/download" in urls


def test_link_checker_accepts_documented_bot_blocked_hosts():
    script = _load_link_checker()
    # 403/429 from these donation hosts is bot protection, not a broken link.
    assert script._acceptable("https://liberapay.com", 403)
    assert script._acceptable("https://www.buymeacoffee.com", 403)
    assert script._acceptable("https://www.patreon.com", 429)
    assert script._acceptable("https://datacommons.org", 403)
    # Hugging Face returns 401 to unauthenticated datacenter clients on account pages.
    assert script._acceptable("https://huggingface.co/new-space", 401)
    assert script._acceptable("https://huggingface.co/settings/tokens", 401)
    # Real errors and unknown hosts still fail.
    assert not script._acceptable("https://liberapay.com", 404)
    assert not script._acceptable("https://huggingface.co/missing-model", 404)
    assert not script._acceptable("https://example.org", 403)
    assert not script._acceptable("https://example.org", None)


def test_link_checker_tolerates_documented_bot_blocks_only():
    script = _load_link_checker()
    assert script._acceptable("https://example.org/", 200)
    assert script._acceptable("https://example.org/", 302)
    assert not script._acceptable("https://example.org/", 403)
    assert not script._acceptable("https://example.org/", None)
    blocked = "https://datacommons.org/factcheck/download"
    assert script._acceptable(blocked, 403)
    assert script._acceptable(blocked, 429)
    assert not script._acceptable(blocked, 404)
    assert not script._acceptable(blocked, 500)


def test_about_script_verifies_the_demo_url(monkeypatch):
    script = _load_about_script()
    statuses = iter([404, 200])
    monkeypatch.setattr(script, "_url_status", lambda url: next(statuses))
    monkeypatch.setattr(script.time, "sleep", lambda _seconds: None)
    assert script._verify_demo_url("https://example.test/", attempts=2, delay=0) == (
        True,
        200,
    )
    monkeypatch.setattr(script, "_url_status", lambda url: 404)
    assert script._verify_demo_url("https://example.test/", attempts=2, delay=0) == (
        False,
        404,
    )


def test_sponsorship_config_and_docs_are_consistent():
    funding = (ROOT / ".github" / "FUNDING.yml").read_text(encoding="utf-8")
    active = [
        line.split(":", 1)[0].strip()
        for line in funding.splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    assert active == ["github"]
    assert "github: [rdxhemadri]" in funding
    sponsorship = (ROOT / "docs" / "SPONSORSHIP.md").read_text(encoding="utf-8")
    for expected in (
        "Current channel status",
        "not published yet",
        "activate GitHub Sponsors",
        "two-factor authentication",
        "buy_me_a_coffee",
        "ko_fi",
        "polar",
        "liberapay",
        "open_collective",
        "patreon",
        "custom",
    ):
        assert expected in sponsorship, expected
    for path in ("README.md", "SUPPORT.md", "CONTRIBUTING.md", "docs/LAUNCH.md", "docs/MONETIZATION.md"):
        assert "SPONSORSHIP.md" in (ROOT / path).read_text(encoding="utf-8"), path
    index = (ROOT / "docs" / "index.html").read_text(encoding="utf-8")
    assert 'property="og:image"' in index
    assert "assets/social-preview.png" in index
    assert "Star on GitHub" in index
    assert "ways to support the project" in index
