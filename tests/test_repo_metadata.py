from __future__ import annotations

import importlib.util
import re
from pathlib import Path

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
    assert len(titles) == 8
    assert len(set(titles)) == 8
    assert all(body.strip() for _title, body in script.ISSUES)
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
    assert output.count("Would create:") == 8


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
    assert "Pillow>=10.0" in ml
    assert "ffmpeg" in dockerfile


def test_package_metadata_includes_cli_assets_and_runtime_deps():
    pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert 'fnd = "fnd.__main__:main"' in pyproject
    assert "gunicorn>=27.0.1" in pyproject
    assert 'include = ["fnd*"]' in pyproject
    assert '"share/fnd/templates"' in pyproject
    assert '"share/fnd/models"' in pyproject
    assert "Pillow>=10.0" in pyproject
    assert (resource_root() / "templates").is_dir()
    assert (resource_root() / "models" / "satire_model.json.gz").is_file()


def test_dockerignore_excludes_local_secrets_and_big_data():
    dockerignore = (ROOT / ".dockerignore").read_text(encoding="utf-8").splitlines()
    assert ".env" in dockerignore
    assert ".venv" in dockerignore
    assert "data" in dockerignore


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
