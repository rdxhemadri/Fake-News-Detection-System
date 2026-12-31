from __future__ import annotations

import ssl
import types

import pytest
from helpers import FakeModel

from fnd import media, provenance, scraper, security
from fnd.ai_detect import _iter_sentence_spans, _score_spans, _split_sentences
from fnd.app import create_app
from fnd.brain.runtime import is_anthropic_url, is_local_url, resolve_runtime
from fnd.config import Settings
from fnd.detector import Detector

ARTICLE = (
    "The ministry of health confirmed that the vaccination campaign will start in "
    "April and that two million doses have been ordered."
)


def _client(settings=None, **detector_kwargs):
    settings = settings or Settings(offline=True, enable_web_check=False)
    app = create_app(settings, detector=Detector(settings, transformer=FakeModel(), **detector_kwargs))
    app.config.update(TESTING=True)
    return app.test_client()


def test_anthropic_host_check_rejects_lookalike_urls():
    assert is_anthropic_url("https://api.anthropic.com/v1") is True
    assert is_anthropic_url("api.anthropic.com") is True
    assert is_anthropic_url("https://api.anthropic.com.evil.example/v1") is False
    assert is_anthropic_url("https://evil.example/api.anthropic.com") is False
    assert is_anthropic_url("https://evil.example/?next=api.anthropic.com") is False
    assert is_anthropic_url("") is False


def test_local_host_check_uses_exact_hostname():
    assert is_local_url("http://127.0.0.1:11434/v1") is True
    assert is_local_url("http://localhost:8000") is True
    assert is_local_url("http://[::1]:8000/v1") is True
    assert is_local_url("https://localhost/v1") is True
    assert is_local_url("http://127.0.0.1.evil.example/v1") is False
    assert is_local_url("http://localhost.evil.example/v1") is False
    assert is_local_url("ftp://localhost/v1") is False


def test_lookalike_anthropic_base_url_does_not_enable_native_api_mode():
    lookalike = Settings(
        offline=False,
        brain_base_url="https://api.anthropic.com.evil.example",
        brain_api_key="test-key",
    )
    target = resolve_runtime(lookalike, probe=False).target
    assert target.api_mode == "chat_completions"
    assert target.base_url == "https://api.anthropic.com.evil.example/v1"

    real = Settings(
        offline=False,
        brain_base_url="https://api.anthropic.com",
        brain_api_key="test-key",
    )
    real_target = resolve_runtime(real, probe=False).target
    assert real_target.api_mode == "anthropic_messages"
    assert real_target.base_url == "https://api.anthropic.com"

    legacy = Settings(
        offline=False,
        agent_endpoint="https://api.anthropic.com.evil.example",
        agent_api_key="test-key",
    )
    legacy_target = resolve_runtime(legacy, probe=False).target
    assert legacy_target.source == "legacy_agent_endpoint"
    assert legacy_target.api_mode == "chat_completions"


def test_api_key_bucket_is_stable_and_never_contains_the_secret():
    assert security.api_key_bucket("secret-b", ("secret-a", "secret-b")) == "key:1"
    assert security.api_key_bucket("wrong", ("secret-a", "secret-b")) == ""
    assert security.api_key_bucket("", ("secret-a",)) == ""
    assert security.api_key_bucket("secret-a", ()) == ""


def test_tls_contexts_enforce_minimum_tls_12(monkeypatch):
    seen = []
    real_create = ssl.create_default_context

    def capture(*args, **kwargs):
        context = real_create(*args, **kwargs)
        seen.append(context)
        return context

    def no_network(*_args, **_kwargs):
        raise OSError("network disabled in test")

    monkeypatch.setattr(provenance.ssl, "create_default_context", capture)
    monkeypatch.setattr(provenance.socket, "getaddrinfo", no_network)
    monkeypatch.setattr(provenance.socket, "create_connection", no_network)
    monkeypatch.setattr("requests.get", no_network)

    info = provenance.domain_info("https://example.org")
    assert info["dns_error"] == "DNS lookup failed"
    assert info["tls_error"] == "TLS connection failed"
    assert seen and seen[-1].minimum_version == ssl.TLSVersion.TLSv1_2

    seen.clear()
    # scraper imports ssl lazily, so the same module-level patch applies.
    monkeypatch.setattr(scraper.socket, "create_connection", no_network)
    with pytest.raises(OSError):
        scraper._http_transport("93.184.216.34", 443, True, "example.org", "/", {}, 1.0)
    assert seen and seen[-1].minimum_version == ssl.TLSVersion.TLSv1_2


def test_sentence_split_handles_abbreviations_and_punctuation_runs():
    assert _split_sentences("Mr.Smith went home. Wait...what? Yes!") == [
        "Mr.Smith went home",
        "Wait...what",
        "Yes",
    ]
    assert _split_sentences("") == []
    assert _split_sentences("Hello world.") == ["Hello world"]

    text = "!!Hello world. Next sentence?!"
    spans = list(_iter_sentence_spans(text))
    assert [text[start:end] for start, end in spans] == [
        "Hello world.",
        " Next sentence?!",
    ]

    # A long punctuation run must stay linear and still return safe bounds.
    adversarial = "A useful sentence here. " + "!" * 5000 + " Another useful sentence follows."
    ratio, flagged = _score_spans(adversarial)
    assert 0.0 <= ratio <= 1.0
    assert isinstance(flagged, tuple)


def test_provenance_failure_does_not_expose_exception_text(monkeypatch):
    def broken(**_kwargs):
        raise RuntimeError("SECRET internal path /etc/shadow")

    monkeypatch.setattr(provenance, "provenance_report", broken)
    settings = Settings(
        offline=True,
        enable_web_check=False,
        enable_provenance=True,
        enable_evidence_snapshots=False,
    )
    client = _client(settings)
    response = client.post("/api/predict", json={"text": ARTICLE})
    assert response.status_code == 200
    payload = response.get_json()
    assert payload["provenance"]["error"] == "Provenance report failed."
    assert "SECRET" not in response.get_data(as_text=True)


def test_detector_trail_hides_exception_details():
    class BrokenAI:
        def analyze(self, _text: str):
            raise RuntimeError("SECRET ai backend detail")

    settings = Settings(
        offline=True,
        enable_web_check=False,
        enable_provenance=False,
        enable_evidence_snapshots=False,
    )
    client = _client(settings, ai_detector=BrokenAI())
    response = client.post("/api/predict", json={"text": ARTICLE})
    assert response.status_code == 200
    payload = response.get_json()
    assert payload["label"] == "Real"
    ai_steps = [step for step in payload["trail"] if step["stage"] == "ai"]
    assert ai_steps and ai_steps[0]["status"] == "error"
    assert ai_steps[0]["detail"] == "AI-text check failed"
    assert "SECRET" not in response.get_data(as_text=True)


def test_media_endpoint_returns_safe_base64_error():
    client = _client(Settings(offline=True, enable_web_check=False, enable_media_check=True))
    response = client.post(
        "/api/analyze-media",
        json={"filename": "sample.png", "data_base64": "!!!not base64!!!"},
    )
    assert response.status_code == 422
    payload = response.get_json()
    assert payload["error"] == "Invalid base64 media data."
    assert "binascii" not in response.get_data(as_text=True).lower()


def test_media_detector_errors_are_sanitized(monkeypatch):
    def broken_post(*_args, **_kwargs):
        raise RuntimeError("SECRET upstream URL")

    monkeypatch.setattr("requests.post", broken_post)
    settings = Settings(media_detector_endpoint="http://127.0.0.1:9/detect")
    result = media._remote_detector("sample.png", b"x", "image", settings)
    assert result["error"] == "Remote media detector request failed."
    assert "SECRET" not in result["error"]


def test_media_temp_file_ignores_user_supplied_suffix(monkeypatch):
    commands = []

    class Completed:
        returncode = 0
        stdout = "{}"

    def fake_run(command, **_kwargs):
        commands.append(command)
        return Completed()

    monkeypatch.setattr(provenance.subprocess, "run", fake_run)
    provenance._ffprobe_metadata(b"data", "../../evil;rm -rf /")
    assert commands
    temp_path = commands[0][-1]
    assert temp_path.endswith(".bin")
    assert "evil" not in temp_path

    # Video frame extraction uses a fixed suffix too.
    monkeypatch.setattr(media.shutil, "which", lambda _name: "/usr/bin/ffmpeg")

    def fake_ffmpeg(command, **_kwargs):
        commands.append(command)
        frame_path = command[-1]
        with open(frame_path, "wb") as handle:
            handle.write(b"png")
        return types.SimpleNamespace(returncode=0, stdout=b"", stderr=b"")

    monkeypatch.setattr(media.subprocess, "run", fake_ffmpeg)
    frames = media._extract_video_frames(
        b"video", "../../evil;rm -rf /", {"av": {"duration": "2"}}, max_frames=1
    )
    assert frames
    media_command = commands[-1]
    input_index = media_command.index("-i")
    input_path = media_command[input_index + 1]
    assert input_path.endswith(".mp4")
    assert "evil" not in input_path
