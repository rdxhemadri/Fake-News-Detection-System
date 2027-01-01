from __future__ import annotations

import io
import json

import pytest
from helpers import FakeModel

from fnd import __main__ as cli
from fnd.config import Settings
from fnd.detector import Detector

ARTICLE = (
    "The ministry of health confirmed that the vaccination campaign will start in "
    "April and that two million doses have been ordered."
)


def _fake_detector(monkeypatch):
    def build(settings: Settings) -> Detector:
        return Detector(
            settings,
            transformer=FakeModel("Fake", 91.5),
            legacy=FakeModel("Real", 60.0),
            web_checker=None,
        )

    monkeypatch.setattr(cli, "build_detector", build)


def test_cli_check_prints_text_and_json(monkeypatch, capsys):
    _fake_detector(monkeypatch)
    assert cli.main(["check", ARTICLE]) == 0
    output = capsys.readouterr().out
    assert "Label:      Fake" in output
    assert "Confidence: 91.5" in output
    assert "separate signal" in output

    assert cli.main(["check", ARTICLE, "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["label"] == "Fake"
    assert payload["confidence"] == 91.5
    assert payload["trail"]


def test_cli_check_rejects_short_text_and_missing_input(monkeypatch, capsys):
    assert cli.main(["check", "short"]) == 2
    assert "few sentences" in capsys.readouterr().err
    with pytest.raises(SystemExit) as excinfo:
        cli.main(["check"])
    assert excinfo.value.code == 2
    with pytest.raises(SystemExit) as excinfo:
        cli.main(["check", ARTICLE, "--url", "https://example.com"])
    assert excinfo.value.code == 2


def test_cli_check_url_uses_scraper(monkeypatch, capsys):
    _fake_detector(monkeypatch)

    class FakeArticle:
        full_text = ARTICLE

    monkeypatch.setattr(cli, "_scrape", lambda _url, _settings: FakeArticle.full_text)
    assert cli.main(["check", "--url", "https://example.com/news", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["label"] == "Fake"


def test_cli_url_failure_returns_input_error(monkeypatch, capsys):
    monkeypatch.setattr(cli, "_scrape", lambda _url, _settings: "")
    assert cli.main(["check", "--url", "https://example.com/missing"]) == 2
    assert "Could not read that URL" in capsys.readouterr().err


def test_cli_offline_rejects_url_without_scraping(monkeypatch, capsys):
    def fail_scrape(_url, _settings):
        raise AssertionError("_scrape must not be called in offline mode")

    monkeypatch.setattr(cli, "_scrape", fail_scrape)
    assert cli.main(["check", "--offline", "--url", "https://example.com/story"]) == 2
    assert "offline" in capsys.readouterr().err.lower()


def test_cli_media_reports_hashes(tmp_path, capsys):
    image = tmp_path / "sample.png"
    image.write_bytes(b"\x89PNG\r\n\x1a\n" + b"fake-image-body")
    assert cli.main(["media", str(image), "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["media_type"] == "image"
    assert len(payload["sha256"]) == 64
    assert payload["filename"] == "sample.png"

    assert cli.main(["media", str(image)]) == 0
    output = capsys.readouterr().out
    assert "SHA-256:" in output
    assert "Label:" in output


def test_cli_media_prints_reverse_lookup_matches_and_unavailable(monkeypatch, tmp_path, capsys):
    from fnd import media as media_module

    image = tmp_path / "sample.png"
    image.write_bytes(b"\x89PNG\r\n\x1a\n" + b"fake-image-body")
    result = {
        "filename": "sample.png",
        "media_type": "image",
        "sha256": "0" * 64,
        "label": "Unknown",
        "ai_probability": None,
        "method": "Deterministic provenance only",
        "reverse_lookup": {
            "checked": True,
            "available": True,
            "reason": "ok",
            "matches": [
                {
                    "source": "Example archive",
                    "url": "https://example.org/original.jpg",
                    "score": 0.97,
                    "title": "Original photo",
                }
            ],
        },
        "findings": [],
        "notes": [],
    }
    monkeypatch.setattr(media_module, "analyze_media", lambda *_args, **_kwargs: result)
    assert cli.main(["media", str(image)]) == 0
    output = capsys.readouterr().out
    assert "Match:      0.97 Example archive https://example.org/original.jpg" in output
    assert "Lookup:" not in output

    result["reverse_lookup"] = {
        "checked": True,
        "available": False,
        "reason": "index unavailable",
        "matches": [],
    }
    assert cli.main(["media", str(image)]) == 0
    assert "Lookup:     unavailable (index unavailable)" in capsys.readouterr().out


def test_cli_media_missing_file_returns_error(tmp_path, capsys):
    assert cli.main(["media", str(tmp_path / "missing.jpg")]) == 2
    assert "File not found" in capsys.readouterr().err


def test_cli_version(capsys):
    assert cli.main(["version"]) == 0
    assert capsys.readouterr().out.startswith("fnd ")


def test_cli_serve_starts_the_app(monkeypatch, capsys):
    import fnd.app as app_module

    calls = []

    class FakeApp:
        def run(self, **kwargs):
            calls.append(kwargs)

    monkeypatch.setattr(app_module, "create_app", lambda _settings: FakeApp())
    assert cli.main(["serve", "--host", "127.0.0.2", "--port", "5999"]) == 0
    output = capsys.readouterr().out
    assert "http://127.0.0.2:5999" in output
    assert calls == [{"host": "127.0.0.2", "port": 5999, "debug": False}]


def test_cli_check_jsonl_prints_one_result_per_line(monkeypatch, tmp_path, capsys):
    _fake_detector(monkeypatch)
    batch = tmp_path / "articles.jsonl"
    batch.write_text(
        json.dumps({"id": "a1", "text": ARTICLE}) + "\n\n" + ARTICLE + "\n",
        encoding="utf-8",
    )
    assert cli.main(["check", "--jsonl", str(batch)]) == 0
    rows = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert [row["line"] for row in rows] == [1, 3]
    assert rows[0]["id"] == "a1"
    assert "id" not in rows[1]
    assert all(row["label"] == "Fake" for row in rows)


def test_cli_check_jsonl_reports_short_rows_and_keeps_going(monkeypatch, tmp_path, capsys):
    _fake_detector(monkeypatch)
    batch = tmp_path / "articles.jsonl"
    batch.write_text(json.dumps({"text": "too short"}) + "\n" + ARTICLE + "\n", encoding="utf-8")
    assert cli.main(["check", "--jsonl", str(batch)]) == 1
    rows = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert "few sentences" in rows[0]["error"]
    assert rows[1]["label"] == "Fake"


def test_cli_check_jsonl_reads_stdin(monkeypatch, capsys):
    _fake_detector(monkeypatch)
    monkeypatch.setattr("sys.stdin", io.StringIO(ARTICLE + "\n"))
    assert cli.main(["check", "--jsonl", "-"]) == 0
    rows = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert len(rows) == 1
    assert rows[0]["label"] == "Fake"


def test_cli_check_jsonl_reports_broken_json_rows(monkeypatch, tmp_path, capsys):
    _fake_detector(monkeypatch)
    batch = tmp_path / "articles.jsonl"
    lines = ['{"text": "' + ARTICLE, json.dumps({"text": 42}), "[1, 2]", "[Breaking] " + ARTICLE]
    batch.write_text("\n".join(lines) + "\n", encoding="utf-8")
    assert cli.main(["check", "--jsonl", str(batch)]) == 1
    rows = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert [row["line"] for row in rows] == [1, 2, 3, 4]
    assert "not valid JSON" in rows[0]["error"]
    assert "label" not in rows[0]
    assert "must be a string" in rows[1]["error"]
    assert "JSON object" in rows[2]["error"]
    assert rows[3]["label"] == "Fake"


class _LineStream(io.StringIO):
    def read(self, *args):
        raise AssertionError("the batch must be read line by line")


def test_cli_check_jsonl_streams_large_input(monkeypatch, capsys):
    _fake_detector(monkeypatch)
    lines = [json.dumps({"id": n, "text": ARTICLE}) if n % 3 else "" for n in range(1, 601)]
    monkeypatch.setattr("sys.stdin", _LineStream("\n".join(lines) + "\n"))
    assert cli.main(["check", "--jsonl", "-"]) == 0
    rows = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert len(rows) == 400
    assert all(row["line"] == row["id"] for row in rows)


def test_cli_check_jsonl_missing_file_and_mixed_input(tmp_path, capsys):
    assert cli.main(["check", "--jsonl", str(tmp_path / "missing.jsonl")]) == 2
    assert "Could not read" in capsys.readouterr().err
    with pytest.raises(SystemExit) as excinfo:
        cli.main(["check", ARTICLE, "--jsonl", "batch.jsonl"])
    assert excinfo.value.code == 2


def test_cli_media_refuses_oversized_file_before_reading(monkeypatch, tmp_path, capsys):
    import types
    from pathlib import Path

    sample = tmp_path / "huge.mp4"
    sample.write_bytes(b"small")

    monkeypatch.setenv("FND_MAX_MEDIA_BYTES", "10000")
    real_stat = Path.stat

    def fake_stat(self, *args, **kwargs):
        if self == sample:
            return types.SimpleNamespace(st_size=20_000, st_mode=real_stat(self).st_mode)
        return real_stat(self, *args, **kwargs)

    def fail_read_bytes(self):
        if self == sample:
            raise AssertionError("oversized file must not be read into memory")
        return b""

    monkeypatch.setattr(Path, "stat", fake_stat)
    monkeypatch.setattr(Path, "read_bytes", fail_read_bytes)

    assert cli.main(["media", str(sample)]) == 2
    assert "byte limit" in capsys.readouterr().err

