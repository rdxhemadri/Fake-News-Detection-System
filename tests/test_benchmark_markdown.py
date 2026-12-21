"""Offline checks for the benchmark runner's alternate console output."""

import json
from types import SimpleNamespace

from benchmark import run_benchmark as runner


def test_markdown_format_preserves_output_files(monkeypatch, tmp_path, capsys):
    items = [
        {
            "id": "case|one\r\ncontinued",
            "category": "real",
            "expected": "Real",
            "text": "A fictional example.",
        },
    ]
    dataset = tmp_path / "dataset.jsonl"
    dataset.write_text(json.dumps(items[0]) + "\n", encoding="utf-8")
    output = tmp_path / "results.json"
    report = tmp_path / "report.md"
    monkeypatch.setattr(
        runner,
        "Settings",
        lambda **_: SimpleNamespace(
            web_enabled=False, enable_transformer=False, enable_legacy=False
        ),
    )
    verdict = SimpleNamespace(
        label="Real",
        confidence=80,
        method="fictional|stage\nname",
        reason="example",
        trail=[],
    )
    monkeypatch.setattr(
        runner, "Detector", lambda *_, **__: SimpleNamespace(analyze=lambda _: verdict)
    )
    args = [
        "--skip-web",
        "--dataset", str(dataset),
        "--output", str(output),
        "--report", str(report),
    ]

    assert runner.main(args) == 0
    console = capsys.readouterr()
    default_json = json.loads(output.read_text(encoding="utf-8"))
    assert "[01/1]" in console.out and "Summary" in console.out
    assert report.read_text(encoding="utf-8").startswith("# Benchmark report:")

    assert runner.main([*args, "--format", "markdown"]) == 0
    markdown = capsys.readouterr()
    lines = markdown.out.splitlines()
    assert len(lines) == 3
    assert all(line.count("|") == 7 for line in lines)
    assert "case&#124;one continued" in lines[2]
    assert "fictional&#124;stage name" in lines[2]
    assert "[01/1]" in markdown.err
    assert default_json["results"] == json.loads(output.read_text(encoding="utf-8"))["results"]
    assert markdown.out.rstrip() in report.read_text(encoding="utf-8")
