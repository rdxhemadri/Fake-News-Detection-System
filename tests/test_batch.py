import json
from unittest.mock import Mock

import fakeredis
import pytest

from fnd.app import create_app
from fnd.config import Settings
from fnd.detector import Verdict

PATH = "/api/predict/batch"
ARTICLE = "The city council approved two new bus routes after a public meeting on Tuesday."
VERDICT = Verdict("Real", 82.0, "Local report", "fixture")


def batch_client(**overrides):
    settings = Settings(offline=True, enable_provenance=False, **overrides)
    detector = Mock()
    detector.analyze.return_value = VERDICT
    app = create_app(settings, detector=detector)
    app.config["TESTING"] = True
    return app.test_client(), detector.analyze


def test_batch_keeps_order_and_audits_only_valid_articles():
    client, analyze = batch_client(max_content_chars=len(ARTICLE))
    items = [
        {"text": ARTICLE, "id": 0},
        {"text": 123, "id": "bad"},
        None,
        {"text": "short"},
        {"text": ARTICLE + "!"},
        {"url": "https://example.org"},
        {"text": ARTICLE},
    ]
    response = client.post(PATH, json={"items": items})
    assert response.status_code == 200
    rows = response.get_json()["results"]
    assert [row["line"] for row in rows] == list(range(1, 8))
    assert rows[0]["id"] == 0
    assert rows[1]["id"] == "bad"
    assert all("error" in row and "audit" not in row for row in rows[1:6])
    assert analyze.call_count == 2
    assert rows[0]["audit"]["id"] != rows[-1]["audit"]["id"]
    for row in (rows[0], rows[-1]):
        assert row["label"] == "Real"
        assert row["confidence"] == 82.0
        saved = client.get("/api/audit/" + row["audit"]["id"]).get_json()
        assert saved == {"record": row["audit"], "valid": True}


def test_jsonl_matches_cli_line_numbers_and_recovers_after_bad_json():
    client, analyze = batch_client()
    data = json.dumps({"text": ARTICLE, "id": "first"}) + "\n\n{bad\n" + ARTICLE
    response = client.post(PATH, data=data, content_type="application/x-ndjson")
    assert response.status_code == 200
    rows = response.get_json()["results"]
    assert [row["line"] for row in rows] == [1, 3, 4]
    assert rows[0]["id"] == "first"
    assert "not valid JSON" in rows[1]["error"]
    assert rows[2]["label"] == "Real"
    assert analyze.call_count == 2


def test_csv_handles_quoted_multiline_articles_and_invalid_rows():
    client, analyze = batch_client()
    data = f'\ufeffid,text\r\na,"Tuesday,\r\n{ARTICLE}"\r\nb,short\r\nc,{ARTICLE}\r\n'
    response = client.post(PATH, data=data.encode(), content_type="text/csv")
    assert response.status_code == 200
    rows = response.get_json()["results"]
    assert [(r["line"], r["id"]) for r in rows] == [(1, "a"), (2, "b"), (3, "c")]
    assert "error" in rows[1]
    assert analyze.call_args_list[0].args == ("Tuesday, " + ARTICLE,)
    assert analyze.call_count == 2


def test_csv_field_errors_do_not_discard_neighboring_records():
    client, analyze = batch_client()
    data = f'id,text\na,{ARTICLE}\nb,"broken"quote\nc,{ARTICLE},extra\nd,{ARTICLE}\n'
    response = client.post(PATH, data=data, content_type="text/csv")
    assert response.status_code == 200
    first, broken, extra, last = response.get_json()["results"]
    assert [first["id"], last["id"]] == ["a", "d"]
    assert broken["line"] == 2 and broken["error"]
    assert extra["id"] == "c" and extra["error"]
    assert analyze.call_count == 2


@pytest.mark.parametrize(
    "kind, data, status",
    [
        ("application/json", "[]", 422),
        ("application/json", '{"items":[]}', 422),
        ("application/json", '{"items":1}', 422),
        ("application/json", "{", 422),
        ("application/jsonl", "  \n", 422),
        ("text/csv", "id,title\na,b", 422),
        ("text/csv", b"\xff", 422),
        ("text/plain", ARTICLE, 415),
        ("application/json", json.dumps({"items": [{"text": ARTICLE}] * 51}), 413),
        ("application/jsonl", (ARTICLE + "\n") * 51, 413),
        ("text/csv", "text\n" + (ARTICLE + "\n") * 51, 413),
    ],
)
def test_bad_batches_do_no_work(kind, data, status):
    client, analyze = batch_client()
    response = client.post(PATH, data=data, content_type=kind)
    assert response.status_code == status
    assert response.get_json()["error"]
    analyze.assert_not_called()


def test_batch_limits_apply_before_analysis():
    client, analyze = batch_client(max_upload_bytes=100)
    assert client.post(PATH, json={"items": [{"text": ARTICLE}] * 2}).status_code == 413
    chunked = client.post(
        PATH,
        data=(ARTICLE + "\n") * 2,
        content_type="application/jsonl",
        environ_overrides={"wsgi.input_terminated": True, "CONTENT_LENGTH": ""},
    )
    assert chunked.status_code == 413
    analyze.assert_not_called()
    client, analyze = batch_client()
    response = client.post(PATH, json={"items": [{"text": ARTICLE}] * 50})
    assert response.status_code == 200
    assert len(response.get_json()["results"]) == analyze.call_count == 50


def test_one_failed_analysis_does_not_hide_the_next_result_or_expose_exception(caplog):
    client, analyze = batch_client()
    unknown = Verdict("Unknown", 0.0, "No result", "fixture")
    analyze.side_effect = [RuntimeError("private input"), unknown, VERDICT]
    response = client.post(PATH, json={"items": [{"text": ARTICLE}] * 3})
    assert response.status_code == 200
    first, second, third = response.get_json()["results"]
    assert first["error"] and third["label"] == "Real"
    assert second["error"] == unknown.reason
    assert second["audit"]["verdict"]["label"] == "Unknown"
    assert "private input" not in response.get_data(as_text=True) + caplog.text


@pytest.mark.parametrize("use_redis", [False, True])
def test_batch_requires_key_and_reserves_each_row_before_checking_any(use_redis):
    client, analyze = batch_client(api_keys=("test-key",), rate_limit_per_minute=4)
    if use_redis:
        client.application.extensions["rate_limiter"]._client = fakeredis.FakeRedis()
    payload = {"items": [{"text": ARTICLE}] * 3}
    assert client.post(PATH, json=payload).status_code == 401
    headers = {"X-API-Key": "test-key"}
    response = client.post(PATH, json=payload, headers=headers)
    assert response.status_code == 200
    assert response.headers["X-RateLimit-Remaining"] == "1"
    denied = client.post(PATH, json=payload, headers=headers)
    assert denied.status_code == 429
    assert denied.headers["Retry-After"]
    assert analyze.call_count == 3
    assert client.post("/api/predict", json={"text": ARTICLE}, headers=headers).status_code == 429
