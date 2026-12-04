"""LLM_FAKE=0: the api calls the llm service over HTTP. The calls are mocked, no model needed."""
import json
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from src import fakes
from src.db import Artifact, SessionLocal
from src.main import app

client = TestClient(app)
_HERE = Path(__file__).resolve()
# repo checkout: <root>/services/api/tests/ ; Docker image: /app/tests/
FX = next(
    p / "fixtures" / "v1"
    for p in _HERE.parents
    if (p / "fixtures" / "v1" / "extraction.json").exists()
)


def _fx(name):
    return json.loads((FX / name).read_text(encoding="utf-8"))


@pytest.fixture(autouse=True)
def setup(monkeypatch):
    monkeypatch.setenv("FAKE_DELAY_S", "0")
    monkeypatch.setenv("LLM_FAKE", "0")
    monkeypatch.setenv("LLM_URL", "http://llm:8000")


def _case_with(**stages):
    """A new case that already has the given stage outputs saved (like after earlier stages)."""
    case_id = client.post("/cases").json()["case_id"]
    with SessionLocal() as db:
        for stage, data in stages.items():
            db.merge(Artifact(case_id=case_id, stage=stage, data=dict(data, case_id=case_id)))
        db.commit()
    return case_id


def _mock_post(monkeypatch, answer, status=200, calls=None):
    """`answer` is a dict, or a function (url, body) -> dict."""
    def fake_post(url, json=None, timeout=None):
        if calls is not None:
            calls.append({"url": url, "json": json})
        body = answer(url, json) if callable(answer) else answer
        return httpx.Response(status, json=body, request=httpx.Request("POST", url))
    monkeypatch.setattr(fakes.httpx, "post", fake_post)


def _echo_case_id(fixture_name):
    return lambda url, body: dict(_fx(fixture_name), case_id=(body.get("case_id") or body["extraction"]["case_id"]))


def test_extract_sends_the_transcript(monkeypatch):
    calls = []
    _mock_post(monkeypatch, _echo_case_id("extraction.json"), calls=calls)
    case_id = _case_with(asr=_fx("transcript.json"))
    out = fakes.run_stage("extract", case_id)
    assert out["case_id"] == case_id
    assert calls[0]["url"] == "http://llm:8000/run"
    assert calls[0]["json"]["case_id"] == case_id and len(calls[0]["json"]["segments"]) > 0


def test_extract_without_transcript_fails(monkeypatch):
    _mock_post(monkeypatch, _echo_case_id("extraction.json"))
    case_id = client.post("/cases").json()["case_id"]
    with pytest.raises(FileNotFoundError):
        fakes.run_stage("extract", case_id)


def test_report_sends_extraction_labs_and_xray(monkeypatch):
    calls = []
    _mock_post(monkeypatch, _echo_case_id("report.json"), calls=calls)
    case_id = _case_with(extract=_fx("extraction.json"), labs=_fx("labs.json"), xray=_fx("xray.json"))
    out = fakes.run_stage("report", case_id)
    assert out["case_id"] == case_id
    assert calls[0]["url"] == "http://llm:8000/report"
    assert set(calls[0]["json"]) == {"extraction", "labs", "xray"}


def test_report_works_without_labs_and_xray(monkeypatch):
    calls = []
    _mock_post(monkeypatch, _echo_case_id("report.json"), calls=calls)
    case_id = _case_with(extract=_fx("extraction.json"))
    fakes.run_stage("report", case_id)
    assert set(calls[0]["json"]) == {"extraction"}


def test_service_error_keeps_the_service_message(monkeypatch):
    _mock_post(monkeypatch, {"detail": "ValueError: bad model output"}, status=502)
    case_id = _case_with(asr=_fx("transcript.json"))
    with pytest.raises(httpx.HTTPStatusError) as e:
        fakes.run_stage("extract", case_id)
    assert "bad model output" in str(e.value)


def test_bad_schema_fails(monkeypatch):
    _mock_post(monkeypatch, {"case_id": "x", "nonsense": True})
    case_id = _case_with(asr=_fx("transcript.json"))
    with pytest.raises(Exception):
        fakes.run_stage("extract", case_id)


def test_full_pipeline_with_real_llm(monkeypatch):
    # asr / labs / xray stay fake (default), extract and report go through the mocked llm service
    def answer(url, body):
        if url.endswith("/run"):
            return dict(_fx("extraction.json"), case_id=body["case_id"])
        return dict(_fx("report.json"), case_id=body["extraction"]["case_id"])

    _mock_post(monkeypatch, answer)
    case_id = client.post("/cases").json()["case_id"]
    task_id = client.post(f"/cases/{case_id}/process").json()["task_id"]
    task = client.get(f"/tasks/{task_id}").json()
    assert task["status"] == "done", task
    assert client.get(f"/cases/{case_id}/report").json()["case_id"] == case_id
