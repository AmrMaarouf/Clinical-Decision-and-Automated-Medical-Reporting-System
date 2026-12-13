"""LLM_FAKE=0: the api calls the llm service over HTTP (/run and /report). Mocked, no model needed."""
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
FIXTURES = next(
    p / "fixtures" / "v1"
    for p in _HERE.parents
    if (p / "fixtures" / "v1" / "extraction.json").exists()
)


@pytest.fixture(autouse=True)
def setup(monkeypatch, tmp_path):
    monkeypatch.setenv("FAKE_DELAY_S", "0")
    monkeypatch.setenv("UPLOAD_DIR", str(tmp_path))
    monkeypatch.setenv("LLM_FAKE", "0")
    monkeypatch.setenv("LLM_URL", "http://llm:8000")


def _fixture(name: str, case_id: str) -> dict:
    data = json.loads((FIXTURES / name).read_text(encoding="utf-8"))
    data["case_id"] = case_id
    return data


def _save_artifact(case_id: str, stage: str, data: dict) -> None:
    with SessionLocal() as db:
        db.merge(Artifact(case_id=case_id, stage=stage, data=data))
        db.commit()


def _mock_llm(monkeypatch, calls=None, extract_status=200, report_status=200,
              extract_body=None, report_body=None):
    def fake_post(url, json=None, timeout=None, **kw):
        if calls is not None:
            calls.append({"url": url, "json": json})
        if url.endswith("/run"):
            cid = json.get("case_id", "c0") if isinstance(json, dict) else "c0"
            body = extract_body if extract_body is not None else _fixture("extraction.json", cid)
            return httpx.Response(extract_status, json=body, request=httpx.Request("POST", url))
        if url.endswith("/report"):
            ex = json.get("extraction", {}) if isinstance(json, dict) else {}
            cid = ex.get("case_id", "c0")
            body = report_body if report_body is not None else _fixture("report.json", cid)
            return httpx.Response(report_status, json=body, request=httpx.Request("POST", url))
        raise AssertionError(f"unexpected URL: {url}")

    monkeypatch.setattr(fakes.httpx, "post", fake_post)


def test_extract_posts_asr_artifact_to_llm(monkeypatch):
    calls = []
    _mock_llm(monkeypatch, calls=calls)
    case_id = client.post("/cases").json()["case_id"]
    _save_artifact(case_id, "asr", _fixture("transcript.json", case_id))

    out = fakes.run_stage("extract", case_id)
    assert out["case_id"] == case_id
    assert len(calls) == 1
    assert calls[0]["url"] == "http://llm:8000/run"
    assert calls[0]["json"]["case_id"] == case_id


def test_report_posts_extraction_labs_and_xray(monkeypatch):
    calls = []
    _mock_llm(monkeypatch, calls=calls)
    case_id = client.post("/cases").json()["case_id"]
    _save_artifact(case_id, "extract", _fixture("extraction.json", case_id))
    _save_artifact(case_id, "labs", _fixture("labs.json", case_id))
    _save_artifact(case_id, "xray", _fixture("xray.json", case_id))

    out = fakes.run_stage("report", case_id)
    assert out["case_id"] == case_id
    assert calls[0]["url"] == "http://llm:8000/report"
    assert calls[0]["json"]["extraction"]["case_id"] == case_id
    assert calls[0]["json"]["labs"]["case_id"] == case_id
    assert calls[0]["json"]["xray"]["case_id"] == case_id


def test_pipeline_with_real_llm_and_missing_optional_stages(monkeypatch):
    calls = []
    _mock_llm(monkeypatch, calls=calls)
    monkeypatch.setenv("LABS_FAKE", "0")   # labs fails -> artifact is missing -> report receives None
    case_id = client.post("/cases").json()["case_id"]
    task_id = client.post(f"/cases/{case_id}/process").json()["task_id"]

    task = client.get(f"/tasks/{task_id}").json()
    assert task["stages"]["extract"] == "done"
    assert task["stages"]["labs"] == "failed"
    assert task["stages"]["report"] == "done"
    assert task["status"] == "partial"

    report_call = next(c for c in calls if c["url"].endswith("/report"))
    assert report_call["json"]["labs"] is None
    assert report_call["json"]["xray"]["case_id"] == case_id
    assert client.get(f"/cases/{case_id}/report").json()["case_id"] == case_id


def test_extract_failure_skips_report(monkeypatch):
    _mock_llm(monkeypatch, extract_status=502, extract_body={"detail": "upstream error"})
    case_id = client.post("/cases").json()["case_id"]
    task_id = client.post(f"/cases/{case_id}/process").json()["task_id"]

    task = client.get(f"/tasks/{task_id}").json()
    assert task["stages"]["extract"] == "failed"
    assert task["stages"]["report"] == "skipped"
    assert task["status"] == "failed"


def test_bad_schema_fails(monkeypatch):
    _mock_llm(monkeypatch, extract_body={"case_id": "x", "nonsense": True})
    case_id = client.post("/cases").json()["case_id"]
    _save_artifact(case_id, "asr", _fixture("transcript.json", case_id))
    with pytest.raises(Exception):
        fakes.run_stage("extract", case_id)


def test_fake_mode_unchanged(monkeypatch):
    monkeypatch.setenv("LLM_FAKE", "1")
    case_id = client.post("/cases").json()["case_id"]
    assert fakes.run_stage("extract", case_id)["case_id"] == case_id
    assert fakes.run_stage("report", case_id)["case_id"] == case_id
