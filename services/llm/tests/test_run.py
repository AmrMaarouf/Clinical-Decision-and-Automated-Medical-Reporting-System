import json

from fastapi.testclient import TestClient
from mica_schemas import Extraction, Report

import src.main as main

client = TestClient(main.app)

TRANSCRIPT = {
    "case_id": "t001",
    "segments": [
        {"id": 0, "start": 0, "end": 1, "speaker": "S1", "role": "patient",
         "text": "عندي كحة من إمبارح."},
    ],
}


def test_run_fake_mode_returns_fixture(monkeypatch):
    monkeypatch.setenv("LLM_FAKE", "1")
    r = client.post("/run", json=TRANSCRIPT)
    assert r.status_code == 200
    body = r.json()
    Extraction.model_validate(body)
    assert body["case_id"] == "t001"


def test_run_real_mode_calls_extraction(monkeypatch):
    monkeypatch.setenv("LLM_FAKE", "0")
    seen = {}

    def fake_run(tr):
        seen["case_id"] = tr.case_id
        return Extraction(case_id=tr.case_id)

    monkeypatch.setattr(main, "run_extraction", fake_run)
    r = client.post("/run", json=TRANSCRIPT)
    assert r.status_code == 200 and seen["case_id"] == "t001"


def test_run_model_failure_returns_502(monkeypatch):
    monkeypatch.setenv("LLM_FAKE", "0")

    def boom(tr):
        raise ValueError("bad model output")

    monkeypatch.setattr(main, "run_extraction", boom)
    r = client.post("/run", json=TRANSCRIPT)
    assert r.status_code == 502
    assert "bad model output" in r.json()["detail"]


def test_run_rejects_invalid_transcript():
    r = client.post("/run", json={"case_id": "x"})
    assert r.status_code == 422
    
def test_report_fake_mode_returns_fixture(monkeypatch):
    monkeypatch.setenv("LLM_FAKE", "1")
    r = client.post("/report", json={"extraction": {"case_id": "t002"}})
    assert r.status_code == 200
    body = r.json()
    Report.model_validate(body)
    assert body["case_id"] == "t002"


def test_report_real_mode_calls_build_report(monkeypatch):
    monkeypatch.setenv("LLM_FAKE", "0")
    seen = {}
    sample = json.loads((main._fixtures_dir() / "report.json").read_text(encoding="utf-8"))

    def fake_build(ex, labs=None, xray=None):
        seen["case_id"] = ex.case_id
        seen["has_labs"] = labs is not None
        seen["has_xray"] = xray is not None
        data = dict(sample, case_id=ex.case_id)
        return Report.model_validate(data)

    monkeypatch.setattr(main, "build_report", fake_build)
    r = client.post("/report", json={"extraction": {"case_id": "t003"}})
    assert r.status_code == 200
    assert seen == {"case_id": "t003", "has_labs": False, "has_xray": False}


def test_report_failure_returns_502(monkeypatch):
    monkeypatch.setenv("LLM_FAKE", "0")

    def boom(ex, labs=None, xray=None):
        raise ValueError("narrative failed")

    monkeypatch.setattr(main, "build_report", boom)
    r = client.post("/report", json={"extraction": {"case_id": "t004"}})
    assert r.status_code == 502 and "narrative failed" in r.json()["detail"]


def test_report_rejects_invalid_payload():
    r = client.post("/report", json={"extraction": {"case_id": "t005"}, "unknown": 1})
    assert r.status_code == 422


def test_health_reports_llm_external(monkeypatch):
    monkeypatch.setenv("LLM_BASE_URL", "https://api.groq.com/openai/v1")
    r_ext = client.get("/health")
    assert r_ext.status_code == 200
    assert r_ext.json()["status"] == "ok"
    assert r_ext.json()["llm_external"] is True

    monkeypatch.setenv("LLM_BASE_URL", "http://ollama:11434/v1")
    r_loc = client.get("/health")
    assert r_loc.status_code == 200
    assert r_loc.json()["status"] == "ok"
    assert r_loc.json()["llm_external"] is False