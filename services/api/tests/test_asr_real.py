"""ASR_FAKE=0: the api calls the asr service over HTTP. The call is mocked, no model needed."""
import json
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from src import fakes
from src.main import app

client = TestClient(app)
_HERE = Path(__file__).resolve()
# repo checkout: <root>/services/api/tests/ ; Docker image: /app/tests/
FIXTURE = next(
    p / "fixtures" / "v1" / "transcript.json"
    for p in _HERE.parents
    if (p / "fixtures" / "v1" / "transcript.json").exists()
)


@pytest.fixture(autouse=True)
def setup(monkeypatch, tmp_path):
    monkeypatch.setenv("FAKE_DELAY_S", "0")
    monkeypatch.setenv("UPLOAD_DIR", str(tmp_path))
    monkeypatch.setenv("ASR_FAKE", "0")
    monkeypatch.setenv("ASR_URL", "http://asr:8000")


def _case_with_audio(name="visit.wav", content=b"fake-audio-bytes"):
    case_id = client.post("/cases").json()["case_id"]
    r = client.post(f"/cases/{case_id}/audio", files={"file": (name, content, "audio/wav")})
    assert r.status_code == 201
    return case_id


def _mock_post(monkeypatch, status=200, body=None, calls=None):
    def fake_post(url, files=None, data=None, timeout=None):
        if calls is not None:
            calls.append({"url": url, "filename": files["file"][0],
                          "bytes": files["file"][1].read(), "data": data})
        payload = body if body is not None else json.loads(FIXTURE.read_text(encoding="utf-8"))
        payload = dict(payload, case_id=data["case_id"]) if isinstance(payload, dict) else payload
        return httpx.Response(status, json=payload, request=httpx.Request("POST", url))
    monkeypatch.setattr(fakes.httpx, "post", fake_post)


def test_asr_calls_service_with_uploaded_file(monkeypatch):
    calls = []
    _mock_post(monkeypatch, calls=calls)
    case_id = _case_with_audio()
    out = fakes.run_stage("asr", case_id)
    assert out["case_id"] == case_id
    assert calls[0]["url"] == "http://asr:8000/run"
    assert calls[0]["data"] == {"case_id": case_id}
    assert calls[0]["bytes"] == b"fake-audio-bytes"
    assert calls[0]["filename"] == "visit.wav"


def test_uses_latest_audio(monkeypatch):
    calls = []
    _mock_post(monkeypatch, calls=calls)
    case_id = _case_with_audio(content=b"first")
    client.post(f"/cases/{case_id}/audio", files={"file": ("second.wav", b"second", "audio/wav")})
    fakes.run_stage("asr", case_id)
    assert calls[0]["bytes"] == b"second"


def test_no_audio_uploaded_fails(monkeypatch):
    _mock_post(monkeypatch)
    case_id = client.post("/cases").json()["case_id"]
    with pytest.raises(FileNotFoundError):
        fakes.run_stage("asr", case_id)


def test_service_error_fails(monkeypatch):
    _mock_post(monkeypatch, status=503, body={"detail": "model files missing"})
    case_id = _case_with_audio()
    with pytest.raises(httpx.HTTPStatusError):
        fakes.run_stage("asr", case_id)


def test_bad_schema_fails(monkeypatch):
    _mock_post(monkeypatch, body={"case_id": "x", "nonsense": True})
    case_id = _case_with_audio()
    with pytest.raises(Exception):
        fakes.run_stage("asr", case_id)


def test_pipeline_with_real_asr(monkeypatch):
    _mock_post(monkeypatch)
    case_id = _case_with_audio()
    task_id = client.post(f"/cases/{case_id}/process").json()["task_id"]
    task = client.get(f"/tasks/{task_id}").json()
    assert task["stages"]["asr"] == "done"
    assert task["status"] == "done"
    assert client.get(f"/cases/{case_id}/artifacts/asr").json()["case_id"] == case_id


def test_pipeline_asr_without_upload_fails(monkeypatch):
    _mock_post(monkeypatch)
    case_id = client.post("/cases").json()["case_id"]
    task_id = client.post(f"/cases/{case_id}/process").json()["task_id"]
    task = client.get(f"/tasks/{task_id}").json()
    assert task["stages"]["asr"] == "failed"
    assert "no audio uploaded" in task["errors"]["asr"]
    # extract and report depend on asr, so they are skipped and nothing is produced
    assert task["stages"]["extract"] == "skipped"
    assert task["status"] == "failed"


def test_fake_mode_unchanged(monkeypatch):
    monkeypatch.setenv("ASR_FAKE", "1")
    case_id = client.post("/cases").json()["case_id"]
    assert fakes.run_stage("asr", case_id)["case_id"] == case_id
