"""XRAY_FAKE=0: the api calls the xray service over HTTP. The call is mocked, no model needed."""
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
    p / "fixtures" / "v1" / "xray.json"
    for p in _HERE.parents
    if (p / "fixtures" / "v1" / "xray.json").exists()
)


@pytest.fixture(autouse=True)
def setup(monkeypatch, tmp_path):
    monkeypatch.setenv("FAKE_DELAY_S", "0")
    monkeypatch.setenv("UPLOAD_DIR", str(tmp_path))
    monkeypatch.setenv("XRAY_FAKE", "0")
    monkeypatch.setenv("XRAY_URL", "http://xray:8000")


def _case_with_xray(name="chest.png", content=b"fake-image-bytes"):
    case_id = client.post("/cases").json()["case_id"]
    r = client.post(f"/cases/{case_id}/xray", files={"file": (name, content, "image/png")})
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


def test_xray_calls_service_with_uploaded_file(monkeypatch):
    calls = []
    _mock_post(monkeypatch, calls=calls)
    case_id = _case_with_xray()
    out = fakes.run_stage("xray", case_id)
    assert out["case_id"] == case_id
    assert calls[0]["url"] == "http://xray:8000/run"
    assert calls[0]["data"] == {"case_id": case_id}
    assert calls[0]["bytes"] == b"fake-image-bytes"
    assert calls[0]["filename"] == "chest.png"


def test_uses_latest_xray(monkeypatch):
    calls = []
    _mock_post(monkeypatch, calls=calls)
    case_id = _case_with_xray(content=b"first")
    client.post(f"/cases/{case_id}/xray", files={"file": ("second.png", b"second", "image/png")})
    fakes.run_stage("xray", case_id)
    assert calls[0]["bytes"] == b"second"


def test_no_xray_uploaded_fails(monkeypatch):
    _mock_post(monkeypatch)
    case_id = client.post("/cases").json()["case_id"]
    with pytest.raises(FileNotFoundError):
        fakes.run_stage("xray", case_id)


def test_service_error_fails(monkeypatch):
    _mock_post(monkeypatch, status=503, body={"detail": "model files missing"})
    case_id = _case_with_xray()
    with pytest.raises(httpx.HTTPStatusError):
        fakes.run_stage("xray", case_id)


def test_bad_schema_fails(monkeypatch):
    _mock_post(monkeypatch, body={"case_id": "x", "nonsense": True})
    case_id = _case_with_xray()
    with pytest.raises(Exception):
        fakes.run_stage("xray", case_id)


def test_pipeline_with_real_xray(monkeypatch):
    _mock_post(monkeypatch)
    case_id = _case_with_xray()
    task_id = client.post(f"/cases/{case_id}/process").json()["task_id"]
    task = client.get(f"/tasks/{task_id}").json()
    assert task["stages"]["xray"] == "done"
    assert task["status"] == "done"
    assert client.get(f"/cases/{case_id}/artifacts/xray").json()["case_id"] == case_id


def test_pipeline_xray_without_upload_is_partial(monkeypatch):
    _mock_post(monkeypatch)
    case_id = client.post("/cases").json()["case_id"]
    task_id = client.post(f"/cases/{case_id}/process").json()["task_id"]
    task = client.get(f"/tasks/{task_id}").json()
    assert task["stages"]["xray"] == "failed"
    assert "no x-ray uploaded" in task["errors"]["xray"]
    assert task["status"] == "partial"


def test_fake_mode_unchanged(monkeypatch):
    monkeypatch.setenv("XRAY_FAKE", "1")
    case_id = client.post("/cases").json()["case_id"]
    assert fakes.run_stage("xray", case_id)["case_id"] == case_id
