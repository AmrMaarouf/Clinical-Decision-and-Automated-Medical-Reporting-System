
"""Tests for the ASR service endpoints (fake mode, mocked real mode, and input validation)."""
import io
import json
from pathlib import Path

from fastapi.testclient import TestClient
from mica_schemas import Transcript

from src.main import app


def test_run_fake_returns_valid_transcript(monkeypatch):
    monkeypatch.setenv("ASR_FAKE", "1")
    client = TestClient(app)
    r = client.post(
        "/run",
        data={"case_id": "c_test_01"},
        files={"file": ("sample.wav", b"RIFF0000WAVEfmt ", "audio/wav")},
    )
    assert r.status_code == 200
    tr = Transcript.model_validate(r.json())
    assert tr.case_id == "c_test_01"
    assert len(tr.segments) > 0


def test_run_rejects_bad_case_id(monkeypatch):
    monkeypatch.setenv("ASR_FAKE", "1")
    client = TestClient(app)
    r = client.post(
        "/run",
        data={"case_id": "../bad!"},
        files={"file": ("sample.wav", b"123", "audio/wav")},
    )
    assert r.status_code == 422


def test_run_rejects_bad_extension(monkeypatch):
    monkeypatch.setenv("ASR_FAKE", "1")
    client = TestClient(app)
    r = client.post(
        "/run",
        data={"case_id": "c_test_01"},
        files={"file": ("malware.exe", b"123", "application/octet-stream")},
    )
    assert r.status_code == 422


def test_run_real_mode_mocked(monkeypatch):
    monkeypatch.setenv("ASR_FAKE", "0")
    fx = json.loads(
        (Path(__file__).resolve().parents[3] / "fixtures" / "v1" / "transcript.json").read_text(encoding="utf-8")
    )
    fx["case_id"] = "c_mock_02"
    fake_tr = Transcript.model_validate(fx)

    import src.pipeline as pipeline_mod
    monkeypatch.setattr(pipeline_mod, "transcribe_audio_file", lambda path, case_id: fake_tr)

    client = TestClient(app)
    r = client.post(
        "/run",
        data={"case_id": "c_mock_02"},
        files={"file": ("sample.mp4", io.BytesIO(b"fakeaudio"), "video/mp4")},
    )
    assert r.status_code == 200
    assert Transcript.model_validate(r.json()).case_id == "c_mock_02"
