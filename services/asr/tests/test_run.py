"""Tests for the ASR service endpoints (fake mode, mocked real mode, and input validation)."""
import io
import json
from pathlib import Path

from fastapi.testclient import TestClient
from mica_schemas import Transcript

from src.main import _fixtures_dir, app


def _post(client: TestClient, data=b"RIFF0000WAVEfmt ", case_id="c_test_01", filename="sample.wav", ctype="audio/wav"):
    return client.post("/run", data={"case_id": case_id}, files={"file": (filename, data, ctype)})


def test_run_fake_returns_valid_transcript(monkeypatch):
    monkeypatch.setenv("ASR_FAKE", "1")
    r = _post(TestClient(app))
    assert r.status_code == 200
    tr = Transcript.model_validate(r.json())
    assert tr.case_id == "c_test_01"
    assert len(tr.segments) > 0


def test_run_rejects_empty_file(monkeypatch):
    monkeypatch.setenv("ASR_FAKE", "1")
    assert _post(TestClient(app), data=b"").status_code == 400


def test_run_rejects_bad_case_id(monkeypatch):
    monkeypatch.setenv("ASR_FAKE", "1")
    assert _post(TestClient(app), case_id="../bad!").status_code == 422


def test_run_rejects_bad_extension(monkeypatch):
    monkeypatch.setenv("ASR_FAKE", "1")
    assert _post(TestClient(app), filename="malware.exe", ctype="application/octet-stream").status_code == 422


def test_run_requires_file(monkeypatch):
    monkeypatch.setenv("ASR_FAKE", "1")
    assert TestClient(app).post("/run", data={"case_id": "c1"}).status_code == 422


def test_run_real_mode_mocked(monkeypatch):
    monkeypatch.setenv("ASR_FAKE", "0")
    fx = json.loads((_fixtures_dir() / "transcript.json").read_text(encoding="utf-8"))
    fx["case_id"] = "c_mock_02"
    fake_tr = Transcript.model_validate(fx)

    import src.pipeline as pipeline_mod
    monkeypatch.setattr(pipeline_mod, "transcribe_audio_file", lambda path, case_id: fake_tr)

    r = _post(TestClient(app), data=io.BytesIO(b"fakeaudio"), case_id="c_mock_02", filename="sample.mp4", ctype="video/mp4")
    assert r.status_code == 200
    assert Transcript.model_validate(r.json()).case_id == "c_mock_02"


def test_diarization_load_failure_logs_warning_and_returns_none(monkeypatch, caplog):
    import logging
    import sys
    import types
    import src.pipeline as pipeline_mod

    monkeypatch.setenv("HF_TOKEN", "hf_test_token")
    monkeypatch.setattr(pipeline_mod, "_diar_pipe", None)

    fake_pyannote = types.ModuleType("pyannote")
    fake_audio = types.ModuleType("pyannote.audio")

    class FailingPipeline:
        @staticmethod
        def from_pretrained(*args, **kwargs):
            raise RuntimeError("hub unreachable")

    fake_audio.Pipeline = FailingPipeline
    monkeypatch.setitem(sys.modules, "pyannote", fake_pyannote)
    monkeypatch.setitem(sys.modules, "pyannote.audio", fake_audio)

    with caplog.at_level(logging.WARNING, logger="asr"):
        res = pipeline_mod._get_diar()

    assert res is None
    assert "Failed to load pyannote diarization pipeline" in caplog.text
