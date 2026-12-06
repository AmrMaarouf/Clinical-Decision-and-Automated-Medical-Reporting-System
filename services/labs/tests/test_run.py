"""Tests for the Labs OCR service endpoints (fake mode, mocked OCR on image, validation)."""
import cv2
import numpy as np
from fastapi.testclient import TestClient
from mica_schemas import Labs

from src.main import app


def _sample_png_bytes() -> bytes:
    img = np.full((120, 320, 3), 255, dtype=np.uint8)
    ok, buf = cv2.imencode(".png", img)
    assert ok
    return buf.tobytes()


def test_health():
    r = TestClient(app).get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["service"] == "labs" and body["status"] == "ok" and "fake" in body


def test_run_fake_returns_valid_labs(monkeypatch):
    monkeypatch.setenv("LABS_FAKE", "1")
    r = TestClient(app).post(
        "/run",
        data={"case_id": "c_labs_01"},
        files={"file": ("cbc.png", b"fake", "image/png")},
    )
    assert r.status_code == 200
    labs = Labs.model_validate(r.json())
    assert labs.case_id == "c_labs_01"
    assert labs.source_file == "cbc.png"
    assert len(labs.tests) > 0


def test_run_real_mode_with_sample_image(monkeypatch):
    monkeypatch.setenv("LABS_FAKE", "0")
    import src.main as main_mod

    fake_words = [
        {"text": "Hemoglobin", "confidence": 95.0, "left": 10, "top": 20, "width": 80, "height": 20},
        {"text": "10.2", "confidence": 92.0, "left": 120, "top": 20, "width": 40, "height": 20},
    ]
    monkeypatch.setattr(main_mod, "extract_words", lambda image, psm=6: fake_words)

    r = TestClient(app).post(
        "/run",
        data={"case_id": "c_labs_02"},
        files={"file": ("cbc.png", _sample_png_bytes(), "image/png")},
    )
    assert r.status_code == 200
    labs = Labs.model_validate(r.json())
    assert labs.case_id == "c_labs_02"
    assert labs.source_file == "cbc.png"
    assert len(labs.tests) == 1
    t = labs.tests[0]
    assert t.name_std == "HGB"
    assert t.value == 10.2
    assert t.flag == "unknown"
    assert t.needs_review is True
    assert t.ocr_confidence == 0.92


def test_run_rejects_empty_file(monkeypatch):
    monkeypatch.setenv("LABS_FAKE", "0")
    r = TestClient(app).post(
        "/run",
        data={"case_id": "c_labs_03"},
        files={"file": ("empty.png", b"", "image/png")},
    )
    assert r.status_code == 400
