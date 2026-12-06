"""Tests for the Labs OCR service endpoints (fake mode, mocked OCR on image, validation)."""
import io
import shutil

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient
from mica_schemas import Labs
from PIL import Image, ImageDraw, ImageFont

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


def _synthetic_cbc_png_bytes() -> bytes:
    img = Image.new("RGB", (1100, 420), "white")
    draw = ImageDraw.Draw(img)
    font = ImageFont.load_default(size=24)
    lines = [
        "Hemoglobin   10.2   g/dL      12.0 - 16.0",
        "WBC          7.1    10^3/uL   4.0 - 11.0",
        "PLT          250    10^3/uL   150 - 450",
        "RBC          4.1    10^6/uL   3.8 - 5.2",
        "HCT          31.5   %         36.0 - 46.0",
        "MCV          82     fL        80 - 100",
    ]
    y = 30
    for line in lines:
        draw.text((40, y), line, fill="black", font=font)
        y += 60
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


@pytest.mark.skipif(shutil.which("tesseract") is None, reason="tesseract binary not installed")
def test_run_synthetic_cbc_image_extracts_units_ranges_and_flags(monkeypatch):
    monkeypatch.setenv("LABS_FAKE", "0")
    r = TestClient(app).post(
        "/run",
        data={"case_id": "c_labs_synth"},
        files={"file": ("synthetic_cbc.png", _synthetic_cbc_png_bytes(), "image/png")},
    )
    assert r.status_code == 200
    labs = Labs.model_validate(r.json())
    by_name = {t.name_std: t for t in labs.tests}

    expected = {
        "HGB": (10.2, "g/dL", 12.0, 16.0, "low"),
        "WBC": (7.1, "10^3/uL", 4.0, 11.0, "normal"),
        "PLT": (250.0, "10^3/uL", 150.0, 450.0, "normal"),
        "RBC": (4.1, "10^6/uL", 3.8, 5.2, "normal"),
        "HCT": (31.5, "%", 36.0, 46.0, "low"),
        "MCV": (82.0, "fL", 80.0, 100.0, "normal"),
    }
    for name, (val, unit, lo, hi, flag) in expected.items():
        assert name in by_name
        t = by_name[name]
        assert t.value == pytest.approx(val)
        assert t.unit == unit
        assert t.ref_low == pytest.approx(lo)
        assert t.ref_high == pytest.approx(hi)
        assert t.flag == flag
        assert t.ref_source == "printed"


def test_plausibility_check_hct_231_5(monkeypatch):
    monkeypatch.setenv("LABS_FAKE", "0")
    import src.main as main_mod

    fake_words = [
        {"text": "HCT", "confidence": 94.0, "left": 10, "top": 20, "width": 40, "height": 20},
        {"text": "231.5", "confidence": 88.0, "left": 80, "top": 20, "width": 50, "height": 20},
        {"text": "%", "confidence": 90.0, "left": 140, "top": 20, "width": 15, "height": 20},
        {"text": "36.0", "confidence": 91.0, "left": 180, "top": 20, "width": 35, "height": 20},
        {"text": "-", "confidence": 91.0, "left": 220, "top": 20, "width": 10, "height": 20},
        {"text": "46.0", "confidence": 91.0, "left": 235, "top": 20, "width": 35, "height": 20},
    ]
    monkeypatch.setattr(main_mod, "extract_words", lambda image, psm=6: fake_words)

    r = TestClient(app).post(
        "/run",
        data={"case_id": "c_labs_plaus"},
        files={"file": ("hct.png", _sample_png_bytes(), "image/png")},
    )
    assert r.status_code == 200
    labs = Labs.model_validate(r.json())
    assert len(labs.tests) == 1
    t = labs.tests[0]
    assert t.name_std == "HCT"
    assert t.value == 231.5
    assert t.flag == "unknown"
    assert t.needs_review is True
    assert any("قيمة غير منطقية، راجع صورة التحليل" in w for w in labs.warnings)
    assert any("31.5" in w for w in labs.warnings)


def test_normalize_unit_fl_variants():
    from src.ocr import normalize_unit

    for variant in ("fl", "FL", "f1", "fI", "f|", "ft"):
        assert normalize_unit(variant) == "fL"
    assert normalize_unit("unknown_unit") is None
