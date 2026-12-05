from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from src.db import AuditLog, SessionLocal
from src.main import app

client = TestClient(app)


@pytest.fixture(autouse=True)
def no_delay(monkeypatch):
    monkeypatch.setenv("FAKE_DELAY_S", "0")


def _ready_case() -> str:
    case_id = client.post("/cases").json()["case_id"]
    client.post(f"/cases/{case_id}/process")
    return case_id


def test_patch_report_updates_section_and_audits():
    case_id = _ready_case()
    r = client.patch(
        f"/cases/{case_id}/report",
        json={"sections": {"plan": {"text": "متابعة بعد أسبوع مع تحليل دم", "sources": ["seg:1"]}}},
    )
    assert r.status_code == 200
    body = r.json()
    assert body["sections"]["plan"]["text"] == "متابعة بعد أسبوع مع تحليل دم"
    assert body["sections"]["plan"]["sources"] == ["seg:1"]

    with SessionLocal() as db:
        actions = {row.action for row in db.query(AuditLog).filter(AuditLog.case_id == case_id).all()}
    assert "edit_report" in actions


def test_patch_report_rejects_bad_section_and_missing_sources():
    case_id = _ready_case()
    assert client.patch(
        f"/cases/{case_id}/report",
        json={"sections": {"nonexistent": {"text": "x", "sources": ["seg:1"]}}},
    ).status_code == 422

    assert client.patch(
        f"/cases/{case_id}/report",
        json={"sections": {"plan": {"text": "خطة بدون مصدر", "sources": []}}},
    ).status_code == 422


def test_approve_report_transitions_and_locks_signed_report():
    case_id = _ready_case()
    r1 = client.post(f"/cases/{case_id}/report/approve")
    assert r1.status_code == 200 and r1.json()["status"] == "reviewed"

    r2 = client.post(f"/cases/{case_id}/report/approve")
    assert r2.status_code == 200 and r2.json()["status"] == "signed"

    # already signed -> cannot approve again or downgrade or edit
    assert client.post(f"/cases/{case_id}/report/approve").status_code == 409
    assert client.post(f"/cases/{case_id}/report/approve", json={"status": "reviewed"}).status_code == 409
    assert client.patch(
        f"/cases/{case_id}/report",
        json={"sections": {"plan": {"text": "تعديل متأخر", "sources": ["seg:1"]}}},
    ).status_code == 409


def test_export_docx_returns_word_file():
    case_id = _ready_case()
    r = client.get(f"/cases/{case_id}/export?fmt=docx")
    assert r.status_code == 200
    assert r.headers["content-type"].startswith(
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
    )
    assert r.content[:2] == b"PK"


def test_export_pdf_mocked(monkeypatch):
    case_id = _ready_case()
    import src.main as main_mod

    def fake_export(report, out_dir, fmt="both"):
        pdf = Path(out_dir) / f"report_{case_id}.pdf"
        pdf.write_bytes(b"%PDF-1.4\n" + b"0" * 600)
        return {"pdf": pdf}

    monkeypatch.setattr(main_mod, "_load_report_exporter", lambda: (fake_export, RuntimeError))
    r = client.get(f"/cases/{case_id}/export?fmt=pdf")
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("application/pdf")
    assert r.content.startswith(b"%PDF-")


def test_cors_allows_local_frontend():
    r = client.options(
        "/cases",
        headers={"Origin": "http://localhost:3000", "Access-Control-Request-Method": "POST"},
    )
    assert r.status_code == 200
    assert r.headers.get("access-control-allow-origin") == "http://localhost:3000"
