"""Tests for GET /cases/{case_id}/xray/gradcam (ownership, fake/upstream 404, PNG proxy, audit)."""
import uuid

import httpx
import pytest
from fastapi.testclient import TestClient

from src import main as main_mod
from src.auth import get_current_user, hash_password
from src.db import SessionLocal, User
from src.main import app

client = TestClient(app)
PASSWORD = "correct-horse-123"


@pytest.fixture(autouse=True)
def setup(fake_login, monkeypatch):
    app.dependency_overrides.pop(get_current_user, None)
    monkeypatch.setenv("FAKE_DELAY_S", "0")
    monkeypatch.setenv("XRAY_FAKE", "0")
    monkeypatch.setenv("XRAY_URL", "http://xray:8000")


def _auth_headers(role="doctor"):
    name = f"{role} {uuid.uuid4().hex[:6]}"
    email = f"{role}_{uuid.uuid4().hex[:6]}@example.test"
    with SessionLocal() as db:
        db.add(User(
            id="u" + uuid.uuid4().hex[:8],
            name=name,
            email=email,
            password_hash=hash_password(PASSWORD),
            role=role,
        ))
        db.commit()
    token = client.post("/auth/login", data={"username": email, "password": PASSWORD}).json()["access_token"]
    return {"Authorization": f"Bearer {token}"}


def test_gradcam_other_doctor_returns_404(monkeypatch):
    doc_a = _auth_headers("doctor")
    doc_b = _auth_headers("doctor")
    case_id = client.post("/cases", headers=doc_a).json()["case_id"]

    called = []
    monkeypatch.setattr(
        main_mod.httpx,
        "get",
        lambda url, timeout=None: called.append(url) or httpx.Response(200, content=b"png"),
    )

    r = client.get(f"/cases/{case_id}/xray/gradcam", headers=doc_b)
    assert r.status_code == 404
    assert called == []


def test_gradcam_fake_mode_returns_404(monkeypatch):
    monkeypatch.setenv("XRAY_FAKE", "1")
    doc = _auth_headers("doctor")
    case_id = client.post("/cases", headers=doc).json()["case_id"]

    r = client.get(f"/cases/{case_id}/xray/gradcam", headers=doc)
    assert r.status_code == 404


def test_gradcam_upstream_404_returns_404(monkeypatch):
    doc = _auth_headers("doctor")
    case_id = client.post("/cases", headers=doc).json()["case_id"]

    monkeypatch.setattr(
        main_mod.httpx,
        "get",
        lambda url, timeout=None: httpx.Response(404, request=httpx.Request("GET", url)),
    )

    r = client.get(f"/cases/{case_id}/xray/gradcam", headers=doc)
    assert r.status_code == 404


def test_gradcam_success_returns_png_and_audits(monkeypatch):
    doc = _auth_headers("doctor")
    admin = _auth_headers("admin")
    case_id = client.post("/cases", headers=doc).json()["case_id"]
    png_bytes = b"\x89PNG\r\n\x1a\nfake-gradcam"

    seen = []

    def fake_get(url, timeout=None):
        seen.append(url)
        return httpx.Response(200, content=png_bytes, request=httpx.Request("GET", url))

    monkeypatch.setattr(main_mod.httpx, "get", fake_get)

    r = client.get(f"/cases/{case_id}/xray/gradcam", headers=doc)
    assert r.status_code == 200
    assert r.headers["content-type"] == "image/png"
    assert r.content == png_bytes
    assert seen == [f"http://xray:8000/files/{case_id}/gradcam.png"]

    audit_rows = client.get("/audit?limit=1000", headers=admin).json()
    assert any(row["case_id"] == case_id and row["action"] == "view_gradcam" for row in audit_rows)
