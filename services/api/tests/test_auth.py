import os
import uuid
from datetime import datetime, timedelta, timezone

import jwt
import pytest
from fastapi.testclient import TestClient

from src.auth import get_current_user, hash_password, jwt_secret, seed_admin, verify_password
from src.db import SessionLocal, User
from src.main import app

client = TestClient(app)
PASSWORD = "correct-horse-123"


@pytest.fixture(autouse=True)
def real_login(fake_login, monkeypatch):
    """Depends on fake_login so it runs after it, then switches the fake login off."""
    app.dependency_overrides.pop(get_current_user, None)
    monkeypatch.setenv("FAKE_DELAY_S", "0")


def make_user(role="doctor"):
    name = f"{role} {uuid.uuid4().hex[:6]}"
    email = f"{role}_{uuid.uuid4().hex[:6]}@example.test"
    with SessionLocal() as db:
        user = User(id="u" + uuid.uuid4().hex[:8], name=name, email=email,
                    password_hash=hash_password(PASSWORD), role=role)
        db.add(user)
        db.commit()
        return user.id, name, email


def login(email, password=PASSWORD):
    # OAuth2PasswordRequestForm keeps the form key name "username"; its value is our email.
    return client.post("/auth/login", data={"username": email, "password": password})


def headers(role="doctor"):
    _, _, email = make_user(role)
    return {"Authorization": f"Bearer {login(email).json()['access_token']}"}


def audit_rows(admin_headers):
    return client.get("/audit?limit=1000", headers=admin_headers).json()


# ------------------------------------------------------------------ passwords and login
def test_password_hashing():
    h1, h2 = hash_password("same-password-1"), hash_password("same-password-1")
    assert h1 != h2                                   # random salt
    assert verify_password("same-password-1", h1)
    assert not verify_password("other-password", h1)
    assert not verify_password("x", "not-a-hash")


def test_login_and_me():
    _, name, email = make_user("doctor")
    r = login(email)
    assert r.status_code == 200 and r.json()["token_type"] == "bearer"
    me = client.get("/auth/me", headers={"Authorization": f"Bearer {r.json()['access_token']}"}).json()
    assert me["name"] == name and me["role"] == "doctor"


def test_wrong_password_and_unknown_user_are_401_and_audited():
    _, _, email = make_user("doctor")
    assert login(email, "wrong-password-1").status_code == 401
    unknown_email = "nobody_" + uuid.uuid4().hex[:6] + "@example.test"
    assert login(unknown_email).status_code == 401
    rows = audit_rows(headers("admin"))
    assert any(r["action"] == "login_failed" and r["username"] == email for r in rows)


def test_disabled_user_loses_access():
    user_id, _, email = make_user("doctor")
    token = login(email).json()["access_token"]
    with SessionLocal() as db:
        db.get(User, user_id).is_active = False
        db.commit()
    assert client.get("/auth/me", headers={"Authorization": f"Bearer {token}"}).status_code == 401
    assert login(email).status_code == 401


# ------------------------------------------------------------------ tokens
def test_missing_garbage_and_expired_tokens_are_401():
    assert client.post("/cases").status_code == 401
    assert client.post("/cases", headers={"Authorization": "Bearer garbage"}).status_code == 401
    user_id, _, _ = make_user("doctor")
    expired = jwt.encode(
        {"sub": user_id, "role": "doctor", "exp": datetime.now(timezone.utc) - timedelta(minutes=1)},
        os.environ["JWT_SECRET"], algorithm="HS256")
    assert client.post("/cases", headers={"Authorization": f"Bearer {expired}"}).status_code == 401


# ------------------------------------------------------------------ who can see what
def test_a_doctor_cannot_see_another_doctors_case():
    a, b = headers(), headers()
    case_id = client.post("/cases", headers=a).json()["case_id"]
    task_id = client.post(f"/cases/{case_id}/process", headers=a).json()["task_id"]
    assert client.get(f"/cases/{case_id}/report", headers=a).status_code == 200

    for method, url in [("get", f"/cases/{case_id}/report"),
                        ("get", f"/cases/{case_id}/files"),
                        ("get", f"/cases/{case_id}/artifacts/asr"),
                        ("post", f"/cases/{case_id}/process"),
                        ("get", f"/tasks/{task_id}")]:
        assert getattr(client, method)(url, headers=b).status_code == 404, url
    r = client.post(f"/cases/{case_id}/audio", headers=b,
                    files={"file": ("visit.wav", b"RIFF data", "audio/wav")})
    assert r.status_code == 404


def test_list_cases_shows_only_my_cases():
    a, b = headers(), headers()
    mine = client.post("/cases", headers=a).json()["case_id"]
    other = client.post("/cases", headers=b).json()["case_id"]
    ids = [c["case_id"] for c in client.get("/cases", headers=a).json()]
    assert mine in ids and other not in ids


def test_admin_cannot_touch_cases_and_doctor_cannot_use_admin_endpoints():
    admin, doctor = headers("admin"), headers("doctor")
    case_id = client.post("/cases", headers=doctor).json()["case_id"]
    assert client.post("/cases", headers=admin).status_code == 403
    assert client.get("/cases", headers=admin).status_code == 403
    assert client.get(f"/cases/{case_id}/report", headers=admin).status_code == 403
    assert client.get("/audit", headers=doctor).status_code == 403
    assert client.get("/users", headers=doctor).status_code == 403
    assert client.post("/users", headers=doctor,
                       json={"name": "Doctor One", "email": "doctor@example.test", "password": "a-long-password", "role": "doctor"}).status_code == 403


# ------------------------------------------------------------------ users and audit
def test_admin_creates_users():
    admin = headers("admin")
    name = "new_" + uuid.uuid4().hex[:6]
    email = f"{name}@example.test"
    body = {"name": name, "email": email, "password": "a-long-password-1", "role": "doctor"}
    assert client.post("/users", headers=admin, json=body).status_code == 201
    assert client.post("/users", headers=admin, json=body).status_code == 409            # duplicate email
    assert client.post("/users", headers=admin, json=dict(body, email="other@example.test", password="short")).status_code == 422
    assert client.post("/users", headers=admin, json=dict(body, name="A", email="another@example.test")).status_code == 422
    assert login(email, "a-long-password-1").status_code == 200                          # email is the login identifier
    assert name in [u["name"] for u in client.get("/users", headers=admin).json()]


def test_audit_trail_of_a_case():
    admin, doctor = headers("admin"), headers("doctor")
    case_id = client.post("/cases", headers=doctor).json()["case_id"]
    client.post(f"/cases/{case_id}/process", headers=doctor)
    client.get(f"/cases/{case_id}/report", headers=doctor)
    client.get(f"/cases/{case_id}/artifacts/asr", headers=doctor)
    actions = {r["action"] for r in audit_rows(admin) if r["case_id"] == case_id}
    assert {"create_case", "process_case", "view_report", "view_artifact"} <= actions


def test_long_email_login_failed_is_truncated_in_audit():
    long_email = "long_user_" + "x" * 50 + "@example.test"
    assert login(long_email, "wrong-password-1").status_code == 401
    rows = audit_rows(headers("admin"))
    assert any(r["action"] == "login_failed" and r["username"] == long_email[:32] for r in rows)


def test_change_me_defaults_are_rejected(monkeypatch):
    monkeypatch.setenv("JWT_SECRET", "change_me_to_a_long_random_string_16_chars_min")
    with pytest.raises(RuntimeError):
        jwt_secret()

    with SessionLocal() as db:
        db.query(User).filter(User.role == "admin").delete()
        db.commit()
    monkeypatch.setenv("ADMIN_NAME", "Seed Admin")
    monkeypatch.setenv("ADMIN_EMAIL", "seed-admin@example.test")
    monkeypatch.setenv("ADMIN_PASSWORD", "change_me_10_chars_min")
    with pytest.raises(RuntimeError):
        seed_admin()


def test_login_rate_limit_returns_429(monkeypatch):
    monkeypatch.setenv("LOGIN_RATE_LIMIT", "3")
    monkeypatch.setenv("LOGIN_RATE_WINDOW_S", "60")
    _, _, email = make_user("doctor")
    for _ in range(3):
        assert login(email, "wrong-password-1").status_code == 401
    r = login(email, PASSWORD)
    assert r.status_code == 429
    assert int(r.headers["retry-after"]) >= 1


def test_admin_can_disable_user_and_cannot_disable_self():
    admin = headers("admin")
    doc_id, _, doc_email = make_user("doctor")
    doc_token = login(doc_email).json()["access_token"]

    assert client.delete(f"/users/{doc_id}", headers={"Authorization": f"Bearer {doc_token}"}).status_code == 403
    r = client.delete(f"/users/{doc_id}", headers=admin)
    assert r.status_code == 200 and r.json()["is_active"] is False
    assert client.get("/auth/me", headers={"Authorization": f"Bearer {doc_token}"}).status_code == 401
    assert login(doc_email).status_code == 401

    me_id = client.get("/auth/me", headers=admin).json()["id"]
    assert client.delete(f"/users/{me_id}", headers=admin).status_code == 400

    # permanent delete removes the row while keeping audit history
    assert client.delete(f"/users/{me_id}?permanent=true", headers=admin).status_code == 400
    perm = client.delete(f"/users/{doc_id}?permanent=true", headers=admin)
    assert perm.status_code == 200 and perm.json()["deleted"] == doc_id
    with SessionLocal() as db:
        assert db.get(User, doc_id) is None
