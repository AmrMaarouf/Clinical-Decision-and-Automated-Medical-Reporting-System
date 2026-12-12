import uuid

import pytest
from fastapi.testclient import TestClient

from src.auth import get_current_user, hash_password
from src.db import AuditLog, SessionLocal, User
from src.main import app, oauth

client = TestClient(app)


@pytest.fixture(autouse=True)
def real_login(fake_login):
    """Google callbacks must not be replaced by the fake logged-in doctor."""
    app.dependency_overrides.pop(get_current_user, None)


def google_profile_for(monkeypatch, **profile):
    async def fake_authorize_access_token(request):
        return {"userinfo": profile}

    monkeypatch.setattr(oauth.google, "authorize_access_token", fake_authorize_access_token)


def callback():
    return client.get("/auth/google/callback", follow_redirects=False)


def unique_email():
    return f"google_{uuid.uuid4().hex[:8]}@example.test"


def test_new_google_account_is_created_inactive_and_needs_approval(monkeypatch):
    email = unique_email()
    google_profile_for(
        monkeypatch,
        sub="g-" + uuid.uuid4().hex,
        email=email.upper(),          # Google may return mixed case; we normalise it
        email_verified=True,
        name="New Doctor",
    )

    r = callback()
    assert r.status_code in (302, 307)
    assert r.headers["location"].endswith("/login?google_pending=1")

    with SessionLocal() as db:
        user = db.query(User).filter(User.email == email).first()
        assert user is not None
        assert user.role == "doctor"
        assert user.is_active is False
        assert user.password_hash is None
        assert user.google_subject
        assert user.email_verified_at is not None
        assert db.query(AuditLog).filter(AuditLog.action == "google_signup_pending").count() >= 1


def test_pending_account_still_gets_no_token(monkeypatch):
    email = unique_email()
    google_profile_for(monkeypatch, sub="g-" + uuid.uuid4().hex, email=email,
                       email_verified=True, name="Pending Doctor")
    assert callback().headers["location"].endswith("/login?google_pending=1")

    # A second attempt while still disabled must not log the user in.
    r = callback()
    assert r.headers["location"].endswith("/login?google_pending=1")


def test_active_user_is_logged_in_and_linked(monkeypatch):
    email = unique_email()
    with SessionLocal() as db:
        user = User(id="u" + uuid.uuid4().hex[:8], name="Linked Doctor", email=email,
                    password_hash=hash_password("correct-horse-123"), role="doctor")
        db.add(user)
        db.commit()

    subject = "g-" + uuid.uuid4().hex
    google_profile_for(monkeypatch, sub=subject, email=email,
                       email_verified=True, name="Linked Doctor")

    r = callback()
    assert "google_token=" in r.headers["location"]
    with SessionLocal() as db:
        stored = db.query(User).filter(User.email == email).first()
        assert stored.google_subject == subject
        assert stored.email_verified_at is not None


def test_account_approved_by_admin_can_then_sign_in(monkeypatch):
    email = unique_email()
    subject = "g-" + uuid.uuid4().hex
    google_profile_for(monkeypatch, sub=subject, email=email,
                       email_verified=True, name="Approved Doctor")
    callback()

    with SessionLocal() as db:
        db.query(User).filter(User.email == email).one().is_active = True
        db.commit()

    r = callback()
    assert "google_token=" in r.headers["location"]


def test_google_subject_of_another_identity_is_rejected(monkeypatch):
    email = unique_email()
    with SessionLocal() as db:
        user = User(id="u" + uuid.uuid4().hex[:8], name="Already Linked", email=email,
                    password_hash=hash_password("correct-horse-123"), role="doctor",
                    google_subject="g-original")
        db.add(user)
        db.commit()

    google_profile_for(monkeypatch, sub="g-other", email=email,
                       email_verified=True, name="Already Linked")
    assert callback().headers["location"].endswith("/login?google_error=1")


def test_changed_google_address_follows_the_stable_subject(monkeypatch):
    old_email = unique_email()
    subject = "g-" + uuid.uuid4().hex
    with SessionLocal() as db:
        db.add(
            User(
                id="u" + uuid.uuid4().hex[:8],
                name="Renamed Doctor",
                email=old_email,
                password_hash=hash_password("correct-horse-123"),
                role="doctor",
                google_subject=subject,
            )
        )
        db.commit()

    new_email = unique_email()
    google_profile_for(monkeypatch, sub=subject, email=new_email,
                       email_verified=True, name="Renamed Doctor")
    assert "google_token=" in callback().headers["location"]
    with SessionLocal() as db:
        user = db.query(User).filter(User.google_subject == subject).one()
        assert user.email == new_email


def test_unverified_email_is_rejected_without_creating_a_user(monkeypatch):
    email = unique_email()
    google_profile_for(monkeypatch, sub="g-" + uuid.uuid4().hex, email=email,
                       email_verified=False, name="Unverified")
    assert callback().headers["location"].endswith("/login?google_error=1")
    with SessionLocal() as db:
        assert db.query(User).filter(User.email == email).first() is None
