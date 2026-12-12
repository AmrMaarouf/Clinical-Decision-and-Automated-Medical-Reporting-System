"""Passwords, JWT tokens, "who is asking?", the audit-log helper and the first admin.

- Passwords are stored as scrypt hashes (Python standard library), never as text.
- A login gives a JWT signed with JWT_SECRET. The client sends it as `Authorization: Bearer <token>`.
- Every request loads the user from the database, so a disabled user stops working at once.
"""
import hashlib
import hmac
import os
import threading
import time
import uuid
from collections import defaultdict, deque
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

import jwt
from fastapi import Depends, HTTPException
from fastapi.security import OAuth2PasswordBearer

from .db import AuditLog, SessionLocal, User

ALGORITHM = "HS256"
SCRYPT = dict(n=2**14, r=8, p=1, dklen=32)
MIN_PASSWORD_LENGTH = 10
oauth2_scheme = OAuth2PasswordBearer(tokenUrl="/auth/login")   # gives the "Authorize" button in /docs


@dataclass(frozen=True)
class CurrentUser:
    id: str
    name: str
    role: str          # "doctor" | "admin"


# ---------------------------------------------------------------- passwords
def hash_password(password: str) -> str:
    salt = os.urandom(16)
    digest = hashlib.scrypt(password.encode("utf-8"), salt=salt, **SCRYPT)
    return f"scrypt${salt.hex()}${digest.hex()}"


def verify_password(password: str, stored: str) -> bool:
    try:
        _, salt_hex, hash_hex = stored.split("$")
        digest = hashlib.scrypt(password.encode("utf-8"), salt=bytes.fromhex(salt_hex), **SCRYPT)
    except ValueError:
        return False
    return hmac.compare_digest(digest.hex(), hash_hex)


# Checked when the email does not exist, so a wrong email takes as long as a wrong password.
DUMMY_HASH = hash_password("not-a-real-password")


# ---------------------------------------------------------------- tokens
def jwt_secret() -> str:
    secret = os.getenv("JWT_SECRET", "")
    if len(secret) < 16 or secret.lower().startswith("change_me"):
        raise RuntimeError(
            "JWT_SECRET is missing, placeholder, or too short (at least 16 random characters). Add it to .env: "
            'python -c "import secrets; print(secrets.token_hex(32))"'
        )
    return secret


def create_token(user) -> str:
    """`user` is a row of the users table (needs .id and .role)."""
    now = datetime.now(timezone.utc)
    minutes = int(os.getenv("JWT_EXPIRE_MINUTES", "480"))
    claims = {"sub": user.id, "role": user.role, "iat": now, "exp": now + timedelta(minutes=minutes)}
    return jwt.encode(claims, jwt_secret(), algorithm=ALGORITHM)


# ---------------------------------------------------------------- who is asking
def _unauthorized(detail: str) -> HTTPException:
    return HTTPException(status_code=401, detail=detail, headers={"WWW-Authenticate": "Bearer"})


def get_current_user(token: str = Depends(oauth2_scheme)) -> CurrentUser:
    try:
        claims = jwt.decode(token, jwt_secret(), algorithms=[ALGORITHM], options={"require": ["exp", "sub"]})
    except jwt.PyJWTError:
        raise _unauthorized("invalid or expired token")
    with SessionLocal() as db:
        user = db.get(User, str(claims["sub"]))
    if user is None or not user.is_active:
        raise _unauthorized("user not found or disabled")
    return CurrentUser(id=user.id, name=user.name, role=user.role)


def require_role(role: str):
    def dependency(user: CurrentUser = Depends(get_current_user)) -> CurrentUser:
        if user.role != role:
            raise HTTPException(status_code=403, detail=f"this needs the '{role}' role")
        return user
    return dependency


require_doctor = require_role("doctor")
require_admin = require_role("admin")

# ---------------------------------------------------------------- login rate limit
_login_lock = threading.Lock()
_login_attempts: dict[str, deque[float]] = defaultdict(deque)


def check_login_rate_limit(key: str) -> None:
    """Sliding-window rate limit for /auth/login (LOGIN_RATE_LIMIT attempts per LOGIN_RATE_WINDOW_S)."""
    limit = int(os.getenv("LOGIN_RATE_LIMIT", "10"))
    window = float(os.getenv("LOGIN_RATE_WINDOW_S", "60"))
    if limit <= 0 or window <= 0:
        return
    now = time.monotonic()
    cutoff = now - window
    with _login_lock:
        attempts = _login_attempts[key]
        while attempts and attempts[0] <= cutoff:
            attempts.popleft()
        if len(attempts) >= limit:
            retry_after = max(1, int(window - (now - attempts[0])))
            raise HTTPException(
                status_code=429,
                detail="too many login attempts, try again later",
                headers={"Retry-After": str(retry_after)},
            )
        attempts.append(now)


def reset_login_rate_limit() -> None:
    with _login_lock:
        _login_attempts.clear()


# ---------------------------------------------------------------- audit log
def audit(db, action: str, user=None, username: str | None = None, case_id: str | None = None,
          detail: str | None = None) -> None:
    """Add one row to the audit log. The caller commits, so the log row and the action are saved together.
    Never put patient data, file names or passwords in `detail`."""
    raw_username = user.name if user else username
    db.add(AuditLog(
        user_id=user.id if user else None,
        username=raw_username[:32] if raw_username else None,
        action=action,
        case_id=case_id,
        detail=detail[:255] if detail else None,
    ))


# ---------------------------------------------------------------- first admin
def seed_admin() -> None:
    """Create the first admin from ADMIN_NAME / ADMIN_EMAIL, only if there is no admin yet."""
    name = os.getenv("ADMIN_NAME", "").strip()
    email = os.getenv("ADMIN_EMAIL", "").strip().lower()
    password = os.getenv("ADMIN_PASSWORD", "")
    with SessionLocal() as db:
        if db.query(User).filter(User.role == "admin").first() is not None:
            return
        if not name or not email or not password:
            print("WARNING: there is no admin user yet. Set ADMIN_NAME, ADMIN_EMAIL and ADMIN_PASSWORD in .env and restart.")
            return
        if len(password) < MIN_PASSWORD_LENGTH or password.lower().startswith("change_me"):
            raise RuntimeError(
                f"ADMIN_PASSWORD must be at least {MIN_PASSWORD_LENGTH} characters and not a 'change_me' placeholder"
            )
        db.add(
            User(
            id="u" + uuid.uuid4().hex[:8],
            name=name,
            email=email,
            password_hash=hash_password(password),
            role="admin",
            )
            )
        db.commit()
