"""Database layer: engine, session factory and the tables.

DATABASE_URL decides where data lives:
  - Docker / real use: postgresql+psycopg://postgres:<password>@postgres:5432/postgres
  - not set (tests, quick local runs): in-memory SQLite, so no Postgres is needed
"""
import os
from datetime import datetime, timezone

from sqlalchemy import JSON, DateTime, ForeignKey, String, create_engine
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, sessionmaker
from sqlalchemy.pool import StaticPool

DATABASE_URL = os.getenv("DATABASE_URL", "sqlite://")

if DATABASE_URL.startswith("sqlite"):
    # one shared connection, so the in-memory database survives across threads
    engine = create_engine(
        DATABASE_URL, connect_args={"check_same_thread": False}, poolclass=StaticPool
    )
else:
    engine = create_engine(DATABASE_URL, pool_pre_ping=True)

SessionLocal = sessionmaker(engine, expire_on_commit=False)


def _now() -> datetime:
    return datetime.now(timezone.utc)


class Base(DeclarativeBase):
    pass


class User(Base):
    """A person who can log in. `role` is "doctor" (uses cases) or "admin" (manages users)."""

    __tablename__ = "users"

    id: Mapped[str] = mapped_column(String(32), primary_key=True)
    name: Mapped[str] = mapped_column(String(80), index=True)
    password_hash: Mapped[str | None] = mapped_column(
    String(255), nullable=True
    )  # يسمح بحساب Google بدون كلمة مرور محلية

    email: Mapped[str | None] = mapped_column(
    String(255), unique=True, index=True, nullable=True
    )

    email_verified_at: Mapped[datetime | None] = mapped_column(
    DateTime(timezone=True), nullable=True
    )

    google_subject: Mapped[str | None] = mapped_column(
    String(255), unique=True, index=True, nullable=True
    )
    role: Mapped[str] = mapped_column(String(16), default="doctor")
    is_active: Mapped[bool] = mapped_column(default=True)       # switch off instead of deleting: the audit keeps the history
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)

class PasswordResetToken(Base):
    __tablename__ = "password_reset_tokens"

    id: Mapped[str] = mapped_column(String(32), primary_key=True)

    user_id: Mapped[str] = mapped_column(
        ForeignKey("users.id", ondelete="CASCADE"),
        index=True,
    )

    # خزّن Hash للرمز فقط، وليس الرمز الذي يصل للطبيب بالبريد
    token_hash: Mapped[str] = mapped_column(
        String(64), unique=True, index=True
    )

    expires_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), index=True
    )

    # يصبح له قيمة بعد استخدام الرابط، لمنع استعماله مرتين
    used_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_now
    )
class PasswordResetOtp(Base):
    __tablename__ = "password_reset_otps"

    id: Mapped[str] = mapped_column(String(32), primary_key=True)

    user_id: Mapped[str] = mapped_column(
        ForeignKey("users.id", ondelete="CASCADE"),
        index=True,
    )

    # لا تحفظ رقم OTP نفسه؛ خزّن الـhash فقط
    otp_hash: Mapped[str] = mapped_column(String(64))

    expires_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), index=True
    )

    attempts: Mapped[int] = mapped_column(default=0)
    used_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_now
    )
class AuditLog(Base):
    """One row per interesting action: who did what, on which case.

    No foreign key to users on purpose: a user row can be removed and the history must stay.
    Never store patient data, file names or passwords in `detail`.
    """

    __tablename__ = "audit_log"

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now, index=True)
    user_id: Mapped[str | None] = mapped_column(String(32), index=True)
    username: Mapped[str | None] = mapped_column(String(32))
    action: Mapped[str] = mapped_column(String(32), index=True)
    case_id: Mapped[str | None] = mapped_column(String(32), index=True)
    detail: Mapped[str | None] = mapped_column(String(255))


class Case(Base):
    """One doctor-patient visit, owned by the doctor who created it."""

    __tablename__ = "cases"

    id: Mapped[str] = mapped_column(String(32), primary_key=True)
    # users.id, but no foreign key: a case must survive its doctor's row being removed
    owner_id: Mapped[str] = mapped_column(String(32), index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)


class Task(Base):
    """One processing run of a case, with the state of each stage."""

    __tablename__ = "tasks"

    id: Mapped[str] = mapped_column(String(32), primary_key=True)
    case_id: Mapped[str] = mapped_column(ForeignKey("cases.id"), index=True)
    status: Mapped[str] = mapped_column(String(16))
    stages: Mapped[dict] = mapped_column(JSON)     # {"asr": "done", "extract": "running", ...}
    errors: Mapped[dict] = mapped_column(JSON, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)


class Artifact(Base):
    """The JSON output of one stage for one case (transcript, extraction, ...)."""

    __tablename__ = "artifacts"

    case_id: Mapped[str] = mapped_column(ForeignKey("cases.id"), primary_key=True)
    stage: Mapped[str] = mapped_column(String(16), primary_key=True)
    data: Mapped[dict] = mapped_column(JSON)


class UploadedFile(Base):
    """A file the doctor uploaded for a case (audio recording, lab report, x-ray)."""

    __tablename__ = "uploaded_files"

    id: Mapped[str] = mapped_column(String(32), primary_key=True)
    case_id: Mapped[str] = mapped_column(ForeignKey("cases.id"), index=True)
    kind: Mapped[str] = mapped_column(String(16))              # "audio" | "labs" | "xray"
    original_name: Mapped[str] = mapped_column(String(255))    # shown to the user, never used as a path
    stored_path: Mapped[str] = mapped_column(String(255))      # relative to UPLOAD_DIR
    size_bytes: Mapped[int] = mapped_column()
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)


def init_db() -> None:
    """Create the tables if they do not exist yet (no migrations tool for now).

    Note: this does NOT change tables that already exist. A database created before the
    users/audit tables and cases.owner_id existed needs either a fresh volume or:
        ALTER TABLE cases ADD COLUMN owner_id VARCHAR(32);
        CREATE INDEX ix_cases_owner_id ON cases (owner_id);
    """
    Base.metadata.create_all(engine)
