import copy
import json
import logging
import os
import shutil
import sys
import tempfile
import threading
import time
import uuid
import hashlib
import secrets
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Literal

from authlib.integrations.starlette_client import OAuth
from fastapi.responses import RedirectResponse
from starlette.middleware.sessions import SessionMiddleware

import httpx
from fastapi import BackgroundTasks, Depends, FastAPI, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response
from fastapi.security import OAuth2PasswordRequestForm
from mica_schemas.report import Report, Sections
from pydantic import BaseModel, Field, ValidationError
from sqlalchemy import delete, or_, select
from sqlalchemy.exc import IntegrityError
from starlette.concurrency import run_in_threadpool
from .db import PasswordResetOtp
from .email_service import send_password_reset_otp

from .auth import (
    DUMMY_HASH,
    MIN_PASSWORD_LENGTH,
    CurrentUser,
    audit,
    check_login_rate_limit,
    create_token,
    hash_password,
    get_current_user,
    require_admin,
    require_doctor,
    seed_admin,
    verify_password,
)
from .db import AuditLog, Artifact, Case, SessionLocal, Task, UploadedFile, User, init_db
from .fakes import STAGES, is_fake
from .pipeline import run_pipeline
from .storage import (
    cleanup_expired_artifacts,
    cleanup_expired_uploads,
    save_upload,
    upload_dir,
)

SERVICE = "api"
log = logging.getLogger(SERVICE)
app = FastAPI(title=f"mica-{SERVICE}")

app.add_middleware(
    SessionMiddleware,
    secret_key=os.getenv("JWT_SECRET"),
    same_site="lax",
    https_only=False,
)

oauth = OAuth()
oauth.register(
    name="google",
    client_id=os.getenv("GOOGLE_CLIENT_ID"),
    client_secret=os.getenv("GOOGLE_CLIENT_SECRET"),
    server_metadata_url="https://accounts.google.com/.well-known/openid-configuration",
    client_kwargs={"scope": "openid email profile"},
)

_cors_origins = [
    origin.strip()
    for origin in os.getenv("CORS_ORIGINS", "http://localhost:3000,http://localhost:5173").split(",")
    if origin.strip()
]
if _cors_origins:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=_cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

init_db()       # create the tables on startup if they are missing
seed_admin()    # first admin from ADMIN_USERNAME / ADMIN_PASSWORD, only if there is none yet
with SessionLocal() as _db:
    _removed_files = cleanup_expired_uploads(_db)
    _removed_artifacts = cleanup_expired_artifacts(_db)
    if _removed_files or _removed_artifacts:
        audit(
            _db,
            "retention_cleanup",
            detail=f"startup removed {_removed_files} files, {_removed_artifacts} artifacts",
        )
        _db.commit()


def _cleanup_interval_minutes() -> float:
    return float(os.getenv("CLEANUP_INTERVAL_MIN", "60"))


def _periodic_cleanup_loop(interval_s: float) -> None:
    while True:
        time.sleep(interval_s)
        try:
            with SessionLocal() as db:
                removed_files = cleanup_expired_uploads(db)
                removed_artifacts = cleanup_expired_artifacts(db)
                if removed_files or removed_artifacts:
                    audit(
                        db,
                        "retention_cleanup",
                        detail=f"periodic removed {removed_files} files, {removed_artifacts} artifacts",
                    )
                    db.commit()
        except Exception:
            log.exception("periodic retention cleanup failed")


_interval_min = _cleanup_interval_minutes()
if _interval_min > 0:
    threading.Thread(
        target=_periodic_cleanup_loop,
        args=(_interval_min * 60.0,),
        daemon=True,
        name="retention-cleanup",
    ).start()


@app.get("/health")
def health():
    return {
        "service": SERVICE,
        "status": "ok",
        "fake": os.getenv("API_FAKE", "1") == "1",
    }


# ------------------------------------------------------------------ login
@app.post("/auth/login")
def login(request: Request, form: OAuth2PasswordRequestForm = Depends()):
    """email + password in, a bearer token out. Wrong user and wrong password both give 401."""
    check_login_rate_limit(request.client.host if request.client else "unknown")
    with SessionLocal() as db:
        email = form.username.strip().lower()
        user = db.query(User).filter(User.email == email).first()
        # Always run a hash check so an unknown email is not faster than a wrong password.
        password_ok = verify_password(
            form.password,
            user.password_hash if user and user.password_hash else DUMMY_HASH,
        )
        if user is None or not password_ok:
            audit(db, "login_failed", username=form.username[:32])
            db.commit()
            raise HTTPException(
                status_code=401,
                detail="incorrect email or password",
                headers={"WWW-Authenticate": "Bearer"},
            )
        if not user.is_active:
            audit(db, "login_failed", username=user.name, detail="account disabled")
            db.commit()
            raise HTTPException(
                status_code=401,
                detail="incorrect email or password",
                headers={"WWW-Authenticate": "Bearer"},
            )
        token = create_token(user)
        audit(db, "login", user=user)
        db.commit()
    return {"access_token": token, "token_type": "bearer"}


@app.get("/auth/me")
def me(user: CurrentUser = Depends(get_current_user)):
    return {"id": user.id, "name": user.name, "role": user.role}

@app.get("/auth/google/login")
async def google_login(request: Request):
    return await oauth.google.authorize_redirect(
        request,
        os.getenv("GOOGLE_REDIRECT_URI"),
        prompt="select_account",
    )


def _public_url() -> str:
    return os.getenv("APP_PUBLIC_URL", "http://localhost:3000").rstrip("/")


def _google_redirect(param: str) -> RedirectResponse:
    """Send the browser to the login page with a single status flag (?google_error / ?google_pending).

    It must target /login directly: the SPA catch-all redirects "/" to "/login" and would drop
    the query string, so the message would never be shown.
    """
    return RedirectResponse(f"{_public_url()}/login?{param}=1")


@app.get("/auth/google/callback")
async def google_callback(request: Request):
    try:
        token = await oauth.google.authorize_access_token(request)
        profile = token["userinfo"]
    except Exception:
        return _google_redirect("google_error")

    email = (profile.get("email") or "").strip().lower()
    google_subject = (profile.get("sub") or "").strip()

    # Google tells us whether the address is verified; never trust an unverified one.
    if not email or not google_subject or profile.get("email_verified") is False:
        return _google_redirect("google_error")

    now = datetime.now(timezone.utc)
    with SessionLocal() as db:
        user = db.query(User).filter(User.email == email).first()
        if user is None:
            # The same Google account may have changed its address; `sub` is the stable identity.
            user = db.query(User).filter(User.google_subject == google_subject).first()
            if user is not None:
                user.email = email
                user.email_verified_at = now

        if user is None:
            # Self-registration: create a doctor account that stays disabled until an admin approves it.
            # password_hash is NULL on purpose: this account can only sign in through Google.
            raw_name = (profile.get("name") or "").strip() or email.split("@")[0]
            db.add(
                User(
                    id="u" + uuid.uuid4().hex[:8],
                    name=raw_name[:80],
                    email=email,
                    password_hash=None,
                    role="doctor",
                    is_active=False,
                    email_verified_at=now,
                    google_subject=google_subject,
                )
            )
            audit(
                db,
                "google_signup_pending",
                username=raw_name[:32],
                detail="awaiting admin approval",
            )
            try:
                db.commit()
            except IntegrityError:
                db.rollback()   # another callback created the same email first
            return _google_redirect("google_pending")

        # An account can be linked to one Google identity only.
        if user.google_subject and user.google_subject != google_subject:
            return _google_redirect("google_error")

        # Disabled accounts (pending approval, or switched off by an admin) never get a token.
        if not user.is_active:
            return _google_redirect("google_pending")

        user.google_subject = google_subject
        user.email_verified_at = now
        jwt_token = create_token(user)
        audit(db, "google_login", user=user)
        db.commit()

    return RedirectResponse(f"{_public_url()}?google_token={jwt_token}")


# ------------------------------------------------------------------ users (admin only)
class NewUser(BaseModel):
    name: str = Field(min_length=2, max_length=80)
    email: str = Field(min_length=5, max_length=255)
    password: str = Field(min_length=MIN_PASSWORD_LENGTH, max_length=256)
    role: Literal["doctor", "admin"] = "doctor"


@app.post("/users", status_code=201)
def create_user(body: NewUser, admin: CurrentUser = Depends(require_admin)):
    with SessionLocal() as db:
        email = body.email.strip().lower()

        if db.query(User).filter(User.email == email).first() is not None:
            raise HTTPException(status_code=409, detail="email already taken")
        user = User(
            id="u" + uuid.uuid4().hex[:8],
            name=body.name.strip(),
            email=email,
            password_hash=hash_password(body.password),
            role=body.role,
        )
        db.add(user)
        audit(db, "create_user", user=admin, detail=f"new {body.role} '{body.name}'")
        try:
            db.commit()
        except IntegrityError:
            db.rollback()
            raise HTTPException(status_code=409, detail="email already taken")
    return {
        "id": user.id,
        "name": user.name,
        "email": user.email,
        "role": user.role,
        "is_active": user.is_active,
        "has_password": user.password_hash is not None,
    }


@app.get("/users")
def list_users(admin: CurrentUser = Depends(require_admin)):
    with SessionLocal() as db:
        rows = db.query(User).order_by(User.name).all()
        return [
            {
                "id": u.id,
                "name": u.name,
                "email": u.email,
                "role": u.role,
                "is_active": u.is_active,
                "has_password": u.password_hash is not None,
                "created_at": u.created_at.isoformat(),
            }
            for u in rows
        ]


class UserStatusPatch(BaseModel):
    is_active: bool


class UserProfilePatch(BaseModel):
    name: str = Field(min_length=2, max_length=80)
    email: str = Field(min_length=5, max_length=255)

@app.patch("/users/{user_id}/profile")
def update_user_profile(
    user_id: str,
    body: UserProfilePatch,
    admin: CurrentUser = Depends(require_admin),
):
    email = body.email.strip().lower()
    name = body.name.strip()

    with SessionLocal() as db:
        user = db.get(User, user_id)
        if user is None:
            raise HTTPException(status_code=404, detail="user not found")

        duplicate_email = (
            db.query(User)
            .filter(User.email == email, User.id != user_id)
            .first()
        )

        if duplicate_email is not None:
            raise HTTPException(status_code=409, detail="email already taken")

        user.name = name
        user.email = email

        audit(db, "update_user_profile", user=admin, detail=f"updated '{name}'")
        db.commit()

        return {
            "id": user.id,
            "name": user.name,
            "email": user.email,
            "role": user.role,
            "is_active": user.is_active,
        }


@app.patch("/users/{user_id}")
def update_user_status(user_id: str, body: UserStatusPatch, admin: CurrentUser = Depends(require_admin)):
    if user_id == admin.id and not body.is_active:
        raise HTTPException(status_code=400, detail="cannot disable your own account")
    with SessionLocal() as db:
        user = db.get(User, user_id)
        if user is None:
            raise HTTPException(status_code=404, detail="user not found")
        user.is_active = body.is_active
        action = "enable_user" if body.is_active else "disable_user"
        audit(db, action, user=admin, detail=f"{action} '{user.name}'")
        db.commit()
        return {
            "id": user.id,
            "name": user.name,
            "email": user.email,
            "role": user.role,
            "is_active": user.is_active,
        }


@app.delete("/users/{user_id}")
def delete_user(user_id: str, permanent: bool = False, admin: CurrentUser = Depends(require_admin)):
    """Disable a user by default, or permanently delete the user row when `permanent=true`."""
    if not permanent:
        return update_user_status(user_id, UserStatusPatch(is_active=False), admin)
    if user_id == admin.id:
        raise HTTPException(status_code=400, detail="cannot delete your own account")
    with SessionLocal() as db:
        user = db.get(User, user_id)
        if user is None:
            raise HTTPException(status_code=404, detail="user not found")
        name = user.name
        db.delete(user)
        audit(db, "delete_user", user=admin, detail=f"deleted '{name}'")
        db.commit()
    return {"deleted": user_id, "name": name}


@app.get("/audit")
def read_audit(limit: int = 200, admin: CurrentUser = Depends(require_admin)):
    limit = max(1, min(limit, 1000))
    with SessionLocal() as db:
        rows = db.query(AuditLog).order_by(AuditLog.id.desc()).limit(limit).all()
        return [
            {
                "id": r.id,
                "created_at": r.created_at.isoformat(),
                "user_id": r.user_id,
                "username": r.username,
                "action": r.action,
                "case_id": r.case_id,
                "detail": r.detail,
            }
            for r in rows
        ]


@app.post("/maintenance/cleanup")
def run_retention_cleanup(admin: CurrentUser = Depends(require_admin)):
    """Delete expired uploaded files and artifacts (admin only)."""
    with SessionLocal() as db:
        removed_files = cleanup_expired_uploads(db)
        removed_artifacts = cleanup_expired_artifacts(db)
        audit(
            db,
            "retention_cleanup",
            user=admin,
            detail=f"removed {removed_files} files, {removed_artifacts} artifacts",
        )
        db.commit()
    return {"removed_files": removed_files, "removed_artifacts": removed_artifacts}


# ------------------------------------------------------------------ cases
def _owned_case_or_404(db, case_id: str, user: CurrentUser) -> Case:
    """A case the doctor does not own is reported as missing, so nobody can probe for ids."""
    case = db.get(Case, case_id)
    if case is None or case.owner_id != user.id:
        raise HTTPException(status_code=404, detail="case not found")
    return case


def _task_dict(task: Task) -> dict:
    return {
        "task_id": task.id,
        "case_id": task.case_id,
        "status": task.status,
        "stages": task.stages,
        "errors": task.errors,
    }


@app.post("/cases", status_code=201)
def create_case(user: CurrentUser = Depends(require_doctor)):
    case_id = "c" + uuid.uuid4().hex[:8]
    with SessionLocal() as db:
        db.add(Case(id=case_id, owner_id=user.id))
        audit(db, "create_case", user=user, case_id=case_id)
        db.commit()             # the case and its audit row are saved together
    return {"case_id": case_id}


@app.get("/cases")
def list_cases(user: CurrentUser = Depends(require_doctor)):
    """Only my own cases."""
    with SessionLocal() as db:
        rows = (
            db.query(Case)
            .filter(Case.owner_id == user.id)
            .order_by(Case.created_at.desc())
            .all()
        )
        return [{"case_id": c.id, "created_at": c.created_at.isoformat()} for c in rows]


@app.delete("/cases/{case_id}")
def delete_case(case_id: str, user: CurrentUser = Depends(require_doctor)):
    with SessionLocal() as db:
        case = _owned_case_or_404(db, case_id, user)
        active = (
            db.query(Task)
            .filter(Task.case_id == case_id, Task.status.in_(("queued", "running")))
            .first()
        )
        if active is not None:
            raise HTTPException(status_code=409, detail="cannot delete case while processing is active")

        db.execute(delete(UploadedFile).where(UploadedFile.case_id == case_id))
        db.execute(delete(Artifact).where(Artifact.case_id == case_id))
        db.execute(delete(Task).where(Task.case_id == case_id))
        db.delete(case)
        audit(db, "delete_case", user=user, case_id=case_id)
        db.commit()

    shutil.rmtree(upload_dir() / case_id, ignore_errors=True)
    if not is_fake("xray"):
        xray_url = os.getenv("XRAY_URL", "http://xray:8000").rstrip("/")
        try:
            httpx.delete(f"{xray_url}/files/{case_id}", timeout=5.0)
        except httpx.HTTPError:
            pass
    return {"deleted": case_id}


@app.post("/cases/{case_id}/process", status_code=202)
def process_case(
    case_id: str,
    background_tasks: BackgroundTasks,
    user: CurrentUser = Depends(require_doctor),
):
    task_id = "t" + uuid.uuid4().hex[:8]
    warning: str | None = None
    with SessionLocal() as db:
        _owned_case_or_404(db, case_id, user)
        report_artifact = db.get(Artifact, (case_id, "report"))
        if report_artifact is not None:
            report_status = (report_artifact.data or {}).get("status")
            if report_status == "signed":
                raise HTTPException(status_code=409, detail="signed report cannot be reprocessed")
            has_edits = (
                report_status == "reviewed"
                or db.execute(
                    select(AuditLog.id)
                    .where(AuditLog.case_id == case_id, AuditLog.action == "edit_report")
                    .limit(1)
                ).first() is not None
            )
            if has_edits:
                warning = "reprocessing overwrites existing report edits/review"
                log.warning("case %s reprocessed despite existing report edits/review (user=%s)", case_id, user.name)
        # start clean if the case is processed again
        db.execute(delete(Artifact).where(Artifact.case_id == case_id))
        db.add(Task(
            id=task_id,
            case_id=case_id,
            status="queued",
            stages={stage: "pending" for stage in STAGES},
            errors={},
        ))
        detail = f"task {task_id}" + (f" ({warning})" if warning else "")
        audit(db, "process_case", user=user, case_id=case_id, detail=detail)
        db.commit()
    if os.getenv("USE_CELERY", "0") == "1":
        from .worker import run_pipeline_task
        run_pipeline_task.delay(task_id)
    else:
        background_tasks.add_task(run_pipeline, task_id)
    resp: dict[str, Any] = {"task_id": task_id}
    if warning:
        resp["warning"] = warning
    return resp


@app.get("/tasks/{task_id}")
def get_task(task_id: str, user: CurrentUser = Depends(require_doctor)):
    with SessionLocal() as db:
        task = db.get(Task, task_id)
        if task is None:
            raise HTTPException(status_code=404, detail="task not found")
        _owned_case_or_404(db, task.case_id, user)      # a task is visible only through its case
        return _task_dict(task)


@app.get("/cases/{case_id}/report")
def get_report(case_id: str, user: CurrentUser = Depends(require_doctor)):
    with SessionLocal() as db:
        _owned_case_or_404(db, case_id, user)
        artifact = db.get(Artifact, (case_id, "report"))
        if artifact is None:
            raise HTTPException(
                status_code=409, detail="report not ready: call /process and wait for the task"
            )
        audit(db, "view_report", user=user, case_id=case_id)
        db.commit()
        return artifact.data


class SectionPatch(BaseModel):
    text: str | None = None
    sources: list[str] | None = None
    requires_review: bool | None = None


class ReportPatch(BaseModel):
    sections: dict[str, SectionPatch] = Field(min_length=1)


class ApproveReportBody(BaseModel):
    status: Literal["reviewed", "signed"] | None = None


_VALID_SECTIONS = set(Sections.model_fields)
_MEDIA_TYPES = {
    "docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    "pdf": "application/pdf",
}


def _load_report_exporter():
    """Import report_export from /app/report_export (Docker) or services/xray (local checkout)."""
    try:
        from report_export import ExportError, export_report
        return export_report, ExportError
    except ImportError:
        xray_dir = Path(__file__).resolve().parents[2] / "xray"
        if (xray_dir / "report_export").is_dir() and str(xray_dir) not in sys.path:
            sys.path.insert(0, str(xray_dir))
        from report_export import ExportError, export_report
        return export_report, ExportError


@app.patch("/cases/{case_id}/report")
def patch_report(case_id: str, body: ReportPatch, user: CurrentUser = Depends(require_doctor)):
    unknown = set(body.sections) - _VALID_SECTIONS
    if unknown:
        raise HTTPException(status_code=422, detail=f"unknown report sections: {sorted(unknown)}")

    with SessionLocal() as db:
        _owned_case_or_404(db, case_id, user)
        artifact = db.get(Artifact, (case_id, "report"))
        if artifact is None:
            raise HTTPException(
                status_code=409, detail="report not ready: call /process and wait for the task"
            )
        if artifact.data.get("status") == "signed":
            raise HTTPException(status_code=409, detail="signed report cannot be edited")

        updated = copy.deepcopy(artifact.data)
        for name, patch in body.sections.items():
            sec = updated["sections"][name]
            if patch.text is not None:
                sec["text"] = patch.text
            if patch.sources is not None:
                sec["sources"] = patch.sources
            if patch.requires_review is not None:
                sec["requires_review"] = patch.requires_review

        try:
            validated = Report.model_validate(updated).model_dump(mode="json")
        except ValidationError as exc:
            raise HTTPException(status_code=422, detail=json.loads(exc.json()))

        artifact.data = validated
        audit(db, "edit_report", user=user, case_id=case_id, detail=",".join(sorted(body.sections)))
        db.commit()
        return validated


@app.post("/cases/{case_id}/report/approve")
def approve_report(
    case_id: str,
    body: ApproveReportBody | None = None,
    user: CurrentUser = Depends(require_doctor),
):
    with SessionLocal() as db:
        _owned_case_or_404(db, case_id, user)
        artifact = db.get(Artifact, (case_id, "report"))
        if artifact is None:
            raise HTTPException(
                status_code=409, detail="report not ready: call /process and wait for the task"
            )

        current = artifact.data.get("status", "draft")
        requested = body.status if body else None
        if requested is None:
            if current == "draft":
                target_status = "reviewed"
            elif current == "reviewed":
                target_status = "signed"
            else:
                raise HTTPException(status_code=409, detail="report is already signed")
        else:
            if current == "signed" and requested != "signed":
                raise HTTPException(status_code=409, detail="signed report cannot be downgraded")
            target_status = requested

        updated = copy.deepcopy(artifact.data)
        updated["status"] = target_status
        validated = Report.model_validate(updated).model_dump(mode="json")
        artifact.data = validated
        audit(db, "approve_report", user=user, case_id=case_id, detail=target_status)
        db.commit()
        return validated


@app.get("/cases/{case_id}/export")
async def export_case_report(
    case_id: str,
    background_tasks: BackgroundTasks,
    fmt: Literal["docx", "pdf"] = "pdf",
    user: CurrentUser = Depends(require_doctor),
):
    with SessionLocal() as db:
        _owned_case_or_404(db, case_id, user)
        artifact = db.get(Artifact, (case_id, "report"))
        if artifact is None:
            raise HTTPException(
                status_code=409, detail="report not ready: call /process and wait for the task"
            )
        report_data = copy.deepcopy(artifact.data)
        audit(db, "export_report", user=user, case_id=case_id, detail=fmt)
        db.commit()

    export_report, export_err_cls = _load_report_exporter()
    out_dir = Path(tempfile.mkdtemp(prefix="mica_export_"))
    try:
        paths = await run_in_threadpool(export_report, report_data, out_dir, fmt)
    except export_err_cls as exc:
        shutil.rmtree(out_dir, ignore_errors=True)
        raise HTTPException(status_code=503, detail=str(exc))
    except Exception as exc:
        shutil.rmtree(out_dir, ignore_errors=True)
        raise HTTPException(status_code=500, detail=f"{type(exc).__name__}: {exc}")

    background_tasks.add_task(shutil.rmtree, out_dir, True)
    return FileResponse(paths[fmt], media_type=_MEDIA_TYPES[fmt], filename=f"report_{case_id}.{fmt}")


@app.get("/cases/{case_id}/artifacts/{stage}")
def get_artifact(case_id: str, stage: str, user: CurrentUser = Depends(require_doctor)):
    """Raw output of one stage (transcript, extraction, ...). The UI needs the
    transcript to show the evidence behind each report sentence."""
    if stage not in STAGES:
        raise HTTPException(status_code=404, detail=f"unknown stage, use one of {STAGES}")
    with SessionLocal() as db:
        _owned_case_or_404(db, case_id, user)
        artifact = db.get(Artifact, (case_id, stage))
        if artifact is None:
            raise HTTPException(status_code=409, detail=f"{stage} output not available")
        audit(db, "view_artifact", user=user, case_id=case_id, detail=stage)
        db.commit()
        return artifact.data


@app.get("/cases/{case_id}/xray/gradcam")
def get_xray_gradcam(case_id: str, user: CurrentUser = Depends(require_doctor)):
    """Proxy the Grad-CAM PNG from the xray service for the owning doctor."""
    with SessionLocal() as db:
        _owned_case_or_404(db, case_id, user)
        if is_fake("xray"):
            raise HTTPException(status_code=404, detail="gradcam not available in fake mode")
        xray_url = os.getenv("XRAY_URL", "http://xray:8000").rstrip("/")
        timeout = float(os.getenv("XRAY_TIMEOUT_S", "120"))
        try:
            resp = httpx.get(f"{xray_url}/files/{case_id}/gradcam.png", timeout=timeout)
        except httpx.HTTPError as exc:
            raise HTTPException(status_code=502, detail=f"xray service unreachable: {exc}")
        if resp.status_code == 404:
            raise HTTPException(status_code=404, detail="gradcam not found")
        if resp.status_code >= 400:
            raise HTTPException(status_code=502, detail=f"xray service returned {resp.status_code}")
        audit(db, "view_gradcam", user=user, case_id=case_id)
        db.commit()
        return Response(content=resp.content, media_type="image/png")


# ------------------------------------------------------------------ uploads
def _upload(kind: str, case_id: str, file: UploadFile, user: CurrentUser) -> dict:
    with SessionLocal() as db:
        _owned_case_or_404(db, case_id, user)
        original, rel_path, size = save_upload(file, case_id, kind)
        record = UploadedFile(
            id="f" + uuid.uuid4().hex[:8],
            case_id=case_id,
            kind=kind,
            original_name=original,
            stored_path=rel_path,
            size_bytes=size,
        )
        try:
            db.add(record)
            audit(db, "upload_file", user=user, case_id=case_id, detail=kind)
            db.commit()
        except Exception:
            db.rollback()
            (upload_dir() / rel_path).unlink(missing_ok=True)   # do not leave an orphan file
            raise
        return {"file_id": record.id, "kind": kind, "filename": original, "size_bytes": size}


@app.post("/cases/{case_id}/audio", status_code=201)
def upload_audio(case_id: str, file: UploadFile, user: CurrentUser = Depends(require_doctor)):
    """The recorded visit (wav, mp3 or m4a)."""
    return _upload("audio", case_id, file, user)


@app.post("/cases/{case_id}/labs", status_code=201)
def upload_labs(case_id: str, file: UploadFile, user: CurrentUser = Depends(require_doctor)):
    """A lab report as a PDF or an image."""
    return _upload("labs", case_id, file, user)


@app.post("/cases/{case_id}/xray", status_code=201)
def upload_xray(case_id: str, file: UploadFile, user: CurrentUser = Depends(require_doctor)):
    """A chest x-ray (png, jpg or dcm)."""
    return _upload("xray", case_id, file, user)


@app.get("/cases/{case_id}/files")
def list_files(case_id: str, user: CurrentUser = Depends(require_doctor)):
    with SessionLocal() as db:
        _owned_case_or_404(db, case_id, user)
        rows = (
            db.query(UploadedFile)
            .filter(UploadedFile.case_id == case_id)
            .order_by(UploadedFile.created_at)
            .all()
        )
        return [
            {
                "file_id": r.id,
                "kind": r.kind,
                "filename": r.original_name,
                "size_bytes": r.size_bytes,
                "uploaded_at": r.created_at.isoformat(),
            }
            for r in rows
        ]


class RequestPasswordOtpBody(BaseModel):
    email: str = Field(min_length=5, max_length=255)


@app.post("/auth/request-password-otp")
def request_password_otp(
    body: RequestPasswordOtpBody,
    background_tasks: BackgroundTasks,
):
    email = body.email.strip().lower()

    with SessionLocal() as db:
        user = db.query(User).filter(User.email == email).first()

        # لا نكشف هل البريد موجود أم لا
        if user is None or not user.is_active:
            return {
                "message": "إذا كان البريد مسجلًا، فسيصلك رمز إعادة التعيين."
            }

        # احذف الأكواد السابقة لهذا الطبيب
        db.execute(
            delete(PasswordResetOtp).where(
                PasswordResetOtp.user_id == user.id
            )
        )

        otp = f"{secrets.randbelow(1_000_000):06d}"
        otp_hash = hashlib.sha256(otp.encode()).hexdigest()

        reset_otp = PasswordResetOtp(
            id="otp" + uuid.uuid4().hex[:8],
            user_id=user.id,
            otp_hash=otp_hash,
            expires_at=datetime.now(timezone.utc)
            + timedelta(minutes=int(os.getenv("PASSWORD_RESET_OTP_MINUTES", "10"))),
            attempts=0,
        )

        db.add(reset_otp)
        audit(db, "password_reset_requested", user=user)
        db.commit()

    background_tasks.add_task(send_password_reset_otp, email, otp)

    return {
        "message": "إذا كان البريد مسجلًا، فسيصلك رمز إعادة التعيين."
    }
class ResetPasswordWithOtpBody(BaseModel):
    email: str = Field(min_length=5, max_length=255)
    otp: str = Field(min_length=6, max_length=6)
    password: str = Field(min_length=MIN_PASSWORD_LENGTH, max_length=256)


@app.post("/auth/reset-password-with-otp")
def reset_password_with_otp(body: ResetPasswordWithOtpBody):
    email = body.email.strip().lower()
    now = datetime.now(timezone.utc)
    entered_otp_hash = hashlib.sha256(body.otp.encode()).hexdigest()

    with SessionLocal() as db:
        user = db.query(User).filter(User.email == email).first()

        if user is None or not user.is_active:
            raise HTTPException(
                status_code=400,
                detail="رمز التحقق غير صحيح أو انتهت صلاحيته",
            )

        record = (
            db.query(PasswordResetOtp)
            .filter(
                PasswordResetOtp.user_id == user.id,
                PasswordResetOtp.used_at.is_(None),
            )
            .order_by(PasswordResetOtp.created_at.desc())
            .first()
        )

        if record is None or record.expires_at <= now:
            raise HTTPException(
                status_code=400,
                detail="رمز التحقق غير صحيح أو انتهت صلاحيته",
            )

        if record.attempts >= 5:
            raise HTTPException(
                status_code=429,
                detail="تم تجاوز عدد المحاولات المسموح بها. اطلب رمزًا جديدًا.",
            )

        if not secrets.compare_digest(entered_otp_hash, record.otp_hash):
            record.attempts += 1
            audit(db, "password_reset_otp_failed", user=user)
            db.commit()

            raise HTTPException(
                status_code=400,
                detail="رمز التحقق غير صحيح أو انتهت صلاحيته",
            )

        user.password_hash = hash_password(body.password)
        record.used_at = now

        audit(db, "password_reset_completed", user=user)
        db.commit()

    return {"message": "تم تغيير كلمة المرور بنجاح"}