import pytest
from fastapi.testclient import TestClient

from src.main import app

client = TestClient(app)


@pytest.fixture(autouse=True)
def upload_folder(tmp_path, monkeypatch):
    monkeypatch.setenv("UPLOAD_DIR", str(tmp_path))
    return tmp_path


def new_case():
    return client.post("/cases").json()["case_id"]


def disk_files(folder):
    return [p for p in folder.rglob("*") if p.is_file()]


def test_upload_audio_is_saved_and_listed(upload_folder):
    case_id = new_case()
    r = client.post(f"/cases/{case_id}/audio",
                    files={"file": ("visit.wav", b"RIFF" + b"0" * 100, "audio/wav")})
    assert r.status_code == 201
    body = r.json()
    assert body["kind"] == "audio" and body["filename"] == "visit.wav" and body["size_bytes"] == 104

    saved = disk_files(upload_folder)
    assert len(saved) == 1 and saved[0].parent.name == case_id

    listed = client.get(f"/cases/{case_id}/files").json()
    assert [f["file_id"] for f in listed] == [body["file_id"]]


def test_labs_accepts_pdf_and_xray_accepts_dicom():
    case_id = new_case()
    assert client.post(f"/cases/{case_id}/labs",
                       files={"file": ("cbc.pdf", b"%PDF-1.4 data", "application/pdf")}).status_code == 201
    assert client.post(f"/cases/{case_id}/xray",
                       files={"file": ("chest.dcm", b"DICM data", "application/dicom")}).status_code == 201
    assert len(client.get(f"/cases/{case_id}/files").json()) == 2


def test_wrong_file_type_is_rejected(upload_folder):
    case_id = new_case()
    r = client.post(f"/cases/{case_id}/audio",
                    files={"file": ("virus.exe", b"MZ data", "application/octet-stream")})
    assert r.status_code == 415
    assert disk_files(upload_folder) == []


def test_file_type_depends_on_the_endpoint():
    case_id = new_case()
    # a PDF is fine for labs but not for audio
    r = client.post(f"/cases/{case_id}/audio", files={"file": ("cbc.pdf", b"%PDF data", "application/pdf")})
    assert r.status_code == 415


def test_too_large_file_is_rejected_and_not_kept(upload_folder, monkeypatch):
    monkeypatch.setenv("MAX_UPLOAD_MB", "0.001")          # about 1 KB
    case_id = new_case()
    r = client.post(f"/cases/{case_id}/audio",
                    files={"file": ("big.wav", b"0" * 5000, "audio/wav")})
    assert r.status_code == 413
    assert disk_files(upload_folder) == []


def test_empty_file_is_rejected(upload_folder):
    case_id = new_case()
    r = client.post(f"/cases/{case_id}/audio", files={"file": ("empty.wav", b"", "audio/wav")})
    assert r.status_code == 400
    assert disk_files(upload_folder) == []


def test_unknown_case_is_404_and_nothing_saved(upload_folder):
    r = client.post("/cases/nope/audio", files={"file": ("visit.wav", b"RIFF data", "audio/wav")})
    assert r.status_code == 404
    assert disk_files(upload_folder) == []
    assert client.get("/cases/nope/files").status_code == 404


def test_folder_tricks_in_file_name_stay_inside_upload_dir(upload_folder):
    case_id = new_case()
    r = client.post(f"/cases/{case_id}/audio",
                    files={"file": ("../../evil.wav", b"RIFF data", "audio/wav")})
    assert r.status_code == 201
    assert r.json()["filename"] == "evil.wav"
    for path in disk_files(upload_folder):
        assert upload_folder in path.parents


def test_cleanup_expired_uploads_removes_only_old_files(upload_folder, monkeypatch):
    from datetime import datetime, timedelta, timezone
    from src.auth import CurrentUser, get_current_user
    from src.db import SessionLocal, UploadedFile

    case_id = new_case()
    old_id = client.post(
        f"/cases/{case_id}/audio", files={"file": ("old.wav", b"RIFF old", "audio/wav")}
    ).json()["file_id"]
    fresh_id = client.post(
        f"/cases/{case_id}/audio", files={"file": ("fresh.wav", b"RIFF fresh", "audio/wav")}
    ).json()["file_id"]

    with SessionLocal() as db:
        db.get(UploadedFile, old_id).created_at = datetime.now(timezone.utc) - timedelta(days=10)
        db.commit()

    monkeypatch.setenv("UPLOAD_RETENTION_HOURS", "168")
    app.dependency_overrides[get_current_user] = lambda: CurrentUser("uadmin", "admin", "admin")
    r = client.post("/maintenance/cleanup")
    assert r.status_code == 200
    assert r.json()["removed_files"] == 1

    app.dependency_overrides[get_current_user] = lambda: CurrentUser("utest", "tester", "doctor")
    remaining = client.get(f"/cases/{case_id}/files").json()
    assert [f["file_id"] for f in remaining] == [fresh_id]
    assert len(disk_files(upload_folder)) == 1


def test_cleanup_expired_artifacts_skips_active_and_keeps_case(monkeypatch):
    from datetime import datetime, timedelta, timezone
    from src.auth import CurrentUser, get_current_user
    from src.db import Artifact, Case, SessionLocal, Task
    from src.storage import cleanup_expired_artifacts

    old_done = new_case()
    old_active = new_case()
    fresh_done = new_case()
    old_ts = datetime.now(timezone.utc) - timedelta(hours=48)

    with SessionLocal() as db:
        for cid in (old_done, old_active):
            db.get(Case, cid).created_at = old_ts
        db.add(Artifact(case_id=old_done, stage="asr", data={"case_id": old_done}))
        db.add(Artifact(case_id=old_done, stage="xray", data={"case_id": old_done}))
        db.add(Task(id="t_old_done", case_id=old_done, status="done", stages={}, errors={}))

        db.add(Artifact(case_id=old_active, stage="asr", data={"case_id": old_active}))
        db.add(Task(id="t_old_run", case_id=old_active, status="running", stages={}, errors={}))

        db.add(Artifact(case_id=fresh_done, stage="asr", data={"case_id": fresh_done}))
        db.add(Task(id="t_fresh", case_id=fresh_done, status="done", stages={}, errors={}))
        db.commit()

        removed = cleanup_expired_artifacts(db, max_age_hours=24)
        db.commit()
        assert removed == 2

        assert db.get(Case, old_done) is not None
        assert db.query(Artifact).filter(Artifact.case_id == old_done).count() == 0
        assert db.query(Task).filter(Task.case_id == old_done).count() == 0
        assert db.query(Artifact).filter(Artifact.case_id == old_active).count() == 1
        assert db.query(Artifact).filter(Artifact.case_id == fresh_done).count() == 1

    monkeypatch.setenv("ARTIFACT_RETENTION_HOURS", "24")
    app.dependency_overrides[get_current_user] = lambda: CurrentUser("uadmin", "admin", "admin")
    r = client.post("/maintenance/cleanup")
    assert r.status_code == 200
    assert "removed_artifacts" in r.json() and r.json()["removed_artifacts"] == 0
