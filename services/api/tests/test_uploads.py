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
