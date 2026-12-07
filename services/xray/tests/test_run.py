"""HTTP tests for the fake mode (what the backend integrates against). Needs fastapi (in the image)."""
import io
import os

os.environ["XRAY_FAKE"] = "1"

from fastapi.testclient import TestClient
from PIL import Image

from src.main import app
from mica_schemas.xray import Xray

client = TestClient(app)


def _png():
    b = io.BytesIO(); Image.new("L", (64, 64), 128).save(b, format="PNG"); return b.getvalue()


def test_run_fake_returns_valid_xray():
    r = client.post("/run", files={"file": ("x.png", _png(), "image/png")}, data={"case_id": "c001"})
    assert r.status_code == 200
    assert Xray.model_validate(r.json()).case_id == "c001"


def test_run_rejects_bad_case_id():
    r = client.post("/run", files={"file": ("x.png", _png(), "image/png")}, data={"case_id": "../etc"})
    assert r.status_code == 422


def test_health_reports_fake():
    j = client.get("/health").json()
    assert j["status"] == "ok" and j["fake"] is True


def test_files_whitelist():
    assert client.get("/files/c001/secret.txt").status_code == 404


def test_demo_page_served():
    r = client.get("/demo")
    assert r.status_code == 200 and "text/html" in r.headers["content-type"]
    assert "مش تشخيص" in r.text


def test_cleanup_expired_outputs_removes_only_old_dirs(tmp_path, monkeypatch):
    import time
    from src.main import cleanup_expired_outputs

    monkeypatch.setenv("XRAY_OUT_DIR", str(tmp_path))
    monkeypatch.setenv("XRAY_OUT_RETENTION_HOURS", "24")

    old_dir = tmp_path / "c_old"
    fresh_dir = tmp_path / "c_fresh"
    old_dir.mkdir()
    fresh_dir.mkdir()
    (old_dir / "xray.json").write_text("{}", encoding="utf-8")
    (fresh_dir / "xray.json").write_text("{}", encoding="utf-8")

    old_mtime = time.time() - 48 * 3600
    os.utime(old_dir, (old_mtime, old_mtime))

    removed = cleanup_expired_outputs()
    assert removed == 1
    assert not old_dir.exists()
    assert fresh_dir.exists()


def test_run_triggers_output_cleanup(tmp_path, monkeypatch):
    import time

    monkeypatch.setenv("XRAY_OUT_DIR", str(tmp_path))
    monkeypatch.setenv("XRAY_OUT_RETENTION_HOURS", "24")

    old_dir = tmp_path / "c_stale"
    old_dir.mkdir()
    old_mtime = time.time() - 48 * 3600
    os.utime(old_dir, (old_mtime, old_mtime))

    r = client.post("/run", files={"file": ("x.png", _png(), "image/png")}, data={"case_id": "c002"})
    assert r.status_code == 200
    assert not old_dir.exists()


def test_delete_files_removes_case_dir_and_validates_case_id(tmp_path, monkeypatch):
    monkeypatch.setenv("XRAY_OUT_DIR", str(tmp_path))
    case_dir = tmp_path / "c001"
    case_dir.mkdir()
    (case_dir / "gradcam.png").write_bytes(b"png")

    r = client.delete("/files/c001")
    assert r.status_code == 200
    assert r.json() == {"deleted": "c001", "existed": True}
    assert not case_dir.exists()

    assert client.delete("/files/bad!id").status_code == 404
