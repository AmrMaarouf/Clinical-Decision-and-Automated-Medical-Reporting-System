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
    assert "not a diagnosis" in r.text
