"""Fake pipeline stages.

Each stage returns the matching fixture (validated against its schema) instead
of running a real model. When a teammate's real service is ready, the real call
goes where `NotImplementedError` is raised below, and nothing else changes.
"""
import json
import os
import time
from pathlib import Path

import httpx
from mica_schemas import Extraction, Labs, Report, Transcript, Xray

from .db import SessionLocal, UploadedFile
from .storage import upload_dir

# Execution order. A stage only runs after the ones it depends on (see main.py).
STAGES = ["asr", "extract", "labs", "xray", "report"]

# stage -> (fixture file, schema model, env flag that turns fake mode on/off)
STAGE_CONFIG = {
    "asr": ("transcript.json", Transcript, "ASR_FAKE"),
    "extract": ("extraction.json", Extraction, "LLM_FAKE"),
    "labs": ("labs.json", Labs, "LABS_FAKE"),
    "xray": ("xray.json", Xray, "XRAY_FAKE"),
    "report": ("report.json", Report, "LLM_FAKE"),
}


def _fixtures_dir() -> Path:
    """FIXTURES_DIR if set, else look for fixtures/v1 in the parents of this file
    (works both inside Docker: /app/fixtures, and locally: <repo>/fixtures)."""
    env = os.getenv("FIXTURES_DIR")
    if env:
        return Path(env)
    for base in Path(__file__).resolve().parents:
        candidate = base / "fixtures" / "v1"
        if candidate.is_dir():
            return candidate
    raise FileNotFoundError("fixtures/v1 not found; set FIXTURES_DIR")


def is_fake(stage: str) -> bool:
    flag = STAGE_CONFIG[stage][2]
    return os.getenv(flag, "1") == "1"


def _run_xray(case_id: str) -> dict:
    """Real x-ray stage: send the latest uploaded x-ray of the case to the xray service
    (POST {XRAY_URL}/run, multipart: file + case_id) and validate the answer."""
    with SessionLocal() as db:
        record = (
            db.query(UploadedFile)
            .filter(UploadedFile.case_id == case_id, UploadedFile.kind == "xray")
            .order_by(UploadedFile.created_at.desc())
            .first()
        )
    if record is None:
        raise FileNotFoundError("no x-ray uploaded for this case (POST /cases/{id}/xray first)")
    path = upload_dir() / record.stored_path
    if not path.is_file():
        raise FileNotFoundError(f"x-ray file is missing on disk: {record.stored_path}")

    url = os.getenv("XRAY_URL", "http://xray:8000").rstrip("/") + "/run"
    timeout = float(os.getenv("XRAY_TIMEOUT_S", "120"))
    with open(path, "rb") as f:
        response = httpx.post(
            url,
            files={"file": (record.original_name, f)},
            data={"case_id": case_id},
            timeout=timeout,
        )
    response.raise_for_status()      # 4xx/5xx from the xray service -> the stage fails with a clear error
    # an answer that does not match the schema fails loudly here
    return Xray.model_validate(response.json()).model_dump(mode="json")


# stage -> function that calls the real service (stages not listed are not connected yet)
REAL_STAGES = {"xray": _run_xray}


def run_stage(stage: str, case_id: str) -> dict:
    """Run one stage and return its JSON output (a plain dict)."""
    if stage not in STAGE_CONFIG:
        raise ValueError(f"unknown stage: {stage}")
    filename, model, flag = STAGE_CONFIG[stage]

    if not is_fake(stage):
        if stage in REAL_STAGES:
            return REAL_STAGES[stage](case_id)
        # TODO: connect the other stages the same way (asr, labs, llm)
        raise NotImplementedError(f"{stage}: real service not connected yet (set {flag}=1)")

    # pretend the model takes time, so polling /tasks/{id} shows progress
    time.sleep(float(os.getenv("FAKE_DELAY_S", "1")))

    data = json.loads((_fixtures_dir() / filename).read_text(encoding="utf-8"))
    data["case_id"] = case_id
    # validating here means a broken fixture or schema fails loudly, like a real service would
    return model.model_validate(data).model_dump(mode="json")
