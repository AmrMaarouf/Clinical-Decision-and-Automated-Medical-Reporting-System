"""Pipeline stages: fake (fixtures) or real (HTTP call to the teammate's service).

Fake mode returns the matching fixture (validated against its schema).
Real mode (the stage's *_FAKE=0) calls the service and validates its answer
against the same schema, so a wrong shape fails loudly here.
"""
import json
import os
import time
from pathlib import Path

import httpx
from mica_schemas import Extraction, Labs, Report, Transcript, Xray

from .db import Artifact, SessionLocal, UploadedFile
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


# ------------------------------------------------ services that take an uploaded FILE
def _call_service(label: str, kind: str, case_id: str, url_env: str, default_url: str,
                  timeout_env: str, default_timeout: str, model) -> dict:
    """Send the latest uploaded file of this kind to a real service
    (POST {url}/run, multipart: file + case_id) and validate the answer against the schema."""
    with SessionLocal() as db:
        record = (
            db.query(UploadedFile)
            .filter(UploadedFile.case_id == case_id, UploadedFile.kind == kind)
            .order_by(UploadedFile.created_at.desc())
            .first()
        )
    if record is None:
        raise FileNotFoundError(f"no {label} uploaded for this case (POST /cases/{{id}}/{kind} first)")
    path = upload_dir() / record.stored_path
    if not path.is_file():
        raise FileNotFoundError(f"{label} file is missing on disk: {record.stored_path}")

    url = os.getenv(url_env, default_url).rstrip("/") + "/run"
    timeout = float(os.getenv(timeout_env, default_timeout))
    with open(path, "rb") as f:
        response = httpx.post(
            url,
            files={"file": (record.original_name, f)},
            data={"case_id": case_id},
            timeout=timeout,
        )
    response.raise_for_status()      # 4xx/5xx from the service -> the stage fails with a clear error
    # an answer that does not match the schema fails loudly here
    return model.model_validate(response.json()).model_dump(mode="json")


def _run_xray(case_id: str) -> dict:
    return _call_service("x-ray", "xray", case_id, "XRAY_URL", "http://xray:8000",
                         "XRAY_TIMEOUT_S", "120", Xray)


def _run_asr(case_id: str) -> dict:
    # speech-to-text on a long recording is slow, so the default timeout is 10 minutes
    return _call_service("audio", "audio", case_id, "ASR_URL", "http://asr:8000",
                         "ASR_TIMEOUT_S", "600", Transcript)


# ------------------------------------------------ services that take the OUTPUT of earlier stages
def _get_artifact(case_id: str, stage: str):
    """The saved JSON output of an earlier stage of this case, or None."""
    with SessionLocal() as db:
        row = db.get(Artifact, (case_id, stage))
        return row.data if row else None


def _post_json(path: str, payload: dict, model) -> dict:
    """POST a JSON body to the llm service and validate the answer against the schema."""
    url = os.getenv("LLM_URL", "http://llm:8000").rstrip("/") + path
    timeout = float(os.getenv("LLM_TIMEOUT_S", "300"))
    response = httpx.post(url, json=payload, timeout=timeout)
    try:
        response.raise_for_status()
    except httpx.HTTPStatusError as exc:
        # keep the error type, but add the service's own message (e.g. "ValueError: bad model output")
        raise httpx.HTTPStatusError(
            f"{exc} | {response.text[:300]}", request=exc.request, response=exc.response
        ) from exc
    return model.model_validate(response.json()).model_dump(mode="json")


def _run_extract(case_id: str) -> dict:
    transcript = _get_artifact(case_id, "asr")
    if transcript is None:
        raise FileNotFoundError("no transcript for this case (the asr stage must finish first)")
    return _post_json("/run", transcript, Extraction)


def _run_report(case_id: str) -> dict:
    extraction = _get_artifact(case_id, "extract")
    if extraction is None:
        raise FileNotFoundError("no extraction for this case (the extract stage must finish first)")
    payload = {"extraction": extraction}
    for stage in ("labs", "xray"):          # optional: the report says "not mentioned" without them
        data = _get_artifact(case_id, stage)
        if data is not None:
            payload[stage] = data
    return _post_json("/report", payload, Report)


# stage -> function that calls the real service (stages not listed are not connected yet)
REAL_STAGES = {"xray": _run_xray, "asr": _run_asr, "extract": _run_extract, "report": _run_report}


def run_stage(stage: str, case_id: str) -> dict:
    """Run one stage and return its JSON output (a plain dict)."""
    if stage not in STAGE_CONFIG:
        raise ValueError(f"unknown stage: {stage}")
    filename, model, flag = STAGE_CONFIG[stage]

    if not is_fake(stage):
        if stage in REAL_STAGES:
            return REAL_STAGES[stage](case_id)
        # TODO: labs (the labs service has no POST /run yet)
        raise NotImplementedError(f"{stage}: real service not connected yet (set {flag}=1)")

    # pretend the model takes time, so polling /tasks/{id} shows progress
    time.sleep(float(os.getenv("FAKE_DELAY_S", "1")))

    data = json.loads((_fixtures_dir() / filename).read_text(encoding="utf-8"))
    data["case_id"] = case_id
    # validating here means a broken fixture or schema fails loudly, like a real service would
    return model.model_validate(data).model_dump(mode="json")
