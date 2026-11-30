import json
import os
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, HTTPException
from mica_schemas import Extraction, Labs, Report, Transcript, Xray
from pydantic import BaseModel, ConfigDict

from .extract import run_extraction
from .report.build import build_report

SERVICE = "llm"
app = FastAPI(title=f"mica-{SERVICE}")


class ReportRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    extraction: Extraction
    labs: Optional[Labs] = None
    xray: Optional[Xray] = None


def is_fake() -> bool:
    return os.getenv("LLM_FAKE", "1") == "1"


def _fixtures_dir() -> Path:
    """FIXTURES_DIR if set, else look for fixtures/v1 in the parents of this file
    (works inside Docker: /app/fixtures, and locally: <repo>/fixtures)."""
    env = os.getenv("FIXTURES_DIR")
    if env:
        return Path(env)
    for base in Path(__file__).resolve().parents:
        candidate = base / "fixtures" / "v1"
        if candidate.is_dir():
            return candidate
    raise FileNotFoundError("fixtures/v1 not found; set FIXTURES_DIR")


@app.get("/health")
def health():
    return {"service": SERVICE, "status": "ok", "fake": is_fake()}


@app.post("/run", response_model=Extraction)
def run(tr: Transcript):
    """Transcript in (from the ASR stage), Extraction out (grounded)."""
    if is_fake():
        path = _fixtures_dir() / "extraction.json"
        data = json.loads(path.read_text(encoding="utf-8"))
        data["case_id"] = tr.case_id
        return Extraction.model_validate(data)
    try:
        return run_extraction(tr)
    except Exception as exc:  # bad model output, network, auth, ...
        raise HTTPException(status_code=502, detail=f"{type(exc).__name__}: {exc}")


@app.post("/report", response_model=Report)
def report(req: ReportRequest):
    """Extraction + optional Labs/Xray in, guardrail-checked Arabic Report out."""
    if is_fake():
        path = _fixtures_dir() / "report.json"
        data = json.loads(path.read_text(encoding="utf-8"))
        data["case_id"] = req.extraction.case_id
        return Report.model_validate(data)
    try:
        return build_report(req.extraction, labs=req.labs, xray=req.xray)
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"{type(exc).__name__}: {exc}")