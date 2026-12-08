import json
import os
import re
import sys
import tempfile
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from mica_schemas import Transcript

SERVICE = "asr"
app = FastAPI(title=f"mica-{SERVICE}")

CASE_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
ALLOWED_EXT = {".wav", ".mp3", ".m4a", ".ogg", ".flac", ".aac", ".opus", ".mp4", ".webm", ".mpeg", ".3gp", ".amr"}
MAX_BYTES = 200 * 1024 * 1024


def is_fake() -> bool:
    return os.getenv("ASR_FAKE", "1") == "1"


def _fixtures_dir() -> Path:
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
    pipeline_mod = sys.modules.get("src.pipeline")
    ready = pipeline_mod.models_ready() if pipeline_mod is not None else False
    payload = {
        "service": SERVICE,
        "status": "ok",
        "fake": is_fake(),
        "models_ready": ready,
    }
    if pipeline_mod is not None:
        # makes it obvious *what* a tunnel is actually serving (model / device / language)
        payload.update(pipeline_mod.model_info())
    return payload


@app.post("/run", response_model=Transcript)
async def run(
    file: UploadFile = File(...),
    case_id: str = Form(...),
):
    """Audio file + case_id in -> validated mica_schemas.Transcript out."""
    if not CASE_ID_RE.match(case_id):
        raise HTTPException(status_code=422, detail="case_id must be 1-64 chars of [A-Za-z0-9_-]")

    suffix = Path(file.filename or "audio.wav").suffix.lower() or ".wav"
    if suffix not in ALLOWED_EXT:
        raise HTTPException(status_code=422, detail=f"unsupported audio extension: {suffix}")

    audio = await file.read()
    if not audio:
        raise HTTPException(status_code=400, detail="empty audio file")
    if len(audio) > MAX_BYTES:
        raise HTTPException(status_code=413, detail="audio file too large")

    if is_fake():
        path = _fixtures_dir() / "transcript.json"
        data = json.loads(path.read_text(encoding="utf-8"))
        data["case_id"] = case_id
        return Transcript.model_validate(data)

    from .pipeline import transcribe_audio_file

    try:
        with tempfile.TemporaryDirectory() as tmpdir:
            audio_path = Path(tmpdir) / f"input{suffix}"
            audio_path.write_bytes(audio)
            return await run_in_threadpool(transcribe_audio_file, audio_path, case_id=case_id)
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"{type(exc).__name__}: {exc}")
