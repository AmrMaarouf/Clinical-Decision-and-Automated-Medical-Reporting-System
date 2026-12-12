import logging
import os
import re
import shutil
import threading
import time
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse
from typing import Optional
from mica_schemas.xray import Xray
from PIL import Image
from starlette.concurrency import run_in_threadpool

from . import inference as inf

SERVICE = "xray"
log = logging.getLogger(SERVICE)
app = FastAPI(title=f"mica-{SERVICE}")

CASE_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")          # case_id is used in a path: keep it strict
MAX_BYTES = 20 * 1024 * 1024
SERVED = {"image.png", "gradcam.png", "xray.json"}       # whitelist for GET /files


def _fake() -> bool:
    return os.getenv("XRAY_FAKE", "1") == "1"


def _paths():
    return (Path(os.getenv("XRAY_CKPT", "/models/xray/ckpt_stage2.pt")),
            Path(os.getenv("XRAY_CAL", "/models/xray/calibration.json")),
            Path(os.getenv("XRAY_OUT_DIR", "/tmp/xray_out")))


def _ood_path() -> Path:
    return Path(os.getenv("XRAY_OOD", "/models/xray/ood_gate.npz"))       # optional


def _out_retention_hours() -> float:
    return float(os.getenv("XRAY_OUT_RETENTION_HOURS", "24"))


def cleanup_expired_outputs(max_age_hours: float | None = None) -> int:
    """Delete case output folders under XRAY_OUT_DIR older than `max_age_hours`."""
    hours = _out_retention_hours() if max_age_hours is None else max_age_hours
    if hours <= 0:
        return 0
    out_dir = _paths()[2]
    if not out_dir.is_dir():
        return 0
    cutoff = time.time() - hours * 3600.0
    removed = 0
    for entry in out_dir.iterdir():
        if entry.is_dir():
            try:
                if entry.stat().st_mtime < cutoff:
                    shutil.rmtree(entry, ignore_errors=True)
                    removed += 1
            except OSError:
                pass
    return removed


cleanup_expired_outputs()


_engine = None
_engine_lock = threading.Lock()


def get_engine():
    global _engine
    with _engine_lock:
        if _engine is None:
            ckpt, cal, _ = _paths()
            if not ckpt.exists() or not cal.exists():
                raise HTTPException(503, f"model files missing: {ckpt} / {cal}")
            try:
                _engine = inf.Engine(ckpt, cal, ood_path=_ood_path())
            except Exception:
                log.exception("model load failed")
                raise HTTPException(503, "model failed to load (see service logs)")
        return _engine


@app.get("/health")
def health():
    ckpt, cal, _ = _paths()
    return {
        "service": SERVICE,
        "status": "ok",
        "fake": _fake(),
        "model_loaded": _engine is not None,
        "model_files_present": ckpt.exists() and cal.exists(),
        "ood_gate_present": _ood_path().exists(),
    }


def _track_prediction(res, eng, view: str, warns: list[str]) -> None:
    """One MLflow run per real prediction: aggregate numbers only, no image or case id."""
    try:
        from .tracking import track_run

        params = {
            "model_name": inf.MODEL_NAME,
            "model_version": eng.cal.model_version,
            "calibration_a": eng.cal.a,
            "calibration_b": eng.cal.b,
            "threshold_cal": eng.cal.threshold_cal,
            "margin_logit": eng.cal.margin_logit,
            "view": view,
            "label": res.label,
        }
        metrics = {
            "probability": res.p,
            "confidence": res.conf,
            "uncertain": res.label == "uncertain",
            "border_mass": res.border_mass,
            "ood_score": res.ood_score,
            "ood_flag": res.ood_flag,
            "has_gradcam": res.overlay is not None,
            "warnings": len(warns),
        }

        with track_run("mica-xray", run_name="xray-predict",
                       tags={"service": "xray", "source": "serving"}) as tracker:
            if tracker.active:
                tracker.log_params(params)
                tracker.log_metrics(metrics)
                tracker.log_dict({"params": params, "metrics": metrics}, "xray_run.json")
    except Exception as exc:             # tracking must never break a prediction
        log.warning("MLflow xray tracking skipped: %s: %s", type(exc).__name__, exc)


@app.post("/run", response_model=Xray)
async def run(file: UploadFile = File(...), case_id: str = Form(...)):
    """image (PNG/JPEG/DICOM) + case_id -> xray.json (validated against mica_schemas).
    Heatmap and de-identified image are served at /files/{case_id}/gradcam.png and image.png.
    Output is an assistive note, not a diagnosis."""
    if not CASE_RE.match(case_id):
        raise HTTPException(422, "case_id must match [A-Za-z0-9_-]{1,64}")
    cleanup_expired_outputs()
    data = await file.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "file too large (max 20 MB)")
    if _fake():
        return inf.fake_record(case_id)

    try:
        img, view = inf.load_image_bytes(data)
    except Exception:
        raise HTTPException(422, "could not read the image (expected PNG, JPEG or DICOM)")

    eng = get_engine()
    res = await run_in_threadpool(eng.analyze, img)

    warns = inf.quality_warnings(img)
    if res.overlay is None:
        warns.append("gradcam_failed")
    elif res.border_mass is not None and res.border_mass > inf.BORDER_WARN:
        warns.append("gradcam_focus_on_border")
    if res.ood_flag:
        warns.append("possibly_not_chest_xray")
    # The screening cut is high (see calibration.json), so a "normal" label can still carry
    # a majority pneumonia probability. Surface that instead of showing a confidently normal
    # image: the doctor must review it.
    if res.label == "normal" and res.p >= 0.5:
        warns.append("near_decision_threshold")

    rec = inf.make_record(case_id, view, res.p, inf.apply_ood_policy(res.label, res.ood_flag), res.conf, warns,
                          eng.cal.model_version, has_gradcam=res.overlay is not None,
                          threshold=eng.cal.threshold_cal)

    d = _paths()[2] / case_id
    d.mkdir(parents=True, exist_ok=True)
    Image.fromarray(img).save(d / "image.png")           # de-identified copy, no metadata
    if res.overlay is not None:
        Image.fromarray(res.overlay).save(d / "gradcam.png")
    (d / "xray.json").write_text(rec.model_dump_json(indent=2), encoding="utf-8")
    _track_prediction(res, eng, view, warns)
    return rec


@app.get("/files/{case_id}/{name}")
def get_file(case_id: str, name: str):
    if not CASE_RE.match(case_id) or name not in SERVED:
        raise HTTPException(404)
    f = _paths()[2] / case_id / name
    if not f.is_file():
        raise HTTPException(404)
    return FileResponse(f)


@app.delete("/files/{case_id}")
def delete_case_files(case_id: str):
    if not CASE_RE.match(case_id):
        raise HTTPException(404)
    d = _paths()[2] / case_id
    existed = d.is_dir()
    if existed:
        shutil.rmtree(d, ignore_errors=True)
    return {"deleted": case_id, "existed": existed}


@app.get("/demo", response_class=HTMLResponse, include_in_schema=False)
def demo():
    """Single-page demo UI (upload -> result + heatmap). Calls POST /run of this same service."""
    return HTMLResponse((Path(__file__).with_name("demo.html")).read_text(encoding="utf-8"))


@app.post("/demo/report", include_in_schema=False)
async def demo_report(case_id: str = Form(...), complaint: Optional[str] = Form(None)):
    """Demo: X-ray result of `case_id` -> Arabic PDF report (needs python-docx + LibreOffice + an Arabic font)."""
    if not CASE_RE.match(case_id):
        raise HTTPException(422, "case_id must match [A-Za-z0-9_-]{1,64}")
    try:
        from report_export import ExportError, export_report
    except ImportError:
        raise HTTPException(501, "report export is not installed (pip install python-docx)")
    from .demo_report import build_demo_report
    f = _paths()[2] / case_id / "xray.json"
    if f.is_file():
        x = Xray.model_validate_json(f.read_text(encoding="utf-8"))
    elif _fake():
        x = inf.fake_record(case_id)
    else:
        raise HTTPException(404, "run the analysis first")
    out = _paths()[2] / case_id
    out.mkdir(parents=True, exist_ok=True)
    try:
        res = await run_in_threadpool(export_report, build_demo_report(x, complaint), out, "pdf")
    except ExportError as e:
        raise HTTPException(501, str(e))
    return FileResponse(res["pdf"], media_type="application/pdf", filename=f"report_{case_id}.pdf")
