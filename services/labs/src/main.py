import json
import os
from pathlib import Path

import cv2
import fitz
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from mica_schemas import Labs, LabTest

from .config import OCR_PSM, OCR_VARIANT
from .ocr import extract_cbc_values, extract_words, group_words_into_rows
from .preprocessing import decode_image, preprocess_array

SERVICE = "labs"
app = FastAPI(title=f"mica-{SERVICE}")
MAX_PDF_PAGES = 3


def is_fake() -> bool:
    return os.getenv("LABS_FAKE", "1") == "1"


def _fixtures_dir() -> Path:
    env = os.getenv("FIXTURES_DIR")
    if env:
        return Path(env)
    for base in Path(__file__).resolve().parents:
        candidate = base / "fixtures" / "v1"
        if candidate.is_dir():
            return candidate
    raise FileNotFoundError("fixtures/v1 not found; set FIXTURES_DIR")


def _pdf_to_images(data: bytes) -> list[np.ndarray]:
    images = []
    with fitz.open(stream=data, filetype="pdf") as doc:
        for page in doc[:MAX_PDF_PAGES]:
            pix = page.get_pixmap(matrix=fitz.Matrix(2, 2), alpha=False)
            rgb = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
            images.append(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    if not images:
        raise ValueError("PDF has no pages")
    return images


def _to_lab_test(item: dict) -> LabTest:
    conf = item.get("confidence")
    norm_conf = max(0.0, min(1.0, float(conf) / 100.0)) if conf is not None and conf >= 0 else None
    return LabTest(
        name_raw=item["test"],
        name_std=item["test"],
        value=item["value"],
        unit=None,
        ref_low=None,
        ref_high=None,
        flag="unknown",
        ref_source="none",
        ocr_confidence=norm_conf,
        needs_review=True,
        bbox=None,
    )


@app.get("/health")
def health():
    return {
        "service": SERVICE,
        "status": "ok",
        "fake": is_fake(),
    }


@app.post("/run", response_model=Labs)
async def run(file: UploadFile = File(...), case_id: str = Form(...)):
    source_file = Path(file.filename or "upload").name
    if is_fake():
        data = json.loads((_fixtures_dir() / "labs.json").read_text(encoding="utf-8"))
        data["case_id"] = case_id
        data["source_file"] = source_file
        return Labs.model_validate(data)

    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Empty file")

    is_pdf = source_file.lower().endswith(".pdf") or raw[:4] == b"%PDF"
    try:
        images = _pdf_to_images(raw) if is_pdf else [decode_image(raw)]
    except Exception as exc:
        raise HTTPException(status_code=422, detail=str(exc))

    tests: list[LabTest] = []
    seen: set[str] = set()
    for image in images:
        processed = preprocess_array(image)
        words = extract_words(processed[OCR_VARIANT], psm=OCR_PSM)
        rows = group_words_into_rows(words)
        for item in extract_cbc_values(rows):
            if item["test"] not in seen:
                seen.add(item["test"])
                tests.append(_to_lab_test(item))

    warnings = [] if tests else ["No known lab tests were found in the file"]
    return Labs(case_id=case_id, source_file=source_file, tests=tests, warnings=warnings)
