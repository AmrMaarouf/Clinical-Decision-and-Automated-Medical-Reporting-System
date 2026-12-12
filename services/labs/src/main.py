import json
import logging
import os
from pathlib import Path

import cv2
import fitz
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from mica_schemas import Labs, LabTest

from .config import OCR_LANGUAGES, OCR_PSM, OCR_VARIANT
from .ocr import (
    compute_flag,
    extract_cbc_details,
    extract_words,
    group_words_into_rows,
    is_plausible,
    leading_digit_suggestion,
)
from .preprocessing import decode_image, preprocess_array

SERVICE = "labs"
log = logging.getLogger(SERVICE)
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


def _crop_row(row: list[dict], img: np.ndarray, pad: int = 10) -> np.ndarray | None:
    if img is None or not row:
        return None
    h, w = img.shape[:2]
    x1 = max(0, min(int(wd["left"]) for wd in row) - pad)
    y1 = max(0, min(int(wd["top"]) for wd in row) - pad)
    x2 = min(w, max(int(wd["left"]) + int(wd["width"]) for wd in row) + pad)
    y2 = min(h, max(int(wd["top"]) + int(wd["height"]) for wd in row) + pad)
    if x2 <= x1 or y2 <= y1:
        return None
    return img[y1:y2, x1:x2]


def _second_pass_item(item: dict, processed: dict) -> dict | None:
    raw_row = item.get("row")
    row = raw_row.get("words", []) if isinstance(raw_row, dict) else (raw_row or [])
    img = processed.get("binary")
    if img is None:
        img = processed.get("gray")
    crop = _crop_row(row, img, pad=8)
    if crop is None:
        return None
    words2 = extract_words(crop, psm=7)
    rows2 = group_words_into_rows(words2)
    for cand in extract_cbc_details(rows2):
        if cand["test"] == item["test"] and is_plausible(cand["test"], cand["value"]):
            if cand.get("unit") is None:
                cand["unit"] = item.get("unit")
            if cand.get("ref_low") is None and cand.get("ref_high") is None:
                cand["ref_low"] = item.get("ref_low")
                cand["ref_high"] = item.get("ref_high")
            return cand
    return None


def _fill_missing_metadata(item: dict, processed: dict) -> dict:
    if item.get("unit") is not None and (
        item.get("ref_low") is not None or item.get("ref_high") is not None
    ):
        return item
    raw_row = item.get("row")
    row = raw_row.get("words", []) if isinstance(raw_row, dict) else (raw_row or [])
    crop = _crop_row(row, processed.get("gray"), pad=10)
    if crop is None:
        return item
    words2 = extract_words(crop, psm=7)
    rows2 = group_words_into_rows(words2)
    for cand in extract_cbc_details(rows2):
        if cand["test"] == item["test"]:
            if item.get("unit") is None and cand.get("unit") is not None:
                item["unit"] = cand["unit"]
            if item.get("ref_low") is None and item.get("ref_high") is None:
                if cand.get("ref_low") is not None or cand.get("ref_high") is not None:
                    item["ref_low"] = cand["ref_low"]
                    item["ref_high"] = cand["ref_high"]
            break
    return item


def _to_lab_test(item: dict, warnings: list[str]) -> LabTest:
    conf = item.get("confidence")
    norm_conf = max(0.0, min(1.0, float(conf) / 100.0)) if conf is not None and conf >= 0 else None
    test_name = item["test"]
    value = item["value"]
    unit = item.get("unit")
    ref_low = item.get("ref_low")
    ref_high = item.get("ref_high")

    if not is_plausible(test_name, value):
        msg = f"{test_name} ({value}): قيمة غير منطقية، راجع صورة التحليل"
        suggested = leading_digit_suggestion(test_name, value, ref_low, ref_high)
        if suggested is not None:
            msg += f" (خطأ OCR محتمل: قد تكون القيمة {suggested})"
        warnings.append(msg)
        return LabTest(
            name_raw=test_name,
            name_std=test_name,
            value=value,
            unit=unit,
            ref_low=None,
            ref_high=None,
            flag="unknown",
            ref_source="none",
            ocr_confidence=norm_conf,
            needs_review=True,
            bbox=None,
        )

    has_ref = ref_low is not None or ref_high is not None
    flag = compute_flag(value, ref_low, ref_high)
    return LabTest(
        name_raw=test_name,
        name_std=test_name,
        value=value,
        unit=unit,
        ref_low=ref_low,
        ref_high=ref_high,
        flag=flag,
        ref_source="printed" if has_ref else "none",
        ocr_confidence=norm_conf,
        needs_review=not has_ref,
        bbox=None,
    )


@app.get("/health")
def health():
    return {
        "service": SERVICE,
        "status": "ok",
        "fake": is_fake(),
    }


def _track_ocr(tests: list[LabTest], images: list[np.ndarray], warnings: list[str],
               is_pdf: bool) -> None:
    """One MLflow run per real OCR request. No report text or values are logged."""
    try:
        from .tracking import track_run

        confs = [t.ocr_confidence for t in tests if t.ocr_confidence is not None]
        metrics = {
            "images": len(images),
            "tests_found": len(tests),
            "warnings": len(warnings),
        }
        if confs:
            metrics["mean_ocr_confidence"] = float(sum(confs) / len(confs))
        params = {
            "ocr_languages": OCR_LANGUAGES,
            "ocr_psm": OCR_PSM,
            "ocr_variant": OCR_VARIANT,
            "oem": 3,                    # ocr.extract_words runs tesseract with --oem 3
            "is_pdf": is_pdf,
        }

        with track_run("mica-labs", run_name="labs-ocr",
                       tags={"service": "labs", "source": "serving"}) as tracker:
            if tracker.active:
                tracker.log_params(params)
                tracker.log_metrics(metrics)
                tracker.log_dict({"params": params, "metrics": metrics}, "labs_run.json")
    except Exception as exc:             # tracking must never break OCR
        log.warning("MLflow labs tracking skipped: %s: %s", type(exc).__name__, exc)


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
    warnings: list[str] = []
    seen: set[str] = set()
    for image in images:
        processed = preprocess_array(image)
        words = extract_words(processed[OCR_VARIANT], psm=OCR_PSM)
        rows = group_words_into_rows(words)
        for item in extract_cbc_details(rows):
            if item["test"] not in seen:
                seen.add(item["test"])
                if not is_plausible(item["test"], item["value"]):
                    better = _second_pass_item(item, processed)
                    if better is not None:
                        item = better
                item = _fill_missing_metadata(item, processed)
                tests.append(_to_lab_test(item, warnings))

    if not tests:
        warnings.append("No known lab tests were found in the file")
    _track_ocr(tests, images, warnings, is_pdf)
    return Labs(case_id=case_id, source_file=source_file, tests=tests, warnings=warnings)
