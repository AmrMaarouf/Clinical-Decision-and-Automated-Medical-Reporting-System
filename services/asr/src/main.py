from typing import List, Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from pydantic import BaseModel

from src.config import OCR_PSM, OCR_VARIANT
from src.ocr import average_confidence, extract_cbc_values, extract_words, group_words_into_rows
from src.preprocessing import decode_image, preprocess_array

app = FastAPI(title="MICA - Labs OCR")


# ---------------------------------------------------------------------------
# ASSUMED response shape. Replace these models (and build_labs_result below)
# with the real labs schema from the `schemas/` folder.
# ---------------------------------------------------------------------------
class LabItem(BaseModel):
    test: str
    value: float
    confidence: float


class LabsResult(BaseModel):
    case_id: str
    labs: List[LabItem]
    ocr_confidence: float
    warnings: Optional[List[str]] = None


def build_labs_result(case_id: str, labs: list, ocr_conf: float) -> LabsResult:
    warnings = [] if labs else ["No known lab tests were found in the file"]
    return LabsResult(
        case_id=case_id,
        labs=[LabItem(**item) for item in labs],
        ocr_confidence=ocr_conf,
        warnings=warnings or None,
    )


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/run", response_model=LabsResult)
async def run(case_id: str = Form(...), file: UploadFile = File(...)):
    data = await file.read()
    if not data:
        raise HTTPException(status_code=400, detail="Empty file")

    try:
        image = decode_image(data)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))

    processed = preprocess_array(image)
    words = extract_words(processed[OCR_VARIANT], psm=OCR_PSM)
    rows = group_words_into_rows(words)
    labs = extract_cbc_values(rows)

    return build_labs_result(case_id, labs, average_confidence(words))
