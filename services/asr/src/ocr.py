"""OCR (Tesseract), row reconstruction and CBC value extraction."""
import re

import numpy as np
import pytesseract
from pytesseract import Output

from .config import OCR_LANGUAGES, OCR_PSM, TESSERACT_CMD

if TESSERACT_CMD:
    pytesseract.pytesseract.tesseract_cmd = TESSERACT_CMD


# ---------- number helpers ----------
NUM_RE = re.compile(r"\d+(?:\.\d+)?")


def clean_number(text):
    """Strip surrounding punctuation and unify the decimal separator ('10,2' -> '10.2')."""
    return str(text).strip().strip(".:;|[]()*").replace(",", ".")


def is_number(text):
    return NUM_RE.fullmatch(clean_number(text)) is not None


# ---------- OCR ----------
def extract_words(image, psm=OCR_PSM, lang=OCR_LANGUAGES):
    """Run Tesseract once and return word dicts (text, confidence, box)."""
    data = pytesseract.image_to_data(
        image, lang=lang, config=f"--oem 3 --psm {psm}", output_type=Output.DICT
    )
    words = []
    for i, txt in enumerate(data["text"]):
        txt = txt.strip()
        if not txt:
            continue
        try:
            conf = float(data["conf"][i])
        except (ValueError, TypeError):
            conf = -1
        words.append({
            "text": txt,
            "confidence": conf,
            "left": data["left"][i],
            "top": data["top"][i],
            "width": data["width"][i],
            "height": data["height"][i],
        })
    return words


def average_confidence(words):
    vals = [w["confidence"] for w in words if w["confidence"] >= 0]
    return round(sum(vals) / len(vals), 2) if vals else 0.0


# ---------- row reconstruction ----------
def group_words_into_rows(words, min_conf=0, tol_factor=0.6):
    """Cluster words into table rows by the vertical centre of their boxes."""
    ws = [w for w in words if w["confidence"] >= min_conf]
    if not ws:
        return []

    tol = tol_factor * float(np.median([w["height"] for w in ws]))
    centre = lambda w: w["top"] + w["height"] / 2

    rows = []
    for w in sorted(ws, key=centre):
        if rows and abs(centre(w) - rows[-1]["cy"]) <= tol:
            rows[-1]["words"].append(w)
            rows[-1]["cy"] = float(np.mean([centre(x) for x in rows[-1]["words"]]))
        else:
            rows.append({"cy": centre(w), "words": [w]})

    for r in rows:
        r["words"].sort(key=lambda w: w["left"])
        r["text"] = " ".join(w["text"] for w in r["words"])
        r["top"] = min(w["top"] for w in r["words"])
        r["bottom"] = max(w["top"] + w["height"] for w in r["words"])
        r["left"] = min(w["left"] for w in r["words"])
        r["right"] = max(w["left"] + w["width"] for w in r["words"])
    return rows


# ---------- CBC test lookup ----------
CBC_ALIASES = {
    "HGB":  {"aliases": ["hemoglobin", "haemoglobin", "hgb", "hb"],
             "exclude": ["corpuscular", "mean", "mch", "mchc"]},
    "WBC":  {"aliases": ["wbc", "leukocytes", "leucocytes", "white blood"], "exclude": []},
    "RBC":  {"aliases": ["rbc", "erythrocytes", "red blood"], "exclude": ["distribution", "rdw"]},
    "HCT":  {"aliases": ["hematocrit", "haematocrit", "hct", "pcv"], "exclude": []},
    "PLT":  {"aliases": ["platelet", "platelets", "plt"],
             "exclude": ["distribution", "pdw", "mpv", "mean"]},
    "MCV":  {"aliases": ["mcv", "mean corpuscular volume"], "exclude": []},
    "MCH":  {"aliases": ["mch", "mean corpuscular hemoglobin"], "exclude": ["mchc", "concentration"]},
    "MCHC": {"aliases": ["mchc", "mean corpuscular hemoglobin concentration"], "exclude": []},
}


def find_test_in_rows(rows, test_code):
    """Return (value_str, confidence) of the first number right of the test name, or None."""
    spec = CBC_ALIASES.get(test_code)
    if not spec or not rows:
        return None

    for r in rows:
        tokens = [re.sub(r"[^a-z]", "", w["text"].lower()) for w in r["words"]]
        if any(ex in tokens or ex in r["text"].lower() for ex in spec["exclude"]):
            continue

        name_idx = None
        for alias in spec["aliases"]:
            a = alias.split()
            for i in range(len(tokens) - len(a) + 1):
                if tokens[i:i + len(a)] == a:
                    name_idx = i + len(a) - 1
                    break
            if name_idx is not None:
                break
        if name_idx is None:
            continue

        for w in r["words"][name_idx + 1:]:
            if is_number(w["text"]):
                return clean_number(w["text"]), w["confidence"]
    return None


def row_value_for_test(rows, test_code):
    """Notebook-compatible wrapper: value string only."""
    hit = find_test_in_rows(rows, test_code)
    return hit[0] if hit else None


def extract_cbc_values(rows, tests=None):
    """Extract every known CBC test found in the rows."""
    found = []
    for code in tests or CBC_ALIASES:
        hit = find_test_in_rows(rows, code)
        if hit:
            found.append({"test": code, "value": float(hit[0]), "confidence": hit[1]})
    return found
