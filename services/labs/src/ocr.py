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


RANGE_RE = re.compile(r"(\d+(?:\.\d+)?)\s*[-–]\s*(\d+(?:\.\d+)?)")
LT_RE = re.compile(r"<\s*=?\s*(\d+(?:\.\d+)?)")
GT_RE = re.compile(r">\s*=?\s*(\d+(?:\.\d+)?)")
EXP_UNIT_RE = re.compile(r"^(?:x)?10[\^*°~'`4a-z]?([369])/([a-z0-9]+)$")
TWO_NUM_RANGE_RE = re.compile(r"(\d+(?:\.\d+)?)\s+(\d+(?:\.\d+)?)\s*$")

CANONICAL_UNITS = {
    "%": "%",
    "fl": "fL",
    "f1": "fL",
    "fi": "fL",
    "f|": "fL",
    "ft": "fL",
    "f!": "fL",
    "f/": "fL",
    "um3": "fL",
    "um^3": "fL",
    "pg": "pg",
    "g/dl": "g/dL",
    "g/d1": "g/dL",
    "g/di": "g/dL",
    "mg/dl": "mg/dL",
    "u/l": "U/L",
    "mmol/l": "mmol/L",
    "k/ul": "10^3/uL",
    "m/ul": "10^6/uL",
    "/ul": "/uL",
}


def normalize_unit(raw: str) -> str | None:
    cleaned = raw.strip(".,;()[]").replace("µ", "u").replace("μ", "u")
    if not cleaned:
        return None
    low = re.sub(r"\s+", "", cleaned).lower()
    if low in CANONICAL_UNITS:
        return CANONICAL_UNITS[low]
    if m := EXP_UNIT_RE.fullmatch(low):
        exp, denom = m.group(1), m.group(2)
        denom_canon = "uL" if denom in {"ul", "uul", "pl", "il"} else ("L" if denom == "l" else denom)
        return f"10^{exp}/{denom_canon}"
    return None

PLAUSIBLE_BOUNDS = {
    "HGB": (3.0, 25.0),
    "WBC": (0.1, 100.0),
    "RBC": (1.0, 9.0),
    "HCT": (5.0, 70.0),
    "PLT": (5.0, 1500.0),
    "MCV": (40.0, 140.0),
    "MCH": (15.0, 50.0),
    "MCHC": (20.0, 45.0),
}


def is_plausible(test_code: str, value: float) -> bool:
    bounds = PLAUSIBLE_BOUNDS.get(test_code)
    if bounds is None:
        return True
    return bounds[0] <= value <= bounds[1]


def leading_digit_suggestion(
    test_code: str, value: float, ref_low: float | None, ref_high: float | None
) -> float | None:
    s = f"{value:g}"
    if len(s) < 2 or not s[0].isdigit():
        return None
    try:
        candidate = float(s[1:])
    except ValueError:
        return None
    if not is_plausible(test_code, candidate):
        return None
    if ref_low is not None and candidate < ref_low:
        return None
    if ref_high is not None and candidate > ref_high:
        return None
    return candidate


def compute_flag(value: float | None, ref_low: float | None, ref_high: float | None) -> str:
    if value is None or (ref_low is None and ref_high is None):
        return "unknown"
    if ref_low is not None and value < ref_low:
        return "low"
    if ref_high is not None and value > ref_high:
        return "high"
    return "normal"


def _find_unit_in_text(text: str) -> str | None:
    text = text.strip()
    if not text:
        return None
    for tok in text.split():
        if u := normalize_unit(tok):
            return u
    return normalize_unit(text)


def _parse_unit_and_range(tail_tokens: list[str]) -> tuple[str | None, float | None, float | None]:
    tail_text = " ".join(tail_tokens)
    ref_low = ref_high = None
    range_start = len(tail_text)
    range_end = len(tail_text)
    if m := RANGE_RE.search(tail_text):
        lo, hi = float(m.group(1)), float(m.group(2))
        if lo <= hi:
            ref_low, ref_high = lo, hi
            range_start, range_end = m.start(), m.end()
    elif m := LT_RE.search(tail_text):
        ref_high = float(m.group(1))
        range_start, range_end = m.start(), m.end()
    elif m := GT_RE.search(tail_text):
        ref_low = float(m.group(1))
        range_start, range_end = m.start(), m.end()
    elif m := TWO_NUM_RANGE_RE.search(tail_text):
        lo, hi = float(m.group(1)), float(m.group(2))
        if lo <= hi:
            ref_low, ref_high = lo, hi
            range_start, range_end = m.start(), m.end()

    unit = _find_unit_in_text(tail_text[:range_start])
    if unit is None and range_end < len(tail_text):
        unit = _find_unit_in_text(tail_text[range_end:])

    return unit, ref_low, ref_high


def extract_cbc_details(rows, tests=None):
    """Extract CBC tests with value, confidence, unit, reference range, and row."""
    found = []
    for code in tests or CBC_ALIASES:
        spec = CBC_ALIASES.get(code)
        if not spec or not rows:
            continue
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
            for j, w in enumerate(r["words"][name_idx + 1:], start=name_idx + 1):
                if is_number(w["text"]):
                    val = float(clean_number(w["text"]))
                    tail = [tw["text"] for tw in r["words"][j + 1:]]
                    unit, ref_low, ref_high = _parse_unit_and_range(tail)
                    if unit is None and j > name_idx + 1:
                        pre_text = " ".join(tw["text"] for tw in r["words"][name_idx + 1:j])
                        unit = _find_unit_in_text(pre_text)
                    found.append({
                        "test": code,
                        "value": val,
                        "confidence": w["confidence"],
                        "unit": unit,
                        "ref_low": ref_low,
                        "ref_high": ref_high,
                        "row": r,
                    })
                    break
            if found and found[-1]["test"] == code:
                break
    return found


def row_value_for_test(rows, test_code):
    """Notebook-compatible wrapper: value string only."""
    hit = find_test_in_rows(rows, test_code)
    return hit[0] if hit else None


def extract_cbc_values(rows, tests=None):
    """Extract every known CBC test found in the rows."""
    return [
        {"test": d["test"], "value": d["value"], "confidence": d["confidence"]}
        for d in extract_cbc_details(rows, tests=tests)
    ]
