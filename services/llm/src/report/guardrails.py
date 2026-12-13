"""Safety and faithfulness checks run on the assembled Report before returning it."""
import re
from typing import Iterable, Optional

from mica_schemas import (
    Extraction,
    Labs,
    NOT_MENTIONED_AR,
    Report,
    UnsupportedClaim,
    Xray,
)

from ..normalize import ar_normalize

_NUM_RE = re.compile(r"\d+(?:\.\d+)?")

_FORBIDDEN_PHRASES = (
    "تشخيص نهائي",
    "التشخيص النهائي",
    "مؤكد أنه مصاب",
    "المريض مصاب ب",
    "يعاني بالتأكيد من",
    "يجب تناول",
    "يُصرف له",
    "يصرف له",
    "أصف له",
)

# Common Egyptian-clinic medications (Arabic + English) checked if ungrounded.
_COMMON_DRUGS = (
    "بنادول", "بانادول", "panadol",
    "كونكور", "concor",
    "بروفين", "brufen", "ibuprofen",
    "كتافلام", "cataflam",
    "فولتارين", "voltaren", "diclofenac",
    "أوجمنتين", "اوجمنتين", "augmentin", "amoxicillin",
    "ميتفورمين", "جلوكوفاج", "metformin", "glucophage",
    "نيكسيوم", "nexium", "omeprazole",
    "أسبرين", "اسبرين", "aspirin",
    "إنسولين", "انسولين", "insulin",
    "لازيكس", "lasix",
    "ليبيتور", "lipitor", "atorvastatin",
    "بلافيكس", "plavix",
    "كلكسان", "clexane",
    "وارفارين", "warfarin",
    "فنتولين", "ventolin",
    "فلاجيل", "flagyl",
    "زيثروماكس", "zithromax",
)


_AR_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789")


def _find_numbers(text: str) -> list[str]:
    return _NUM_RE.findall((text or "").translate(_AR_DIGITS))


def _extract_numbers(texts: Iterable[str]) -> set[str]:
    nums: set[str] = set()
    for t in texts:
        if not t:
            continue
        for m in _find_numbers(t):
            val = m.rstrip("0").rstrip(".") if "." in m else m
            nums.add(m)
            nums.add(val or "0")
    return nums


def _collect_allowed_texts(
    ex: Extraction,
    labs: Optional[Labs],
    xray: Optional[Xray],
) -> list[str]:
    texts: list[str] = []
    if ex.chief_complaint:
        texts.extend([ex.chief_complaint.value, ex.chief_complaint.evidence])
    for s in ex.symptoms:
        texts.extend([s.name, s.name_ar or "", s.duration or "", s.severity or "", s.onset or "", s.evidence])
    for d in ex.denied_symptoms:
        texts.extend([d.name, d.name_ar or "", d.evidence])
    for h in (*ex.past_history, *ex.allergies, *ex.family_history, *ex.social_history):
        texts.extend([h.value, h.duration or "", h.evidence])
    for m in ex.medications:
        texts.extend([m.name, m.dose or "", m.frequency or "", m.evidence])

    if labs is not None:
        for t in labs.tests:
            parts = [t.name_raw, t.name_std or "", t.unit or ""]
            if t.value is not None:
                parts.extend([str(t.value), f"{t.value:g}"])
            if t.ref_low is not None:
                parts.append(f"{t.ref_low:g}")
            if t.ref_high is not None:
                parts.append(f"{t.ref_high:g}")
            texts.extend(parts)

    if xray is not None:
        p = xray.prediction.probability
        texts.extend([xray.view, xray.prediction.label, str(p), f"{p:.2f}", xray.disclaimer])
        # numbers the report sections are allowed to quote next to the label
        for extra in (xray.probabilities.get("pneumonia"), xray.prediction.decision_threshold):
            if extra is not None:
                texts.extend([str(extra), f"{extra:.2f}"])

    return texts


def check_report(
    report: Report,
    ex: Extraction,
    labs: Optional[Labs] = None,
    xray: Optional[Xray] = None,
) -> list[UnsupportedClaim]:
    """Validate report numbers, medications, sources, and non-diagnostic phrasing."""
    claims: list[UnsupportedClaim] = []
    allowed_texts = _collect_allowed_texts(ex, labs, xray)
    allowed_numbers = _extract_numbers(allowed_texts)
    allowed_corpus = " ".join(ar_normalize(t) for t in allowed_texts if t)

    for sec_name, sec in report.sections.model_dump().items():
        text = sec["text"]
        if text.strip() == NOT_MENTIONED_AR:
            continue

        if not sec["sources"]:
            claims.append(UnsupportedClaim(
                section=sec_name, text=text[:80], reason="missing_sources"
            ))

        norm_sec = ar_normalize(text)
        for num in _find_numbers(text):
            trimmed = num.rstrip("0").rstrip(".") if "." in num else num
            if num not in allowed_numbers and trimmed not in allowed_numbers:
                claims.append(UnsupportedClaim(
                    section=sec_name, text=num, reason="unknown_number"
                ))

        if sec_name in ("hpi", "assessment", "past_history"):
            for drug in _COMMON_DRUGS:
                nd = ar_normalize(drug)
                if re.search(rf"(?<!\S){re.escape(nd)}(?!\S)", norm_sec):
                    if not re.search(rf"(?<!\S){re.escape(nd)}(?!\S)", allowed_corpus):
                        claims.append(UnsupportedClaim(
                            section=sec_name, text=drug, reason="ungrounded_medication"
                        ))

        if sec_name in ("hpi", "assessment", "investigations"):
            for phrase in _FORBIDDEN_PHRASES:
                if phrase in text:
                    claims.append(UnsupportedClaim(
                        section=sec_name, text=phrase, reason="definitive_diagnosis"
                    ))

        if sec_name == "assessment" and "مقترح للمراجعة" not in text:
            claims.append(UnsupportedClaim(
                section="assessment", text=text[:80], reason="missing_review_prefix"
            ))

    return claims
