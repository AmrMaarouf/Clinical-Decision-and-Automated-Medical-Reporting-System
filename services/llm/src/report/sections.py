"""Deterministic (code-only) report sections built from Extraction, Labs, and Xray."""
from typing import Optional

from mica_schemas import Extraction, Labs, NOT_MENTIONED_AR, Section, Xray

_FLAG_AR = {
    "low": "منخفض",
    "normal": "طبيعي",
    "high": "مرتفع",
    "unknown": "غير محدد",
}

_XRAY_LABEL_AR = {
    "normal": "طبيعي",
    "pneumonia": "التهاب رئوي",
    "uncertain": "غير مؤكد",
    "fracture": "كسر",
}


def not_mentioned_section() -> Section:
    """Return the standard empty section allowed by the Report schema."""
    return Section(text=NOT_MENTIONED_AR, sources=[], generated_by="code", requires_review=False)


def build_chief_complaint(ex: Extraction) -> Section:
    if ex.chief_complaint is None:
        return not_mentioned_section()
    return Section(
        text=f"{ex.chief_complaint.value}.",
        sources=["extraction.chief_complaint"],
        generated_by="code",
        requires_review=False,
    )


def build_past_history(ex: Extraction) -> Section:
    parts: list[str] = []
    sources: list[str] = []

    if ex.past_history:
        items = [
            f"{it.value} ({it.duration})" if it.duration else it.value
            for it in ex.past_history
        ]
        parts.append("الأمراض السابقة: " + "، ".join(items) + ".")
        sources.append("extraction.past_history")
    else:
        parts.append(f"الأمراض السابقة: {NOT_MENTIONED_AR}.")

    if ex.medications:
        meds = []
        for m in ex.medications:
            details = [d for d in (m.dose, m.frequency) if d]
            meds.append(f"{m.name} ({' - '.join(details)})" if details else m.name)
        parts.append("الأدوية: " + "، ".join(meds) + ".")
        sources.append("extraction.medications")
    else:
        parts.append(f"الأدوية: {NOT_MENTIONED_AR}.")

    if ex.allergies:
        allergies = [a.value for a in ex.allergies]
        parts.append("الحساسية: " + "، ".join(allergies) + ".")
        sources.append("extraction.allergies")
    else:
        parts.append(f"الحساسية: {NOT_MENTIONED_AR}.")

    if ex.family_history:
        fam = [f.value for f in ex.family_history]
        parts.append("التاريخ العائلي: " + "، ".join(fam) + ".")
        sources.append("extraction.family_history")

    if ex.social_history:
        soc = [s.value for s in ex.social_history]
        parts.append("التاريخ الاجتماعي: " + "، ".join(soc) + ".")
        sources.append("extraction.social_history")

    if not sources:
        return not_mentioned_section()

    return Section(
        text=" ".join(parts),
        sources=sources,
        generated_by="code",
        requires_review=False,
    )


def build_investigations(
    labs: Optional[Labs] = None,
    xray: Optional[Xray] = None,
) -> Section:
    parts: list[str] = []
    sources: list[str] = []
    needs_review = False

    if labs is not None and labs.tests:
        lab_strs: list[str] = []
        for t in labs.tests:
            name = t.name_std or t.name_raw
            val = f"{t.value:g}" if t.value is not None else "غير مقروء"
            unit = f" {t.unit}" if t.unit else ""
            flag_ar = _FLAG_AR.get(t.flag, t.flag)
            suffix = " - يحتاج مراجعة" if t.needs_review else ""
            lab_strs.append(f"{name}: {val}{unit} ({flag_ar}{suffix})")
            if t.needs_review:
                needs_review = True
        if labs.warnings:
            needs_review = True
        parts.append("التحاليل: " + "، ".join(lab_strs) + ".")
        sources.append("labs")

    if xray is not None:
        label_ar = _XRAY_LABEL_AR.get(xray.prediction.label, xray.prediction.label)
        # The label is a threshold decision, so it can be "normal" while the model still
        # gives pneumonia a high probability. Quote the pneumonia probability (and the
        # threshold that produced the label), never the label confidence.
        p_pneu = xray.probabilities.get("pneumonia")
        thr = xray.prediction.decision_threshold
        prob = (f"احتمال الالتهاب الرئوي {p_pneu:.2f}" if p_pneu is not None
                else f"احتمال {xray.prediction.probability:.2f}")
        if thr is not None:
            prob += f" (عتبة القرار {thr:.2f})"
        parts.append(
            f"الأشعة ({xray.view}): نتيجة آلية مساعدة تشير إلى ({label_ar})، "
            f"{prob}. {xray.disclaimer}"
        )
        sources.append("xray")
        if xray.prediction.label == "uncertain" or xray.quality_warnings:
            needs_review = True

    if not sources:
        return not_mentioned_section()

    return Section(
        text=" ".join(parts),
        sources=sources,
        generated_by="code",
        requires_review=needs_review,
    )