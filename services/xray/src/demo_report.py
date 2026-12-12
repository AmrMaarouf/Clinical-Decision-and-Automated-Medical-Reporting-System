"""Demo only: build a Report (mica_schemas.Report) from an X-ray result, to export it as PDF right from the demo page.
Only what the X-ray service really knows is filled; everything else is 'not mentioned' (never invented)."""
from __future__ import annotations

from typing import Optional

from mica_schemas.report import NOT_MENTIONED_AR, Report, ReportMeta, Section, Sections
from mica_schemas.xray import Xray

LABEL_AR = {"normal": "طبيعية", "pneumonia": "تشير لاشتباه التهاب رئوي", "uncertain": "غير مؤكدة"}
WARN_AR = {
    "low_resolution": "دقة الصورة منخفضة", "low_contrast": "تباين ضعيف", "unusual_brightness": "سطوع غير معتاد",
    "unusual_aspect_ratio": "نسبة أبعاد غير معتادة", "gradcam_focus_on_border": "خريطة الحرارة مركزة على الحواف",
    "gradcam_failed": "تعذّر إنشاء خريطة الحرارة", "possibly_not_chest_xray": "الصورة غالبًا ليست أشعة صدر والنتيجة غير صالحة",
    "near_decision_threshold": "احتمال الالتهاب الرئوي أعلى من 50% رغم أن التصنيف «طبيعي» (عتبة القرار عالية لزيادة الحساسية)، ويحتاج مراجعة أخصائي",
}
MAX_COMPLAINT = 500


def _missing() -> Section:
    return Section(text=NOT_MENTIONED_AR, sources=[], generated_by="code", requires_review=False)


def build_demo_report(x: Xray, complaint: Optional[str] = None) -> Report:
    label = x.prediction.label
    # Quote P(pneumonia): the label is a threshold decision and "normal" can still
    # carry a high pneumonia probability with the high-sensitivity screening cut.
    p_pneu = x.probabilities.get("pneumonia", x.prediction.probability)
    thr = x.prediction.decision_threshold
    thr_txt = f"، وعتبة القرار {thr:.2f}" if thr is not None else ""
    inv = (f"الأشعة: نتيجة آلية مساعدة {LABEL_AR.get(label, label)} "
           f"(احتمال الالتهاب الرئوي {p_pneu:.2f}{thr_txt})، وليست تشخيصًا ومحتاجة مراجعة أخصائي أشعة.")
    if x.quality_warnings:
        inv += " تنبيهات الصورة: " + "، ".join(WARN_AR.get(w, w) for w in x.quality_warnings) + "."
    c = (complaint or "").strip()[:MAX_COMPLAINT]
    chief = Section(text=c, sources=["demo_input"], generated_by="code") if c else _missing()
    return Report(
        case_id=x.case_id,
        status="draft",
        sections=Sections(
            chief_complaint=chief,
            hpi=_missing(),
            past_history=_missing(),
            examination=_missing(),
            investigations=Section(text=inv, sources=["xray"], generated_by="code"),
            assessment=Section(
                text=f"مقترح للمراجعة: نتيجة الأشعة الآلية ({LABEL_AR.get(label, label)}) تحتاج تقييم الدكتور.",
                sources=["xray"], generated_by="code", requires_review=True),
            plan=_missing(),
        ),
        meta=ReportMeta(model=f"{x.model.name} {x.model.version}", prompt_version=None),
    )
