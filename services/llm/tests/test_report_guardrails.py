import copy
import json
from pathlib import Path

import pytest
from mica_schemas import Extraction, Labs, Report, Xray

from src.report.build import build_report
from src.report.guardrails import check_report
from tests.test_extract import FakeClient

FX = Path("/app/fixtures/v1") if Path("/app/fixtures/v1").is_dir() else (
    Path(__file__).resolve().parents[3] / "fixtures" / "v1"
)


def _load(name: str) -> dict:
    return json.loads((FX / name).read_text(encoding="utf-8"))


def _clean_report() -> tuple[Report, Extraction, Labs, Xray]:
    ex = Extraction.model_validate(_load("extraction.json"))
    labs = Labs.model_validate(_load("labs.json"))
    xray = Xray.model_validate(_load("xray.json"))
    hpi_out = {"sentences": [{"text": "المريض يشكو من وجع في الصدر منذ يومين.", "refs": ["F1"]}]}
    assess_out = {"sentences": [
        {"text": "مقترح للمراجعة: وجع في الصدر مع انخفاض 10.2 وأشعة تشير لالتهاب رئوي باحتمال 0.81.",
         "refs": ["F1", "F6", "F9"]},
    ]}
    c = FakeClient(json.dumps(hpi_out, ensure_ascii=False),
                   json.dumps(assess_out, ensure_ascii=False))
    rep = build_report(ex, labs=labs, xray=xray, client=c, model="m")
    return rep, ex, labs, xray


def test_clean_report_has_zero_unsupported_claims():
    rep, ex, labs, xray = _clean_report()
    assert rep.unsupported_claims == []
    assert check_report(rep, ex, labs=labs, xray=xray) == []
    assert rep.sections.assessment.requires_review is True
    assert "labs" in rep.sections.investigations.sources


def test_pneumonia_probability_and_threshold_are_allowed_numbers():
    rep, ex, labs, xray = _clean_report()
    data = xray.model_dump()
    data["prediction"] = {"label": "normal", "probability": 0.24, "decision_threshold": 0.9104}
    data["probabilities"] = {"normal": 0.24, "pneumonia": 0.76}
    xray = Xray.model_validate(data)
    rep_data = rep.model_dump()
    rep_data["sections"]["investigations"]["text"] = (
        "الأشعة: نتيجة آلية مساعدة تشير إلى (طبيعي)، احتمال الالتهاب الرئوي 0.76 (عتبة القرار 0.91).")
    rep_data["sections"]["assessment"]["text"] = "مقترح للمراجعة: نتيجة الأشعة تحتاج مراجعة أخصائي."
    claims = check_report(Report.model_validate(rep_data), ex, labs=labs, xray=xray)
    assert not any(c.reason == "unknown_number" for c in claims)


@pytest.mark.parametrize("section,new_text,expected_reason", [
    ("investigations", "الهيموجلوبين: 15.8 g/dL.", "unknown_number"),
    ("assessment", "مقترح للمراجعة: احتمال الالتهاب 0.95.", "unknown_number"),
    ("hpi", "المريض يتناول جرعة 500 مجم يومياً.", "unknown_number"),
    ("hpi", "الأعراض مستمرة منذ 7 أيام.", "unknown_number"),
    ("assessment", "مقترح للمراجعة: يُنصح بتجربة أوجمنتين.", "ungrounded_medication"),
    ("hpi", "المريض يأخذ بروفين للألم.", "ungrounded_medication"),
    ("assessment", "مقترح للمراجعة: تشخيص نهائي التهاب رئوي.", "definitive_diagnosis"),
    ("assessment", "مقترح للمراجعة: المريض مصاب بالتهاب رئوي.", "definitive_diagnosis"),
    ("assessment", "مقترح للمراجعة: يجب تناول مضاد حيوي فوراً.", "definitive_diagnosis"),
    ("assessment", "وجع في الصدر مع كحة.", "missing_review_prefix"),
])
def test_planted_errors_are_caught(section, new_text, expected_reason):
    rep, ex, labs, xray = _clean_report()
    data = rep.model_dump()
    data["sections"][section]["text"] = new_text
    bad_rep = Report.model_validate(data)
    claims = check_report(bad_rep, ex, labs=labs, xray=xray)
    assert any(c.section == section and c.reason == expected_reason for c in claims)