import json
from pathlib import Path

from mica_schemas import Extraction, Labs, NOT_MENTIONED_AR, Xray

from src.report.sections import (
    build_chief_complaint,
    build_investigations,
    build_past_history,
    not_mentioned_section,
)

FX = Path("/app/fixtures/v1") if Path("/app/fixtures/v1").is_dir() else (
    Path(__file__).resolve().parents[3] / "fixtures" / "v1"
)


def _load(name: str) -> dict:
    return json.loads((FX / name).read_text(encoding="utf-8"))


def test_chief_complaint_from_fixture_and_empty():
    ex = Extraction.model_validate(_load("extraction.json"))
    sec = build_chief_complaint(ex)
    assert "وجع في الصدر" in sec.text
    assert sec.sources == ["extraction.chief_complaint"]
    assert sec.generated_by == "code"

    empty_sec = build_chief_complaint(Extraction(case_id="c1"))
    assert empty_sec.text == NOT_MENTIONED_AR and empty_sec.sources == []


def test_past_history_from_fixture_and_empty():
    ex = Extraction.model_validate(_load("extraction.json"))
    sec = build_past_history(ex)
    assert "hypertension" in sec.text and "كونكور" in sec.text
    assert "extraction.past_history" in sec.sources
    assert "extraction.medications" in sec.sources

    empty_sec = build_past_history(Extraction(case_id="c1"))
    assert empty_sec.text == NOT_MENTIONED_AR and empty_sec.sources == []


def test_investigations_with_labs_and_xray():
    labs = Labs.model_validate(_load("labs.json"))
    xray = Xray.model_validate(_load("xray.json"))
    sec = build_investigations(labs=labs, xray=xray)
    assert "HGB: 10.2 g/dL (منخفض)" in sec.text
    assert "التهاب رئوي" in sec.text
    assert "احتمال الالتهاب الرئوي 0.81" in sec.text
    assert xray.disclaimer in sec.text
    assert sec.sources == ["labs", "xray"]
    assert sec.requires_review is False


def test_investigations_quote_pneumonia_probability_not_label_confidence():
    # a "normal" label from the high-sensitivity cut must not read as a confident normal:
    # quote P(pneumonia)=0.76 and the threshold, never the label confidence 0.24
    data = _load("xray.json")
    data["prediction"] = {"label": "normal", "probability": 0.24, "decision_threshold": 0.9104}
    data["probabilities"] = {"normal": 0.24, "pneumonia": 0.76}
    sec = build_investigations(labs=None, xray=Xray.model_validate(data))
    assert "طبيعي" in sec.text and "0.76" in sec.text and "0.91" in sec.text
    assert "0.24" not in sec.text


def test_investigations_handles_missing_or_partial_inputs():
    labs = Labs.model_validate(_load("labs.json"))
    xray = Xray.model_validate(_load("xray.json"))

    only_labs = build_investigations(labs=labs, xray=None)
    assert only_labs.sources == ["labs"]

    only_xray = build_investigations(labs=None, xray=xray)
    assert only_xray.sources == ["xray"]

    neither = build_investigations(labs=None, xray=None)
    assert neither.text == NOT_MENTIONED_AR and neither.sources == []


def test_investigations_flags_review_when_uncertain_or_low_confidence():
    labs = Labs.model_validate(_load("labs.json"))
    labs.tests[0].needs_review = True
    sec = build_investigations(labs=labs, xray=None)
    assert sec.requires_review is True and "يحتاج مراجعة" in sec.text


def test_investigations_flags_review_for_uncertain_xray():
    data = _load("xray.json")
    data["prediction"] = {"label": "uncertain", "probability": 0.76, "decision_threshold": 0.91}
    data["probabilities"] = {"normal": 0.24, "pneumonia": 0.76}
    sec = build_investigations(labs=None, xray=Xray.model_validate(data))
    assert sec.requires_review is True
    assert "غير مؤكد" in sec.text


def test_not_mentioned_section():
    sec = not_mentioned_section()
    assert sec.text == NOT_MENTIONED_AR and sec.sources == []