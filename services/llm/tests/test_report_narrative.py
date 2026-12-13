import json
from pathlib import Path

import pytest
from mica_schemas import Extraction, Labs, NOT_MENTIONED_AR, Xray

from src.report.narrative import MAX_RETRIES, _build_assessment_facts, write_assessment, write_hpi
from tests.test_extract import FakeClient

FX = Path("/app/fixtures/v1") if Path("/app/fixtures/v1").is_dir() else (
    Path(__file__).resolve().parents[3] / "fixtures" / "v1"
)


def _load(name: str) -> dict:
    return json.loads((FX / name).read_text(encoding="utf-8"))


def test_write_hpi_happy_path():
    ex = Extraction.model_validate(_load("extraction.json"))
    out = {
        "sentences": [
            {"text": "المريض يشكو من وجع في الصدر منذ يومين.", "refs": ["F1", "F2"]},
            {"text": "ويوجد كحة وينفي وجود سخونية.", "refs": ["F3", "F4"]},
        ]
    }
    c = FakeClient(json.dumps(out, ensure_ascii=False))
    sec = write_hpi(ex, client=c, model="m")
    assert sec.generated_by == "llm"
    assert sec.sources == ["seg:1", "seg:3"]
    assert "وجع في الصدر" in sec.text


def test_write_hpi_empty_skips_llm():
    c = FakeClient()
    sec = write_hpi(Extraction(case_id="c1"), client=c, model="m")
    assert c.calls == [] and sec.text == NOT_MENTIONED_AR and sec.sources == []


def test_write_assessment_combines_extraction_labs_and_xray():
    ex = Extraction.model_validate(_load("extraction.json"))
    labs = Labs.model_validate(_load("labs.json"))
    xray = Xray.model_validate(_load("xray.json"))
    out = {
        "sentences": [
            {"text": "وجع في الصدر مع كحة وانخفاض HGB ونتيجة أشعة تشير إلى التهاب رئوي باحتمال 0.81.",
             "refs": ["F1", "F7", "F10"]},
        ]
    }
    c = FakeClient(json.dumps(out, ensure_ascii=False))
    sec = write_assessment(ex, labs=labs, xray=xray, client=c, model="m")
    assert sec.requires_review is True
    assert sec.text.startswith("مقترح للمراجعة:")
    assert "extraction.chief_complaint" in sec.sources
    assert "labs" in sec.sources and "xray" in sec.sources


def test_assessment_fact_quotes_pneumonia_probability_and_threshold():
    data = _load("xray.json")
    data["prediction"] = {"label": "normal", "probability": 0.24, "decision_threshold": 0.9104}
    data["probabilities"] = {"normal": 0.24, "pneumonia": 0.76}
    facts = _build_assessment_facts(Extraction(case_id="c1"), None, Xray.model_validate(data))
    x_fact = next(f for f in facts if f.source == "xray")
    assert "0.76" in x_fact.text and "0.91" in x_fact.text
    assert "0.24" not in x_fact.text


def test_write_assessment_empty_keeps_requires_review():
    c = FakeClient()
    sec = write_assessment(Extraction(case_id="c1"), client=c, model="m")
    assert c.calls == []
    assert sec.text == NOT_MENTIONED_AR and sec.requires_review is True


def test_unknown_fact_ref_retries_and_rejects():
    ex = Extraction.model_validate(_load("extraction.json"))
    bad = {"sentences": [{"text": "جملة بمصدر وهمي.", "refs": ["F99"]}]}
    good = {"sentences": [{"text": "المريض يشكو من وجع في الصدر.", "refs": ["F1"]}]}
    c = FakeClient(json.dumps(bad, ensure_ascii=False), json.dumps(good, ensure_ascii=False))
    sec = write_hpi(ex, client=c, model="m")
    assert len(c.calls) == 2 and sec.sources == ["seg:1"]

    c_fail = FakeClient(*[json.dumps(bad, ensure_ascii=False)] * (MAX_RETRIES + 1))
    with pytest.raises(ValueError):
        write_hpi(ex, client=c_fail, model="m")