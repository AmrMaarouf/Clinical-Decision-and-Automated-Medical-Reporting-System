import copy
import json
import shutil
from pathlib import Path

import pytest
from docx import Document
from docx.oxml.ns import qn

from report_export import ExportError, export_report, pick_font

DATA = Path(__file__).parent / "data" / "report_demo.json"
HAS_SOFFICE = bool(shutil.which("soffice") or shutil.which("libreoffice"))


@pytest.fixture
def rep():
    return json.loads(DATA.read_text(encoding="utf-8"))


def _text(path):
    return "\n".join(p.text for p in Document(path).paragraphs)


def test_docx_is_rtl_and_has_all_sections(tmp_path, rep):
    res = export_report(rep, tmp_path, "docx")
    d = Document(res["docx"])
    text = _text(res["docx"])
    for s in rep["sections"].values():
        assert s["text"] in text
    for h in ("الشكوى الرئيسية", "التقييم المقترح", "الخطة"):
        assert h in text
    body = [p for p in d.paragraphs if p.text.strip()]
    assert all(p._p.pPr.find(qn("w:bidi")) is not None for p in body)
    assert "مسودة" in text and "مقترح للمراجعة" in text
    assert "يحتاج مراجعة الدكتور" in text


def test_sources_and_ai_marker_are_printed(tmp_path, rep):
    text = _text(export_report(rep, tmp_path, "docx")["docx"])
    assert "seg:1" in text and "extraction.chief_complaint" in text
    assert "صيغ بواسطة الذكاء الاصطناعي" in text


def test_status_and_unsupported_claims_shown(tmp_path, rep):
    r = copy.deepcopy(rep)
    r["status"] = "signed"
    r["unsupported_claims"] = [{"section": "hpi", "text": "ضغط 150", "reason": "الرقم غير موجود في المدخلات"}]
    r["meta"] = {"model": "qwen-x", "prompt_version": "v3"}
    text = _text(export_report(r, tmp_path, "docx")["docx"])
    assert "موقّع" in text and "ضغط 150" in text and "qwen-x" in text


def test_invalid_report_is_rejected(tmp_path, rep):
    bad = copy.deepcopy(rep)
    bad["sections"]["assessment"]["requires_review"] = False
    with pytest.raises(Exception):
        export_report(bad, tmp_path, "docx")


def test_bad_fmt(tmp_path, rep):
    with pytest.raises(ExportError):
        export_report(rep, tmp_path, "html")


def test_weird_case_id_makes_safe_filename(tmp_path, rep):
    r = copy.deepcopy(rep)
    r["case_id"] = "../x y"
    out = export_report(r, tmp_path, "docx")["docx"]
    assert out.parent == tmp_path and ".." not in out.name and " " not in out.name


def test_control_characters_do_not_crash(tmp_path, rep):
    r = copy.deepcopy(rep)
    r["sections"]["hpi"]["text"] = "وجع\x00 في\x0b الصدر"
    export_report(r, tmp_path, "docx")


def test_pick_font_returns_a_name():
    assert isinstance(pick_font(), str) and pick_font()


@pytest.mark.skipif(not HAS_SOFFICE, reason="LibreOffice not installed")
def test_pdf_is_made(tmp_path, rep):
    res = export_report(rep, tmp_path, "both")
    pdf = res["pdf"].read_bytes()
    assert pdf.startswith(b"%PDF") and len(pdf) > 5000
    only = export_report(rep, tmp_path / "o", "pdf")
    assert list(only) == ["pdf"] and only["pdf"].is_file()
