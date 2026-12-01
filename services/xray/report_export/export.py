"""report.json (mica_schemas.Report) -> Arabic right-to-left DOCX, then PDF through LibreOffice.

Route chosen by the project guide (Task 4): python-docx with w:bidi/w:rtl + an Arabic font, then
`soffice --headless --convert-to pdf`. This avoids the broken/reversed Arabic that many PDF libraries
produce. The report is a DRAFT for the doctor: status, 'AI-generated' and 'needs review' markers and
the sources of every section are printed in the document, nothing is hidden.
"""
from __future__ import annotations

import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Union

from docx import Document
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor
from mica_schemas.report import NOT_MENTIONED_AR, Report

FONT_PREFERENCE = ["Amiri", "Noto Naskh Arabic", "Noto Sans Arabic", "Noto Kufi Arabic", "DejaVu Sans"]
CASE_RE = re.compile(r"[^A-Za-z0-9_-]")
_BAD_XML = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")

HEADINGS = [
    ("chief_complaint", "الشكوى الرئيسية"),
    ("hpi", "تاريخ الحالة الحالية"),
    ("past_history", "التاريخ المرضي والأدوية والحساسية"),
    ("examination", "الفحص السريري"),
    ("investigations", "الفحوصات (التحاليل والأشعة)"),
    ("assessment", "التقييم المقترح"),
    ("plan", "الخطة"),
]
STATUS_AR = {
    "draft": ("مسودة", "هذا التقرير مسودة مولّدة آليًا ولم تتم مراجعته بعد. لا يُعتمد قبل مراجعة الدكتور."),
    "reviewed": ("تمت المراجعة", "تمت مراجعة التقرير ولم يُوقَّع بعد."),
    "signed": ("موقّع", "تقرير موقّع."),
}
DISCLAIMER = "ملاحظة مساعدة آلية، ليست تشخيصًا، وتحتاج مراجعة الدكتور."

DARK, GREY, ACCENT, WARN = RGBColor(0x1B, 0x24, 0x30), RGBColor(0x5D, 0x6B, 0x7A), RGBColor(0x1F, 0x3A, 0x5F), RGBColor(0xB7, 0x79, 0x1F)

RPR_ORDER = ["w:rStyle", "w:rFonts", "w:b", "w:bCs", "w:i", "w:iCs", "w:caps", "w:smallCaps", "w:strike", "w:dstrike",
             "w:outline", "w:shadow", "w:emboss", "w:imprint", "w:noProof", "w:snapToGrid", "w:vanish", "w:webHidden",
             "w:color", "w:spacing", "w:w", "w:kern", "w:position", "w:sz", "w:szCs", "w:highlight", "w:u", "w:effect",
             "w:bdr", "w:shd", "w:fitText", "w:vertAlign", "w:rtl", "w:cs", "w:em", "w:lang"]
PPR_ORDER = ["w:pStyle", "w:keepNext", "w:keepLines", "w:pageBreakBefore", "w:framePr", "w:widowControl", "w:numPr",
             "w:suppressLineNumbers", "w:pBdr", "w:shd", "w:tabs", "w:suppressAutoHyphens", "w:kinsoku", "w:wordWrap",
             "w:overflowPunct", "w:topLinePunct", "w:autoSpaceDE", "w:autoSpaceDN", "w:bidi", "w:adjustRightInd",
             "w:snapToGrid", "w:spacing", "w:ind", "w:contextualSpacing", "w:mirrorIndents", "w:suppressOverlap",
             "w:jc", "w:textDirection", "w:textAlignment", "w:textboxTightWrap", "w:outlineLvl", "w:divId",
             "w:cnfStyle", "w:rPr", "w:sectPr", "w:pPrChange"]


class ExportError(RuntimeError):
    pass


def _put(parent, tag: str, order: list[str], **attrs):
    """Insert <tag> into parent at the schema-correct position (Word is strict about child order)."""
    old = parent.find(qn(tag))
    if old is not None:
        parent.remove(old)
    el = OxmlElement(tag)
    for k, v in attrs.items():
        el.set(qn(k), v)
    parent.insert_element_before(el, *order[order.index(tag) + 1:])
    return el


def pick_font(preferred: list[str] = FONT_PREFERENCE) -> str:
    """First preferred font that fontconfig knows; last resort is the last entry."""
    try:
        out = subprocess.run(["fc-list", ":", "family"], capture_output=True, text=True, timeout=20).stdout
        have = {f.strip().lower() for line in out.splitlines() for f in line.split(",")}
    except Exception:
        return preferred[-1]
    for f in preferred:
        if f.lower() in have:
            return f
    return preferred[-1]


def _clean(s: str) -> str:
    return _BAD_XML.sub("", s)


def _par(container, font: str, align_rtl: bool = True, space_after: float = 4, keep_next: bool = False):
    p = container.add_paragraph()
    p.paragraph_format.space_after = Pt(space_after)
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.line_spacing = 1.3
    if keep_next:
        p.paragraph_format.keep_with_next = True
    ppr = p._p.get_or_add_pPr()
    if align_rtl:
        _put(ppr, "w:bidi", PPR_ORDER)
    return p


def _run(p, text: str, font: str, size: float = 12, bold: bool = False, italic: bool = False, color=DARK):
    r = p.add_run(_clean(text))
    r.font.size = Pt(size)
    r.font.bold = bold
    r.font.italic = italic
    r.font.color.rgb = color
    rpr = r._r.get_or_add_rPr()
    fonts = rpr.get_or_add_rFonts()
    for a in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
        fonts.set(qn(a), font)
    if bold:
        _put(rpr, "w:bCs", RPR_ORDER)
    if italic:
        _put(rpr, "w:iCs", RPR_ORDER)
    _put(rpr, "w:szCs", RPR_ORDER, **{"w:val": str(int(size * 2))})
    _put(rpr, "w:rtl", RPR_ORDER)
    return r


def _bottom_border(p, color="1F3A5F"):
    ppr = p._p.get_or_add_pPr()
    bdr = _put(ppr, "w:pBdr", PPR_ORDER)
    b = OxmlElement("w:bottom")
    for k, v in (("w:val", "single"), ("w:sz", "6"), ("w:space", "1"), ("w:color", color)):
        b.set(qn(k), v)
    bdr.append(b)


def _page_field(p, font: str):
    r = p.add_run()
    for kind, text in (("begin", None), (None, " PAGE "), ("end", None)):
        if kind:
            el = OxmlElement("w:fldChar")
            el.set(qn("w:fldCharType"), kind)
        else:
            el = OxmlElement("w:instrText")
            el.set(qn("xml:space"), "preserve")
            el.text = text
        r._r.append(el)
    r.font.size = Pt(9)


def build_docx(report: Report, path: Path, font: str) -> Path:
    doc = Document()
    sec = doc.sections[0]
    sec.page_width, sec.page_height = Cm(21), Cm(29.7)
    sec.left_margin = sec.right_margin = Cm(2.2)
    sec.top_margin, sec.bottom_margin = Cm(2.2), Cm(2.0)
    sec._sectPr.insert_element_before(OxmlElement("w:bidi"), "w:rtlGutter", "w:docGrid", "w:printerSettings", "w:sectPrChange")  # RTL page
    doc.core_properties.title = f"تقرير طبي - {report.case_id}"
    doc.core_properties.language = "ar"
    st = doc.styles["Normal"]
    st.font.name = font
    st.font.size = Pt(12)

    # header / footer
    hp = _par(sec.header, font, space_after=0)
    sec.header.paragraphs[0]._p.getparent().remove(sec.header.paragraphs[0]._p)
    _run(hp, f"MICA  ·  رقم الحالة: {report.case_id}", font, 9, color=GREY)
    fp = _par(sec.footer, font, space_after=0)
    sec.footer.paragraphs[0]._p.getparent().remove(sec.footer.paragraphs[0]._p)
    _run(fp, DISCLAIMER + "   |   صفحة ", font, 9, color=GREY)
    _page_field(fp, font)

    status_name, status_note = STATUS_AR.get(report.status, (report.status, ""))
    t = _par(doc, font, space_after=2)
    _run(t, "تقرير طبي", font, 22, bold=True, color=ACCENT)
    m = _par(doc, font, space_after=6)
    _run(m, f"رقم الحالة: {report.case_id}   ·   حالة التقرير: {status_name}", font, 11, color=GREY)
    b = _par(doc, font, space_after=10)
    _run(b, status_note, font, 11, bold=True, color=WARN if report.status != "signed" else ACCENT)
    _bottom_border(b, "B7791F")

    for key, title in HEADINGS:
        s = getattr(report.sections, key)
        h = _par(doc, font, space_after=3, keep_next=True)
        h.paragraph_format.space_before = Pt(10)
        _run(h, title, font, 14, bold=True, color=ACCENT)
        _bottom_border(h)
        body = _par(doc, font, space_after=3)
        missing = s.text.strip() == NOT_MENTIONED_AR
        _run(body, s.text, font, 12, italic=missing, color=GREY if missing else DARK)
        tags = []
        if s.generated_by == "llm":
            tags.append("صيغ بواسطة الذكاء الاصطناعي")
        if s.requires_review:
            tags.append("يحتاج مراجعة الدكتور")
        if tags:
            tp = _par(doc, font, space_after=2)
            _run(tp, "  ·  ".join(tags), font, 10, bold=True, color=WARN)
        if s.sources:
            sp = _par(doc, font, space_after=2)
            _run(sp, "المصادر: " + "، ".join(s.sources), font, 9, color=GREY)

    if report.unsupported_claims:
        h = _par(doc, font, space_after=3, keep_next=True)
        h.paragraph_format.space_before = Pt(14)
        _run(h, "ملاحظات الفحص الآلي: عبارات بدون دعم من المدخلات", font, 13, bold=True, color=WARN)
        _bottom_border(h, "B7791F")
        for c in report.unsupported_claims:
            p = _par(doc, font, space_after=3)
            _run(p, f"[{c.section}] {c.text}", font, 11)
            _run(p, f"  ({c.reason})", font, 10, color=GREY)

    if report.meta and (report.meta.model or report.meta.prompt_version):
        mp = _par(doc, font, space_after=0)
        mp.paragraph_format.space_before = Pt(14)
        _run(mp, f"النموذج: {report.meta.model or '-'}   ·   نسخة الـ prompt: {report.meta.prompt_version or '-'}",
             font, 9, color=GREY)

    doc.save(path)
    return path


def docx_to_pdf(docx: Path, out_dir: Path, timeout: int = 180) -> Path:
    soffice = shutil.which("soffice") or shutil.which("libreoffice")
    if not soffice:
        raise ExportError("LibreOffice (soffice) is not installed; cannot make PDF. Install libreoffice-writer.")
    out_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as profile:                       # private profile: no lock clashes, HOME may be read-only
        cmd = [soffice, f"-env:UserInstallation=file://{profile}", "--headless", "--norestore",
               "--convert-to", "pdf", "--outdir", str(out_dir), str(docx)]
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            raise ExportError("PDF conversion timed out")
    pdf = out_dir / (docx.stem + ".pdf")
    if r.returncode != 0 or not pdf.is_file() or pdf.stat().st_size < 500:
        raise ExportError(f"PDF conversion failed: {(r.stderr or r.stdout).strip()[:300]}")
    return pdf


def export_report(report: Union[Report, dict], out_dir: Union[str, Path], fmt: str = "both",
                  font: str | None = None) -> dict[str, Path]:
    """Return {'docx': path, 'pdf': path} (keys depend on fmt: 'pdf' | 'docx' | 'both').
    The DOCX is always built (the PDF is made from it); with fmt='pdf' it is kept in a temp dir."""
    if fmt not in ("pdf", "docx", "both"):
        raise ExportError("fmt must be 'pdf', 'docx' or 'both'")
    rep = report if isinstance(report, Report) else Report.model_validate(report)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    base = "report_" + CASE_RE.sub("_", rep.case_id)[:64]
    font = font or pick_font()
    res: dict[str, Path] = {}
    if fmt == "docx":
        res["docx"] = build_docx(rep, out / f"{base}.docx", font)
        return res
    if fmt == "both":
        res["docx"] = build_docx(rep, out / f"{base}.docx", font)
        res["pdf"] = docx_to_pdf(res["docx"], out)
        return res
    with tempfile.TemporaryDirectory() as tmp:
        d = build_docx(rep, Path(tmp) / f"{base}.docx", font)
        res["pdf"] = docx_to_pdf(d, out)
    return res
