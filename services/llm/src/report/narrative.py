"""LLM-written narrative report sections (HPI and Assessment) grounded in numbered facts."""
import json
import os
from dataclasses import dataclass
from typing import Optional

from mica_schemas import Extraction, Labs, NOT_MENTIONED_AR, Section, Xray
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from ..extract import get_client
from .sections import not_mentioned_section

REPORT_PROMPT_VERSION = "report-v1"
MAX_RETRIES = 2
REVIEW_PREFIX = "مقترح للمراجعة:"

_FLAG_AR = {"low": "منخفض", "normal": "طبيعي", "high": "مرتفع", "unknown": "غير محدد"}
_XRAY_AR = {
    "normal": "طبيعي",
    "pneumonia": "التهاب رئوي",
    "uncertain": "غير مؤكد",
    "fracture": "كسر",
}


@dataclass(frozen=True)
class _Fact:
    fid: str
    text: str
    source: str


class _Sentence(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text: str = Field(min_length=1)
    refs: list[str] = Field(min_length=1)


class _NarrativeOut(BaseModel):
    model_config = ConfigDict(extra="forbid")

    sentences: list[_Sentence] = Field(min_length=1)


_HPI_SYSTEM = """You write the Arabic History of Present Illness (HPI) paragraph for a clinical report.
Use ONLY the numbered facts provided by the user.

Return ONLY one JSON object matching:
{"sentences": [{"text": "<Arabic clinical sentence>", "refs": ["F1", "F2"]}]}

Rules:
1. Write concise, professional Modern Standard Arabic.
2. Every sentence MUST include "refs" citing ONLY the F# IDs that support it.
3. NEVER add symptoms, durations, numbers, diagnoses, or medications not in the facts.
4. Keep negated symptoms explicitly marked as denied (e.g., وينفي وجود...)."""

_ASSESSMENT_SYSTEM = """You write the Arabic preliminary clinical Assessment for a physician to review.
Correlate the patient's symptoms/history with any available lab and X-ray findings using ONLY the numbered facts provided.

Return ONLY one JSON object matching:
{"sentences": [{"text": "<Arabic clinical sentence>", "refs": ["F1", "F3"]}]}

Rules:
1. Write concise Arabic starting with "مقترح للمراجعة:" in the first sentence.
2. NEVER give a final diagnosis or prescribe treatment; frame findings as preliminary for physician review.
3. Every sentence MUST include "refs" citing ONLY the F# IDs that support it.
4. NEVER invent numbers, probabilities, lab values, or facts not in the list."""


def _build_hpi_facts(ex: Extraction) -> list[_Fact]:
    facts: list[_Fact] = []
    idx = 1
    if ex.chief_complaint is not None:
        facts.append(_Fact(f"F{idx}", f"الشكوى الرئيسية: {ex.chief_complaint.value}",
                           f"seg:{ex.chief_complaint.segment_id}"))
        idx += 1
    for s in ex.symptoms:
        details = [d for d in (s.duration, s.severity, s.onset) if d]
        extra = f" ({'، '.join(details)})" if details else ""
        facts.append(_Fact(f"F{idx}", f"عرض موجود: {s.name_ar or s.name}{extra}",
                           f"seg:{s.segment_id}"))
        idx += 1
    for d in ex.denied_symptoms:
        facts.append(_Fact(f"F{idx}", f"عرض منفي: {d.name_ar or d.name}",
                           f"seg:{d.segment_id}"))
        idx += 1
    return facts


def _build_assessment_facts(
    ex: Extraction,
    labs: Optional[Labs] = None,
    xray: Optional[Xray] = None,
) -> list[_Fact]:
    facts: list[_Fact] = []
    idx = 1

    if ex.chief_complaint is not None:
        facts.append(_Fact(f"F{idx}", f"الشكوى الرئيسية: {ex.chief_complaint.value}",
                           "extraction.chief_complaint"))
        idx += 1
    for s in ex.symptoms:
        details = [d for d in (s.duration, s.severity, s.onset) if d]
        extra = f" ({'، '.join(details)})" if details else ""
        facts.append(_Fact(f"F{idx}", f"عرض موجود: {s.name_ar or s.name}{extra}",
                           "extraction.symptoms"))
        idx += 1
    for d in ex.denied_symptoms:
        facts.append(_Fact(f"F{idx}", f"عرض منفي: {d.name_ar or d.name}",
                           "extraction.denied_symptoms"))
        idx += 1
    for h in ex.past_history:
        dur = f" ({h.duration})" if h.duration else ""
        facts.append(_Fact(f"F{idx}", f"تاريخ مرضي: {h.value}{dur}", "extraction.past_history"))
        idx += 1
    for m in ex.medications:
        details = [d for d in (m.dose, m.frequency) if d]
        extra = f" ({' - '.join(details)})" if details else ""
        facts.append(_Fact(f"F{idx}", f"دواء: {m.name}{extra}", "extraction.medications"))
        idx += 1
    for a in ex.allergies:
        facts.append(_Fact(f"F{idx}", f"حساسية: {a.value}", "extraction.allergies"))
        idx += 1

    if labs is not None:
        for t in labs.tests:
            name = t.name_std or t.name_raw
            val = f"{t.value:g}" if t.value is not None else "غير مقروء"
            unit = f" {t.unit}" if t.unit else ""
            flag_ar = _FLAG_AR.get(t.flag, t.flag)
            facts.append(_Fact(f"F{idx}", f"تحليل {name}: {val}{unit} ({flag_ar})", "labs"))
            idx += 1

    if xray is not None:
        label_ar = _XRAY_AR.get(xray.prediction.label, xray.prediction.label)
        p_pneu = xray.probabilities.get("pneumonia", xray.prediction.probability)
        thr = xray.prediction.decision_threshold
        thr_text = f"، عتبة القرار {thr:.2f}" if thr is not None else ""
        facts.append(_Fact(
            f"F{idx}",
            f"نتيجة الأشعة الآلية ({xray.view}): {label_ar} "
            f"باحتمال التهاب رئوي {p_pneu:.2f}{thr_text} (تحتاج مراجعة أخصائي)",
            "xray",
        ))
        idx += 1

    return facts


def _call_narrative_llm(
    system_prompt: str,
    facts: list[_Fact],
    client=None,
    model: Optional[str] = None,
) -> tuple[str, list[str]]:
    client = client or get_client()
    model = model or os.environ["LLM_MODEL"]
    fact_by_id = {f.fid: f for f in facts}
    facts_text = "\n".join(f"[{f.fid}] {f.text}" for f in facts)
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": f"Facts:\n{facts_text}"},
    ]

    last_err = None
    for _ in range(MAX_RETRIES + 1):
        resp = client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=0,
            response_format={"type": "json_object"},
        )
        raw = resp.choices[0].message.content or ""
        try:
            parsed = _NarrativeOut.model_validate_json(raw)
            cited_sources: list[str] = []
            for sent in parsed.sentences:
                for ref in sent.refs:
                    if ref not in fact_by_id:
                        raise ValueError(f"Unknown fact reference: {ref}")
                    src = fact_by_id[ref].source
                    if src not in cited_sources:
                        cited_sources.append(src)
            paragraph = " ".join(s.text.strip() for s in parsed.sentences).strip()
            return paragraph, cited_sources
        except (ValidationError, ValueError) as exc:
            last_err = exc
            messages += [
                {"role": "assistant", "content": raw},
                {"role": "user", "content": f"Invalid output: {exc}\nFix and return valid JSON only."},
            ]
    raise ValueError(f"Narrative generation failed after {MAX_RETRIES + 1} attempts: {last_err}")


def write_hpi(
    ex: Extraction,
    client=None,
    model: Optional[str] = None,
) -> Section:
    facts = _build_hpi_facts(ex)
    if not facts:
        return not_mentioned_section()
    text, sources = _call_narrative_llm(_HPI_SYSTEM, facts, client=client, model=model)
    return Section(text=text, sources=sources, generated_by="llm", requires_review=False)


def write_assessment(
    ex: Extraction,
    labs: Optional[Labs] = None,
    xray: Optional[Xray] = None,
    client=None,
    model: Optional[str] = None,
) -> Section:
    facts = _build_assessment_facts(ex, labs=labs, xray=xray)
    if not facts:
        return Section(text=NOT_MENTIONED_AR, sources=[], generated_by="code", requires_review=True)
    text, sources = _call_narrative_llm(_ASSESSMENT_SYSTEM, facts, client=client, model=model)
    if not text.startswith(REVIEW_PREFIX):
        text = f"{REVIEW_PREFIX} {text}"
    return Section(text=text, sources=sources, generated_by="llm", requires_review=True)