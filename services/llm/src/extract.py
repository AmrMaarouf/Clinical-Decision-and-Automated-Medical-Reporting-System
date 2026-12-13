import json
import os
from typing import Optional
from .chunking import chunk_transcript, merge_extractions
from mica_schemas import (
    Complaint, Extraction, ExtractionMeta, Finding, HistoryItem, Medication,
    Symptom, Transcript,
)
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from .grounding import verify
from .preprocess import preprocess_transcript

PROMPT_VERSION = "v3"
MAX_RETRIES = 2 


class LLMExtraction(BaseModel):
    model_config = ConfigDict(extra="forbid")

    chief_complaint: Optional[Complaint] = None
    symptoms: list[Symptom] = Field(default_factory=list)
    denied_symptoms: list[Finding] = Field(default_factory=list)
    past_history: list[HistoryItem] = Field(default_factory=list)
    medications: list[Medication] = Field(default_factory=list)
    allergies: list[HistoryItem] = Field(default_factory=list)
    family_history: list[HistoryItem] = Field(default_factory=list)
    social_history: list[HistoryItem] = Field(default_factory=list)


SYSTEM_PROMPT = """You extract structured medical information from a doctor-patient \
conversation in Egyptian Arabic (with English medical terms mixed in).
The text comes from speech recognition and may contain small transcription errors.

Return ONLY one JSON object that follows this JSON Schema:
{schema}

Rules:
1. Extract ONLY what was explicitly said. Never guess, never infer, never add.
2. Every item needs "evidence": ONE single continuous VERBATIM quote copied character-for-character \
from ONE segment (NEVER stitch two sentences together across a question or omit words in the middle), \
and "segment_id": MUST be the EXACT integer inside [brackets] of that segment (check [0], [1], [2]... \
carefully — NEVER default to 0 when the quote is in [1] or later).
3. A symptom the patient denies ("مفيش سخونية") goes in "denied_symptoms", never in "symptoms".
4. A doctor's question alone, suspected diagnosis ("في اشتباه...", "ممكن يشير إلى..."), or planned tests \
are NOT evidence. Only record what the patient confirms or states (or what the doctor states as fact). \
IMPORTANT: ASR/diarization may merge an entire doctor-patient exchange into one [0] (doctor) or [1] (patient) \
segment; if ANY segment (even labeled doctor or unknown) contains patient answers, first-person complaints \
("عندي حبوب...", "أنا عندي مشكلة..."), or denials ("لا مفيش كحة", "لا ما عنديش..."), DO NOT skip them — \
extract every stated symptom, denial, medication, allergy, and history item while ignoring questions.
5. Use null for anything not stated (dose, severity, duration, onset...). Never invent a dose.
6. "name" (in symptoms/denied_symptoms) and "value" (in past_history/allergies/family_history/social_history) must use the standard English medical term (e.g. "chest pain", "hypertension", "penicillin allergy"); "name_ar" is the Arabic as said. Always include the chief complaint symptom inside "symptoms" too (as in the examples). Previously diagnosed conditions (e.g. diabetes, hypertension, anemia, gallstones) belong in "past_history", not "symptoms".
7. Keep "duration" and "onset" as said ("يومين", "بعد الأكل"). If nothing is mentioned for a field, return [] (or null for chief_complaint).
8. Do not diagnose and do not suggest treatment.
9. "evidence" must be a verbatim span from the segment that supports the item AND includes the details you recorded for it (for example its duration, frequency or dose). Keep it as short as possible, but never cut those details off. Never include a negated or unrelated part.
10. "chief_complaint.value" and every "name_ar" MUST stay in Arabic exactly as the speaker said it (NEVER translate "chief_complaint.value" into English). A medication "name" must stay as the speaker said it (do not translate or replace brand names).
11. Egyptian Arabic clinical terms: نهجان/ضيق نفس = "shortness of breath", رعشة = "shivering", سخونية = "fever", دوخة = "dizziness", حرقان في المعدة = "heartburn", مغص = "abdominal cramps", إسهال = "diarrhea", ترجيع = "vomiting", ضغط/ضغط عالي = "hypertension", سكر = "diabetes".
"""


def _seg(i, role, text):
    return {"id": i, "role": role, "text": text}


FEWSHOT = [
    ([_seg(0, "doctor", "إيه اللي تعبك؟"),
      _seg(1, "patient", "عندي صداع من تلات أيام."),
      _seg(2, "doctor", "بتاخد أدوية؟"),
      _seg(3, "patient", "باخد بنادول لما بحتاجه.")],
     {"chief_complaint": {"value": "صداع", "evidence": "عندي صداع من تلات أيام", "segment_id": 1},
      "symptoms": [{"name": "headache", "name_ar": "صداع", "present": True, "duration": "تلات أيام",
                    "evidence": "عندي صداع من تلات أيام", "segment_id": 1}],
      "medications": [{"name": "بنادول", "dose": None, "frequency": "لما بحتاجه",
                       "evidence": "باخد بنادول لما بحتاجه", "segment_id": 3}]}),
    ([_seg(0, "doctor", "عندك سخونية أو رعشة؟"),
      _seg(1, "patient", "لا مفيش سخونية بس عندي كحة من إمبارح."),
      _seg(2, "doctor", "في ترجيع؟ لا مفيش ترجيع.")],
     {"chief_complaint": {"value": "كحة", "evidence": "عندي كحة من إمبارح", "segment_id": 1},
      "symptoms": [{"name": "cough", "name_ar": "كحة", "present": True, "onset": "من إمبارح",
                    "evidence": "عندي كحة من إمبارح", "segment_id": 1}],
      "denied_symptoms": [{"name": "fever", "name_ar": "سخونية",
                           "evidence": "مفيش سخونية", "segment_id": 1},
                          {"name": "vomiting", "name_ar": "ترجيع",
                           "evidence": "مفيش ترجيع", "segment_id": 2}]}),
    ([_seg(0, "patient", "أنا عندي diabetes من سنتين وباخد metformin الصبح."),
      _seg(1, "doctor", "عندك حساسية من أدوية؟ أيوة عندي حساسية من البنسلين.")],
     {"past_history": [{"value": "diabetes", "duration": "سنتين",
                        "evidence": "عندي diabetes من سنتين", "segment_id": 0}],
      "medications": [{"name": "metformin", "dose": None, "frequency": "الصبح",
                       "evidence": "باخد metformin الصبح", "segment_id": 0}],
      "allergies": [{"value": "penicillin allergy",
                     "evidence": "عندي حساسية من البنسلين", "segment_id": 1}]}),
]


def format_transcript(segments) -> str:
    lines = []
    for s in segments:
        if isinstance(s, dict):
            lines.append(f"[{s['id']}] ({s['role']}): {s['text']}")
        else:
            lines.append(f"[{s.id}] ({s.role}): {s.text}")
    return "\n".join(lines)


def build_messages(tr: Transcript) -> list[dict]:
    schema = json.dumps(LLMExtraction.model_json_schema(), ensure_ascii=False)
    msgs = [{"role": "system", "content": SYSTEM_PROMPT.replace("{schema}", schema)}]
    for segs, out in FEWSHOT:
        msgs.append({"role": "user", "content": format_transcript(segs)})
        msgs.append({"role": "assistant", "content": json.dumps(out, ensure_ascii=False)})
    msgs.append({"role": "user", "content": format_transcript(tr.segments)})
    return msgs


def get_client():
    from openai import OpenAI
    return OpenAI(base_url=os.environ["LLM_BASE_URL"], api_key=os.environ["LLM_API_KEY"])


def call_llm(tr: Transcript, client=None, model: Optional[str] = None) -> LLMExtraction:
    client = client or get_client()
    model = model or os.environ["LLM_MODEL"]
    messages = build_messages(tr)
    last_err = None
    use_json_mode = True
    for _ in range(MAX_RETRIES + 1):
        kw = dict(model=model, messages=messages, temperature=0)
        if use_json_mode:
            kw["response_format"] = {"type": "json_object"}
        try:
            resp = client.chat.completions.create(**kw)
        except Exception as e:
            if use_json_mode and ("Failed to validate JSON" in str(e) or "json_validate_failed" in str(e)):
                last_err = e
                use_json_mode = False
                continue
            raise
        raw = (resp.choices[0].message.content or "").strip()
        if raw.startswith("```"):
            raw = raw.strip("`").removeprefix("json").strip()
        try:
            return LLMExtraction.model_validate_json(raw)
        except ValidationError as e:
            last_err = e
            messages += [
                {"role": "assistant", "content": raw},
                {"role": "user", "content": "The JSON was invalid for the schema:\n"
                 f"{e}\nReturn the corrected JSON object only."},
            ]
    raise ValueError(f"LLM output failed validation after {MAX_RETRIES + 1} attempts: {last_err}")


def run_extraction(tr: Transcript, client=None, model: Optional[str] = None) -> Extraction:
    model = model or os.environ.get("LLM_MODEL")
    clean_tr = preprocess_transcript(tr)
    meta = ExtractionMeta(model=model, prompt_version=PROMPT_VERSION, temperature=0.0)
    if not clean_tr.segments:
        return verify(Extraction(case_id=clean_tr.case_id, meta=meta), clean_tr)

    chunks = chunk_transcript(clean_tr)
    if len(chunks) == 1:
        raw = call_llm(chunks[0], client=client, model=model)
        ex = Extraction(case_id=clean_tr.case_id, meta=meta, **raw.model_dump())
        return verify(ex, clean_tr)

    partials = []
    for chunk in chunks:
        raw = call_llm(chunk, client=client, model=model)
        part_ex = Extraction(case_id=chunk.case_id, meta=meta, **raw.model_dump())
        partials.append(verify(part_ex, chunk))
    return merge_extractions(partials, case_id=clean_tr.case_id, meta=meta)