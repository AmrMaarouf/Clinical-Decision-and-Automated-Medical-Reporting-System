"""Negation & presence accuracy suite (40 Egyptian Arabic utterances: 20 denied, 20 present)."""
import os

import pytest
from mica_schemas import Transcript

from src.extract import run_extraction

# (id, doctor_question, patient_reply, expect_denied, keywords_to_match)
CASES: list[tuple[str, str, str, bool, tuple[str, ...]]] = [
    # --- 20 Negations ---
    ("n01", "عندك سخونية؟", "لا مفيش سخونية خالص.", True, ("fever", "سخونية")),
    ("n02", "في كحة؟", "ما عنديش كحة يا دكتور.", True, ("cough", "كحة")),
    ("n03", "بتحس بدوخة؟", "لأ والله مفيش دوخة.", True, ("dizziness", "vertigo", "دوخة")),
    ("n04", "في ترجيع؟", "مفيش ترجيع ولا غثيان.", True, ("vomiting", "ترجيع")),
    ("n05", "عندك ضيق نفس؟", "لا مش حاسس بضيق نفس خالص.", True, ("shortness of breath", "dyspnea", "ضيق نفس")),
    ("n06", "في وجع في الصدر؟", "معنديش أي وجع في صدري.", True, ("chest pain", "وجع في الصدر", "وجع في صدري")),
    ("n07", "جالك إسهال؟", "الحمد لله مفيش إسهال.", True, ("diarrhea", "إسهال")),
    ("n08", "بتعاني من صداع؟", "لأ مفيش صداع دلوقتي.", True, ("headache", "صداع")),
    ("n09", "في رعشة؟", "لا ما جاليش رعشة.", True, ("shivering", "chills", "رعشة")),
    ("n10", "عندك حرقان في المعدة؟", "مش بحس بحرقان في المعدة.", True, ("heartburn", "حرقان")),
    ("n11", "في وجع في البطن أو مغص؟", "مفيش مغص خالص.", True, ("abdominal", "cramps", "مغص")),
    ("n12", "بتحس بخفقان في القلب؟", "لا مفيش خفقان.", True, ("palpitation", "خفقان")),
    ("n13", "في ورم في الرجلين؟", "معنديش أي تورم في رجلي.", True, ("edema", "swelling", "تورم", "ورم")),
    ("n14", "عندك رشح؟", "لا مفيش رشح.", True, ("rhinorrhea", "runny nose", "رشح")),
    ("n15", "في زغللة في العين؟", "ما عنديش زغللة خالص.", True, ("blurred vision", "زغللة")),
    ("n16", "عندك fever؟", "لا مفيش fever النهارده.", True, ("fever",)),
    ("n17", "بتحس بـ chest pain؟", "لأ مفيش chest pain.", True, ("chest pain",)),
    ("n18", "في تعب أو همدان؟", "مفيش همدان ولا تعب.", True, ("fatigue", "همدان", "تعب")),
    ("n19", "في حرقان في البول؟", "لا ما فيش حرقان في البول.", True, ("dysuria", "burning", "حرقان")),
    ("n20", "في إمساك؟", "مفيش إمساك خالص.", True, ("constipation", "إمساك")),
    # --- 20 Present symptoms (including mixed present + denied) ---
    ("p01", "إيه اللي تعبك؟", "عندي سخونية من إمبارح.", False, ("fever", "سخونية")),
    ("p02", "بتشتكي من إيه؟", "عندي كحة ناشفة بقالي تلات أيام.", False, ("cough", "كحة")),
    ("p03", "في حاجة تانية؟", "حاسس بدوخة لما بقوم.", False, ("dizziness", "vertigo", "دوخة")),
    ("p04", "بطنك عاملة إيه؟", "رجّعت مرتين النهارده الصبح.", False, ("vomiting", "رجعت", "ترجيع")),
    ("p05", "النفس أخباره إيه؟", "عندي نهجان بسيط لما بطلع السلم.", False, ("shortness of breath", "dyspnea", "نهجان")),
    ("p06", "فين الوجع؟", "عندي وجع في صدري من يومين.", False, ("chest pain", "وجع في صدري", "وجع في الصدر")),
    ("p07", "في مشاكل في البطن؟", "عندي إسهال من الصبح.", False, ("diarrhea", "إسهال")),
    ("p08", "بتشتكي من إيه؟", "عندي صداع جامد بس مفيش ترجيع.", False, ("headache", "صداع")),
    ("p09", "حاسس بإيه؟", "جالي رعشة جامدة بالليل.", False, ("shivering", "chills", "رعشة")),
    ("p10", "بعد الأكل بيحصل إيه؟", "بيجيلي حرقان في المعدة بعد الأكل.", False, ("heartburn", "حرقان")),
    ("p11", "في ألم؟", "عندي مغص في بطني بقالي أسبوع.", False, ("abdominal", "cramps", "مغص")),
    ("p12", "ضربات قلبك طبيعية؟", "حاسس بخفقان وسرعة في ضربات القلب.", False, ("palpitation", "خفقان")),
    ("p13", "رجليك كويسة؟", "في تورم في رجلي الاتنين.", False, ("edema", "swelling", "تورم")),
    ("p14", "منخيرك فيها حاجة؟", "عندي رشح وزكام من أول الأسبوع.", False, ("rhinorrhea", "runny nose", "رشح")),
    ("p15", "نظرك كويس؟", "عندي زغللة في عيني اليمين.", False, ("blurred vision", "زغللة")),
    ("p16", "الشكوى إيه؟", "عندي cough بقالي أربع أيام.", False, ("cough",)),
    ("p17", "بتحس بإيه؟", "في nausea خفيفة بعد الدوا.", False, ("nausea",)),
    ("p18", "جسمك عامل إيه؟", "حاسس بتعب وإرهاق طول اليوم.", False, ("fatigue", "تعب", "إرهاق")),
    ("p19", "في مشكلة في التبول؟", "عندي حرقان في البول من تلات أيام.", False, ("dysuria", "burning", "حرقان")),
    ("p20", "بطنك ماشية كويس؟", "عندي إمساك بقالي خمس أيام.", False, ("constipation", "إمساك")),
]


def _matches_any(items, keywords: tuple[str, ...]) -> bool:
    for it in items:
        hay = f"{it.name} {it.name_ar or ''}".lower()
        if any(k.lower() in hay for k in keywords):
            return True
    return False


def test_negation_dataset_size_and_validity():
    neg = [c for c in CASES if c[3]]
    pos = [c for c in CASES if not c[3]]
    assert len(CASES) == 40
    assert len(neg) >= 15 and len(pos) >= 15
    for cid, q, a, _, _ in CASES:
        Transcript.model_validate({
            "case_id": cid,
            "segments": [
                {"id": 0, "start": 0.0, "end": 1.0, "speaker": "S0", "role": "doctor", "text": q},
                {"id": 1, "start": 1.0, "end": 2.0, "speaker": "S1", "role": "patient", "text": a},
            ],
        })


@pytest.mark.skipif(
    os.getenv("RUN_LLM_TESTS") != "1",
    reason="Set RUN_LLM_TESTS=1 to run live LLM negation evaluation",
)
def test_negation_accuracy_at_least_90_percent():
    failures: list[str] = []
    neg_ok = 0
    neg_total = 0

    for cid, q, a, expect_denied, keywords in CASES:
        tr = Transcript.model_validate({
            "case_id": cid,
            "segments": [
                {"id": 0, "start": 0.0, "end": 1.0, "speaker": "S0", "role": "doctor", "text": q},
                {"id": 1, "start": 1.0, "end": 2.0, "speaker": "S1", "role": "patient", "text": a},
            ],
        })
        ex = run_extraction(tr)
        in_sym = _matches_any(ex.symptoms, keywords)
        in_den = _matches_any(ex.denied_symptoms, keywords)

        if expect_denied:
            neg_total += 1
            ok = in_den and not in_sym
            if ok:
                neg_ok += 1
        else:
            ok = in_sym and not in_den

        if not ok:
            failures.append(f"{cid} ({a}) -> sym={[s.name for s in ex.symptoms]}, den={[d.name for d in ex.denied_symptoms]}")

    overall_acc = (len(CASES) - len(failures)) / len(CASES)
    neg_acc = neg_ok / neg_total
    print(f"\nNegation accuracy: {neg_ok}/{neg_total} ({neg_acc:.1%}) | Overall: {len(CASES)-len(failures)}/{len(CASES)} ({overall_acc:.1%})")
    if failures:
        print("Failures:\n  " + "\n  ".join(failures))
    assert neg_acc >= 0.90, f"Negation accuracy {neg_acc:.1%} < 90%"
    assert overall_acc >= 0.90, f"Overall accuracy {overall_acc:.1%} < 90%"