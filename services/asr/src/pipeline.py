"""Core ASR + Diarization + Arabic medical dictionary pipeline for MICA ASR service."""
import difflib
import gc
import json
import logging
import os
import re
import subprocess
import tempfile
from pathlib import Path
from typing import Optional

import soundfile as sf
import torch
from mica_schemas import Segment, Transcript

WHISPER_MODEL = os.getenv("ASR_MODEL_SIZE") or os.getenv("ASR_WHISPER_MODEL", "large-v3")
LANGUAGE = os.getenv("ASR_LANGUAGE", "ar")
BEAM_SIZE = int(os.getenv("ASR_BEAM_SIZE", "5"))
NOISE_LEVEL = os.getenv("ASR_NOISE", "light")  # "off" | "light" | "medium"
MIN_SPEAKERS = int(os.getenv("ASR_MIN_SPEAKERS", "2"))
MAX_SPEAKERS = int(os.getenv("ASR_MAX_SPEAKERS", "4"))
MIN_SPEAKER_SECONDS = float(os.getenv("ASR_MIN_SPEAKER_SECONDS", "2.0"))
SPEAKER_MODE = os.getenv("ASR_SPEAKER_MODE", "hybrid" if os.getenv("ASR_USE_LLM", "0") == "1" else "audio")
LLM_BATCH = int(os.getenv("ASR_LLM_BATCH", "8"))

MEDICAL_DICT = {
    "سي بي سي": "CBC", "سى بى سى": "CBC", "اكس راي": "X-ray", "إكس راي": "X-ray", "اكسراي": "X-ray",
    "ام ار اي": "MRI", "ام آر آي": "MRI", "إم آر آي": "MRI", "سي تي": "CT", "اي سي جي": "ECG",
    "إي سي جي": "ECG", "ايكو": "Echo", "إيكو": "Echo", "ايه وان سي": "HbA1c",
    "اتش بي ايه وان سي": "HbA1c", "كوليسترول": "cholesterol", "كولسترول": "cholesterol",
    "تراي جلسرايد": "triglycerides", "تراى جليسرايد": "triglycerides", "فيتامين دي": "Vitamin D",
    "فيتامين بي 12": "Vitamin B12", "فيتامين بي١٢": "Vitamin B12", "كرياتينين": "creatinine",
    "يوريا": "urea", "ال دي ال": "LDL", "اتش دي ال": "HDL", "تي اس اتش": "TSH", "سي ار بي": "CRP",
    "اي سي يو": "ICU", "هايبرتنشن": "hypertension", "هايبرتنشان": "hypertension",
    "دايابيتس": "diabetes", "دياباتس": "diabetes", "ديابيتس": "diabetes",
    "انيميا": "anemia", "أنيميا": "anemia", "اسثما": "asthma", "ازما": "asthma",
    "ميجرين": "migraine", "ميغرين": "migraine", "اليرجي": "allergy", "أليرجي": "allergy",
    "انفلونزا": "flu", "اي بي اس": "IBS", "جي ار دي": "GERD", "ثايرويد": "thyroid",
    "سيروم": "serum", "فيتامين": "vitamin", "بروبيوتيك": "probiotic",
    "اوميجا ثري": "Omega-3", "أوميجا 3": "Omega-3", "بليفايك": "pelvic",
    "ألتراسوند": "ultrasound", "التراسوند": "ultrasound", "اندومتريس": "endometriosis",
    "اندوميتريوسيس": "endometriosis", "سونار": "ultrasound", "سونار دوبلر": "Doppler ultrasound",
    "دوبلر": "Doppler", "سي تي سكان": "CT scan", "ماموجرام": "mammogram", "ديكسا": "DEXA",
    "باب سمير": "Pap smear", "اندوسكوبي": "endoscopy", "كولونوسكوبي": "colonoscopy",
    "بيوبسي": "biopsy", "هولتر": "Holter", "ستريس تيست": "stress test", "اي اي جي": "EEG",
    "اي ام جي": "EMG", "اتش اس جي": "HSG", "ان تي سكان": "NT scan",
    "هيموجلوبين": "hemoglobin", "اتش بي": "Hb", "فيريتين": "ferritin", "ايرون": "iron",
    "كالسيوم": "calcium", "بوتاسيوم": "potassium", "صوديوم": "sodium", "ماغنسيوم": "magnesium",
    "جلوكوز": "glucose", "فاستنج": "fasting", "فاستينج": "fasting", "راندوم": "random",
    "يوريك اسيد": "uric acid", "ليفر فانكشن": "liver function", "كيدني فانكشن": "kidney function",
    "ثايرويد بروفايل": "thyroid profile", "ليبيد بروفايل": "lipid profile", "بي اس ايه": "PSA",
    "اتش سي جي": "hCG", "اف اس اتش": "FSH", "ال اتش": "LH", "بروجيستيرون": "progesterone",
    "استرادايول": "estradiol", "برولاكتين": "prolactin", "تستوستيرون": "testosterone",
    "كورتيزول": "cortisol", "هيليكوباكتر": "H. pylori", "بايلوري": "H. pylori",
    "ستول": "stool", "كلتشر": "culture", "يورين كلتشر": "urine culture", "سيمن": "semen",
    "تروبونين": "troponin", "سي كي ام بي": "CK-MB", "اي ان ار": "INR", "بي سي ار": "PCR",
    "دي دايمر": "D-dimer", "اتش سي في": "HCV", "اتش اي في": "HIV", "اتش بي اس اي جي": "HBsAg",
    "اي اس ار": "ESR", "اي ال تي": "ALT", "ايه ال تي": "ALT", "اي اس تي": "AST",
    "ايه اس تي": "AST", "اس بي او تو": "SpO2", "بي ام اي": "BMI", "ايه بي جي": "ABG",
    "ايزي جي": "ECG", "ايزي شي": "ECG", "هارت فيلير": "heart failure", "ايسكيميا": "ischemia",
    "انفاركشن": "infarction", "اتريال فيبريليشن": "atrial fibrillation", "ثرومبوسيس": "thrombosis",
    "انيوريزم": "aneurysm", "تاكيكارديا": "tachycardia", "اريثميا": "arrhythmia",
    "انجاينا": "angina", "ستروك": "stroke", "هايبوتنشن": "hypotension", "كوبد": "COPD",
    "نيمونيا": "pneumonia", "نيومونيا": "pneumonia", "برونكايتس": "bronchitis",
    "كوفيد": "COVID", "جاستريتس": "gastritis", "ريفلكس": "reflux", "جيرد": "GERD",
    "اسيديتي": "acidity", "هارت بيرن": "heartburn", "دسبيبسيا": "dyspepsia",
    "اولسر": "ulcer", "بيبتيك اولسر": "peptic ulcer", "كونستيبيشن": "constipation",
    "هيموروندز": "hemorrhoids", "كولايتس": "colitis", "جاستروانتريتس": "gastroenteritis",
    "كوليسيستايتس": "cholecystitis", "بانكرياتايتس": "pancreatitis", "جالستونز": "gallstones",
    "فاتي ليفر": "fatty liver", "هيباتايتس": "hepatitis", "هيباتايتس سي": "hepatitis C",
    "هيباتايتس بي": "hepatitis B", "سيروسيس": "cirrhosis", "ابنديسايتس": "appendicitis",
    "هيرنيا": "hernia", "بري دايابيتس": "pre-diabetes", "انسولين ريزيستانس": "insulin resistance",
    "ميتابوليك سيندروم": "metabolic syndrome", "هيبوجلايسيميا": "hypoglycemia",
    "هايبرجلايسيميا": "hyperglycemia", "كيتواسيدوسيس": "ketoacidosis",
    "نيوروباثي": "neuropathy", "نيفروباثي": "nephropathy", "ريتينوباثي": "retinopathy",
    "اوبيسيتي": "obesity", "ديهيدريشن": "dehydration", "كيدني ستونز": "kidney stones",
    "سيستايتس": "cystitis", "بروستاتايتس": "prostatitis", "بيلونفرايتس": "pyelonephritis",
    "يو تي اي": "UTI", "جويتر": "goiter", "نودول": "nodule",
    "هايبو ثايرويد": "hypothyroidism", "هايبر ثايرويد": "hyperthyroidism",
    "بي سي او اس": "PCOS", "بوليسيستيك": "polycystic", "فايبرويد": "fibroid",
    "فايبرويدز": "fibroids", "اوفيريان سيست": "ovarian cyst", "سيست": "cyst",
    "بليفيك": "pelvic", "ايكتوبيك": "ectopic", "بري ايكلامبسيا": "preeclampsia",
    "جيستيشنال دايابيتس": "gestational diabetes", "مينوبوز": "menopause",
    "ديسمينوريا": "dysmenorrhea", "منوراجيا": "menorrhagia", "اوفيوليشن": "ovulation",
    "بي ام اس": "PMS", "بي اي دي": "PID", "سي سكشن": "C-section", "هوت فلاشز": "hot flashes",
    "باركنسون": "Parkinson", "الزهايمر": "Alzheimer", "ابيليبسي": "epilepsy",
    "فيرتيجو": "vertigo", "انسومنيا": "insomnia", "انكزايتي": "anxiety",
    "ديبريشن": "depression", "بانيك اتاك": "panic attack", "اوسي دي": "OCD",
    "بي تي اس دي": "PTSD", "بايبولار": "bipolar", "شيزوفرينيا": "schizophrenia",
    "ستريس": "stress", "ايه دي اتش دي": "ADHD", "سياتيكا": "sciatica", "ديسك": "disc",
    "سبوندايلوسيس": "spondylosis", "كارپال تانل": "carpal tunnel",
    "فايبرومايالجيا": "fibromyalgia", "اوستيوارثرايتس": "osteoarthritis",
    "ارثرايتس": "arthritis", "رومتويد": "rheumatoid", "لوبس": "lupus",
    "اوستيوبوروسيس": "osteoporosis", "جاوت": "gout", "دي في تي": "DVT",
    "اكني": "acne", "اورتيكاريا": "urticaria", "فيتيليجو": "vitiligo",
    "دراماتايتس": "dermatitis", "اكزيما": "eczema", "سورياسيس": "psoriasis",
    "سينوسايتس": "sinusitis", "ساينوسايتس": "sinusitis", "اوتايتس": "otitis",
    "فارينجايتس": "pharyngitis", "لارينجايتس": "laryngitis", "تونسيلايتس": "tonsillitis",
    "رينايتس": "rhinitis", "اليرجيك رينايتس": "allergic rhinitis", "ادينويد": "adenoids",
    "كونجنكتيفايتس": "conjunctivitis", "جلوكوما": "glaucoma", "كاتاراكت": "cataract",
    "كانسر": "cancer", "تيومر": "tumor", "بوليب": "polyp", "ليمفوما": "lymphoma",
    "ليوكيميا": "leukemia", "كيموثيرابي": "chemotherapy", "راديوثيرابي": "radiotherapy",
    "ميتاستاسيس": "metastasis", "بالبيتيشن": "palpitations", "ديسبنيا": "dyspnea",
    "فاتيج": "fatigue", "راش": "rash", "كرامبس": "cramps", "سبازم": "spasm",
    "نامبنس": "numbness", "تينجلنج": "tingling", "بلوتنج": "bloating",
    "فيتامين سي": "Vitamin C", "فيتامين دال": "Vitamin D",
    "فيتامين بي كومبلكس": "Vitamin B complex", "فيتامين ايه": "Vitamin A",
    "فيتامين كي": "Vitamin K", "فوليك اسيد": "folic acid", "كولاجين": "collagen",
    "بيوتين": "biotin", "تشيك اب": "check-up", "فولو اب": "follow-up",
    "ريزلت": "result", "سكان": "scan", "سايد افكت": "side effect",
    "سايد افكتس": "side effects", "اوبريشن": "operation", "كانيولا": "cannula",
    "انفكشن": "infection", "انفلاميشن": "inflammation",
}

DRUG_DICT = {
    "كونكور": "Concor", "بانادول": "Panadol", "بنادول": "Panadol", "بروفين": "Brufen",
    "فولتارين": "Voltaren", "كتافلام": "Cataflam", "اوجمنتين": "Augmentin",
    "أوجمنتين": "Augmentin", "نيكسيوم": "Nexium", "جلوكوفاج": "Glucophage",
    "جلوكوفاچ": "Glucophage", "كلاريتين": "Claritin", "زيرتك": "Zyrtec",
    "فنتولين": "Ventolin", "ميتفورمين": "Metformin", "اسبرين": "Aspirin",
    "أسبرين": "Aspirin", "انسولين": "insulin", "إنسولين": "insulin",
    "كورتيزون": "cortisone", "انتيبيوتيك": "antibiotic", "أنتيبيوتيك": "antibiotic",
    "اتورفاستاتين": "Atorvastatin", "املوديبين": "Amlodipine", "بروفينه": "Brufen",
    "ديكلوفيناك": "diclofenac", "بونستان": "Ponstan", "اركوكسيا": "Arcoxia",
    "سيليبركس": "Celebrex", "ترامادول": "tramadol", "ترامال": "Tramal",
    "باراسيتامول": "paracetamol", "ايبوبروفين": "ibuprofen", "نابروكسين": "naproxen",
    "اموكسيل": "Amoxil", "اوجمانتين": "Augmentin", "زيثروماكس": "Zithromax",
    "كلاسيد": "Klacid", "زينات": "Zinnat", "سوبراكس": "Suprax", "روسيفين": "Rocephin",
    "ازيثروميسين": "azithromycin", "اموكسيسيلين": "amoxicillin",
    "سيبروفلوكساسين": "ciprofloxacin", "ميترونيدازول": "metronidazole",
    "سيفترياكسون": "ceftriaxone", "بنسلين": "penicillin", "فلاجيل": "Flagyl",
    "ديفلوكان": "Diflucan", "فلوكونازول": "fluconazole", "كانستين": "Canesten",
    "زوفيراكس": "Zovirax", "اسيكلوفير": "acyclovir", "تاميفلو": "Tamiflu",
    "كونترولوك": "Controloc", "انتينال": "Antinal", "بوسكوبان": "Buscopan",
    "اوميبرازول": "omeprazole", "ايزوميبرازول": "esomeprazole",
    "بانتوبرازول": "pantoprazole", "جافيسكون": "Gaviscon", "موتيليوم": "Motilium",
    "دوسباتالين": "Duspatalin", "دوفالاك": "Duphalac", "لاكتولوز": "lactulose",
    "اوتريفين": "Otrivin", "بريكانيل": "Bricanyl", "سيريتايد": "Seretide",
    "بيرودوال": "Berodual", "بولميكورت": "Pulmicort", "سنجيولير": "Singulair",
    "مونتيلوكاست": "montelukast", "ليبيتور": "Lipitor", "نورفاسك": "Norvasc",
    "كوزار": "Cozaar", "لازيكس": "Lasix", "الداكتون": "Aldactone", "كابوتين": "Capoten",
    "تنورمين": "Tenormin", "انديرال": "Inderal", "ديوفان": "Diovan",
    "فالسارتان": "valsartan", "اتينولول": "atenolol", "بيسوبرولول": "bisoprolol",
    "كارفيديلول": "carvedilol", "ديجوكسين": "digoxin", "كلكسان": "Clexane",
    "بلافيكس": "Plavix", "وارفارين": "warfarin", "زاريلتو": "Xarelto",
    "ايليكويس": "Eliquis", "سيمفاستاتين": "simvastatin", "روزوفاستاتين": "rosuvastatin",
    "كريستور": "Crestor", "اميريل": "Amaryl", "جانوفيا": "Januvia",
    "جاردينس": "Jardiance", "لانتوس": "Lantus", "نوفورابيد": "NovoRapid",
    "ميكستارد": "Mixtard", "ديابيتون": "Diabeton", "كلوميد": "Clomid",
    "بروجينوفا": "Progynova", "دوفاستون": "Duphaston", "يوتروجستان": "Utrogestan",
    "سيتوتك": "Cytotec", "كابرجولين": "cabergoline", "دوستينكس": "Dostinex",
    "ايلتروكسين": "Eltroxin", "ليفوثيروكسين": "levothyroxine",
    "بريدنيزولون": "prednisolone", "ديكساميثازون": "dexamethasone",
    "سيبراليكس": "Cipralex", "بروزاك": "Prozac", "زولوفت": "Zoloft",
    "زاناكس": "Xanax", "نيورونتين": "Neurontin", "ليريكا": "Lyrica",
    "ديباكين": "Depakine", "تيجريتول": "Tegretol", "بيتادين": "Betadine",
}

MEDICAL_DICT.update(DRUG_DICT)

WHISPER_PROMPT = (
    "بقالي كام يوم عندي صداع ووجع في دماغي، وعملت CBC و MRI إمبارح، "
    "وباخد Panadol بس مفيش فايدة. يعني... أممم، مش عارف."
)

_AR = r"\u0600-\u06FF"
_CLS = {"ا": "[اأإآ]", "أ": "[اأإآ]", "إ": "[اأإآ]", "آ": "[اأإآ]",
        "ة": "[هة]", "ه": "[هة]", "ى": "[يى]", "ي": "[يى]"}


def _pat(key: str) -> re.Pattern:
    body = "".join(r"\s+" if ch == " " else _CLS.get(ch, re.escape(ch)) for ch in key)
    return re.compile(rf"(?<![{_AR}]){body}(?![{_AR}])")


REPLACERS = [(_pat(k), v) for k, v in sorted(MEDICAL_DICT.items(), key=lambda kv: len(kv[0]), reverse=True)]
_LABEL = re.compile(r"(?<![\u0600-\u06FF])(?:المريضة|المريض|الدكتورة|الدكتور|الطبيبة|الطبيب)\s*[:：]\s*")
_Q = re.compile(r"(؟|\?|(?<![\u0600-\u06FF])(إيه|ايه|ليه|امتى|إمتى|فين|إزاي|ازاي|كام|هل|مين|بتحس|حاسس|حاسة)(?![\u0600-\u06FF]))")

NOISE_FILTERS = {
    "off": "loudnorm=I=-18:TP=-2",
    "light": "highpass=f=80,afftdn=nf=-25,loudnorm=I=-18:TP=-2",
    "medium": "highpass=f=100,lowpass=f=7500,afftdn=nf=-30:nr=12,loudnorm=I=-18:TP=-2",
}

log = logging.getLogger("asr")
_asr_model = None
_diar_pipe = None


def models_ready() -> bool:
    if _asr_model is None:
        return False
    if os.getenv("HF_TOKEN") and _diar_pipe is None:
        return False
    return True


def _get_asr():
    global _asr_model
    if _asr_model is None:
        from faster_whisper import WhisperModel
        device = "cuda" if torch.cuda.is_available() else "cpu"
        _asr_model = WhisperModel(
            WHISPER_MODEL,
            device=device,
            compute_type=os.getenv("ASR_COMPUTE_TYPE") or ("float16" if device == "cuda" else "int8"),
        )
    return _asr_model


def _get_diar():
    global _diar_pipe
    hf_token = os.getenv("HF_TOKEN")
    if not hf_token:
        log.warning("HF_TOKEN is not set; speaker diarization disabled (all segments will be SPEAKER_00)")
        return None
    if _diar_pipe is None:
        from pyannote.audio import Pipeline
        try:
            try:
                _diar_pipe = Pipeline.from_pretrained("pyannote/speaker-diarization-3.1", token=hf_token)
            except TypeError:
                _diar_pipe = Pipeline.from_pretrained("pyannote/speaker-diarization-3.1", use_auth_token=hf_token)
        except Exception as exc:
            log.warning(
                "Failed to load pyannote diarization pipeline (%s: %s); falling back to SPEAKER_00",
                type(exc).__name__,
                exc,
            )
            return None
        if _diar_pipe is not None and torch.cuda.is_available():
            _diar_pipe.to(torch.device("cuda"))
    return _diar_pipe


def _normalize_for_dedup(text: str) -> str:
    t = re.sub(r"[\u064B-\u065F\u0670]", "", text.strip().lower())
    t = t.replace("أ", "ا").replace("إ", "ا").replace("آ", "ا").replace("ى", "ي").replace("ة", "ه")
    t = re.sub(r"[^\w\s]", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def deduplicate_segments(
    segs: list[dict], threshold: float = 0.9, window: int = 3
) -> tuple[list[dict], int]:
    """Drop consecutive/near-consecutive hallucinated repeats within the last `window` kept segments."""
    kept: list[dict] = []
    kept_norms: list[str] = []
    dropped = 0
    for seg in segs:
        norm = _normalize_for_dedup(seg.get("text", ""))
        is_dup = bool(norm) and any(
            difflib.SequenceMatcher(None, norm, prev).ratio() >= threshold
            for prev in kept_norms[-window:]
        )
        if is_dup:
            dropped += 1
            continue
        kept.append(seg)
        kept_norms.append(norm)
    if dropped:
        log.warning("تم حذف مقاطع مكررة ناتجة عن خطأ في التحويل (count=%d)", dropped)
    return kept, dropped


def _apply_dictionary(text: str) -> str:
    t = _LABEL.sub("", text.strip()).strip().strip('"""«»').strip()
    t = re.sub(r"([؟?!])\s*\.", r"\1", t).strip()
    for p, v in REPLACERS:
        t = p.sub(v, t)
    return t


def _preprocess_audio(src: str, dst: str) -> None:
    af = NOISE_FILTERS.get(NOISE_LEVEL, NOISE_FILTERS["light"])
    r = subprocess.run(
        ["ffmpeg", "-y", "-i", src, "-vn", "-ac", "1", "-ar", "16000", "-af", af, dst],
        capture_output=True, text=True,
    )
    if r.returncode != 0:
        raise RuntimeError("ffmpeg failed: " + r.stderr[-500:])


def _heuristic_roles(segs: list[dict]) -> dict[str, str]:
    labels = list(dict.fromkeys(s["speaker"] for s in segs))
    if len(labels) <= 1:
        return {l: "unknown" for l in labels}
    talk = {l: sum(s["end"] - s["start"] for s in segs if s["speaker"] == l) for l in labels}
    q = {l: sum(len(_Q.findall(s["text"])) for s in segs if s["speaker"] == l) for l in labels}
    doctor = max(labels, key=lambda l: (q[l], -labels.index(l)))
    rest = sorted([l for l in labels if l != doctor], key=lambda l: -talk[l])
    roles = {doctor: "doctor", rest[0]: "patient"}
    for l in rest[1:]:
        roles[l] = "unknown"
    return roles


CORRECT_SYSTEM = """You are correcting an automatic speech-recognition (ASR) transcript of an Egyptian Arabic doctor-patient consultation.
Fix words that are clearly misheard. English medical terms, drug names and test names must be written in English letters.
STRICT RULES:
- Keep Egyptian dialect. Do NOT translate Arabic to English. Keep fillers. Do NOT add information.
- NEVER remove, add, or flip negation words (لا، مفيش، مش، معنديش، عمري ما).
Input is {"items": [{"id": int, "text": str}]}. Return ONLY valid JSON: {"items": [{"id": int, "text": str}]} with the same ids."""

ROLE_SYSTEM = """Below is a transcript of a medical consultation in Egyptian Arabic. Speakers are anonymous labels.
Assign each label: "Doctor", "Patient", or "Other".
Exactly one label must be "Doctor" and at least one must be "Patient".
Return ONLY JSON such as {"SPEAKER_00": "Doctor", "SPEAKER_01": "Patient"}."""

SPLIT_SYSTEM = """You receive words of a doctor-patient consultation in Egyptian Arabic, each with an index (index:word).
Return ONLY valid JSON: {"turns": [{"start": <index>, "speaker": "Doctor" | "Patient" | "Other"}]}.
The first item must start at the first index."""

HINT_NOTE = "\nTokens like <V1> mark where audio voice detector believes a different voice starts. Use as weak hint only."


class OpenAICompatLLM:
    def __init__(self):
        from openai import OpenAI
        self.client = OpenAI(
            base_url=os.environ["LLM_BASE_URL"],
            api_key=os.environ["LLM_API_KEY"],
            default_headers={"Accept-Encoding": "gzip, deflate"},
        )
        self.model_name = os.environ["LLM_MODEL"]

    def ask(self, system: str, user: str, max_tokens: int = 4096, json_mode: bool = True) -> str:
        kw = dict(
            model=self.model_name,
            temperature=0,
            max_tokens=max(max_tokens, 4096),
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        )
        if json_mode:
            kw["response_format"] = {"type": "json_object"}
        r = self.client.chat.completions.create(**kw)
        return r.choices[0].message.content or ""


def make_llm() -> Optional[OpenAICompatLLM]:
    if os.getenv("ASR_USE_LLM", "0") != "1":
        return None
    return OpenAICompatLLM()


def _parse_json(s: str):
    s = re.sub(r"^```(?:json)?|```$", "", s.strip(), flags=re.M).strip()
    i = min([x for x in (s.find("["), s.find("{")) if x >= 0], default=0)
    return json.loads(s[i:])


def _normalize_role(label: Optional[str]) -> str:
    if not label:
        return "unknown"
    low = label.strip().lower()
    if low == "doctor":
        return "doctor"
    if low == "patient":
        return "patient"
    return "unknown"


def _safe_text(original: str, corrected: str, min_ratio: float = 0.6) -> str:
    if not isinstance(corrected, str) or not corrected.strip():
        return original
    if abs(len(original.split()) - len(corrected.split())) > 1:
        return original
    return corrected if difflib.SequenceMatcher(None, original, corrected).ratio() >= min_ratio else original


def _llm_correct(segs: list[dict], llm: Optional[OpenAICompatLLM]) -> None:
    if not llm:
        return
    for i in range(0, len(segs), LLM_BATCH):
        chunk = segs[i:i + LLM_BATCH]
        payload = {"items": [{"id": j, "text": s["text"]} for j, s in enumerate(chunk)]}
        try:
            raw = _parse_json(llm.ask(CORRECT_SYSTEM, json.dumps(payload, ensure_ascii=False)))
            fixed = raw["items"] if isinstance(raw, dict) else raw
            by_id = {f["id"]: f["text"] for f in fixed}
        except Exception as e:
            print(f"  [warn] LLM batch {i} failed: {e}")
            by_id = {}
        for j, s in enumerate(chunk):
            s["text"] = _safe_text(s["text"], by_id.get(j, s["text"]))


def _identify_roles(segs: list[dict], llm: Optional[OpenAICompatLLM]) -> tuple[dict[str, str], str]:
    labels = list(dict.fromkeys(s["speaker"] for s in segs))
    if llm and len(labels) >= 2:
        sample = "\n".join(f'{s["speaker"]}: {s["text"]}' for s in segs[:50])
        try:
            r = _parse_json(llm.ask(ROLE_SYSTEM, sample, 300))
            ok = (set(r) == set(labels) and list(r.values()).count("Doctor") == 1
                  and "Patient" in r.values() and set(r.values()) <= {"Doctor", "Patient", "Other"})
            if ok:
                return {l: _normalize_role(r[l]) for l in labels}, "audio+llm"
        except Exception as e:
            print(f"  [warn] role detection failed: {e}")
    return _heuristic_roles(segs), "audio+heuristic"


def _split_turns_by_text(words: list[dict], llm: OpenAICompatLLM, chunk: int = 120, hints: bool = False) -> list[str]:
    system = SPLIT_SYSTEM + (HINT_NOTE if hints else "")
    roles, prev, vname = [], None, {}
    for a in range(0, len(words), chunk):
        part = words[a:a + chunk]
        toks, last = [], None
        for i, w_ in enumerate(part):
            tok = f"{a + i}:{w_['text'].strip()}"
            if hints and w_.get("speaker") != last:
                last = w_.get("speaker")
                tok = f"<{vname.setdefault(last, 'V' + str(len(vname) + 1))}> " + tok
            toks.append(tok)
        hint = (f"The speaker of the word just before index {a} was: {prev}.\n"
                if prev else "The consultation starts here (the doctor usually speaks first).\n")
        starts = {}
        try:
            raw_turns = _parse_json(llm.ask(system, hint + " ".join(toks), 1500))
            turns_list = raw_turns["turns"] if isinstance(raw_turns, dict) else raw_turns
            for t in turns_list:
                i = int(t["start"])
                if a <= i < a + len(part) and t.get("speaker") in ("Doctor", "Patient", "Other"):
                    starts[i] = t["speaker"]
        except Exception as e:
            print(f"  [warn] turn splitting failed: {e}")
        if not starts and hints:
            spk_map = {}
            for w_ in part:
                spk = w_.get("speaker", "SPEAKER_00")
                if spk not in spk_map:
                    spk_map[spk] = "Doctor" if len(spk_map) == 0 else ("Patient" if len(spk_map) == 1 else "Other")
                roles.append(_normalize_role(spk_map[spk]))
            prev = spk_map.get(part[-1].get("speaker", "SPEAKER_00"), "Doctor")
            continue
        cur = starts.get(a, prev or "Doctor")
        for i in range(len(part)):
            cur = starts.get(a + i, cur)
            roles.append(_normalize_role(cur))
        prev = cur
    return roles


def transcribe_audio_file(audio_path: Path, case_id: str) -> Transcript:
    """Run ffmpeg preprocessing + Whisper + Pyannote + medical dict -> mica_schemas.Transcript."""
    with tempfile.TemporaryDirectory() as tmpdir:
        wav_path = str(Path(tmpdir) / "clean.wav")
        _preprocess_audio(str(audio_path), wav_path)
        audio, sr = sf.read(wav_path, dtype="float32")
        if audio.ndim > 1:
            audio = audio.mean(axis=1)

    duration_s = round(len(audio) / sr, 2) if sr else None
    asr = _get_asr()
    raw_segs, _ = asr.transcribe(
        audio,
        language=LANGUAGE,
        task="transcribe",
        initial_prompt=WHISPER_PROMPT,
        word_timestamps=True,
        vad_filter=True,
        vad_parameters={"min_silence_duration_ms": 500, "speech_pad_ms": 200},
        condition_on_previous_text=False,
        beam_size=BEAM_SIZE,
        temperature=[0.0, 0.2, 0.4],
        compression_ratio_threshold=2.0,
        log_prob_threshold=-1.0,
        no_speech_threshold=0.6,
    )
    words = [
        {
            "start": float(w.start),
            "end": float(w.end),
            "text": w.word,
            "prob": getattr(w, "probability", None),
        }
        for s in raw_segs
        for w in (s.words or [])
    ]
    if not words:
        return Transcript(case_id=case_id, duration_s=duration_s, segments=[], role_method=None)

    diar = _get_diar()
    if diar is not None:
        inp = {"waveform": torch.from_numpy(audio).unsqueeze(0), "sample_rate": sr}
        kw = {}
        if MIN_SPEAKERS == MAX_SPEAKERS:
            kw["num_speakers"] = MIN_SPEAKERS
        else:
            kw["min_speakers"] = MIN_SPEAKERS
            kw["max_speakers"] = MAX_SPEAKERS
        out = diar(inp, **kw)
        ann = getattr(out, "speaker_diarization", out)
        turns = [(t.start, t.end, spk) for t, _, spk in ann.itertracks(yield_label=True)]
        for w in words:
            best, best_ov = None, 0.0
            for s, e, spk in turns:
                ov = min(w["end"], e) - max(w["start"], s)
                if ov > best_ov:
                    best, best_ov = spk, ov
            if best is None and turns:
                mid = (w["start"] + w["end"]) / 2
                best = min(turns, key=lambda t: min(abs(mid - t[0]), abs(mid - t[1])))[2]
            w["speaker"] = best or "SPEAKER_00"
        role_method: Optional[str] = "audio+heuristic"
    else:
        for w in words:
            w["speaker"] = "SPEAKER_00"
        role_method = None

    llm = make_llm()
    by_meaning = bool(llm) and SPEAKER_MODE in ("text", "hybrid")

    if by_meaning:
        for w, role in zip(words, _split_turns_by_text(words, llm, hints=(diar is not None))):
            w["role"] = role
        role_method = f"{SPEAKER_MODE}+llm" if diar is not None else "text+llm"
    else:
        for w in words:
            w["role"] = "unknown"
        role_method = "audio+heuristic" if diar is not None else None

    segs, cur = [], None
    for w in words:
        w_role = w.get("role", "unknown")
        prob = w.get("prob")
        if cur and cur["speaker"] == w["speaker"] and cur["role"] == w_role and (w["start"] - cur["end"]) < 2.0:
            cur["end"] = w["end"]
            cur["text"] += w["text"]
            if prob is not None:
                cur["probs"].append(float(prob))
        else:
            if cur:
                segs.append(cur)
            cur = {
                "speaker": w["speaker"],
                "role": w_role,
                "start": w["start"],
                "end": w["end"],
                "text": w["text"],
                "probs": [float(prob)] if prob is not None else [],
            }
    if cur:
        segs.append(cur)

    for s in segs:
        s["start"] = round(float(s["start"]), 2)
        s["end"] = max(s["start"], round(float(s["end"]), 2))
        s["text"] = _apply_dictionary(s["text"])
        probs = s.pop("probs", [])
        s["confidence"] = min(1.0, max(0.0, round(sum(probs) / len(probs), 3))) if probs else None

    _llm_correct(segs, llm)
    segs, _ = deduplicate_segments(segs)

    if not by_meaning and diar is not None:
        spk_roles, role_method = _identify_roles(segs, llm)
        for s in segs:
            s["role"] = spk_roles.get(s["speaker"], "unknown")

    segments = [
        Segment(
            id=i,
            start=s["start"],
            end=s["end"],
            speaker=s["speaker"],
            role=s.get("role", "unknown"),
            text=s["text"],
            confidence=s.get("confidence"),
        )
        for i, s in enumerate(segs)
    ]

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return Transcript(
        case_id=case_id,
        duration_s=duration_s,
        segments=segments,
        role_method=role_method,
    )
