"""Core ASR + Diarization + Arabic medical dictionary pipeline for MICA ASR service."""
import base64
import difflib
import gc
import hashlib
import inspect
import json
import logging
import os
import re
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Optional

import httpx
import soundfile as sf
import torch
from mica_schemas import Segment, Transcript

WHISPER_MODEL = os.getenv("ASR_MODEL_SIZE") or os.getenv("ASR_WHISPER_MODEL", "large-v3")
LANGUAGE = os.getenv("ASR_LANGUAGE", "ar")
BEAM_SIZE = int(os.getenv("ASR_BEAM_SIZE", "5"))
NOISE_LEVEL = os.getenv("ASR_NOISE", "off")  # "off" | "light" | "medium" (denoising hurts ASR more than it helps)
FFMPEG_FILTER = os.getenv("ASR_FFMPEG_FILTER", "").strip()  # full -af override
MIN_SPEAKERS = int(os.getenv("ASR_MIN_SPEAKERS", "2"))
MAX_SPEAKERS = int(os.getenv("ASR_MAX_SPEAKERS", "4"))
MIN_SPEAKER_SECONDS = float(os.getenv("ASR_MIN_SPEAKER_SECONDS", "2.0"))
SPEAKER_MODE = os.getenv("ASR_SPEAKER_MODE", "hybrid" if os.getenv("ASR_USE_LLM", "0") == "1" else "audio")
LLM_BATCH = int(os.getenv("ASR_LLM_BATCH", "8"))

# --- decoding knobs (all overridable, so a Kaggle/CPU profile can be tuned without code changes) ---
VAD_MIN_SILENCE_MS = int(os.getenv("ASR_VAD_MIN_SILENCE_MS", "1000"))   # 500ms cut words at every short pause
VAD_SPEECH_PAD_MS = int(os.getenv("ASR_VAD_SPEECH_PAD_MS", "400"))
VAD_THRESHOLD = float(os.getenv("ASR_VAD_THRESHOLD", "0.45"))
CONDITION_ON_PREVIOUS_TEXT = os.getenv("ASR_CONDITION_ON_PREV", "0") == "1"
TEMPERATURES = [float(t) for t in os.getenv("ASR_TEMPERATURES", "0.0,0.2").split(",") if t.strip()]
COMPRESSION_RATIO_THRESHOLD = float(os.getenv("ASR_COMPRESSION_RATIO", "2.4"))
LOG_PROB_THRESHOLD = float(os.getenv("ASR_LOG_PROB", "-1.0"))
NO_SPEECH_THRESHOLD = float(os.getenv("ASR_NO_SPEECH", "0.6"))
HOTWORDS = os.getenv("ASR_HOTWORDS", "").strip()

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
    "هايبوثيرويديزم": "hypothyroidism", "هايبوثايرويديزم": "hypothyroidism",
    "هايبرثيرويديزم": "hyperthyroidism", "هايبوثيرويد": "hypothyroidism",
    "فري تي فور": "Free T4", "فري تي 4": "Free T4",
    "ثايرويد انتي بودي": "Thyroid Antibody", "ثايرويد انتيبودي": "Thyroid Antibody",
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
    "اوميبرازول": "omeprazole", "إيميبرازول": "omeprazole", "اوبيميزول": "omeprazole", "امومابيزول": "omeprazole", "ايزوميبرازول": "esomeprazole",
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

WHISPER_PROMPT = os.getenv("ASR_INITIAL_PROMPT") or (
    "المريض بيقول للدكتور: بقالي كام يوم عندي وجع في رقبتي وكتفي وضهري، "
    "والركبة بتتقل وبتوجعني لما بنزل السلم، وعملت أشعة MRI و CBC، "
    "وباخد Brufen 400 مرتين في اليوم. الدكتور بيسأل: فيه سخونية أو تورم؟ "
    "بتقدر تمشي عليها؟ عندك حساسية من أي أدوية؟"
)

# Whisper's Arabic hallucinations on silence/noise. These leak into the transcript
# and are never something a real consultation contains.
HALLUCINATIONS = (
    "ترجمة نانسي قنقر",
    "ترجمه نانسي قنقر",
    "اشترك في القناة",
    "اشتركوا في القناة",
    "لا تنسى الاشتراك",
    "شكرا للمشاهدة",
    "شكراً للمشاهدة",
    "المزيد من الفيديوهات",
    "ترجمة آلاء",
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
    # For ASR, less is more: spectral denoising (afftdn) eats the consonants that
    # distinguish Egyptian dialect words (ظ/ط، ك/ق) and Silero VAD then drops them.
    "off": "highpass=f=70,loudnorm=I=-16:TP=-1.5:LRA=11",
    "light": "highpass=f=70,afftdn=nf=-40:nr=6,loudnorm=I=-16:TP=-1.5:LRA=11",
    "medium": "highpass=f=100,lowpass=f=7800,afftdn=nf=-32:nr=10,loudnorm=I=-16:TP=-1.5:LRA=11",
}

log = logging.getLogger("asr")
_asr_model = None
_diar_pipe = None


def _backend() -> str:
    return (os.getenv("ASR_BACKEND") or "whisper").strip().lower()


def _gemini_model() -> str:
    return (os.getenv("GEMINI_ASR_MODEL") or "gemini-3.5-flash-lite").strip()


def _gemini_api_key() -> str:
    return (os.getenv("GEMINI_API_KEY") or "").strip()


def models_ready() -> bool:
    if _backend() == "gemini":
        return bool(_gemini_api_key())
    if _asr_model is None:
        return False
    if os.getenv("HF_TOKEN") and _diar_pipe is None:
        return False
    return True


def _device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def _compute_type() -> str:
    return os.getenv("ASR_COMPUTE_TYPE") or ("float16" if _device() == "cuda" else "int8")


def model_info() -> dict:
    """What the service is *actually* running (visible from /health, e.g. through a tunnel)."""
    if _backend() == "gemini":
        return {
            "backend": "gemini",
            "model": _gemini_model(),
            "device": "api",
            "compute_type": "remote",
            "language": LANGUAGE,
            "beam_size": None,
            "noise_filter": FFMPEG_FILTER or NOISE_LEVEL,
            "model_loaded": bool(_gemini_api_key()),
            "diarization_loaded": bool(_gemini_api_key()),
        }
    return {
        "backend": "whisper",
        "model": WHISPER_MODEL,
        "device": _device(),
        "compute_type": _compute_type(),
        "language": LANGUAGE,
        "beam_size": BEAM_SIZE,
        "noise_filter": FFMPEG_FILTER or NOISE_LEVEL,
        "model_loaded": _asr_model is not None,
        "diarization_loaded": _diar_pipe is not None,
    }


def _prompt_version() -> str:
    """Stable fingerprint of the initial prompt (there is no separate version constant)."""
    digest = hashlib.sha256(WHISPER_PROMPT.encode("utf-8")).hexdigest()[:12]
    return f"{'override' if os.getenv('ASR_INITIAL_PROMPT') else 'builtin'}-{digest}"


def _get_asr():
    global _asr_model
    if _asr_model is None:
        from faster_whisper import WhisperModel
        _asr_model = WhisperModel(
            WHISPER_MODEL,
            device=_device(),
            compute_type=_compute_type(),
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
    t = re.sub(r"\bcyroid\b", "Thyroid", t, flags=re.IGNORECASE)
    t = re.sub(r"\bhypocyroidism\b", "hypothyroidism", t, flags=re.IGNORECASE)
    for p, v in REPLACERS:
        t = p.sub(v, t)
    return t


_HALLUCINATION_NORMS = tuple(_normalize_for_dedup(h) for h in HALLUCINATIONS)


def _is_hallucination(text: str) -> bool:
    norm = _normalize_for_dedup(text)
    return bool(norm) and any(h in norm for h in _HALLUCINATION_NORMS)


def _preprocess_audio(src: str, dst: str) -> None:
    af = FFMPEG_FILTER or NOISE_FILTERS.get(NOISE_LEVEL, NOISE_FILTERS["off"])
    cmd = ["ffmpeg", "-y", "-i", src, "-vn", "-map", "0:a:0", "-ac", "1", "-ar", "16000"]
    if af:
        cmd += ["-af", af]
    cmd += ["-c:a", "pcm_s16le", dst]
    r = subprocess.run(cmd, capture_output=True, text=True)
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
Fix words that are clearly misheard phonetically OR contradict the medical/conversational context (e.g. an antonym or wrong word like "مش حار" when asking about feeling cold -> "مش ساقع", "سقعوا ساخنين" -> "بيبقوا ساقعين", "نبدأ العلاقة" -> "نبدأ العلاج", "ابدى" -> "أبطأ").
English medical terms, drug names and test names must be written in English letters.
STRICT RULES:
- Keep Egyptian dialect. Do NOT translate Arabic to English. Keep fillers. Do NOT add information.
- NEVER remove, add, or flip negation words (لا، مفيش، مش، معنديش، عمري ما).
Input is {"items": [{"id": int, "role": str, "text": str}]}. Return ONLY valid JSON: {"items": [{"id": int, "text": str}]} with the same ids."""

ROLE_SYSTEM = """Below is a transcript of a medical consultation in Egyptian Arabic. Speakers are anonymous labels.
Assign each label: "Doctor", "Patient", or "Other".
Exactly one label must be "Doctor" and at least one must be "Patient".
Return ONLY JSON such as {"SPEAKER_00": "Doctor", "SPEAKER_01": "Patient"}."""

SPLIT_SYSTEM = """You receive words of a doctor-patient consultation in Egyptian Arabic, each with an index (index:word).
The Doctor asks clinical questions, orders tests/labs, gives diagnoses, and prescribes treatment; the Patient describes symptoms and answers.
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
    body = s[i:]
    try:
        return json.loads(body)
    except json.JSONDecodeError:
        cleaned = re.sub(r'\\(?!["\\/bfnrt]|u[0-9a-fA-F]{4})', r'\\\\', body)
        try:
            return json.loads(cleaned, strict=False)
        except json.JSONDecodeError:
            # Recover valid segment objects if output was truncated mid-stream
            objs = []
            for m in re.finditer(r'\{[^{}]*"text"\s*:\s*"(?:\\.|[^"\\])*"[^{}]*\}', cleaned):
                try:
                    objs.append(json.loads(m.group(0), strict=False))
                except json.JSONDecodeError:
                    pass
            if objs:
                return {"segments": objs}
            raise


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
    threshold = 0.45 if len(original.split()) <= 3 else min_ratio
    return corrected if difflib.SequenceMatcher(None, original, corrected).ratio() >= threshold else original


def _llm_correct(segs: list[dict], llm: Optional[OpenAICompatLLM]) -> None:
    if not llm:
        return
    for i in range(0, len(segs), LLM_BATCH):
        chunk = segs[i:i + LLM_BATCH]
        payload = {"items": [{"id": j, "role": s.get("role", "unknown"), "text": s["text"]} for j, s in enumerate(chunk)]}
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


def _decode(asr, audio):
    """faster-whisper call with our decoding defaults, tolerant of older versions."""
    opts = dict(
        language=LANGUAGE,
        task="transcribe",
        initial_prompt=WHISPER_PROMPT,
        word_timestamps=True,
        vad_filter=True,
        vad_parameters={
            "threshold": VAD_THRESHOLD,
            "min_silence_duration_ms": VAD_MIN_SILENCE_MS,
            "speech_pad_ms": VAD_SPEECH_PAD_MS,
        },
        condition_on_previous_text=CONDITION_ON_PREVIOUS_TEXT,
        beam_size=BEAM_SIZE,
        temperature=TEMPERATURES,
        compression_ratio_threshold=COMPRESSION_RATIO_THRESHOLD,
        log_prob_threshold=LOG_PROB_THRESHOLD,
        no_speech_threshold=NO_SPEECH_THRESHOLD,
        prompt_reset_on_temperature=0.5,
    )
    if HOTWORDS:
        opts["hotwords"] = HOTWORDS
    try:  # old faster-whisper releases do not accept every option above
        accepted = inspect.signature(asr.transcribe).parameters
        opts = {k: v for k, v in opts.items() if k in accepted}
    except (TypeError, ValueError):
        pass
    return asr.transcribe(audio, **opts)


def _segments_to_words(raw_segs) -> list[dict]:
    """Flatten Whisper segments to words, dropping invented text on silence."""
    words: list[dict] = []
    dropped = 0
    for s in raw_segs:
        text = (s.text or "").strip()
        if not text:
            continue
        no_speech = float(getattr(s, "no_speech_prob", 0.0) or 0.0)
        logprob = float(getattr(s, "avg_logprob", 0.0) or 0.0)
        # openai-whisper's rule: confidently "no speech" + low confidence means the
        # text was invented from noise ("ترجمة نانسي قنقر" and friends).
        if no_speech > NO_SPEECH_THRESHOLD and logprob < LOG_PROB_THRESHOLD:
            dropped += 1
            continue
        if _is_hallucination(text):
            dropped += 1
            continue
        seg_words = s.words or []
        if not seg_words:
            # word timestamps can fail on short or overlapped windows; do not lose the text
            words.append({"start": float(s.start), "end": float(s.end), "text": text, "prob": None})
            continue
        for w in seg_words:
            words.append({
                "start": float(w.start),
                "end": float(w.end),
                "text": w.word,
                "prob": getattr(w, "probability", None),
            })
    if dropped:
        log.warning("تم حذف مقاطع صامتة/هلوسة من ناتج Whisper (count=%d)", dropped)
    return words


def _track_transcription(case_id: str, duration_s, info, words: list[dict] | None, segments) -> None:
    """Log the ASR configuration and the numbers this run actually computed.

    There is no training/eval split here, so only runtime values are logged.
    Transcript text is deliberately never sent to the tracking server.
    """
    from .tracking import track_run

    if words is None:                      # Gemini backend: no faster-whisper word list
        words = [w for s in segments for w in (s.text or "").split()]
    confs = [s.confidence for s in segments if s.confidence is not None]
    metrics = {"segments": len(segments), "words": len(words)}
    if duration_s is not None:
        metrics["audio_duration_s"] = duration_s
    lang_p = getattr(info, "language_probability", None)
    if lang_p is not None:
        metrics["language_probability"] = float(lang_p)
    vad_s = getattr(info, "duration_after_vad", None)
    if vad_s is not None:
        metrics["speech_duration_s"] = float(vad_s)
    if confs:
        metrics["mean_confidence"] = float(sum(confs) / len(confs))
        metrics["min_confidence"] = float(min(confs))

    if _backend() == "gemini":
        prompt = GEMINI_ASR_PROMPT + "\n" + GEMINI_REFINE_PROMPT
        digest = hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:12]
        params = {
            "backend": "gemini",
            "model": _gemini_model(),
            "language": LANGUAGE,
            "prompt_version": f"gemini-{digest}",
            "refine": os.getenv("GEMINI_ASR_REFINE", "1") == "1",
            "noise_filter": FFMPEG_FILTER or NOISE_LEVEL,
        }
    else:
        params = {
            "backend": "whisper",
            "model_size": WHISPER_MODEL,
            "device": _device(),
            "compute_type": _compute_type(),
            "language": LANGUAGE,
            "beam_size": BEAM_SIZE,
            "prompt_version": _prompt_version(),
            "noise_filter": FFMPEG_FILTER or NOISE_LEVEL,
            "vad_min_silence_ms": VAD_MIN_SILENCE_MS,
            "vad_speech_pad_ms": VAD_SPEECH_PAD_MS,
            "temperatures": os.getenv("ASR_TEMPERATURES", "0.0,0.2"),
            "diarization": _diar_pipe is not None,
        }

    with track_run("mica-asr", run_name="asr-transcribe",
                   tags={"service": "asr", "source": "serving"}) as tracker:
        if tracker.active:
            tracker.log_params(params)
            tracker.log_metrics(metrics)
            tracker.log_dict({"params": params, "metrics": metrics}, "asr_run.json")


GEMINI_ASR_PROMPT = """Transcribe and diarize this Egyptian Arabic medical consultation between a doctor and a patient.

Return ONLY valid JSON with this exact structure:
{
  "segments": [
    {
      "start": 0.0,
      "end": 3.5,
      "speaker": "SPEAKER_00",
      "role": "doctor",
      "text": "...",
      "confidence": 0.95
    }
  ]
}

STRICT RULES:
1. Keep the speech in Egyptian Arabic exactly as spoken. Do NOT translate Arabic into English.
2. Write English medical terms, drug names, and lab test names in English letters (e.g. CBC, MRI, HbA1c, ECG, ultrasound, reflux, Panadol, Concor, Brufen, omeprazole, Augmentin, metformin, diabetes, hypertension).
3. NEVER drop, add, or flip negation words (لا، مفيش، مش، معنديش، عمري ما).
4. Set "role" to "doctor", "patient", or "unknown" (lowercase). Use "SPEAKER_00" for the doctor and "SPEAKER_01" for the patient consistently (do NOT blindly alternate if the same person speaks twice).
5. Provide monotonic timestamps in seconds ("start" >= 0, "end" >= "start") and "confidence" between 0 and 1.
6. Do NOT invent speech during silence. If there is no speech, return {"segments": []}.
7. NEVER merge two speakers into one segment! Even if there is NO pause between a doctor's question and the patient's answer (or a patient's answer and the doctor's next question), ALWAYS split them into separate segments with the right role.
   - Doctor ("doctor"): asks clinical/history questions ("بتاخد أدوية؟", "بيزيد إمتى؟", "وبيروح بإيه؟", "بتشتغل إيه؟"), orders tests, states diagnoses or treatment plans ("هكشف عليك", "هنعمل منظار").
   - Patient ("patient"): describes symptoms, answers questions ("من شهرين", "لما باخد...", "تلات مرات في الأسبوع", "محاسب...").
8. Egyptian medical spelling by context: write "ألم" / "الألم" when meaning pain (NEVER "قلم" unless literally a pen), "مناخيري" (not "منخيلي"), "قيء" (not "كيء"), "غثيان" (not "غساين"), "مضاد حيوي" (not "مضاد حوي"), and "سنين" (not "سنيان")."""

GEMINI_REFINE_PROMPT = """You are reviewing a diarized Egyptian Arabic doctor-patient ASR transcript.
Your ONLY jobs are:
1. If any segment accidentally merged the Doctor and Patient in the same text (for example a doctor's question + the patient's answer, or a patient's answer + the doctor's next question), SPLIT it into separate segments in chronological order with exact text from the original segment.
2. Fix any wrong "role" ("doctor" vs "patient") based on clinical meaning:
   - Clinical questions, examinations, diagnoses, test orders, and treatment plans ("هكشف عليك", "هنعمل منظار", "تبطل...", "بتاخد أدوية؟") MUST be "doctor" (SPEAKER_00).
   - Symptom descriptions and answers to questions ("عندي حرقان", "تلات مرات في الأسبوع", "محاسب وبقعد ساعات طويلة") MUST be "patient" (SPEAKER_01).
3. Fix obvious phonetic typos in Arabic medical words by context ("قلم" meaning pain -> "ألم", "منخيلي" -> "مناخيري", "كيء" -> "قيء") and garbled Latin drug/medical names ("A/M/V/Zool M/N/M" -> "omeprazole") ONLY when unmistakable from context.
STRICT: Do NOT translate Arabic to English. Do NOT remove or flip negation words (لا، مفيش، مش). Keep the exact wording.
Return ONLY valid JSON: {"segments": [{"start": float, "end": float, "speaker": str, "role": "doctor"|"patient"|"unknown", "text": str, "confidence": float}]}."""


def _encode_audio_for_gemini(wav_path: str) -> tuple[bytes, str]:
    """Use WAV directly when <= 15 MB, otherwise transcode to compact MP3 for inline upload."""
    wav_bytes = Path(wav_path).read_bytes()
    if len(wav_bytes) <= 15 * 1024 * 1024:
        return wav_bytes, "audio/wav"
    mp3_path = str(Path(wav_path).with_suffix(".mp3"))
    cmd = ["ffmpeg", "-y", "-i", wav_path, "-ac", "1", "-ar", "16000", "-b:a", "64k", mp3_path]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError("ffmpeg mp3 fallback failed: " + r.stderr[-400:])
    return Path(mp3_path).read_bytes(), "audio/mp3"


def _post_gemini_json(url: str, api_key: str, payload: dict, timeout_s: float) -> dict:
    resp = None
    for attempt in range(4):
        resp = httpx.post(
            url,
            headers={"x-goog-api-key": api_key, "Content-Type": "application/json"},
            json=payload,
            timeout=timeout_s,
        )
        if resp.status_code not in (429, 503) or attempt == 3:
            break
        wait_s = 2 ** (attempt + 1)
        log.warning("Google AI Studio returned %d; retrying in %ds...", resp.status_code, wait_s)
        time.sleep(wait_s)
    if resp.status_code != 200:
        raise RuntimeError(f"Google AI Studio API error {resp.status_code}: {resp.text[:400]}")
    body = resp.json()
    candidates = body.get("candidates") or []
    if not candidates:
        raise RuntimeError(f"Google AI Studio returned no candidates: {str(body)[:300]}")
    parts = (candidates[0].get("content") or {}).get("parts") or []
    raw_text = "".join(p.get("text", "") for p in parts if isinstance(p, dict))
    return _parse_json(raw_text)


_SEG_RESPONSE_SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "segments": {
            "type": "ARRAY",
            "items": {
                "type": "OBJECT",
                "properties": {
                    "start": {"type": "NUMBER"},
                    "end": {"type": "NUMBER"},
                    "speaker": {"type": "STRING"},
                    "role": {"type": "STRING", "enum": ["doctor", "patient", "unknown"]},
                    "text": {"type": "STRING"},
                    "confidence": {"type": "NUMBER"},
                },
                "required": ["start", "end", "speaker", "role", "text"],
            },
        }
    },
    "required": ["segments"],
}


def _clean_gemini_segments(raw_segs: list, duration_s: Optional[float]) -> list[dict]:
    segs: list[dict] = []
    for item in raw_segs:
        if not isinstance(item, dict):
            continue
        text = _apply_dictionary(str(item.get("text") or ""))
        if not text or _is_hallucination(text):
            continue
        start = max(0.0, round(float(item.get("start") or 0.0), 2))
        end = max(start, round(float(item.get("end") or start), 2))
        if duration_s is not None:
            start = min(start, duration_s)
            end = max(start, min(end, duration_s))
        role = _normalize_role(item.get("role"))
        default_spk = "SPEAKER_00" if role == "doctor" else ("SPEAKER_01" if role == "patient" else "SPEAKER_00")
        speaker = default_spk if role in ("doctor", "patient") else (str(item.get("speaker") or default_spk).strip() or default_spk)
        raw_conf = item.get("confidence")
        conf = min(1.0, max(0.0, round(float(raw_conf), 3))) if isinstance(raw_conf, (int, float)) else None
        segs.append({
            "start": start,
            "end": end,
            "speaker": speaker,
            "role": role,
            "text": text,
            "confidence": conf,
        })
    return segs


def _transcribe_with_gemini(wav_path: str, case_id: str, duration_s: Optional[float]) -> Transcript:
    """Call Google AI Studio (Gemini) audio endpoint and validate into mica_schemas.Transcript."""
    api_key = _gemini_api_key()
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is required when ASR_BACKEND=gemini")

    model = _gemini_model()
    audio_bytes, mime_type = _encode_audio_for_gemini(wav_path)
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    payload = {
        "contents": [
            {
                "role": "user",
                "parts": [
                    {"text": GEMINI_ASR_PROMPT},
                    {
                        "inlineData": {
                            "mimeType": mime_type,
                            "data": base64.b64encode(audio_bytes).decode("ascii"),
                        }
                    },
                ],
            }
        ],
        "generationConfig": {
            "temperature": 0.0,
            "maxOutputTokens": 8192,
            "responseMimeType": "application/json",
            "responseSchema": _SEG_RESPONSE_SCHEMA,
        },
    }
    timeout_s = float(os.getenv("GEMINI_ASR_TIMEOUT_S", "180"))
    parsed = _post_gemini_json(url, api_key, payload, timeout_s)
    raw_segs = parsed.get("segments", []) if isinstance(parsed, dict) else parsed
    if not isinstance(raw_segs, list):
        raise ValueError("Gemini ASR response did not contain a segments list")

    segs = _clean_gemini_segments(raw_segs, duration_s)

    # Pass 2: fast text-only turn split & doctor/patient role verification
    if segs and os.getenv("GEMINI_ASR_REFINE", "1") == "1":
        try:
            refine_payload = {
                "contents": [
                    {
                        "role": "user",
                        "parts": [{"text": GEMINI_REFINE_PROMPT + "\n\nInput:\n" + json.dumps({"segments": segs}, ensure_ascii=False)}],
                    }
                ],
                "generationConfig": {
                    "temperature": 0.0,
                    "maxOutputTokens": 8192,
                    "responseMimeType": "application/json",
                    "responseSchema": _SEG_RESPONSE_SCHEMA,
                },
            }
            refined = _post_gemini_json(url, api_key, refine_payload, timeout_s)
            ref_segs = refined.get("segments", []) if isinstance(refined, dict) else refined
            if isinstance(ref_segs, list) and ref_segs:
                cleaned_ref = _clean_gemini_segments(ref_segs, duration_s)
                if cleaned_ref:
                    segs = cleaned_ref
        except Exception as exc:
            log.warning("Gemini role/turn refinement skipped (%s: %s)", type(exc).__name__, exc)

    segs, _ = deduplicate_segments(segs)
    segments = [
        Segment(
            id=i,
            start=s["start"],
            end=s["end"],
            speaker=s["speaker"],
            role=s["role"],
            text=s["text"],
            confidence=s["confidence"],
        )
        for i, s in enumerate(segs)
    ]
    _track_transcription(case_id, duration_s, None, None, segments)
    return Transcript(
        case_id=case_id,
        duration_s=duration_s,
        segments=segments,
        role_method="gemini+audio" if segments else None,
    )


def transcribe_audio_file(audio_path: Path, case_id: str) -> Transcript:
    """Run ffmpeg preprocessing + (Gemini API or Whisper+Pyannote) + medical dict -> mica_schemas.Transcript."""
    with tempfile.TemporaryDirectory() as tmpdir:
        wav_path = str(Path(tmpdir) / "clean.wav")
        _preprocess_audio(str(audio_path), wav_path)
        audio, sr = sf.read(wav_path, dtype="float32")
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        duration_s = round(len(audio) / sr, 2) if sr else None

        if _backend() == "gemini":
            return _transcribe_with_gemini(wav_path, case_id=case_id, duration_s=duration_s)

    asr = _get_asr()
    raw_segs, info = _decode(asr, audio)
    log.info(
        "whisper: model=%s device=%s lang=%s p=%.2f audio=%.1fs after_vad=%.1fs",
        WHISPER_MODEL, _device(), getattr(info, "language", LANGUAGE),
        float(getattr(info, "language_probability", 0.0) or 0.0),
        duration_s or 0.0, float(getattr(info, "duration_after_vad", 0.0) or 0.0),
    )
    if getattr(info, "language", LANGUAGE) != LANGUAGE:
        log.warning(
            "Whisper detected language=%s (expected %s); the audio may be noisy or very quiet",
            getattr(info, "language", "?"), LANGUAGE,
        )
    words = _segments_to_words(raw_segs)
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
        same_turn = bool(cur) and ((cur["role"] == w_role) if by_meaning else (cur["speaker"] == w["speaker"] and cur["role"] == w_role))
        if same_turn and (w["start"] - cur["end"]) < 2.0:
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

    _track_transcription(case_id, duration_s, info, words, segments)

    return Transcript(
        case_id=case_id,
        duration_s=duration_s,
        segments=segments,
        role_method=role_method,
    )
