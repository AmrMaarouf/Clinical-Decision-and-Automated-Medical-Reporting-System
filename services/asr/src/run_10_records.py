# --- Cell 1 ---
# !nvidia-smi -L
# !pip install -q "torch==2.8.0" "torchaudio==2.8.0" "torchvision==0.23.0"
# !pip install -q -U faster-whisper "pyannote.audio==3.4.0" anthropic ipywidgets soundfile pydantic rapidfuzz
# !pip install -q -U bitsandbytes accelerate "transformers>=4.45,<5" "huggingface_hub<1.0" "numpy<2.3" "pytorch-metric-learning<3"
# !ffmpeg -version | head -1

# --- Cell 2 ---
import os, getpass
import torch, torchaudio, huggingface_hub

print("torch:", torch.__version__, "| torchaudio:", torchaudio.__version__)
print("huggingface_hub:", huggingface_hub.__version__)
assert int(huggingface_hub.__version__.split(".")[0]) < 1, "Restart Session first"
assert hasattr(torchaudio, "AudioMetaData"), "Restart Session first"

os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"

# ---------- المسارات ----------
RAW_RECORDS_DIR     = "/kaggle/input/datasets/hagarmohameeeed/new-dataset/records"  # فولدر كل الريكوردات
DATASET_RECORDS_DIR = "/kaggle/working/records_split"  # هيتقسم جواه لـ train/ و test/
RESULTS_ROOT        = "/kaggle/working/results"
TMP_WORDS_DIR       = "/kaggle/working/tmp_words"
TMP_WAV_DIR         = "/kaggle/working/tmp_wav"

# ---------- تقسيم الريكوردات (10 Test والباقي Train) ----------
TEST_COUNT = 10
SPLIT_SEED = 42
RUN_SPLITS = ["test", "train"]  # يشغّل الـ 10 حالات test ثم باقي حالات train

# ---------- Whisper ----------
WHISPER_MODEL = "large-v3"
LANGUAGE      = "ar"
BEAM_SIZE     = 5
NOISE         = "light"         # "off" | "light" | "medium"

# ---------- المتكلمين ----------
MIN_SPEAKERS = 2
MAX_SPEAKERS = 4
MIN_SPEAKER_SECONDS = 2.0
SPEAKER_MODE = "hybrid"         # "audio" | "text" | "hybrid"

# ---------- LLM ----------
LLM_BACKEND  = "qwen"           # "none" | "claude" | "qwen"
CLAUDE_MODEL = "claude-sonnet-4-5-20250929"
QWEN_MODEL   = "Qwen/Qwen3-14B"
LLM_BATCH    = 8

# ---------- قاموس إضافي ----------
CUSTOM_TERMS = {
    "كونكور": "Concor", "بانادول": "Panadol", "بروفين": "Brufen", "بروفينه": "Brufen",
    "كتافلام": "Cataflam", "فولتارين": "Voltaren", "ديكلوفيناك": "diclofenac",
    "اوجمنتين": "Augmentin", "اوجمانتين": "Augmentin", "اموكسيل": "Amoxil", "زيثروماكس": "Zithromax",
    "فلاجيل": "Flagyl", "انتينال": "Antinal", "بوسكوبان": "Buscopan",
    "جلوكوفاج": "Glucophage", "ميتفورمين": "metformin",
    "نيكسيوم": "Nexium", "كونترولوك": "Controloc", "فنتولين": "Ventolin",
    "ليبيتور": "Lipitor", "اتورفاستاتين": "atorvastatin", "كلكسان": "Clexane", "بلافيكس": "Plavix",
    "كوزار": "Cozaar", "نورفاسك": "Norvasc", "ديجوكسين": "digoxin", "بريدنيزولون": "prednisolone",
    "كلاريتين": "Claritin", "زيرتك": "Zyrtec", "بيتادين": "Betadine",
}

def get_secret(name, required=True):
    if os.getenv(name):
        return os.environ[name]
    try:
        from kaggle_secrets import UserSecretsClient
        return UserSecretsClient().get_secret(name)
    except Exception:
        if required:
            return getpass.getpass(f"{name} not found. Paste it here: ")
        return None

HF_TOKEN = get_secret("HF_TOKEN")
os.environ["HF_TOKEN"] = HF_TOKEN
if LLM_BACKEND == "claude":
    os.environ["ANTHROPIC_API_KEY"] = get_secret("ANTHROPIC_API_KEY")

print("Config & Tokens OK")

# --- Cell 3 ---
import re, json, difflib, gc, subprocess, shutil, csv, os
from pathlib import Path
from typing import Literal, Optional
import soundfile as sf
import torch
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator
from rapidfuzz import fuzz

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

# ==============================================================================
# 1) MICA Schemas
# ==============================================================================
class MicaModel(BaseModel):
    model_config = ConfigDict(extra="forbid")

Role = Literal["doctor", "patient", "unknown"]

class Segment(MicaModel):
    id: int = Field(ge=0)
    start: float = Field(ge=0)
    end: float = Field(ge=0)
    speaker: str
    role: Role = "unknown"
    text: str
    confidence: Optional[float] = Field(default=None, ge=0, le=1)

    @model_validator(mode="after")
    def _end_after_start(self):
        if self.end < self.start:
            raise ValueError("segment end must be >= start")
        return self

class Transcript(MicaModel):
    schema_version: str = "1.0"
    case_id: str
    language: str = "ar-EG"
    duration_s: Optional[float] = Field(default=None, ge=0)
    segments: list[Segment]
    role_method: Optional[str] = None

class Grounded(MicaModel):
    evidence: str = Field(min_length=1)
    segment_id: int = Field(ge=0)

class Complaint(Grounded):
    value: str

class Finding(Grounded):
    name: str
    name_ar: Optional[str] = None

class Symptom(Finding):
    present: bool = True
    duration: Optional[str] = None
    severity: Optional[str] = None
    onset: Optional[str] = None

class HistoryItem(Grounded):
    value: str
    duration: Optional[str] = None

class Medication(Grounded):
    name: str
    dose: Optional[str] = None
    frequency: Optional[str] = None

class Dropped(MicaModel):
    field: str
    quote: Optional[str] = None
    reason: str

class ExtractionMeta(MicaModel):
    model: Optional[str] = None
    prompt_version: Optional[str] = None
    temperature: Optional[float] = None

class Extraction(MicaModel):
    schema_version: str = "1.0"
    case_id: str
    chief_complaint: Optional[Complaint] = None
    symptoms: list[Symptom] = Field(default_factory=list)
    denied_symptoms: list[Finding] = Field(default_factory=list)
    past_history: list[HistoryItem] = Field(default_factory=list)
    medications: list[Medication] = Field(default_factory=list)
    allergies: list[HistoryItem] = Field(default_factory=list)
    family_history: list[HistoryItem] = Field(default_factory=list)
    social_history: list[HistoryItem] = Field(default_factory=list)
    not_mentioned: list[str] = Field(default_factory=list)
    dropped: list[Dropped] = Field(default_factory=list)
    meta: Optional[ExtractionMeta] = None

class LLMExtraction(MicaModel):
    chief_complaint: Optional[Complaint] = None
    symptoms: list[Symptom] = Field(default_factory=list)
    denied_symptoms: list[Finding] = Field(default_factory=list)
    past_history: list[HistoryItem] = Field(default_factory=list)
    medications: list[Medication] = Field(default_factory=list)
    allergies: list[HistoryItem] = Field(default_factory=list)
    family_history: list[HistoryItem] = Field(default_factory=list)
    social_history: list[HistoryItem] = Field(default_factory=list)

# ==============================================================================
# 2) القاموس
# ==============================================================================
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
    "اندوميتريوسيس": "endometriosis", "MII": "MRI", "سونار": "ultrasound",
    "سونار دوبلر": "Doppler ultrasound", "دوبلر": "Doppler", "سي تي سكان": "CT scan",
    "ماموجرام": "mammogram", "ديكسا": "DEXA", "باب سمير": "Pap smear",
    "اندوسكوبي": "endoscopy", "كولونوسكوبي": "colonoscopy", "بيوبسي": "biopsy",
    "هولتر": "Holter", "ستريس تيست": "stress test", "اي اي جي": "EEG",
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
MEDICAL_DICT.update(CUSTOM_TERMS)

WHISPER_PROMPT = (
    "بقالي كام يوم عندي صداع ووجع في دماغي، وعملت CBC و MRI إمبارح، "
    "وباخد Panadol بس مفيش فايدة. يعني... أممم، مش عارف."
)

_AR = r"\u0600-\u06FF"
_CLS = {"ا": "[اأإآ]", "أ": "[اأإآ]", "إ": "[اأإآ]", "آ": "[اأإآ]",
        "ة": "[هة]", "ه": "[هة]", "ى": "[يى]", "ي": "[يى]"}

def _pat(key):
    body = "".join(r"\s+" if ch == " " else _CLS.get(ch, re.escape(ch)) for ch in key)
    return re.compile(rf"(?<![{_AR}]){body}(?![{_AR}])")

REPLACERS = [(_pat(k), v) for k, v in sorted(MEDICAL_DICT.items(), key=lambda kv: len(kv[0]), reverse=True)]
_LABEL = re.compile(r"(?<![\u0600-\u06FF])(?:المريضة|المريض|الدكتورة|الدكتور|الطبيبة|الطبيب)\s*[:：]\s*")

def clean_text(t):
    t = _LABEL.sub("", t.strip()).strip().strip('"""«»').strip()
    return re.sub(r"([؟?!])\s*\.", r"\1", t).strip()

def apply_dictionary(text):
    text = clean_text(text)
    for p, v in REPLACERS:
        text = p.sub(v, text)
    return text

# ==============================================================================
# 3) ASR + Diarization
# ==============================================================================
NOISE_FILTERS = {
    "off":    "loudnorm=I=-18:TP=-2",
    "light":  "highpass=f=80,afftdn=nf=-25,loudnorm=I=-18:TP=-2",
    "medium": "highpass=f=100,lowpass=f=7500,afftdn=nf=-30:nr=12,loudnorm=I=-18:TP=-2",
}

def preprocess(src, dst):
    r = subprocess.run(
        ["ffmpeg", "-y", "-i", src, "-vn", "-ac", "1", "-ar", "16000",
         "-af", NOISE_FILTERS[NOISE], dst],
        capture_output=True, text=True,
    )
    if r.returncode != 0:
        raise RuntimeError("ffmpeg failed: " + r.stderr[-600:])

def read_audio(wav):
    audio, sr = sf.read(wav, dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    return audio, sr

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

def free_gpu():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

def load_asr():
    from faster_whisper import WhisperModel
    return WhisperModel(WHISPER_MODEL, device=DEVICE,
                        compute_type="float16" if DEVICE == "cuda" else "int8")

def transcribe_words(model, audio):
    kw = dict(
        language=LANGUAGE, task="transcribe", initial_prompt=WHISPER_PROMPT,
        word_timestamps=True, vad_filter=True,
        vad_parameters=dict(min_silence_duration_ms=500),
        condition_on_previous_text=False, beam_size=BEAM_SIZE,
        temperature=[0.0, 0.2, 0.4], compression_ratio_threshold=2.0,
        log_prob_threshold=-1.0, no_speech_threshold=0.6,
    )
    segments, _ = model.transcribe(audio, **kw)
    words = []
    for s in segments:
        for w_ in (s.words or []):
            words.append({"start": float(w_.start), "end": float(w_.end), "text": w_.word})
    return words

def load_diar():
    from pyannote.audio import Pipeline
    try:
        pipe = Pipeline.from_pretrained("pyannote/speaker-diarization-3.1", token=HF_TOKEN)
    except TypeError:
        pipe = Pipeline.from_pretrained("pyannote/speaker-diarization-3.1", use_auth_token=HF_TOKEN)
    if pipe is None:
        raise RuntimeError("فشل تحميل pyannote.")
    if DEVICE == "cuda":
        pipe.to(torch.device("cuda"))
    return pipe

def diarize(pipe, audio, sr):
    inp = {"waveform": torch.from_numpy(audio).unsqueeze(0), "sample_rate": sr}
    kw = {}
    if MIN_SPEAKERS and MAX_SPEAKERS and MIN_SPEAKERS == MAX_SPEAKERS:
        kw["num_speakers"] = MIN_SPEAKERS
    else:
        if MIN_SPEAKERS: kw["min_speakers"] = MIN_SPEAKERS
        if MAX_SPEAKERS: kw["max_speakers"] = MAX_SPEAKERS
    out = pipe(inp, **kw)
    ann = getattr(out, "speaker_diarization", out)
    return [(t.start, t.end, spk) for t, _, spk in ann.itertracks(yield_label=True)]

def assign_speakers(words, turns):
    for w_ in words:
        best, best_ov = None, 0.0
        for s, e, spk in turns:
            ov = min(w_["end"], e) - max(w_["start"], s)
            if ov > best_ov:
                best, best_ov = spk, ov
        if best is None and turns:
            mid = (w_["start"] + w_["end"]) / 2
            best = min(turns, key=lambda t: min(abs(mid - t[0]), abs(mid - t[1])))[2]
        w_["speaker"] = best or "SPEAKER_00"

def drop_minor_speakers(words):
    t = {}
    for w_ in words:
        t[w_["speaker"]] = t.get(w_["speaker"], 0) + (w_["end"] - w_["start"])
    total = sum(t.values()) or 1
    minor = {s for s, v in t.items() if v < max(MIN_SPEAKER_SECONDS, 0.03 * total)}
    if not minor or len(minor) == len(t):
        return
    for i, w_ in enumerate(words):
        if w_["speaker"] in minor:
            prev = next((words[j]["speaker"] for j in range(i-1, -1, -1)
                        if words[j]["speaker"] not in minor), None)
            nxt = next((words[j]["speaker"] for j in range(i+1, len(words))
                       if words[j]["speaker"] not in minor), None)
            w_["speaker"] = prev or nxt or "SPEAKER_00"

def group_segments(words, max_gap=2.0):
    segs, cur = [], None
    for w_ in words:
        w_role = w_.get("role", "unknown")
        if (cur and cur["speaker"] == w_["speaker"] and cur["role"] == w_role
                and (w_["start"] - cur["end"]) < max_gap):
            cur["end"] = w_["end"]
            cur["text"] += w_["text"]
        else:
            if cur: segs.append(cur)
            cur = {"speaker": w_["speaker"], "role": w_role,
                   "start": w_["start"], "end": w_["end"], "text": w_["text"]}
    if cur: segs.append(cur)
    for s in segs:
        s["text"] = s["text"].strip()
        s["start"] = round(float(s["start"]), 2)
        s["end"] = max(s["start"], round(float(s["end"]), 2))
    return segs

# ==============================================================================
# 4) اللـ LLM
# ==============================================================================
CORRECT_SYSTEM = """You are correcting an automatic speech-recognition (ASR) transcript of an Egyptian Arabic doctor-patient consultation.
Fix words that are clearly misheard. English medical terms, drug names and test names must be written in English letters.
STRICT RULES: Keep Egyptian dialect. Do NOT translate Arabic to English. Keep fillers. Do NOT add information.
Input is a JSON list of {"id": int, "text": str}. Return ONLY a JSON list with corrected "text". No markdown."""

ROLE_SYSTEM = """Below is a transcript of a medical consultation in Egyptian Arabic. Speakers are anonymous labels.
Assign each label: "Doctor", "Patient", or "Other".
Exactly one label must be "Doctor" and at least one must be "Patient".
Return ONLY JSON such as {"SPEAKER_00": "Doctor", "SPEAKER_01": "Patient"}."""

SPLIT_SYSTEM = """You receive words of a doctor-patient consultation in Egyptian Arabic, each with an index (index:word).
Return speaker turns as JSON list of {"start": <index>, "speaker": "Doctor" | "Patient" | "Other"}.
The first item must start at the first index. Return ONLY the JSON list."""

HINT_NOTE = "\nTokens like <V1> mark where audio voice detector believes a different voice starts. Use as weak hint only."

def normalize_role(label):
    if not label: return "unknown"
    low = label.strip().lower()
    if low == "doctor": return "doctor"
    if low == "patient": return "patient"
    return "unknown"

def parse_json(s):
    s = re.sub(r"^```(?:json)?|```$", "", s.strip(), flags=re.M).strip()
    i = min([x for x in (s.find("["), s.find("{")) if x >= 0], default=0)
    return json.loads(s[i:])

class ClaudeLLM:
    def __init__(self):
        import anthropic
        self.client = anthropic.Anthropic()
        self.model_name = CLAUDE_MODEL
    def chat(self, messages, max_tokens=2048):
        sys_msg = "\n".join(m["content"] for m in messages if m["role"] == "system")
        rest = [m for m in messages if m["role"] != "system"]
        r = self.client.messages.create(model=self.model_name, max_tokens=max_tokens,
                                        temperature=0, system=sys_msg, messages=rest)
        return r.content[0].text
    def ask(self, system, user, max_tokens=4096):
        return self.chat([{"role": "system", "content": system},
                         {"role": "user", "content": user}], max_tokens)

class QwenLLM:
    def __init__(self):
        from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
        bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                 bnb_4bit_compute_dtype=torch.float16)
        self.tok = AutoTokenizer.from_pretrained(QWEN_MODEL)
        self.model = AutoModelForCausalLM.from_pretrained(QWEN_MODEL, quantization_config=bnb,
                                                          device_map="auto")
        self.model_name = QWEN_MODEL
    def chat(self, messages, max_tokens=1500):
        text = self.tok.apply_chat_template(messages, tokenize=False,
                                            add_generation_prompt=True, enable_thinking=False)
        inp = self.tok(text, return_tensors="pt").to(self.model.device)
        with torch.no_grad():
            out = self.model.generate(**inp, max_new_tokens=max_tokens, do_sample=False)
        res = self.tok.decode(out[0][inp["input_ids"].shape[1]:], skip_special_tokens=True)
        return re.sub(r"<think>.*?</think>", "", res, flags=re.S).strip()
    def ask(self, system, user, max_tokens=1500):
        return self.chat([{"role": "system", "content": system},
                         {"role": "user", "content": user}], max_tokens)

def make_llm():
    if LLM_BACKEND == "claude": return ClaudeLLM()
    if LLM_BACKEND == "qwen": return QwenLLM()
    return None

def safe_text(original, corrected, min_ratio=0.6):
    if not isinstance(corrected, str) or not corrected.strip(): return original
    if abs(len(original.split()) - len(corrected.split())) > 1: return original
    return corrected if difflib.SequenceMatcher(None, original, corrected).ratio() >= min_ratio else original

def llm_correct(segs, llm):
    for i in range(0, len(segs), LLM_BATCH):
        chunk = segs[i:i + LLM_BATCH]
        payload = [{"id": j, "text": s["text"]} for j, s in enumerate(chunk)]
        try:
            fixed = parse_json(llm.ask(CORRECT_SYSTEM, json.dumps(payload, ensure_ascii=False)))
            by_id = {f["id"]: f["text"] for f in fixed}
        except Exception as e:
            print(f"  [warn] LLM batch {i} failed: {e}")
            by_id = {}
        for j, s in enumerate(chunk):
            s["text"] = safe_text(s["text"], by_id.get(j, s["text"]))

_Q = re.compile(r"(؟|\?|(?<![\u0600-\u06FF])(إيه|ايه|ليه|امتى|إمتى|فين|إزاي|ازاي|كام|هل|مين|بتحس|حاسس|حاسة)(?![\u0600-\u06FF]))")

def heuristic_roles(segs):
    labels = list(dict.fromkeys(s["speaker"] for s in segs))
    if len(labels) <= 1: return {l: "unknown" for l in labels}
    talk = {l: sum(s["end"] - s["start"] for s in segs if s["speaker"] == l) for l in labels}
    q = {l: sum(len(_Q.findall(s["text"])) for s in segs if s["speaker"] == l) for l in labels}
    doctor = max(labels, key=lambda l: (q[l], -labels.index(l)))
    rest = sorted([l for l in labels if l != doctor], key=lambda l: -talk[l])
    roles = {doctor: "doctor", rest[0]: "patient"}
    for l in rest[1:]: roles[l] = "unknown"
    return roles

def identify_roles(segs, llm):
    labels = list(dict.fromkeys(s["speaker"] for s in segs))
    if llm and len(labels) >= 2:
        sample = "\n".join(f'{s["speaker"]}: {s["text"]}' for s in segs[:50])
        try:
            r = parse_json(llm.ask(ROLE_SYSTEM, sample, 300))
            ok = (set(r) == set(labels) and list(r.values()).count("Doctor") == 1
                  and "Patient" in r.values() and set(r.values()) <= {"Doctor", "Patient", "Other"})
            if ok: return {l: normalize_role(r[l]) for l in labels}, "audio+llm"
        except Exception as e:
            print(f"  [warn] role detection failed: {e}")
    return heuristic_roles(segs), "audio+heuristic"

def split_turns_by_text(words, llm, chunk=220, hints=False):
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
            for t in parse_json(llm.ask(system, hint + " ".join(toks), 900)):
                i = int(t["start"])
                if a <= i < a + len(part) and t.get("speaker") in ("Doctor", "Patient", "Other"):
                    starts[i] = t["speaker"]
        except Exception as e:
            print(f"  [warn] turn splitting failed: {e}")
        cur = starts.get(a, prev or "Doctor")
        for i in range(len(part)):
            cur = starts.get(a + i, cur)
            roles.append(normalize_role(cur))
        prev = cur
    return roles

# ==============================================================================
# 5) Extraction + Grounding (مع chunking تلقائي لحل مشكلة الذاكرة)
# ==============================================================================
PROMPT_VERSION = "v2"
MAX_RETRIES = 2
EXTRACT_MAX_SEGS = 10  # نقسم الـ transcript لـ chunks من 10 segments عشان نحل مشكلة الذاكرة

EXTRACT_SYSTEM_PROMPT = """You extract structured medical information from a doctor-patient \
conversation in Egyptian Arabic (with English medical terms mixed in).
The text comes from speech recognition and may contain small transcription errors.

Return ONLY one JSON object that follows this JSON Schema:
{schema}

Rules:
1. Extract ONLY what was explicitly said. Never guess, never infer, never add.
2. Every item needs "evidence": a VERBATIM quote copied exactly from the segment text, \
and "segment_id": the number in brackets of the segment that contains it.
3. A symptom the patient denies ("مفيش سخونية") goes in "denied_symptoms", never in "symptoms".
4. A doctor's question is NOT evidence. Only record what the patient confirms or states.
5. Use null for anything not stated. Never invent a dose.
6. "name" is the standard English name; "name_ar" is the Arabic as said.
7. Keep "duration" as said. If nothing is mentioned, return [] or null.
8. Do not diagnose and do not suggest treatment.
9. "evidence" must be a verbatim span from the segment. Keep it short but include key details.
10. "chief_complaint.value" and every "name_ar" must stay in Arabic exactly as said.
11. If the patient starts speaking directly without being asked a question, the first main \
problem the patient states is the chief_complaint. Use null only if the patient never states \
any complaint.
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
      _seg(1, "patient", "لا مفيش سخونية بس عندي كحة من إمبارح.")],
     {"chief_complaint": {"value": "كحة", "evidence": "عندي كحة من إمبارح", "segment_id": 1},
      "symptoms": [{"name": "cough", "name_ar": "كحة", "present": True, "onset": "من إمبارح",
                    "evidence": "عندي كحة من إمبارح", "segment_id": 1}],
      "denied_symptoms": [{"name": "fever", "name_ar": "سخونية",
                           "evidence": "مفيش سخونية", "segment_id": 1}]}),
    ([_seg(0, "patient", "أنا عندي diabetes من سنتين وباخد metformin الصبح.")],
     {"past_history": [{"value": "diabetes", "duration": "سنتين",
                        "evidence": "عندي diabetes من سنتين", "segment_id": 0}],
      "medications": [{"name": "metformin", "dose": None, "frequency": "الصبح",
                       "evidence": "باخد metformin الصبح", "segment_id": 0}]}),
    ([_seg(0, "patient", "أنا جاي عشان وجع في بطني من امبارح.")],
     {"chief_complaint": {"value": "وجع في بطني", "evidence": "وجع في بطني من امبارح", "segment_id": 0},
      "symptoms": [{"name": "abdominal pain", "name_ar": "وجع في بطني", "present": True,
                    "onset": "من امبارح", "evidence": "وجع في بطني من امبارح", "segment_id": 0}]}),
]

def ar_normalize(text: str) -> str:
    text = re.sub(r'[\u064B-\u065F\u0670]', '', text)
    text = re.sub(r'\u0640', '', text)
    text = re.sub(r'[\u0622\u0623\u0625]', '\u0627', text)
    text = re.sub(r'\u0629', '\u0647', text)
    text = re.sub(r'\u0649', '\u064A', text)
    text = re.sub(r'\u0671', '\u0627', text)
    text = re.sub(r'[^\w\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    text = text.translate(str.maketrans('٠١٢٣٤٥٦٧٨٩', '0123456789'))
    return text.lower()

FUZZY_THRESHOLD = 90
MIN_FUZZY_LEN = 8
LIST_FIELDS = ("symptoms", "denied_symptoms", "past_history", "medications",
               "allergies", "family_history", "social_history")

def quote_ok(quote: str, segment_text: str) -> bool:
    q, s = ar_normalize(quote or ""), ar_normalize(segment_text or "")
    if not q or not s: return False
    if q in s: return True
    return len(q) >= MIN_FUZZY_LEN and fuzz.partial_ratio(q, s) >= FUZZY_THRESHOLD

def _reason(item, segments):
    if item.segment_id not in segments: return "segment_not_found"
    if not quote_ok(item.evidence, segments[item.segment_id]): return "evidence_not_in_segment"
    return None

def verify_extraction(ex: Extraction, tr: Transcript) -> Extraction:
    segments = {seg.id: seg.text for seg in tr.segments}
    dropped = list(ex.dropped)
    updates = {}
    if ex.chief_complaint is not None:
        r = _reason(ex.chief_complaint, segments)
        if r:
            dropped.append(Dropped(field="chief_complaint", quote=ex.chief_complaint.evidence, reason=r))
            updates["chief_complaint"] = None
    for name in LIST_FIELDS:
        kept = []
        for item in getattr(ex, name):
            r = _reason(item, segments)
            if r: dropped.append(Dropped(field=name, quote=item.evidence, reason=r))
            else: kept.append(item)
        updates[name] = kept
    updates["not_mentioned"] = [n for n in ("chief_complaint", *LIST_FIELDS)
                                if not updates.get(n, getattr(ex, n))]
    updates["dropped"] = dropped
    return ex.model_copy(update=updates)

def format_transcript(segments) -> str:
    lines = []
    for s in segments:
        if isinstance(s, dict): lines.append(f"[{s['id']}] ({s['role']}): {s['text']}")
        else: lines.append(f"[{s.id}] ({s.role}): {s.text}")
    return "\n".join(lines)

def build_extraction_messages(tr: Transcript) -> list[dict]:
    schema = json.dumps(LLMExtraction.model_json_schema(), ensure_ascii=False)
    msgs = [{"role": "system", "content": EXTRACT_SYSTEM_PROMPT.replace("{schema}", schema)}]
    for segs, out in FEWSHOT:
        msgs.append({"role": "user", "content": format_transcript(segs)})
        msgs.append({"role": "assistant", "content": json.dumps(out, ensure_ascii=False)})
    msgs.append({"role": "user", "content": format_transcript(tr.segments)})
    return msgs

EXTRACT_OVERLAP = 3  # تداخل بين الـ chunks عشان ما يضيعش كلام على الحدود

_HISTORY_FIELDS = ("past_history", "allergies", "family_history", "social_history")
_NAME_FIELDS = ("symptoms", "denied_symptoms", "medications")

def _normalize_llm_dict(parsed: dict) -> dict:
    if not isinstance(parsed, dict):
        return parsed
    for f in _HISTORY_FIELDS:
        items = parsed.get(f)
        if isinstance(items, list):
            for it in items:
                if isinstance(it, dict):
                    if "value" not in it and "name" in it:
                        it["value"] = it.pop("name")
                    it.pop("name_ar", None)
    for f in _NAME_FIELDS:
        items = parsed.get(f)
        if isinstance(items, list):
            for it in items:
                if isinstance(it, dict) and "name" not in it and "value" in it:
                    it["name"] = it.pop("value")
    return parsed

def _item_key(field: str, item) -> tuple:
    label = item.name if hasattr(item, "name") else item.value
    return (field, ar_normalize(label), item.segment_id)

def run_extraction(tr: Transcript, llm) -> Extraction:
    meta = ExtractionMeta(model=llm.model_name, prompt_version=PROMPT_VERSION, temperature=0.0)
    if not tr.segments:
        return verify_extraction(Extraction(case_id=tr.case_id, meta=meta), tr)

    segs = tr.segments
    chunks = []
    start = 0
    while start < len(segs):
        end = min(len(segs), start + EXTRACT_MAX_SEGS)
        chunks.append(segs[start:end])
        if end >= len(segs):
            break
        start = max(start + 1, end - EXTRACT_OVERLAP)

    all_results = []
    for chunk in chunks:
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        part = tr.model_copy(update={"segments": chunk})
        msgs = build_extraction_messages(part)
        result = None
        for attempt in range(MAX_RETRIES + 1):
            raw = ""
            try:
                raw = llm.chat(msgs, max_tokens=1500)
                parsed = _normalize_llm_dict(parse_json(raw))
                result = LLMExtraction.model_validate(parsed)
                break
            except Exception as e:
                if attempt == MAX_RETRIES:
                    print(f"  [warn] chunk فشل بعد {MAX_RETRIES+1} محاولات: {e}")
                    result = LLMExtraction()
                else:
                    msgs = msgs + [
                        {"role": "assistant", "content": raw},
                        {"role": "user", "content": f"JSON invalid: {e}\nReturn ONLY valid JSON."},
                    ]
        all_results.append(result)

    # دمج الـ chunks مع إزالة التكرار الناتج عن الـ overlap
    combined = {field: [] for field in LIST_FIELDS}
    seen = set()
    for r in all_results:
        for field in LIST_FIELDS:
            for item in getattr(r, field):
                key = _item_key(field, item)
                if key not in seen:
                    seen.add(key)
                    combined[field].append(item)
    combined["chief_complaint"] = next(
        (r.chief_complaint for r in all_results if r.chief_complaint), None
    )

    ex = Extraction(case_id=tr.case_id, meta=meta, **combined)
    return verify_extraction(ex, tr)


# ==============================================================================
# 6) تقسيم الريكوردات (10 Test والباقي Train) + البايب لاين الكامل
# ==============================================================================
import random

AUDIO_EXT = {".wav", ".mp3", ".m4a", ".ogg", ".flac", ".aac", ".opus", ".mp4", ".webm", ".mpeg", ".3gp", ".amr"}

def prepare_splits(raw_dir: str, out_dir: str, test_count: int = 10, seed: int = 42):
    raw_path = Path(raw_dir)
    out_path = Path(out_dir)
    train_dir = out_path / "train"
    test_dir = out_path / "test"

    if train_dir.exists() and test_dir.exists():
        existing_test = [p for p in test_dir.rglob("*") if p.suffix.lower() in AUDIO_EXT]
        existing_train = [p for p in train_dir.rglob("*") if p.suffix.lower() in AUDIO_EXT]
        if existing_test or existing_train:
            print(f"التقسيم موجود مسبقاً: test={len(existing_test)}, train={len(existing_train)}")
            return

    if (raw_path / "train").is_dir() and (raw_path / "test").is_dir():
        test_files = sorted(p for p in (raw_path / "test").rglob("*") if p.suffix.lower() in AUDIO_EXT)
        train_files = sorted(p for p in (raw_path / "train").rglob("*") if p.suffix.lower() in AUDIO_EXT)
    else:
        all_files = sorted(p for p in raw_path.rglob("*") if p.suffix.lower() in AUDIO_EXT)
        if len(all_files) <= test_count:
            raise ValueError(f"عدد الملفات ({len(all_files)}) مش كافي لتقسيم {test_count} في test.")
        rng = random.Random(seed)
        shuffled = list(all_files)
        rng.shuffle(shuffled)
        test_files = sorted(shuffled[:test_count], key=lambda p: p.name)
        train_files = sorted(shuffled[test_count:], key=lambda p: p.name)

    train_dir.mkdir(parents=True, exist_ok=True)
    test_dir.mkdir(parents=True, exist_ok=True)
    for f in test_files:
        dst = test_dir / f.name
        if not dst.exists():
            shutil.copy2(f, dst)
    for f in train_files:
        dst = train_dir / f.name
        if not dst.exists():
            shutil.copy2(f, dst)

    print(f"تم التقسيم -> test: {len(test_files)} | train: {len(train_files)}")

def run_pipeline():
    prepare_splits(RAW_RECORDS_DIR, DATASET_RECORDS_DIR, test_count=TEST_COUNT, seed=SPLIT_SEED)

    mode = SPEAKER_MODE
    by_meaning = mode in ("text", "hybrid")
    use_audio = mode in ("audio", "hybrid")

    jobs = []
    for split in RUN_SPLITS:
        split_dir = Path(DATASET_RECORDS_DIR) / split
        files = sorted(p for p in split_dir.rglob("*") if p.suffix.lower() in AUDIO_EXT)
        for f in files:
            tr_path = Path(RESULTS_ROOT) / split / "transcripts" / f"{f.stem}.json"
            ex_path = Path(RESULTS_ROOT) / split / "extractions" / f"{f.stem}.json"
            tmp_w_path = Path(TMP_WORDS_DIR) / split / f"{f.stem}.json"
            tr_path.parent.mkdir(parents=True, exist_ok=True)
            ex_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_w_path.parent.mkdir(parents=True, exist_ok=True)
            jobs.append((split, f, tr_path, ex_path, tmp_w_path))

    print(f"إجمالي الملفات في {RUN_SPLITS}: {len(jobs)}")

    # المرحلة 1: ASR + Diarization
    need_asr = [j for j in jobs if not j[2].exists() and not j[4].exists()]
    if need_asr:
        os.makedirs(TMP_WAV_DIR, exist_ok=True)
        print(f"Loading Whisper + Pyannote لعدد {len(need_asr)} ملف ...")
        asr = load_asr()
        diar = load_diar() if use_audio else None
        for idx, (split, f, tr_path, ex_path, tmp_w_path) in enumerate(need_asr, 1):
            print(f"[ASR {idx}/{len(need_asr)}] ({split}) {f.name}")
            wav = str(Path(TMP_WAV_DIR) / f"{f.stem}.wav")
            preprocess(str(f), wav)
            audio, sr = read_audio(wav)
            duration_s = round(len(audio) / sr, 2) if sr else None
            words = transcribe_words(asr, audio)
            if words:
                if use_audio:
                    assign_speakers(words, diarize(diar, audio, sr))
                    drop_minor_speakers(words)
                else:
                    for w_ in words: w_["speaker"] = "SPEAKER_00"
            tmp_w_path.write_text(
                json.dumps({"duration_s": duration_s, "words": words}, ensure_ascii=False),
                encoding="utf-8",
            )
            os.remove(wav)
        del asr, diar
        free_gpu()
        shutil.rmtree(TMP_WAV_DIR, ignore_errors=True)
    else:
        print("كل ملفات الـ ASR اتعملت قبل كده (skip).")

    # المرحلة 2: لكل ريكورد -> Transcript -> Extraction -> طباعة للمراجعة
    need_llm = [j for j in jobs if not (j[2].exists() and j[3].exists())]
    if need_llm:
        print(f"\nLoading LLM ({LLM_BACKEND}) لعدد {len(need_llm)} ملف ...")
        llm = make_llm()
        for idx, (split, f, tr_path, ex_path, tmp_w_path) in enumerate(need_llm, 1):
            print(f"\n{'='*70}")
            print(f"[{idx}/{len(need_llm)}] ({split}) {f.stem}")
            if tr_path.exists():
                tr = Transcript.model_validate_json(tr_path.read_text(encoding="utf-8"))
                print("  -> Transcript موجود مسبقاً (skip)")
            else:
                staged = json.loads(tmp_w_path.read_text(encoding="utf-8"))
                words, duration_s = staged["words"], staged["duration_s"]
                if not words:
                    out = {"schema_version": "1.0", "case_id": f.stem, "language": "ar-EG",
                           "duration_s": duration_s, "segments": [], "role_method": None}
                else:
                    if by_meaning:
                        for w_, role in zip(words, split_turns_by_text(words, llm, hints=use_audio)):
                            w_["role"] = role
                        role_method = f"{mode}+llm"
                    else:
                        for w_ in words: w_["role"] = "unknown"
                        role_method = None
                    segs = group_segments(words)
                    for s in segs: s["text"] = apply_dictionary(s["text"])
                    llm_correct(segs, llm)
                    if not by_meaning:
                        spk_roles, role_method = identify_roles(segs, llm)
                        for s in segs: s["role"] = spk_roles.get(s["speaker"], "unknown")
                    out = {
                        "schema_version": "1.0", "case_id": f.stem, "language": "ar-EG",
                        "duration_s": duration_s, "role_method": role_method,
                        "segments": [
                            {"id": i, "start": s["start"], "end": s["end"],
                             "speaker": s["speaker"], "role": s["role"], "text": s["text"]}
                            for i, s in enumerate(segs)
                        ],
                    }
                tr = Transcript.model_validate(out)
                tr_path.write_text(json.dumps(tr.model_dump(), ensure_ascii=False, indent=2), encoding="utf-8")
                print(f"  -> Transcript حفظ ({len(tr.segments)} segments)")

            if not ex_path.exists():
                try:
                    ex = run_extraction(tr, llm)
                    ex_path.write_text(json.dumps(ex.model_dump(), ensure_ascii=False, indent=2), encoding="utf-8")
                    cc = ex.chief_complaint.value if ex.chief_complaint else "None"
                    print(f"  -> Extraction حفظ | chief={cc} | symptoms={len(ex.symptoms)} | meds={len(ex.medications)} | dropped={len(ex.dropped)}")
                except Exception as e:
                    print(f"  -> Extraction فشل لـ {f.stem}: {e}")
        del llm
        free_gpu()
    else:
        print("كل ملفات الـ Transcript والـ Extraction جاهزة بالفعل!")

    # المرحلة 3: حفظ جدول المراجعة لكل split
    for split in RUN_SPLITS:
        rows = []
        for ex_file in sorted((Path(RESULTS_ROOT) / split / "extractions").glob("*.json")):
            ex = json.loads(ex_file.read_text(encoding="utf-8"))
            rows.append({
                "case_id": ex["case_id"],
                "chief_complaint": (ex["chief_complaint"] or {}).get("value", ""),
                "symptoms": " | ".join(f"{s['name']} ({s.get('name_ar','')})" for s in ex["symptoms"]),
                "denied_symptoms": " | ".join(f"{s['name']} ({s.get('name_ar','')})" for s in ex["denied_symptoms"]),
                "medications": " | ".join(m["name"] for m in ex["medications"]),
                "past_history": " | ".join(h["value"] for h in ex["past_history"]),
                "dropped_count": len(ex["dropped"]),
            })
        csv_path = Path(RESULTS_ROOT) / split / "summary.csv"
        if rows:
            with open(csv_path, "w", newline="", encoding="utf-8-sig") as fp:
                writer = csv.DictWriter(fp, fieldnames=list(rows[0].keys()))
                writer.writeheader()
                writer.writerows(rows)
            print(f"تم حفظ جدول المراجعة: {csv_path}")

    shutil.make_archive("/kaggle/working/results", "zip", RESULTS_ROOT)
    print("\nDONE! كل النتائج محفوظة في /kaggle/working/results.zip")
    try:
        from IPython.display import FileLink, display
        display(FileLink("results.zip"))
    except ImportError:
        pass

def review_results(split: str = "test"):
    tr_dir = Path(RESULTS_ROOT) / split / "transcripts"
    ex_dir = Path(RESULTS_ROOT) / split / "extractions"
    for tr_file in sorted(tr_dir.glob("*.json")):
        tr = json.loads(tr_file.read_text(encoding="utf-8"))
        ex_file = ex_dir / tr_file.name
        ex = json.loads(ex_file.read_text(encoding="utf-8")) if ex_file.exists() else None
        print("=" * 70)
        print(f"CASE ({split}): {tr['case_id']} | segments={len(tr['segments'])}")
        for s in tr["segments"]:
            print(f"  [{s['id']}] ({s['role']}): {s['text']}")
        if ex:
            print("--- EXTRACTION ---")
            print("  Chief Complaint :", ex["chief_complaint"])
            print("  Symptoms        :", ex["symptoms"])
            print("  Denied Symptoms :", ex["denied_symptoms"])
            print("  Medications     :", ex["medications"])
            print("  Past History    :", ex["past_history"])
            print("  Dropped         :", ex["dropped"])

# --- Cell 4 ---
RUN_SPLITS = ['test']
run_pipeline()
review_results('test')

# --- Cell 5 ---
from IPython.display import FileLink
FileLink("results.zip")
