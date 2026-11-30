import json

from mica_schemas import Transcript

from src.extract import run_extraction
from src.preprocess import clean_segment_text, preprocess_transcript
from tests.test_extract import FakeClient


def test_clean_removes_invisible_and_noise_tags():
    raw = "\u200f[موسيقى]  المريض:  عندي\u200b وجع في صدري  (ضحك)  "
    assert clean_segment_text(raw) == "عندي وجع في صدري"


def test_clean_collapses_whisper_repetition_loop():
    raw = "عملت X-ray X-ray X-ray X-ray إمبارح"
    assert clean_segment_text(raw) == "عملت X-ray إمبارح"


def test_clean_applies_optional_typo_map_as_whole_tokens():
    raw = "باخد كونكول كل يوم"
    assert clean_segment_text(raw, typo_map={"كونكول": "كونكور"}) == "باخد كونكور كل يوم"


def test_preprocess_drops_empty_segments_without_renumbering_ids():
    tr = Transcript.model_validate({
        "case_id": "asr001",
        "segments": [
            {"id": 0, "start": 0.0, "end": 1.0, "speaker": "S0", "role": "doctor",
             "text": "[music]"},
            {"id": 1, "start": 1.0, "end": 3.0, "speaker": "S1", "role": "patient",
             "text": "صباح النو، عندي كحة من يومين."},
            {"id": 2, "start": 3.0, "end": 3.5, "speaker": "S0", "role": "doctor",
             "text": "..."},
        ],
    })
    cleaned = preprocess_transcript(tr)
    assert [s.id for s in cleaned.segments] == [1]
    assert cleaned.segments[0].text == "صباح النو، عندي كحة من يومين."


def test_run_extraction_handles_all_noise_transcript_without_calling_llm():
    tr = Transcript.model_validate({
        "case_id": "empty001",
        "segments": [
            {"id": 0, "start": 0.0, "end": 1.0, "speaker": "S0", "role": "unknown",
             "text": "[صمت] ..."},
        ],
    })
    client = FakeClient()  # would raise IndexError if called
    ex = run_extraction(tr, client=client, model="m")
    assert client.calls == []
    assert ex.chief_complaint is None
    assert "chief_complaint" in ex.not_mentioned


def test_run_extraction_grounds_against_preprocessed_segment():
    tr = Transcript.model_validate({
        "case_id": "asr002",
        "segments": [
            {"id": 0, "start": 0.0, "end": 1.0, "speaker": "S0", "role": "doctor",
             "text": "[موسيقى] صباح النو، إيه اللي تعبك؟"},
            {"id": 1, "start": 1.0, "end": 3.5, "speaker": "S1", "role": "patient",
             "text": "المريض:\u200f عندي وجع وجع وجع في صدري من يومين"},
        ],
    })
    out = {
        "chief_complaint": {
            "value": "وجع في الصدر",
            "evidence": "عندي وجع في صدري من يومين",
            "segment_id": 1,
        },
        "symptoms": [{
            "name": "chest pain",
            "name_ar": "وجع في الصدر",
            "present": True,
            "duration": "يومين",
            "evidence": "عندي وجع في صدري من يومين",
            "segment_id": 1,
        }],
    }
    client = FakeClient(json.dumps(out, ensure_ascii=False))
    ex = run_extraction(tr, client=client, model="m")
    assert ex.dropped == []
    assert ex.chief_complaint is not None
    assert client.calls[0]["messages"][-1]["content"] == (
        "[0] (doctor): صباح النو، إيه اللي تعبك؟\n"
        "[1] (patient): عندي وجع في صدري من يومين"
    )
    
def test_clean_collapses_whisper_loop_before_punctuation():
    raw = "وعملت CBC CBC CBC."
    assert clean_segment_text(raw) == "وعملت CBC."