import json

from mica_schemas import Transcript

import src.extract as extract_mod
from src.chunking import chunk_transcript, merge_extractions
from tests.test_extract import FakeClient


def _make_long_transcript(n: int) -> Transcript:
    texts = [
        "عندي وجع في صدري من يومين.",
        "مفيش سخونية بس عندي كحة.",
        "عندي ضغط من سنتين.",
        "باخد كونكور الصبح.",
    ]
    return Transcript.model_validate({
        "case_id": "long001",
        "segments": [
            {"id": i, "start": float(i), "end": float(i) + 0.5,
             "speaker": "S1", "role": "patient", "text": texts[i % len(texts)]}
            for i in range(n)
        ],
    })


def test_short_transcript_stays_single_chunk():
    tr = _make_long_transcript(4)
    chunks = chunk_transcript(tr, max_segments=40, max_chars=6000)
    assert len(chunks) == 1


def test_long_transcript_chunks_with_overlap_and_preserves_ids():
    tr = _make_long_transcript(6)
    chunks = chunk_transcript(tr, max_segments=4, max_chars=6000, overlap=2)
    assert [[s.id for s in c.segments] for c in chunks] == [
        [0, 1, 2, 3],
        [2, 3, 4, 5],
    ]


def test_run_extraction_chunks_merges_and_deduplicates(monkeypatch):
    tr = _make_long_transcript(6)
    monkeypatch.setattr(
        extract_mod,
        "chunk_transcript",
        lambda t: chunk_transcript(t, max_segments=4, max_chars=6000, overlap=2),
    )
    chunk1_out = {
        "chief_complaint": {"value": "وجع في الصدر", "evidence": "عندي وجع في صدري من يومين", "segment_id": 0},
        "symptoms": [{"name": "chest pain", "evidence": "عندي وجع في صدري من يومين", "segment_id": 0}],
        "past_history": [{"value": "hypertension", "evidence": "عندي ضغط من سنتين", "segment_id": 2}],
    }
    chunk2_out = {
        # segment 2 repeated because of overlap -> should be deduplicated
        "past_history": [{"value": "hypertension", "evidence": "عندي ضغط من سنتين", "segment_id": 2}],
        "medications": [
            {"name": "كونكور", "evidence": "باخد كونكور الصبح", "segment_id": 3},
            {"name": "fake", "evidence": "دوا مخترع", "segment_id": 5},
        ],
    }
    client = FakeClient(json.dumps(chunk1_out, ensure_ascii=False),
                        json.dumps(chunk2_out, ensure_ascii=False))
    ex = extract_mod.run_extraction(tr, client=client, model="m")

    assert len(client.calls) == 2
    assert ex.chief_complaint is not None
    assert len(ex.past_history) == 1
    assert [m.name for m in ex.medications] == ["كونكور"]
    assert len(ex.dropped) == 1 and ex.dropped[0].field == "medications"
    assert set(ex.not_mentioned) == {"denied_symptoms", "allergies", "family_history", "social_history"}


def test_merge_extractions_handles_empty_partials():
    ex = merge_extractions([], case_id="empty")
    assert ex.chief_complaint is None
    assert "chief_complaint" in ex.not_mentioned and "medications" in ex.not_mentioned