"""Tests for the ASR service endpoints (fake mode, mocked real mode, and input validation)."""
import io
import json
from pathlib import Path

from fastapi.testclient import TestClient
from mica_schemas import Transcript

from src.main import _fixtures_dir, app


def _post(client: TestClient, data=b"RIFF0000WAVEfmt ", case_id="c_test_01", filename="sample.wav", ctype="audio/wav"):
    return client.post("/run", data={"case_id": case_id}, files={"file": (filename, data, ctype)})


def test_run_fake_returns_valid_transcript(monkeypatch):
    monkeypatch.setenv("ASR_FAKE", "1")
    r = _post(TestClient(app))
    assert r.status_code == 200
    tr = Transcript.model_validate(r.json())
    assert tr.case_id == "c_test_01"
    assert len(tr.segments) > 0


def test_run_rejects_empty_file(monkeypatch):
    monkeypatch.setenv("ASR_FAKE", "1")
    assert _post(TestClient(app), data=b"").status_code == 400


def test_run_rejects_bad_case_id(monkeypatch):
    monkeypatch.setenv("ASR_FAKE", "1")
    assert _post(TestClient(app), case_id="../bad!").status_code == 422


def test_run_rejects_bad_extension(monkeypatch):
    monkeypatch.setenv("ASR_FAKE", "1")
    assert _post(TestClient(app), filename="malware.exe", ctype="application/octet-stream").status_code == 422


def test_run_requires_file(monkeypatch):
    monkeypatch.setenv("ASR_FAKE", "1")
    assert TestClient(app).post("/run", data={"case_id": "c1"}).status_code == 422


def test_run_real_mode_mocked(monkeypatch):
    monkeypatch.setenv("ASR_FAKE", "0")
    fx = json.loads((_fixtures_dir() / "transcript.json").read_text(encoding="utf-8"))
    fx["case_id"] = "c_mock_02"
    fake_tr = Transcript.model_validate(fx)

    import src.pipeline as pipeline_mod
    monkeypatch.setattr(pipeline_mod, "transcribe_audio_file", lambda path, case_id: fake_tr)

    r = _post(TestClient(app), data=io.BytesIO(b"fakeaudio"), case_id="c_mock_02", filename="sample.mp4", ctype="video/mp4")
    assert r.status_code == 200
    assert Transcript.model_validate(r.json()).case_id == "c_mock_02"


def test_diarization_load_failure_logs_warning_and_returns_none(monkeypatch, caplog):
    import logging
    import sys
    import types
    import src.pipeline as pipeline_mod

    monkeypatch.setenv("HF_TOKEN", "hf_test_token")
    monkeypatch.setattr(pipeline_mod, "_diar_pipe", None)

    fake_pyannote = types.ModuleType("pyannote")
    fake_audio = types.ModuleType("pyannote.audio")

    class FailingPipeline:
        @staticmethod
        def from_pretrained(*args, **kwargs):
            raise RuntimeError("hub unreachable")

    fake_audio.Pipeline = FailingPipeline
    monkeypatch.setitem(sys.modules, "pyannote", fake_pyannote)
    monkeypatch.setitem(sys.modules, "pyannote.audio", fake_audio)

    with caplog.at_level(logging.WARNING, logger="asr"):
        res = pipeline_mod._get_diar()

    assert res is None
    assert "Failed to load pyannote diarization pipeline" in caplog.text


def test_deduplicate_segments_drops_6x_repeat_and_logs_warning(caplog):
    import logging
    import src.pipeline as pipeline_mod

    segs = [
        {"start": 0.0, "end": 2.0, "speaker": "SPEAKER_00", "text": "أهلاً بيك، إيه اللي بتشتكي منه؟"},
        {"start": 2.5, "end": 5.0, "speaker": "SPEAKER_01", "text": "تمام هنعمل أشعة على الركبة ونشوفها بعدين."},
        {"start": 5.1, "end": 7.5, "speaker": "SPEAKER_01", "text": "تمام هنعمل أشعة على الركبة ونشوفها بعدين"},
        {"start": 7.6, "end": 10.0, "speaker": "SPEAKER_01", "text": "تمام، هنعمل أشعة على الركبة ونشوفها بعدين!"},
        {"start": 10.1, "end": 12.5, "speaker": "SPEAKER_01", "text": "تمام هنعمل اشعة على الركبة ونشوفها بعدين."},
        {"start": 12.6, "end": 15.0, "speaker": "SPEAKER_01", "text": "تمام هنعمل أشعة علي الركبة ونشوفها بعدين."},
        {"start": 15.1, "end": 17.5, "speaker": "SPEAKER_01", "text": "تمام هنعمل أشعة على الركبة ونشوفها بعدين؟"},
    ]

    with caplog.at_level(logging.WARNING, logger="asr"):
        kept, dropped = pipeline_mod.deduplicate_segments(segs)

    assert dropped == 5
    assert len(kept) == 2
    assert kept[1]["start"] == 2.5 and kept[1]["end"] == 5.0
    assert "تم حذف مقاطع مكررة ناتجة عن خطأ في التحويل" in caplog.text


def test_deduplicate_segments_keeps_normal_non_repeating_segments(caplog):
    import logging
    import src.pipeline as pipeline_mod

    segs = [
        {"start": 0.0, "end": 2.0, "speaker": "SPEAKER_00", "text": "بتحس بوجع في الركبة إمتى؟"},
        {"start": 2.2, "end": 4.5, "speaker": "SPEAKER_01", "text": "لما بنزل السلم أو أمشي مسافة طويلة."},
        {"start": 4.8, "end": 6.5, "speaker": "SPEAKER_00", "text": "في سخونية أو تورم في المفصل؟"},
        {"start": 6.8, "end": 9.0, "speaker": "SPEAKER_01", "text": "آه في ورم بسيط من تلات أيام."},
    ]

    with caplog.at_level(logging.WARNING, logger="asr"):
        kept, dropped = pipeline_mod.deduplicate_segments(segs)

    assert dropped == 0
    assert kept == segs
    assert "تم حذف مقاطع مكررة" not in caplog.text


def test_segments_to_words_keeps_text_when_word_timestamps_are_missing():
    """A segment without `words` must not lose its sentence (happens on overlapped speech)."""
    import types

    import src.pipeline as pipeline_mod

    seg = types.SimpleNamespace(start=1.0, end=2.5, text="وجع في الرقبة",
                                words=[], no_speech_prob=0.1, avg_logprob=-0.3)
    words = pipeline_mod._segments_to_words([seg])

    assert len(words) == 1
    assert words[0]["text"] == "وجع في الرقبة"
    assert words[0]["start"] == 1.0 and words[0]["end"] == 2.5
    assert words[0]["prob"] is None


def test_segments_to_words_flattens_words_and_keeps_probability():
    import types

    import src.pipeline as pipeline_mod

    word = types.SimpleNamespace(start=0.5, end=0.9, word=" الركبة", probability=0.82)
    seg = types.SimpleNamespace(start=0.0, end=1.0, text="الركبة", words=[word],
                                no_speech_prob=0.2, avg_logprob=-0.4)

    words = pipeline_mod._segments_to_words([seg])

    assert words == [{"start": 0.5, "end": 0.9, "text": " الركبة", "prob": 0.82}]


def test_segments_to_words_drops_whisper_silence_hallucinations(caplog):
    import logging
    import types

    import src.pipeline as pipeline_mod

    halluc = types.SimpleNamespace(start=1.0, end=2.0, text="ترجمة نانسي قنقر",
                                   words=[], no_speech_prob=0.9, avg_logprob=-1.4)
    invented = types.SimpleNamespace(start=2.0, end=3.0, text="لا ما فيش كده",
                                     words=[], no_speech_prob=0.9, avg_logprob=-1.4)

    with caplog.at_level(logging.WARNING, logger="asr"):
        kept = pipeline_mod._segments_to_words([halluc, invented])

    assert kept == []
    assert "تم حذف مقاطع صامتة/هلوسة" in caplog.text


def test_apply_dictionary_fixes_thyroid_terms_and_latin_typos():
    import src.pipeline as pipeline_mod

    out = pipeline_mod._apply_dictionary("عملنا Cyroid Antibody وعندها هايبوثيرويديزم و hypocyroidism و فري تي فور")
    assert "Thyroid Antibody" in out
    assert "hypothyroidism" in out
    assert "hypocyroidism" not in out
    assert "Free T4" in out


def test_safe_text_allows_short_segment_fix_and_blocks_rewrites():
    import src.pipeline as pipeline_mod

    assert pipeline_mod._safe_text("بشكل متفرق", "بشكل ملحوظ") == "بشكل ملحوظ"
    assert pipeline_mod._safe_text("كلام قصير", "جملة مختلفة تماما ومزود عليها كلام كتير") == "كلام قصير"


def test_gemini_backend_transcribe_mocked(monkeypatch, tmp_path):
    import types
    import src.pipeline as pipeline_mod

    class _FakeAudio:
        ndim = 1
        def __len__(self):
            return 160000

    monkeypatch.setenv("ASR_BACKEND", "gemini")
    monkeypatch.setenv("GEMINI_API_KEY", "test-gemini-key")

    wav_file = tmp_path / "visit.wav"
    wav_file.write_bytes(b"RIFF0000WAVEfmt ")

    def fake_preprocess(src, dst):
        Path(dst).write_bytes(b"RIFF0000WAVEfmt ")

    monkeypatch.setattr(pipeline_mod, "_preprocess_audio", fake_preprocess)
    monkeypatch.setattr(pipeline_mod.sf, "read", lambda p, dtype="float32": (_FakeAudio(), 16000))

    gemini_payload = {
        "candidates": [{
            "content": {
                "parts": [{
                    "text": json.dumps({
                        "segments": [
                            {"start": 0.0, "end": 2.5, "speaker": "SPEAKER_00", "role": "Doctor", "text": "بتاخد أي أدوية؟", "confidence": 0.94},
                            {"start": 2.6, "end": 5.2, "speaker": "SPEAKER_01", "role": "patient", "text": "باخد كونكور 5 وعملت سي بي سي", "confidence": 0.91},
                            {"start": 5.3, "end": 6.0, "speaker": "SPEAKER_01", "role": "patient", "text": "ترجمة نانسي قنقر", "confidence": 0.5},
                        ]
                    }, ensure_ascii=False)
                }]
            }
        }]
    }

    monkeypatch.setattr(
        pipeline_mod.httpx,
        "post",
        lambda *args, **kwargs: types.SimpleNamespace(status_code=200, json=lambda: gemini_payload, text=""),
    )

    tr = pipeline_mod.transcribe_audio_file(wav_file, case_id="c_gem_01")
    assert tr.case_id == "c_gem_01"
    assert tr.role_method == "gemini+audio"
    assert len(tr.segments) == 2
    assert tr.segments[0].role == "doctor"
    assert "Concor" in tr.segments[1].text
    assert "CBC" in tr.segments[1].text
    assert pipeline_mod.models_ready() is True


def test_gemini_backend_requires_api_key(monkeypatch, tmp_path):
    import pytest
    import src.pipeline as pipeline_mod

    class _FakeAudio:
        ndim = 1
        def __len__(self):
            return 16000

    monkeypatch.setenv("ASR_BACKEND", "gemini")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    wav_file = tmp_path / "visit.wav"
    wav_file.write_bytes(b"RIFF")
    monkeypatch.setattr(pipeline_mod, "_preprocess_audio", lambda s, d: Path(d).write_bytes(b"RIFF"))
    monkeypatch.setattr(pipeline_mod.sf, "read", lambda p, dtype="float32": (_FakeAudio(), 16000))

    assert pipeline_mod.models_ready() is False
    with pytest.raises(RuntimeError, match="GEMINI_API_KEY"):
        pipeline_mod.transcribe_audio_file(wav_file, case_id="c_gem_err")
