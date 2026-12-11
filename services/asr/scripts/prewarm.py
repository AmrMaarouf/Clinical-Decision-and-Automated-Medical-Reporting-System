"""Pre-download and load ASR (faster-whisper) and diarization (pyannote) models."""
from src.pipeline import _backend, _get_asr, _get_diar, models_ready


def main() -> None:
    if _backend() == "gemini":
        print(f"ASR_BACKEND=gemini uses Google AI Studio API; skipping local download (models_ready={models_ready()}).")
        return
    print("Loading faster-whisper model...")
    _get_asr()
    print("Loading pyannote diarization pipeline (if HF_TOKEN is set)...")
    diar = _get_diar()
    if diar is None:
        print("Diarization skipped or failed to load (see warnings above).")
    print(f"Prewarm complete (models_ready={models_ready()}).")


if __name__ == "__main__":
    main()
