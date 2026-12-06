# MICA ASR Service

Speech-to-text (`faster-whisper`) + speaker diarization (`pyannote/speaker-diarization-3.1`) + Egyptian Arabic medical dictionary.

## Pre-warming models (recommended before first `/run`)

By default, `faster-whisper` and `pyannote` download weights on the first real `/run` request, which can exceed `ASR_TIMEOUT_S`. Run the pre-warm script once so weights are cached in the `hf_models` volume:

```bash
docker compose --profile gpu run --rm asr python scripts/prewarm.py
```

`GET /health` includes `"models_ready": true|false` to indicate whether the models are loaded in memory.

## Running on CPU (no NVIDIA GPU)

Use the `cpu` profile, which runs `int8` quantization and defaults `ASR_MODEL_SIZE` to `small` (instead of `large-v3`):

```bash
docker compose --profile cpu up asr-cpu
```

You can override the model size with `ASR_MODEL_SIZE=medium` (or `base`, `tiny`, `large-v3`). If `HF_TOKEN` is missing or `pyannote` fails to load, diarization logs a warning and falls back to `SPEAKER_00` without failing the request.
