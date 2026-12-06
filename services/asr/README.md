# MICA ASR Service

Speech-to-text (`faster-whisper`) + speaker diarization (`pyannote/speaker-diarization-3.1`) + Egyptian Arabic medical dictionary.

## Pre-warming models (recommended before first `/run`)

By default, `faster-whisper` and `pyannote` download weights on the first real `/run` request, which can exceed `ASR_TIMEOUT_S`. Run the pre-warm script once so weights are cached in the `hf_models` volume:

```bash
docker compose --profile gpu run --rm asr python scripts/prewarm.py
```

`GET /health` includes `"models_ready": true|false` to indicate whether the models are loaded in memory.

## Running on CPU (no NVIDIA GPU)

Use the `cpu` profile, which shares the `hf_models` volume (so weights download once) and defaults `ASR_MODEL_SIZE=small` and `ASR_COMPUTE_TYPE=int8`:

1. Set these values in `.env`:

```env
ASR_FAKE=0
ASR_URL=http://asr-cpu:8000
ASR_MODEL_SIZE=small
ASR_TIMEOUT_S=1800
```

(`ASR_TIMEOUT_S=1800` gives enough time for the first-run model download + CPU inference.)

2. Optionally pre-warm the models once, then start the stack with the `cpu` profile:

```bash
docker compose --profile cpu run --rm asr-cpu python scripts/prewarm.py
docker compose --profile cpu up -d
```

You can override the model size with `ASR_MODEL_SIZE=medium` (or `base`, `tiny`, `large-v3`) and `ASR_COMPUTE_TYPE` in `.env`. If `HF_TOKEN` is missing or `pyannote` fails to load, diarization logs a warning and falls back to `SPEAKER_00` without failing the request.
