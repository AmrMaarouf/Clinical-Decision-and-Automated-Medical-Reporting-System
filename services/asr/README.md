# MICA ASR Service

Speech-to-text (`faster-whisper`) + speaker diarization (`pyannote/speaker-diarization-3.1`) + Egyptian Arabic medical dictionary.

## Pre-warming models (recommended before first `/run`)

By default, `faster-whisper` and `pyannote` download weights on the first real `/run` request, which can exceed `ASR_TIMEOUT_S`. Run the pre-warm script once so weights are cached in the `hf_models` volume:

```bash
docker compose --profile gpu run --rm asr python scripts/prewarm.py
```

`GET /health` includes `"models_ready": true|false` to indicate whether the models are loaded in memory, plus the settings the process is actually running (`model`, `device`, `compute_type`, `language`, `beam_size`, `noise_filter`). When the service is behind a tunnel, `curl https://<tunnel>/health` is the fastest way to prove that the tunnel really serves `large-v3` on CUDA and not a stale/CPU copy.

## Accuracy: Egyptian dialect

`large-v3` is the strongest Whisper for Arabic, but Egyptian dialect is still out-of-domain, so the decode settings matter as much as the weights. Defaults in `src/pipeline.py`:

| Setting | Default | Why |
| --- | --- | --- |
| `ASR_NOISE` | `off` (highpass + loudnorm) | `afftdn` spectral denoising deletes the low-energy consonants that distinguish ظ/ط، ك/ق، so words become other words. Turn it on only for very hissy recordings. |
| `ASR_VAD_MIN_SILENCE_MS` / `SPEECH_PAD_MS` | `1000` / `400` | the old `500`/`200` made Silero cut inside words and between words, which shows up as missing words in the transcript. |
| `ASR_TEMPERATURES` | `0.0,0.2` | every extra temperature is a random sample: on noisy Arabic it invents words. |
| `ASR_COMPRESSION_RATIO` | `2.4` | Whisper's own default; `2.0` triggered constant fallbacks to sampling. |
| `ASR_CONDITION_ON_PREV` | `0` | `1` gives the decoder the previous sentence (better dialect continuity) at the cost of occasional repetition loops; the segment deduper catches most of them. |
| `ASR_INITIAL_PROMPT` | built-in Egyptian consultation snippet + glossary | Arabic-only domains need dialect in the prompt; the default prompt mentions the tests/drugs the model must spell in English. |
| `ASR_HOTWORDS` | empty | comma/space separated drug and test names for `faster-whisper>=1.1`; falls back gracefully on older versions. |

Segments Whisper itself marks as `no_speech_prob > 0.6` with `avg_logprob < -1.0`, and the known Arabic silence hallucinations ("ترجمة نانسي قنقر"…), are dropped instead of being passed to the medical dictionary / LLM. If `word_timestamps` fails on overlapped speech, the segment text is kept instead of being thrown away.

Recording quality dominates everything above: a close microphone (or a phone held near the speaker) without room echo is worth more than any parameter here.

## Running with Google AI Studio (free Gemini API, no GPU needed)

To use Google AI Studio's free Gemini API instead of local Whisper + Pyannote (useful on CPU machines or to improve Egyptian dialect + English medical term accuracy without fine-tuning), set in `.env` (synthetic / de-identified audio only):

```env
ASR_FAKE=0
ASR_BACKEND=gemini
GEMINI_API_KEY=<your-google-ai-studio-key>
GEMINI_ASR_MODEL=gemini-3.5-flash-lite
```

All outputs still pass through the Egyptian medical dictionary (`MEDICAL_DICT` + `DRUG_DICT`), segment deduplication, and `mica_schemas.Transcript` validation. `python scripts/prewarm.py` skips downloading local weights when `ASR_BACKEND=gemini`.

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
