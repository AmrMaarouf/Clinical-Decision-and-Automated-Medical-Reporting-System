# MICA LLM Service — Models & Configuration

## Frozen Settings
- **Extraction prompt version:** `v4` (`services/llm/src/extract.py`; `v3` is historical)
- **Report prompt version:** `report-v1` (`services/llm/src/report/narrative.py`)
- **Decoding:** `temperature = 0.0`, `response_format = {"type": "json_object"}`, `MAX_RETRIES = 2`
- **Chunking:** `max_segments = 40`, `max_chars = 6000`, `overlap = 4` (`services/llm/src/chunking.py`)
- **Grounding:** `ar_normalize` + exact substring OR `rapidfuzz.fuzz.partial_ratio >= 90` for quotes `>= 8` chars (`services/llm/src/grounding.py`)

## Models Tested / Configured
| Role | Provider | Model ID | Notes |
|---|---|---|---|
| Cloud dev / eval (synthetic data only) | Groq OpenAI-compatible API | `openai/gpt-oss-120b` | Configured in `.env` via `LLM_BASE_URL` |
| Local privacy-preserving option | Ollama (Docker `local-llm` profile) | Set via `LLM_MODEL` | Switchable via env vars with no code changes |

## Reproducibility
- Unit & contract suite (offline, mocked LLM):
  ```bash
  DOCKER_BUILDKIT=0 docker build -f services/llm/Dockerfile -t mica-llm:ci .
  docker run --rm mica-llm:ci python -m pytest -q
  ```
- Negation suite (live LLM):
  ```bash
  docker run --rm --env-file .env -e RUN_LLM_TESTS=1 mica-llm:ci python -m pytest tests/test_negation.py -s
  ```
- Gold extraction eval (once transcripts are placed in `services/llm/eval/gold/`):
  ```bash
  docker run --rm --env-file .env mica-llm:ci python -m eval.extraction_eval --split dev --delay 1.5
  docker run --rm --env-file .env mica-llm:ci python -m eval.extraction_eval --split test --delay 1.5
  ```

## v4 (pending re-run)
Prompt `v4` (`Rule 2`, `Rule 4`, `FEWSHOT` #3) has not been re-evaluated yet. Reproduce with:
```bash
docker run --rm --env-file .env mica-llm:ci python -m eval.extraction_eval --split dev --delay 1.5
docker run --rm --env-file .env mica-llm:ci python -m eval.extraction_eval --split test --delay 1.5
```

