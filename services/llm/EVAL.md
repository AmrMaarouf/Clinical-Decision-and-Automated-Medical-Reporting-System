# MICA LLM Service — Evaluation Summary

## Verified Results So Far — prompt v3 (historical) (Model: `openai/gpt-oss-120b`, `prompt=v3`, `temperature=0.0`)

| Check | Scope | Result | Target |
|---|---|---|---|
| Unit, schema, preprocessing, chunking, report & API tests | Offline suite (`pytest -q`) | `76 passed, 1 skipped` | 100% pass |
| Egyptian Arabic negation & presence suite | 40 synthetic utterances (20 denied, 20 present) | `20/20 (100.0%)` negation \| `40/40 (100.0%)` overall | `>= 90%` |
| Report safety guardrails (`check_report`) | 10 planted-error reports + clean fixture report | `10/10 (100.0%)` caught, `0` false positives | `>= 90%` |
| End-to-end fixture pipeline (`demo001` + `labs` + `xray`) | Live Groq call | `0` dropped items, `0` unsupported claims | `< 2%` hallucination |

## Model Comparison on `dev` — prompt v3 (historical) (10 Real Team ASR Transcripts, `temperature=0.0`)

| Model | Precision | Recall | F1 | Dropped / Pre-verify | Notes |
|---|---:|---:|---:|---:|---|
| `openai/gpt-oss-120b` (`v3`) | `86.1%` | `51.7%` | `64.6%` | `10/51 (19.61%)` | `100%` precision on `chief_complaint`, `past_history`, `medications`; 6 drops on `rec_28` due to wrong `segment_id` |
| `qwen/qwen3.8-27b` (`v3`) | `69.2%` | `71.4%` | `70.3%` | `5/77 (6.49%)` | Higher recall (`100%` on `denied_symptoms` & `allergies`), lower precision |

## Evaluation on `test` — prompt v3 (historical) (19 Real Team ASR Transcripts, `openai/gpt-oss-120b`, `prompt=v3`)

| Field | TP | FP | FN | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|
| `chief_complaint` | 13 | 3 | 6 | 81.2% | 68.4% | 74.3% |
| `symptoms` | 58 | 4 | 14 | 93.5% | 80.6% | 86.6% |
| `denied_symptoms` | 4 | 1 | 2 | 80.0% | 66.7% | 72.7% |
| `past_history` | 8 | 1 | 1 | 88.9% | 88.9% | 88.9% |
| `medications` | 6 | 2 | 5 | 75.0% | 54.5% | 63.2% |
| `allergies` | 0 | 0 | 0 | 0.0% | 0.0% | 0.0% |
| **OVERALL (Micro)** | **89** | **11** | **28** | **89.0%** | **76.1%** | **82.0%** |

- **Hallucination rate (dropped / pre-verify):** `6/118 (5.08%)` (grounding `segment_id` / span mismatches caught cleanly by `verify()`, never ungrounded clinical text reaching the report).

## v4 (pending re-run)
- Re-run `dev` (10 transcripts) and `test` (18 transcripts after removing duplicate `rec_05`) with `PROMPT_VERSION = "v4"` (`Rule 2` segment ID enforcement, `Rule 4` single-segment overlap, `FEWSHOT` #3):
  ```bash
  docker run --rm --env-file .env mica-llm:ci python -m eval.extraction_eval --split dev --delay 1.5
  docker run --rm --env-file .env mica-llm:ci python -m eval.extraction_eval --split test --delay 1.5
  ```
- Inter-annotator agreement (`10` transcripts, 2nd annotator via `python -m eval.check_gold --annotator2-dir ...`): `Pending`.
