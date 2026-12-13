# MICA LLM Service — Evaluation Summary

## Verified Results So Far (Model: `openai/gpt-oss-120b`, `prompt=v3`, `temperature=0.0`)

| Check | Scope | Result | Target |
|---|---|---|---|
| Unit, schema, preprocessing, chunking, report & API tests | Offline suite (`pytest -q`) | `76 passed, 1 skipped` | 100% pass |
| Egyptian Arabic negation & presence suite | 40 synthetic utterances (20 denied, 20 present) | `20/20 (100.0%)` negation \| `40/40 (100.0%)` overall | `>= 90%` |
| Report safety guardrails (`check_report`) | 10 planted-error reports + clean fixture report | `10/10 (100.0%)` caught, `0` false positives | `>= 90%` |
| End-to-end fixture pipeline (`demo001` + `labs` + `xray`) | Live Groq call | `0` dropped items, `0` unsupported claims | `< 2%` hallucination |

## Model Comparison on `dev` (10 Real Team ASR Transcripts, `temperature=0.0`)

| Model | Precision | Recall | F1 | Dropped / Pre-verify | Notes |
|---|---:|---:|---:|---:|---|
| `openai/gpt-oss-120b` (`v3`, live) | `70.8%` | `56.7%` | `63.0%` | `0/52 (0.00%)` | Zero dropped items; `100%` precision on `denied_symptoms` & `medications` |
| `qwen/qwen3.8-27b` (`v3`, live) | `69.2%` | `71.4%` | `70.3%` | `5/77 (6.49%)` | Higher recall (`100%` on `denied_symptoms` & `allergies`), lower precision |

## Final Single-Run Evaluation on `test` (19 Real Team ASR Transcripts, `openai/gpt-oss-120b`, `prompt=v3`)

| Field | TP | FP | FN | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|
| `chief_complaint` | 15 | 4 | 4 | 78.9% | 78.9% | 78.9% |
| `symptoms` | 53 | 9 | 19 | 85.5% | 73.6% | 79.1% |
| `denied_symptoms` | 4 | 1 | 2 | 80.0% | 66.7% | 72.7% |
| `past_history` | 8 | 0 | 1 | 100.0% | 88.9% | 94.1% |
| `medications` | 5 | 3 | 6 | 62.5% | 45.5% | 52.6% |
| `allergies` | 0 | 0 | 0 | 0.0% | 0.0% | 0.0% |
| **OVERALL (Micro)** | **85** | **17** | **32** | **83.3%** | **72.6%** | **77.6%** |

- **Hallucination rate (dropped / pre-verify):** `2/115 (1.74%)` (meets `< 2%` target on live team ASR transcripts).

## Pending (Optional / Team Step)
- Inter-annotator agreement (`10` transcripts, 2nd annotator via `python -m eval.check_gold --annotator2-dir ...`): `Pending`.
