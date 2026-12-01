# MICA LLM Service — Evaluation Summary

## Verified Results So Far (Model: `openai/gpt-oss-120b`, `prompt=v3`, `temperature=0.0`)

| Check | Scope | Result | Target |
|---|---|---|---|
| Unit, schema, preprocessing, chunking, report & API tests | Offline suite (`pytest -q`) | `76 passed, 1 skipped` | 100% pass |
| Egyptian Arabic negation & presence suite | 40 synthetic utterances (20 denied, 20 present) | `20/20 (100.0%)` negation \| `40/40 (100.0%)` overall | `>= 90%` |
| Report safety guardrails (`check_report`) | 10 planted-error reports + clean fixture report | `10/10 (100.0%)` caught, `0` false positives | `>= 90%` |
| End-to-end fixture pipeline (`demo001` + `labs` + `xray`) | Live Groq call | `0` dropped items, `0` unsupported claims | `< 2%` hallucination |

## Pending (Awaiting ASR Transcripts in `eval/gold/`)
- Model comparison table on `dev` (10 transcripts): `Pending`
- Final single-run evaluation on `test` (20 transcripts): `Pending`
- Inter-annotator agreement (10 transcripts, 2nd annotator): `Pending`