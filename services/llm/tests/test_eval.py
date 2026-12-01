import json
from pathlib import Path

from mica_schemas import Extraction

from eval.extraction_eval import evaluate_predictions, format_markdown_table, score_case

FX = Path("/app/fixtures/v1") if Path("/app/fixtures/v1").is_dir() else (
    Path(__file__).resolve().parents[3] / "fixtures" / "v1"
)


def _fx_extraction() -> Extraction:
    return Extraction.model_validate_json((FX / "extraction.json").read_text(encoding="utf-8"))


def test_perfect_prediction_scores_100_percent():
    gold = _fx_extraction()
    pred = gold.model_copy(deep=True)
    summary = evaluate_predictions([(pred, gold)])
    assert summary["overall"].precision == 1.0
    assert summary["overall"].recall == 1.0
    assert summary["overall"].f1 == 1.0
    assert summary["hallucination_pct"] == 0.0


def test_duplicate_and_wrong_duration_penalized():
    gold = _fx_extraction()
    pred = gold.model_copy(deep=True)
    # duplicate chest pain -> extra FP, plus wrong duration on cough -> FP+FN
    pred.symptoms.append(pred.symptoms[0].model_copy())
    gold.symptoms[1].duration = "أسبوع"
    scores = score_case(pred, gold)
    assert scores["symptoms"].tp == 1
    assert scores["symptoms"].fp == 2
    assert scores["symptoms"].fn == 1


def test_hallucination_rate_and_markdown_output():
    gold = _fx_extraction()
    pred = gold.model_copy(deep=True)
    pred_data = pred.model_dump()
    pred_data["dropped"] = [{"field": "medications", "quote": "fake", "reason": "evidence_not_in_segment"}]
    pred = Extraction.model_validate(pred_data)
    summary = evaluate_predictions([(pred, gold)])
    # 6 kept items + 1 dropped = 7 -> 1/7 = 14.29%
    assert round(summary["hallucination_pct"], 2) == 14.29
    md = format_markdown_table(summary, model="test-model", prompt_version="v3", split="dev")
    assert "| **OVERALL (Micro)** |" in md and "test-model" in md