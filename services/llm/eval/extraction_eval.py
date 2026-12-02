"""Compute P/R/F1 per field and hallucination rate against a labeled gold set.

Usage inside Docker:
  python -m eval.extraction_eval --split dev
  python -m eval.extraction_eval --split dev --model llama-3.3-70b-versatile --delay 1.0
"""
import argparse
import json
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from mica_schemas import Extraction, Transcript
from rapidfuzz import fuzz

from src.extract import PROMPT_VERSION, run_extraction
from src.grounding import LIST_FIELDS
from src.normalize import ar_normalize

EVAL_FIELDS = (
    "chief_complaint",
    "symptoms",
    "denied_symptoms",
    "past_history",
    "medications",
    "allergies",
)
FUZZY_MATCH = 85


@dataclass
class Counts:
    tp: int = 0
    fp: int = 0
    fn: int = 0

    @property
    def precision(self) -> float:
        return self.tp / (self.tp + self.fp) if (self.tp + self.fp) else 0.0

    @property
    def recall(self) -> float:
        return self.tp / (self.tp + self.fn) if (self.tp + self.fn) else 0.0

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return (2 * p * r / (p + r)) if (p + r) else 0.0


def _text_match(a: Optional[str], b: Optional[str]) -> bool:
    na, nb = ar_normalize(a or ""), ar_normalize(b or "")
    if not na or not nb:
        return False
    return na == nb or fuzz.token_set_ratio(na, nb) >= FUZZY_MATCH


def _opt_detail_match(pred_val: Optional[str], gold_val: Optional[str]) -> bool:
    if not gold_val:
        return True
    if not pred_val:
        return False
    np, ng = ar_normalize(pred_val), ar_normalize(gold_val)
    return ng in np or np in ng or fuzz.token_set_ratio(np, ng) >= FUZZY_MATCH


def _item_matches(field: str, pred, gold) -> bool:
    if field in ("symptoms", "denied_symptoms"):
        name_ok = _text_match(pred.name, gold.name) or (
            gold.name_ar and pred.name_ar and _text_match(pred.name_ar, gold.name_ar)
        )
        if not name_ok:
            return False
        if field == "symptoms":
            return _opt_detail_match(pred.duration, gold.duration)
        return True
    if field == "medications":
        return _text_match(pred.name, gold.name) and _opt_detail_match(pred.dose, gold.dose)
    return _text_match(pred.value, gold.value) and _opt_detail_match(pred.duration, gold.duration)


def _match_list(field: str, preds: list, golds: list) -> Counts:
    used_gold: set[int] = set()
    tp = 0
    for p in preds:
        for idx, g in enumerate(golds):
            if idx not in used_gold and _item_matches(field, p, g):
                used_gold.add(idx)
                tp += 1
                break
    return Counts(tp=tp, fp=len(preds) - tp, fn=len(golds) - tp)


def score_case(pred: Extraction, gold: Extraction) -> dict[str, Counts]:
    scores: dict[str, Counts] = {}
    if gold.chief_complaint is None and pred.chief_complaint is None:
        scores["chief_complaint"] = Counts()
    elif gold.chief_complaint is not None and pred.chief_complaint is not None:
        ok = _text_match(pred.chief_complaint.value, gold.chief_complaint.value)
        scores["chief_complaint"] = Counts(tp=1) if ok else Counts(fp=1, fn=1)
    elif pred.chief_complaint is not None:
        scores["chief_complaint"] = Counts(fp=1)
    else:
        scores["chief_complaint"] = Counts(fn=1)

    for field in EVAL_FIELDS[1:]:
        scores[field] = _match_list(field, getattr(pred, field), getattr(gold, field))
    return scores


def evaluate_predictions(pairs: list[tuple[Extraction, Extraction]]) -> dict:
    totals = {f: Counts() for f in EVAL_FIELDS}
    total_kept = 0
    total_dropped = 0

    for pred, gold in pairs:
        case_scores = score_case(pred, gold)
        for f, c in case_scores.items():
            totals[f].tp += c.tp
            totals[f].fp += c.fp
            totals[f].fn += c.fn
        total_kept += sum(len(getattr(pred, f)) for f in LIST_FIELDS) + (1 if pred.chief_complaint else 0)
        total_dropped += len(pred.dropped)

    overall = Counts(
        tp=sum(c.tp for c in totals.values()),
        fp=sum(c.fp for c in totals.values()),
        fn=sum(c.fn for c in totals.values()),
    )
    total_before = total_kept + total_dropped
    hallucination_pct = (100.0 * total_dropped / total_before) if total_before else 0.0
    return {
        "fields": totals,
        "overall": overall,
        "kept": total_kept,
        "dropped": total_dropped,
        "hallucination_pct": hallucination_pct,
    }


def format_markdown_table(summary: dict, model: str, prompt_version: str, split: str) -> str:
    lines = [
        f"### Extraction Eval (`split={split}`, `model={model}`, `prompt={prompt_version}`)",
        "",
        "| Field | TP | FP | FN | Precision | Recall | F1 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for f in EVAL_FIELDS:
        c = summary["fields"][f]
        lines.append(
            f"| {f} | {c.tp} | {c.fp} | {c.fn} | {c.precision:.1%} | {c.recall:.1%} | {c.f1:.1%} |"
        )
    ov = summary["overall"]
    lines.append(
        f"| **OVERALL (Micro)** | **{ov.tp}** | **{ov.fp}** | **{ov.fn}** | "
        f"**{ov.precision:.1%}** | **{ov.recall:.1%}** | **{ov.f1:.1%}** |"
    )
    lines.append("")
    lines.append(
        f"- **Hallucination rate (dropped / pre-verify):** "
        f"{summary['dropped']}/{summary['kept'] + summary['dropped']} "
        f"({summary['hallucination_pct']:.2f}%)"
    )
    return "\n".join(lines)


def _load_split_cases(eval_dir: Path, split: str) -> list[tuple[Transcript, Extraction]]:
    gold_dir = eval_dir / "gold"
    splits_path = eval_dir / "splits.json"
    if not splits_path.is_file():
        raise FileNotFoundError(f"Missing {splits_path}")
    splits = json.loads(splits_path.read_text(encoding="utf-8"))
    if split == "all":
        case_ids = list(splits.get("dev", [])) + list(splits.get("test", []))
    else:
        case_ids = list(splits.get(split, []))
    if not case_ids:
        raise ValueError(f"No case IDs found for split='{split}' in {splits_path}")

    cases: list[tuple[Transcript, Extraction]] = []
    for cid in case_ids:
        tr_path = gold_dir / f"{cid}.transcript.json"
        g_path = gold_dir / f"{cid}.gold.json"
        if not tr_path.is_file():
            tr_path = gold_dir / cid / "transcript.json"
            g_path = gold_dir / cid / "gold.json"
        tr = Transcript.model_validate_json(tr_path.read_text(encoding="utf-8"))
        gold = Extraction.model_validate_json(g_path.read_text(encoding="utf-8"))
        cases.append((tr, gold))
    return cases


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    eval_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Evaluate MICA LLM extraction against gold set.")
    parser.add_argument("--split", choices=["dev", "test", "all"], default="dev")
    parser.add_argument("--eval-dir", type=Path, default=eval_dir)
    parser.add_argument("--model", default=None, help="Override LLM_MODEL env var")
    parser.add_argument("--delay", type=float, default=0.0, help="Seconds to sleep between cases")
    parser.add_argument("--out-md", type=Path, help="Optional path to save Markdown report")
    args = parser.parse_args()

    model = args.model or os.environ.get("LLM_MODEL", "unknown")
    cases = _load_split_cases(args.eval_dir, args.split)
    pairs: list[tuple[Extraction, Extraction]] = []

    for i, (tr, gold) in enumerate(cases):
        if i > 0 and args.delay > 0:
            time.sleep(args.delay)
        for attempt in range(5):
            try:
                pred = run_extraction(tr, model=model)
                break
            except Exception as exc:
                if "429" in str(exc) and attempt < 4:
                    time.sleep(20)
                    continue
                raise
        pairs.append((pred, gold))

    summary = evaluate_predictions(pairs)
    md = format_markdown_table(summary, model=model, prompt_version=PROMPT_VERSION, split=args.split)
    print(md)
    if args.out_md:
        args.out_md.write_text(md + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())