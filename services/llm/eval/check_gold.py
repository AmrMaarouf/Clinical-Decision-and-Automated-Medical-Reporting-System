"""Validate gold Transcript/Extraction pairs, split integrity, and optional IAA."""
import argparse
import json
import sys
from pathlib import Path

from mica_schemas import Extraction, Transcript

from eval.extraction_eval import evaluate_predictions
from src.grounding import verify


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    eval_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Validate gold set and optional second annotator.")
    parser.add_argument("--eval-dir", type=Path, default=eval_dir)
    parser.add_argument("--annotator2-dir", type=Path, help="Optional folder with 2nd annotator *.gold.json")
    args = parser.parse_args()

    splits = json.loads((args.eval_dir / "splits.json").read_text(encoding="utf-8"))
    dev, test = splits.get("dev", []), splits.get("test", [])
    overlap = set(dev) & set(test)
    if overlap:
        raise ValueError(f"Overlap between dev and test splits: {overlap}")

    gold_dir = args.eval_dir / "gold"
    with_neg = with_eng = no_meds = 0
    ann1_by_id: dict[str, Extraction] = {}

    for cid in dev + test:
        tr = Transcript.model_validate_json((gold_dir / f"{cid}.transcript.json").read_text(encoding="utf-8"))
        ex = Extraction.model_validate_json((gold_dir / f"{cid}.gold.json").read_text(encoding="utf-8"))
        checked = verify(ex, tr)
        if checked.dropped:
            raise ValueError(f"{cid}: gold evidence failed grounding: {checked.dropped}")
        if ex.denied_symptoms:
            with_neg += 1
        if any(s.text.isascii() is False and any("a" <= c.lower() <= "z" for c in s.text) for s in tr.segments):
            with_eng += 1
        if not ex.medications:
            no_meds += 1
        ann1_by_id[cid] = ex

    print(f"Validated {len(dev)} dev + {len(test)} test = {len(dev)+len(test)} cases OK.")
    print(f"Coverage -> with_negation={with_neg}, with_english={with_eng}, no_medications={no_meds}")

    if args.annotator2_dir:
        pairs = []
        for f in sorted(args.annotator2_dir.glob("*.gold.json")):
            cid = f.name.replace(".gold.json", "")
            if cid in ann1_by_id:
                ex2 = Extraction.model_validate_json(f.read_text(encoding="utf-8"))
                pairs.append((ex2, ann1_by_id[cid]))
        summary = evaluate_predictions(pairs)
        print(f"Inter-annotator F1 across {len(pairs)} cases: {summary['overall'].f1:.1%}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())