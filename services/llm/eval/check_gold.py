"""Validate gold Transcript/Extraction pairs, split integrity, and optional IAA."""
import argparse
import json
import re
import sys
from pathlib import Path

from mica_schemas import Extraction, Transcript
from rapidfuzz import fuzz

from eval.extraction_eval import evaluate_predictions
from src.grounding import verify
from src.normalize import ar_normalize


def check_medication_doses(case_id: str, ex: Extraction) -> None:
    """Ensure every non-null medication dose has its digits grounded in that item's evidence."""
    for med in ex.medications:
        if med.dose is None:
            continue
        dose_digits = re.findall(r"\d+", ar_normalize(med.dose))
        if not dose_digits:
            continue
        norm_ev = ar_normalize(med.evidence)
        if any(d not in norm_ev for d in dose_digits):
            raise ValueError(
                f"{case_id}: medication {med.name!r} has dose {med.dose!r} "
                f"whose digits do not appear in evidence {med.evidence!r}"
            )


def find_dev_test_leaks(
    dev_ids: list[str], test_ids: list[str], transcripts: dict[str, Transcript]
) -> list[tuple[str, str, str]]:
    """Return (dev_id, test_id, reason) pairs where duration (<0.5s) or text (>=90%) suggests leakage."""
    norm_texts = {
        cid: ar_normalize(" ".join(s.text for s in tr.segments))
        for cid, tr in transcripts.items()
    }
    leaks: list[tuple[str, str, str]] = []
    for d_id in dev_ids:
        tr_d = transcripts[d_id]
        for t_id in test_ids:
            tr_t = transcripts[t_id]
            if (
                tr_d.duration_s is not None
                and tr_t.duration_s is not None
                and abs(tr_d.duration_s - tr_t.duration_s) < 0.5
            ):
                leaks.append(
                    (d_id, t_id, f"duration diff < 0.5s ({tr_d.duration_s}s vs {tr_t.duration_s}s)")
                )
                continue
            sim = fuzz.ratio(norm_texts[d_id], norm_texts[t_id])
            if sim >= 90.0:
                leaks.append((d_id, t_id, f"text similarity {sim:.1f}% >= 90%"))
    return leaks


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
    transcripts_by_id: dict[str, Transcript] = {}

    for cid in dev + test:
        tr = Transcript.model_validate_json((gold_dir / f"{cid}.transcript.json").read_text(encoding="utf-8"))
        ex = Extraction.model_validate_json((gold_dir / f"{cid}.gold.json").read_text(encoding="utf-8"))
        checked = verify(ex, tr)
        if checked.dropped:
            raise ValueError(f"{cid}: gold evidence failed grounding: {checked.dropped}")
        check_medication_doses(cid, ex)
        if ex.denied_symptoms:
            with_neg += 1
        if any(s.text.isascii() is False and any("a" <= c.lower() <= "z" for c in s.text) for s in tr.segments):
            with_eng += 1
        if not ex.medications:
            no_meds += 1
        ann1_by_id[cid] = ex
        transcripts_by_id[cid] = tr

    leaks = find_dev_test_leaks(dev, test, transcripts_by_id)
    for d_id, t_id, reason in leaks:
        print(f"WARNING dev/test leak: dev={d_id} vs test={t_id} ({reason})")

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