"""Run the MICA LLM extraction pipeline on ASR Transcript JSON files or noisy demos."""
import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

DEMO_NOISY_TRANSCRIPTS = [
    {
        "schema_version": "1.0",
        "case_id": "asr_noisy_01",
        "language": "ar-EG",
        "segments": [
            {"id": 0, "start": 0.0, "end": 2.1, "speaker": "SPEAKER_00", "role": "doctor",
             "text": "[موسيقى] صباح الخير، إيه اللي تعبك النهارده؟"},
            {"id": 1, "start": 2.2, "end": 5.5, "speaker": "SPEAKER_01", "role": "patient",
             "text": "صباح النو يا دكتور، عندي وجع وجع وجع في صدري من تلات أيام."},
            {"id": 2, "start": 5.6, "end": 7.0, "speaker": "SPEAKER_00", "role": "doctor",
             "text": "في سخونية أو نهجان؟"},
            {"id": 3, "start": 7.1, "end": 10.2, "speaker": "SPEAKER_01", "role": "patient",
             "text": "لا مفيش سخونية بس حاسس بنهجان بسيط لما بطلع السلم."},
            {"id": 4, "start": 10.3, "end": 11.0, "speaker": "SPEAKER_01", "role": "patient",
             "text": "..."},
            {"id": 5, "start": 11.1, "end": 14.0, "speaker": "SPEAKER_00", "role": "doctor",
             "text": "بتاخد أي أدوية للضغط أو السكر؟"},
            {"id": 6, "start": 14.1, "end": 17.5, "speaker": "SPEAKER_01", "role": "patient",
             "text": "المريض: باخد Concor 5 ملجم الصبح، وعندي ضغط من أربع سنين."},
        ],
    },
    {
        "schema_version": "1.0",
        "case_id": "asr_noisy_02",
        "language": "ar-EG",
        "segments": [
            {"id": 0, "start": 0.0, "end": 2.5, "speaker": "SPEAKER_00", "role": "doctor",
             "text": "أهلاً بيك، بتشتكي من إيه؟"},
            {"id": 1, "start": 2.6, "end": 6.4, "speaker": "SPEAKER_01", "role": "patient",
             "text": "بقالي أسبوع عندي مغص وحرقان في المعدة بعد الأكل، وعملت CBC CBC CBC."},
            {"id": 2, "start": 6.5, "end": 8.0, "speaker": "SPEAKER_00", "role": "doctor",
             "text": "في ترجيع أو حساسية من أدوية؟"},
            {"id": 3, "start": 8.1, "end": 11.2, "speaker": "SPEAKER_01", "role": "patient",
             "text": "مفيش ترجيع، بس عندي حساسية من البنسلين."},
        ],
    },
]


def _load_dotenv_if_needed(env_path: Path) -> None:
    if not env_path.is_file():
        return
    for raw in env_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip())


def _post_json(url: str, payload: dict) -> dict:
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        url, data=data, headers={"Content-Type": "application/json"}, method="POST"
    )
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {e.code} from {url}: {body}") from e


def _run_direct(payload: dict) -> dict:
    from mica_schemas import Transcript
    from src.extract import run_extraction
    from src.grounding import LIST_FIELDS
    from src.preprocess import preprocess_transcript

    tr = Transcript.model_validate(payload)
    clean_tr = preprocess_transcript(tr)
    print("  Cleaned segments:")
    for s in clean_tr.segments:
        print(f"    [{s.id}] ({s.role}): {s.text}")
    ex = run_extraction(tr)
    kept = sum(len(getattr(ex, f)) for f in LIST_FIELDS) + (1 if ex.chief_complaint else 0)
    total_before = kept + len(ex.dropped)
    drop_pct = 100 * len(ex.dropped) / total_before if total_before else 0.0
    print(f"  Hallucination drop rate: {drop_pct:.1f}% (dropped={len(ex.dropped)}/{total_before})")
    return ex.model_dump(mode="json")


def _load_inputs(paths: list[str], demo_noisy: bool) -> list[tuple[str, dict]]:
    items: list[tuple[str, dict]] = []
    if demo_noisy:
        for d in DEMO_NOISY_TRANSCRIPTS:
            items.append((d["case_id"], d))
    for p_str in paths:
        p = Path(p_str)
        if p.is_dir():
            for f in sorted(p.glob("*.json")):
                items.append((f.name, json.loads(f.read_text(encoding="utf-8"))))
        elif p.is_file():
            items.append((p.name, json.loads(p.read_text(encoding="utf-8"))))
        else:
            raise FileNotFoundError(f"Path not found: {p}")
    return items


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(description="Test MICA LLM extraction on ASR transcripts.")
    parser.add_argument("inputs", nargs="*", help="Transcript .json file(s) or directory")
    parser.add_argument("--demo-noisy", action="store_true", help="Run built-in noisy ASR demos")
    parser.add_argument("--url", default="http://localhost:8004/run",
                        help="LLM /run endpoint URL (default: http://localhost:8004/run)")
    parser.add_argument("--direct", action="store_true",
                        help="Call src.extract.run_extraction directly instead of HTTP /run")
    parser.add_argument("--out-dir", help="Optional folder to save resulting extraction JSONs")
    args = parser.parse_args()

    if not args.inputs and not args.demo_noisy:
        parser.error("Provide transcript path(s) or pass --demo-noisy")

    if args.direct:
        llm_root = Path(__file__).resolve().parents[1]
        if str(llm_root) not in sys.path:
            sys.path.insert(0, str(llm_root))
        for parent in Path(__file__).resolve().parents:
            if (parent / ".env").is_file():
                _load_dotenv_if_needed(parent / ".env")
                break

    items = _load_inputs(args.inputs, args.demo_noisy)
    out_dir = Path(args.out_dir) if args.out_dir else None
    if out_dir:
        out_dir.mkdir(parents=True, exist_ok=True)

    for label, payload in items:
        print("=" * 60)
        print(f"Case: {label} (segments={len(payload.get('segments', []))})")
        t0 = time.perf_counter()
        result = _run_direct(payload) if args.direct else _post_json(args.url, payload)
        dt = time.perf_counter() - t0
        print(f"  Latency: {dt:.2f}s | Dropped: {len(result.get('dropped', []))}")
        print(json.dumps(result, ensure_ascii=False, indent=2))
        if out_dir:
            case_id = result.get("case_id", Path(label).stem)
            (out_dir / f"{case_id}_extraction.json").write_text(
                json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())