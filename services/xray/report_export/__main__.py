"""python -m report_export report.json --out out_dir [--fmt pdf|docx|both]"""
import argparse
import json
import sys

from .export import ExportError, export_report


def main() -> int:
    ap = argparse.ArgumentParser(description="report.json -> Arabic RTL DOCX/PDF")
    ap.add_argument("report_json")
    ap.add_argument("--out", default="out")
    ap.add_argument("--fmt", default="both", choices=["pdf", "docx", "both"])
    a = ap.parse_args()
    try:
        with open(a.report_json, encoding="utf-8") as f:
            res = export_report(json.load(f), a.out, a.fmt)
    except ExportError as e:
        print("ERROR:", e, file=sys.stderr)
        return 1
    for k, v in res.items():
        print(k, "->", v)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
