"""Generate an audited review CSV from raw_invoices/ for human approval before model training."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.ocr.reader import DEFAULT_CACHE_ROOT
from src.utils.review_workflow import generate_review_sheet

BASE_DIR = Path(__file__).resolve().parent


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate audited review sheet from raw_invoices/.")
    parser.add_argument("--raw-dir", default=str(BASE_DIR / "raw_invoices"))
    parser.add_argument("--out-csv", default=str(BASE_DIR / "training_data" / "review_for_approval.csv"))
    parser.add_argument("--out-jsonl", default=str(BASE_DIR / "training_data" / "review_candidates.jsonl"))
    parser.add_argument("--max-files", type=int, default=0, help="Limit PDFs processed (0 = all)")
    parser.add_argument("--fast-only", action="store_true", help="Process cached + digital PDFs only (skip uncached scanned)")
    parser.add_argument("--no-resume", action="store_true", help="Start fresh instead of resuming")
    args = parser.parse_args()

    summary = generate_review_sheet(
        raw_dir=Path(args.raw_dir),
        out_csv=Path(args.out_csv),
        out_jsonl=Path(args.out_jsonl),
        cache_root=DEFAULT_CACHE_ROOT,
        max_files=args.max_files,
        include_uncached_scanned=not args.fast_only,
        resume=not args.no_resume,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
