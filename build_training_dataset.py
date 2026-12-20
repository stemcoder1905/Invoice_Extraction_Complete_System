"""Dataset audit, review approval importer & verified-only BIO dataset builder."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.utils.dataset_audit import audit_existing_datasets, build_verified_bio_dataset
from src.utils.review_workflow import import_approved_review_csv

BASE_DIR = Path(__file__).resolve().parent
RAW_DIR = BASE_DIR / "raw_invoices"
TRAIN_DIR = BASE_DIR / "training_data"
VERIFIED_GT = TRAIN_DIR / "verified_ground_truth.jsonl"


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit datasets, import approved review CSV, and build verified BIO splits.")
    parser.add_argument("--audit-only", action="store_true", help="Run quality & leakage audit without building splits.")
    parser.add_argument("--approve-csv", default="", help="Path to reviewed CSV (rows with approval_status=APPROVED) to import.")
    parser.add_argument("--candidates-jsonl", default=str(TRAIN_DIR / "review_candidates.jsonl"))
    parser.add_argument("--verified-gt", default=str(VERIFIED_GT), help="Path to verified_ground_truth.jsonl")
    parser.add_argument("--val-size", type=float, default=0.2, help="Document-level validation fraction")
    args = parser.parse_args()

    if args.approve_csv:
        res = import_approved_review_csv(
            review_csv=Path(args.approve_csv),
            candidates_jsonl=Path(args.candidates_jsonl),
            verified_gt_jsonl=Path(args.verified_gt),
            raw_dir=RAW_DIR,
            train_dir=TRAIN_DIR,
            val_size=args.val_size,
        )
        print("\n=== APPROVED GROUND TRUTH IMPORT SUMMARY ===")
        print(json.dumps(res, indent=2))
        return

    audit_report = audit_existing_datasets(BASE_DIR)
    print("\n=== DATASET QUALITY & LEAKAGE AUDIT ===")
    print(json.dumps(audit_report, indent=2, ensure_ascii=False))

    if args.audit_only:
        return

    gt_path = Path(args.verified_gt)
    if not gt_path.is_file():
        print(
            f"\n[BLOCKED] Verified ground truth not found at {gt_path}.\n"
            "1. Run: python prepare_review_sheet.py\n"
            "2. Open training_data/review_for_approval.csv, verify/edit fields, and set approval_status = APPROVED.\n"
            "3. Run: python build_training_dataset.py --approve-csv training_data/review_for_approval.csv"
        )
        return

    summary = build_verified_bio_dataset(
        verified_gt_jsonl=gt_path,
        raw_dir=RAW_DIR,
        out_dir=TRAIN_DIR,
        val_size=args.val_size,
    )
    print("\n=== VERIFIED DATASET BUILD SUMMARY ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
