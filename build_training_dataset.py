"""Dataset audit & verified-only BIO dataset builder (eliminates leakage & unverified data)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.utils.dataset_audit import audit_existing_datasets, build_verified_bio_dataset

BASE_DIR = Path(__file__).resolve().parent
RAW_DIR = BASE_DIR / "raw_invoices"
TRAIN_DIR = BASE_DIR / "training_data"
VERIFIED_GT = TRAIN_DIR / "verified_ground_truth.jsonl"


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit datasets and build verified BIO splits.")
    parser.add_argument("--audit-only", action="store_true", help="Run quality & leakage audit without building splits.")
    parser.add_argument("--verified-gt", default=str(VERIFIED_GT), help="Path to verified_ground_truth.jsonl")
    parser.add_argument("--val-size", type=float, default=0.2, help="Document-level validation fraction")
    args = parser.parse_args()

    audit_report = audit_existing_datasets(BASE_DIR)
    print("\n=== DATASET QUALITY & LEAKAGE AUDIT ===")
    print(json.dumps(audit_report, indent=2, ensure_ascii=False))

    if args.audit_only:
        return

    gt_path = Path(args.verified_gt)
    if not gt_path.is_file():
        print(
            f"\n[BLOCKED] Verified ground truth not found at {gt_path}.\n"
            "Per project policy, unverified outputs/*_result.json and REVIEW rows in label_audit.csv "
            "must NOT be used as training data. Create verified_ground_truth.jsonl with verified=true records first."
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
