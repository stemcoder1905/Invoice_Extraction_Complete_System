"""CPU-compatible LayoutLMv3 fine-tuning & optional ONNX export on verified splits."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.ml.layoutlmv3 import export_layoutlmv3_onnx, train_layoutlmv3_cpu
from src.utils.dataset_audit import audit_existing_datasets

BASE_DIR = Path(__file__).resolve().parent
RAW_DIR = BASE_DIR / "raw_invoices"
TRAIN_DIR = BASE_DIR / "training_data"


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune LayoutLMv3 on CPU using verified ground truth.")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--export-onnx", action="store_true")
    parser.add_argument("--allow-unverified-audit-override", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()

    audit = audit_existing_datasets(BASE_DIR)
    if not audit.get("ready_for_supervised_training") and not args.allow_unverified_audit_override:
        raise SystemExit(
            "[BLOCKED] No verified ground truth found (label_audit.csv has 0 APPROVED rows and "
            "training_data/verified_ground_truth.jsonl is absent). Refusing to train on unverified/leaked data."
        )

    summary = train_layoutlmv3_cpu(
        train_jsonl=TRAIN_DIR / "train.jsonl",
        val_jsonl=TRAIN_DIR / "val.jsonl",
        labels_json=TRAIN_DIR / "labels.json",
        raw_dir=RAW_DIR,
        epochs=args.epochs,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
    )
    print(json.dumps(summary, indent=2))
    if args.export_onnx:
        onnx_res = export_layoutlmv3_onnx()
        print("ONNX export:", json.dumps(onnx_res, indent=2))


if __name__ == "__main__":
    main()
