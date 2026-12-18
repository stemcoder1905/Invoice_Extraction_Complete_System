"""Traditional ML training and model comparison (LightGBM, XGBoost, RF, LogReg, CRF)."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from src.ml.traditional import train_and_compare_traditional_models
from src.utils.dataset_audit import audit_existing_datasets

BASE_DIR = Path(__file__).resolve().parent
TRAIN_DIR = BASE_DIR / "training_data"
REPORTS_DIR = BASE_DIR / "reports"


def main() -> None:
    audit = audit_existing_datasets(BASE_DIR)
    if not audit.get("ready_for_supervised_training"):
        raise SystemExit(
            "[BLOCKED] No verified ground truth found (label_audit.csv has 0 APPROVED rows and "
            "training_data/verified_ground_truth.jsonl is absent). Refusing to train on unverified/leaked data."
        )

    results = train_and_compare_traditional_models(
        train_jsonl=TRAIN_DIR / "train.jsonl",
        val_jsonl=TRAIN_DIR / "val.jsonl",
        labels_json=TRAIN_DIR / "labels.json",
        save_best_lightgbm=True,
    )
    REPORTS_DIR.mkdir(exist_ok=True)
    comp_csv = REPORTS_DIR / "model_comparison.csv"
    if results:
        keys = list(dict.fromkeys(k for r in results for k in r.keys()))
        with comp_csv.open("w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=keys)
            writer.writeheader()
            writer.writerows(results)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
