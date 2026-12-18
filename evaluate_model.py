"""Verified ground-truth evaluation across fields, line items, CPU time, and memory."""

from __future__ import annotations

import argparse
import csv
import json
import re
import time
import tracemalloc
from collections import defaultdict
from pathlib import Path
from typing import Any

from src.pipeline.hybrid_pipeline import HybridInvoicePipeline
from src.utils.text_utils import parse_locale_number
from src.validation.schema import parse_date_string

BASE_DIR = Path(__file__).resolve().parent
RAW_DIR = BASE_DIR / "raw_invoices"
REPORTS_DIR = BASE_DIR / "reports"
DEFAULT_VERIFIED_GT = BASE_DIR / "training_data" / "verified_ground_truth.jsonl"

EVAL_FIELDS = [
    "invoice_number", "invoice_date", "due_date", "po_number", "reference_number",
    "currency", "invoice_value", "subtotal", "tax_amount", "discount", "freight_charges",
    "incoterms", "consignor_name", "consignor_address", "consignee_name", "consignee_address",
    "country_of_origin", "gross_weight", "net_weight", "packages_count",
    "tracking_id", "container_number", "hs_code", "cbm", "eccn",
]

NUMERIC_EVAL_FIELDS = {
    "invoice_value", "subtotal", "tax_amount", "discount", "freight_charges",
    "gross_weight", "net_weight", "packages_count", "cbm",
}


def _norm_val(field: str, val: Any) -> str:
    if val in (None, "", []):
        return ""
    if field in NUMERIC_EVAL_FIELDS:
        num = parse_locale_number(val)
        return f"{num:.2f}" if num is not None else ""
    if field in {"invoice_date", "due_date"}:
        iso = parse_date_string(val)
        return iso or re.sub(r"[^a-z0-9]", "", str(val).lower())
    if isinstance(val, list):
        return ",".join(sorted(re.sub(r"[^a-z0-9]", "", str(x).lower()) for x in val))
    return re.sub(r"[^a-z0-9]", "", str(val).lower())


def evaluate_against_verified_gt(
    gt_jsonl: Path,
    pipeline: HybridInvoicePipeline,
    label: str = "HybridPipeline",
) -> dict[str, Any]:
    """Evaluate a pipeline strictly on verified=true ground-truth records."""
    if not gt_jsonl.is_file():
        raise FileNotFoundError(f"Verified ground-truth file not found: {gt_jsonl}")

    records = [
        json.loads(line) for line in gt_jsonl.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    verified = [r for r in records if r.get("verified") is True]
    if not verified:
        raise ValueError(f"No verified=true records present in {gt_jsonl}")

    stats = defaultdict(lambda: {"tp": 0, "fp": 0, "fn": 0, "exact": 0, "gt_cnt": 0, "invalid": 0})
    li_tp = li_fp = li_fn = 0
    invoice_exact = 0
    latencies: list[float] = []

    tracemalloc.start()
    for rec in verified:
        pdf_rel = rec["pdf_file"]
        pdf_path = Path(pdf_rel) if Path(pdf_rel).is_absolute() else (RAW_DIR / pdf_rel)
        gt = rec.get("ground_truth", {})

        t0 = time.perf_counter()
        res = pipeline.process_file(pdf_path)
        latencies.append((time.perf_counter() - t0) * 1000)

        pred_inv = res["invoices"][0] if res.get("invoices") else {"data": {}, "validation": {"issues": []}}
        pred = pred_inv.get("data", {})
        all_req_match = True

        for f in EVAL_FIELDS:
            gt_n = _norm_val(f, gt.get(f))
            pr_n = _norm_val(f, pred.get(f))
            if gt_n:
                stats[f]["gt_cnt"] += 1
                if pr_n == gt_n:
                    stats[f]["tp"] += 1
                    stats[f]["exact"] += 1
                elif pr_n:
                    stats[f]["fp"] += 1
                    stats[f]["fn"] += 1
                    stats[f]["invalid"] += 1
                    if f in {"invoice_number", "invoice_date", "invoice_value", "currency"}:
                        all_req_match = False
                else:
                    stats[f]["fn"] += 1
                    if f in {"invoice_number", "invoice_date", "invoice_value", "currency"}:
                        all_req_match = False
            elif pr_n:
                stats[f]["fp"] += 1

        if all_req_match:
            invoice_exact += 1

        gt_items = gt.get("line_items") or []
        pr_items = pred.get("line_items") or []
        gt_amts = [_norm_val("invoice_value", x.get("amount")) for x in gt_items if x.get("amount") is not None]
        pr_amts = [_norm_val("invoice_value", x.get("amount")) for x in pr_items if x.get("amount") is not None]
        matched_here = 0
        rem_gt = list(gt_amts)
        for a in pr_amts:
            if a in rem_gt:
                rem_gt.remove(a)
                matched_here += 1
        li_tp += matched_here
        li_fp += max(0, len(pr_amts) - matched_here)
        li_fn += len(rem_gt)

    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    field_rows = []
    for f in EVAL_FIELDS:
        s = stats[f]
        tp, fp, fn, gt_cnt = s["tp"], s["fp"], s["fn"], s["gt_cnt"]
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec_score = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = (2 * prec * rec_score / (prec + rec_score)) if (prec + rec_score) else 0.0
        field_rows.append({
            "model": label,
            "field": f,
            "gt_count": gt_cnt,
            "precision": round(prec, 4),
            "recall": round(rec_score, 4),
            "f1": round(f1, 4),
            "exact_match_rate": round(s["exact"] / gt_cnt, 4) if gt_cnt else 0.0,
            "missing_rate": round(fn / gt_cnt, 4) if gt_cnt else 0.0,
            "false_positive_rate": round(fp / max(1, len(verified)), 4),
            "invalid_rate": round(s["invalid"] / max(1, tp + fp), 4),
        })

    li_prec = li_tp / (li_tp + li_fp) if (li_tp + li_fp) else 0.0
    li_rec = li_tp / (li_tp + li_fn) if (li_tp + li_fn) else 0.0

    summary = {
        "model": label,
        "verified_invoices": len(verified),
        "invoice_level_required_accuracy": round(invoice_exact / max(1, len(verified)), 4),
        "line_item_precision": round(li_prec, 4),
        "line_item_recall": round(li_rec, 4),
        "mean_latency_ms": round(sum(latencies) / max(1, len(latencies)), 2),
        "peak_memory_mb": round(peak_bytes / (1024 * 1024), 2),
        "per_field": field_rows,
    }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate extraction pipelines on verified ground truth.")
    parser.add_argument("--gt", default=str(DEFAULT_VERIFIED_GT), help="Verified ground-truth JSONL")
    args = parser.parse_args()

    gt_path = Path(args.gt)
    if not gt_path.is_file():
        print(
            f"[INFO] Verified ground truth not found at {gt_path}.\n"
            "Refusing to run fake evaluation against unverified outputs/*_result.json."
        )
        return

    REPORTS_DIR.mkdir(exist_ok=True)
    configs = [
        ("HybridPipeline", HybridInvoicePipeline(use_layoutlmv3=True, use_lightgbm=True)),
        ("LightGBM+Spatial", HybridInvoicePipeline(use_layoutlmv3=False, use_lightgbm=True)),
        ("Spatial+RegexOnly", HybridInvoicePipeline(use_layoutlmv3=False, use_lightgbm=False)),
    ]

    all_summaries = []
    all_field_rows = []
    comp_rows = []
    for name, pipe in configs:
        rep = evaluate_against_verified_gt(gt_path, pipe, label=name)
        all_summaries.append(rep)
        all_field_rows.extend(rep["per_field"])
        comp_rows.append({k: v for k, v in rep.items() if k != "per_field"})

    (REPORTS_DIR / "evaluation_report.json").write_text(
        json.dumps(all_summaries, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    if all_field_rows:
        with (REPORTS_DIR / "evaluation_report.csv").open("w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=list(all_field_rows[0].keys()))
            writer.writeheader()
            writer.writerows(all_field_rows)
    if comp_rows:
        with (REPORTS_DIR / "model_comparison.csv").open("w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=list(comp_rows[0].keys()))
            writer.writeheader()
            writer.writerows(comp_rows)
    print(json.dumps(comp_rows, indent=2))


if __name__ == "__main__":
    main()
