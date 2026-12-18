"""CPU latency, memory, schema pass-rate, and alias-audit batch benchmark."""

from __future__ import annotations

import argparse
import json
import statistics
import tracemalloc
from collections import Counter
from pathlib import Path

from src.extraction.field_aliases import write_alias_audit_csv
from src.pipeline.hybrid_pipeline import HybridInvoicePipeline

BASE_DIR = Path(__file__).resolve().parent
RAW_DIR = BASE_DIR / "raw_invoices"
OUTPUT_DIR = BASE_DIR / "outputs"
REPORTS_DIR = BASE_DIR / "reports"


def run_batch_benchmark(input_dir: Path = RAW_DIR, max_files: int = 0) -> dict:
    OUTPUT_DIR.mkdir(exist_ok=True)
    REPORTS_DIR.mkdir(exist_ok=True)

    pdf_files = sorted({p.resolve() for p in input_dir.rglob("*") if p.is_file() and p.suffix.lower() == ".pdf"})
    if max_files > 0:
        pdf_files = pdf_files[:max_files]
    if not pdf_files:
        print(f"No PDF files found in {input_dir}")
        return {}

    pipeline = HybridInvoicePipeline()
    latencies_ms = []
    status_counts = Counter()
    field_fill_counts = Counter()
    total_invoices = 0
    failure_reasons = []
    alias_rows = []

    tracemalloc.start()
    for idx, pdf_path in enumerate(pdf_files, start=1):
        res = pipeline.process_file(pdf_path, collect_alias_audit=True)
        alias_rows.extend(res.pop("_alias_audit_rows", []))
        latencies_ms.append(res["processing_time_ms"])

        (OUTPUT_DIR / f"{pdf_path.stem}_result.json").write_text(
            json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8"
        )

        for inv in res["invoices"]:
            total_invoices += 1
            st = inv["status"]
            status_counts[st] += 1
            if st == "VALID":
                for k, v in inv["data"].items():
                    if v not in (None, "", [], {}):
                        field_fill_counts[k] += 1
            else:
                failure_reasons.append({
                    "file": pdf_path.name,
                    "pages": inv.get("pages"),
                    "status": st,
                    "issues": inv.get("validation", {}).get("issues", []),
                    "missing_required": inv.get("validation", {}).get("missing_required", []),
                })

        print(f"[{idx:03d}/{len(pdf_files):03d}] {pdf_path.name[:45]:<45} | {res['processing_time_ms']:>7.2f} ms | {[i['status'] for i in res['invoices']]}")

    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    if alias_rows:
        write_alias_audit_csv(alias_rows, REPORTS_DIR / "field_alias_audit.csv")

    valid_count = status_counts.get("VALID", 0)
    report = {
        "total_pdfs_processed": len(pdf_files),
        "total_invoices_extracted": total_invoices,
        "status_counts": dict(status_counts),
        "pass_rate_pct": round((valid_count / max(1, total_invoices)) * 100, 2),
        "peak_memory_mb": round(peak_bytes / (1024 * 1024), 2),
        "latency_stats_ms": {
            "mean_ms": round(statistics.mean(latencies_ms), 2),
            "median_ms": round(statistics.median(latencies_ms), 2),
            "min_ms": round(min(latencies_ms), 2),
            "max_ms": round(max(latencies_ms), 2),
            "total_batch_seconds": round(sum(latencies_ms) / 1000, 2),
        },
        "field_coverage_on_valid": {
            field: f"{count}/{valid_count} ({round((count / max(1, valid_count)) * 100, 1)}%)"
            for field, count in sorted(field_fill_counts.items())
        },
        "failures": failure_reasons[:100],
    }

    (OUTPUT_DIR / "benchmark_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run CPU batch extraction benchmark.")
    parser.add_argument("--input-dir", default=str(RAW_DIR))
    parser.add_argument("--max-files", type=int, default=0)
    args = parser.parse_args()
    run_batch_benchmark(Path(args.input_dir), max_files=args.max_files)
