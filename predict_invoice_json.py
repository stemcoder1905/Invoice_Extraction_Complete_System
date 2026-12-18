"""Canonical invoice prediction CLI wrapper (removes sys.meta_path hack & uses HybridInvoicePipeline)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from src.pipeline.hybrid_pipeline import HybridInvoicePipeline

_PIPELINE: HybridInvoicePipeline | None = None


def _get_pipeline() -> HybridInvoicePipeline:
    global _PIPELINE
    if _PIPELINE is None:
        _PIPELINE = HybridInvoicePipeline()
    return _PIPELINE


def predict_pdf_to_json(pdf_path: str) -> dict:
    """Run canonical hybrid pipeline and return normalized first-invoice record + full invoices list."""
    res = _get_pipeline().process_file(pdf_path)
    first_data = res["invoices"][0]["data"] if res.get("invoices") else {}
    return {
        "file_name": res["file_name"],
        "processing_time_ms": res["processing_time_ms"],
        "total_invoices_found": res["total_invoices_found"],
        "models_active": res["models_active"],
        "invoices": res["invoices"],
        **first_data,
    }


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sample = next(Path("raw_invoices").rglob("*.pdf"))
        target_pdf = str(sample)
    else:
        target_pdf = sys.argv[1]
    print(json.dumps(predict_pdf_to_json(target_pdf), indent=2, ensure_ascii=False))
