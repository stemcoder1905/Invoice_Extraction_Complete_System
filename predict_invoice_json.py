"""Canonical invoice prediction CLI wrapper (removes sys.meta_path hack & uses HybridInvoicePipeline)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.pipeline.hybrid_pipeline import HybridInvoicePipeline
from src.validation.schema import format_custom_pipeline_output

_PIPELINE: HybridInvoicePipeline | None = None


def _get_pipeline() -> HybridInvoicePipeline:
    global _PIPELINE
    if _PIPELINE is None:
        _PIPELINE = HybridInvoicePipeline()
    return _PIPELINE


def predict_pdf_to_json(pdf_path: str, per_page: bool = False, canonical: bool = False):
    """Run hybrid pipeline and return custom `{"invoice": ...}` output (or canonical debug output)."""
    res = _get_pipeline().process_file(pdf_path, per_page=per_page)
    if not canonical:
        return format_custom_pipeline_output(res)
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
    parser = argparse.ArgumentParser(description="Extract structured invoice JSON from a PDF or image.")
    parser.add_argument("target", nargs="?", help="Path to PDF or image (defaults to first PDF in raw_invoices/)")
    parser.add_argument("--per-page", action="store_true", help="Emit one {\"invoice\": ...} object per page")
    parser.add_argument("--canonical", action="store_true", help="Return full canonical debug/validation payload")
    args = parser.parse_args()

    target_pdf = args.target or str(next(Path("raw_invoices").rglob("*.pdf")))
    print(json.dumps(predict_pdf_to_json(target_pdf, per_page=args.per_page, canonical=args.canonical), indent=2, ensure_ascii=False))
