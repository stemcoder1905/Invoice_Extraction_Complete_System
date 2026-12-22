"""Canonical Invoice Extraction Pipeline entrypoint."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.extraction.spatial_extractor import (
    extract_line_items_from_cells as _extract_line_items_new,
    group_tokens_into_cells as _group_cells,
)
from src.extraction.normalizer import validate_candidate_for_field as _valid_for_field
from src.pipeline.hybrid_pipeline import HybridInvoicePipeline, run_cli_batch

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_FOLDER = BASE_DIR / "outputs"
OUTPUT_FOLDER.mkdir(exist_ok=True)


class HeadlessInvoicePipeline(HybridInvoicePipeline):
    """Backward-compatible alias for the canonical HybridInvoicePipeline."""

    def __init__(self, use_gpu: bool = False, **kwargs):
        super().__init__(**kwargs)


def _extract_line_items(cells: list[dict]) -> list[dict]:
    items, charges = _extract_line_items_new(cells)
    return items + charges


def main() -> None:
    parser = argparse.ArgumentParser(description="Run hybrid invoice extraction pipeline.")
    parser.add_argument("target", nargs="?", default="raw_invoices", help="PDF file or folder")
    parser.add_argument("--out", default="outputs", help="Output folder")
    parser.add_argument("--audit-csv", default="reports/field_alias_audit.csv", help="Alias audit CSV path")
    parser.add_argument("--per-page", action="store_true", help="Emit one {\"invoice\": ...} object per page")
    parser.add_argument("--canonical", action="store_true", help="Save full canonical debug/validation payload")
    args = parser.parse_args()

    results = run_cli_batch(
        target=Path(args.target),
        output_dir=Path(args.out),
        audit_csv=Path(args.audit_csv) if args.audit_csv else None,
        per_page=args.per_page,
        canonical=args.canonical,
    )
    print(f"Processed {len(results)} document(s) into {args.out}")
    if results:
        print(json.dumps(results[0], indent=2, ensure_ascii=False)[:1200])


if __name__ == "__main__":
    main()
