"""Test pure neural model (LayoutLMv3) on a single invoice file with weight verification."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from src.ml.layoutlmv3 import LayoutLMv3InvoiceExtractor
from src.ml.model_manager import MissingModelWeightsError
from src.ocr.reader import extract_document_tokens


def main() -> None:
    if len(sys.argv) < 2:
        print("Usage: python test_pure_model.py <path_to_invoice.pdf>")
        return
    target = Path(sys.argv[1])
    if not target.exists():
        print(f"File not found: {target}")
        return

    try:
        extractor = LayoutLMv3InvoiceExtractor(prefer_onnx=False, require_weights=True)
    except MissingModelWeightsError as exc:
        print(f"[BLOCKED] {exc}")
        return

    pages = extract_document_tokens(target, render_images=True)
    for page in pages:
        if not page["tokens"] or page["image"] is None:
            continue
        fields, line_tokens, confs = extractor.extract_entities(page["tokens"], page["image"])
        print(f"--- Page {page['page']} ---")
        print(json.dumps({"fields": fields, "confidences": confs, "line_tokens_count": len(line_tokens)}, indent=2))


if __name__ == "__main__":
    main()
