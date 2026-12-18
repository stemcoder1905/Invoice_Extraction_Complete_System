"""Smart PDF/image reader with table extraction and fixed polygon bbox conversion."""

from __future__ import annotations

from pathlib import Path
from typing import Any
import pdfplumber

from src.ocr.reader import extract_document_tokens


def read_document_smart(file_path: str | Path, use_cache: bool = True) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Return `(pages_out, tables_out)` with normalized 0..1000 bounding boxes."""
    path = Path(file_path)
    pages_out = extract_document_tokens(path, use_cache=use_cache, render_images=False)
    tables_out: list[dict[str, Any]] = []

    if path.suffix.lower() == ".pdf":
        with pdfplumber.open(str(path)) as pdf:
            for idx, page in enumerate(pdf.pages):
                for tbl in (page.extract_tables() or []):
                    cleaned = [
                        [(cell or "").strip() for cell in row]
                        for row in tbl
                        if any(cell and str(cell).strip() for cell in row)
                    ]
                    if cleaned:
                        tables_out.append({"page": idx + 1, "rows": cleaned})

    return pages_out, tables_out
