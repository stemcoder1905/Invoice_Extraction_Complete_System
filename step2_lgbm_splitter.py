"""Page and multi-invoice segmentation wrapper (delegates to src.ml.page_splitter)."""

from __future__ import annotations

from src.extraction.spatial_extractor import group_tokens_into_rows as group_tokens_into_lines
from src.ml.page_splitter import (
    classify_page_role,
    extract_line_features,
    should_merge_with_previous,
    split_invoices_on_page,
)

__all__ = [
    "classify_page_role",
    "extract_line_features",
    "group_tokens_into_lines",
    "should_merge_with_previous",
    "split_invoices_on_page",
]
