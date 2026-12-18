"""Unified OCR and PDF token reader (delegates to src.ocr.reader)."""

from __future__ import annotations

from src.ocr.reader import (
    CACHE_VERSION,
    DEFAULT_CACHE_ROOT as OCR_CACHE_ROOT,
    SUPPORTED_IMAGE_EXTENSIONS,
    calculate_page_text_quality,
    extract_document_tokens,
    get_ocr_engine,
)

__all__ = [
    "CACHE_VERSION",
    "OCR_CACHE_ROOT",
    "SUPPORTED_IMAGE_EXTENSIONS",
    "calculate_page_text_quality",
    "extract_document_tokens",
    "get_ocr_engine",
]
