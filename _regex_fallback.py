"""Multilingual & vendor regex fallback wrapper (delegates to src.extraction.regex_extractor)."""

from __future__ import annotations

from src.extraction.regex_extractor import (
    FIELD_PATTERNS,
    _apply_extra_vendor_rules,
    extract_regex_fields,
)
from src.extraction.normalizer import validate_candidate_for_field as validate_field_value

__all__ = [
    "FIELD_PATTERNS",
    "_apply_extra_vendor_rules",
    "extract_regex_fields",
    "validate_field_value",
]
