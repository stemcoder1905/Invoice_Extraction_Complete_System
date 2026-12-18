"""Party extraction wrapper (delegates to src.extraction.party_extractor)."""

from __future__ import annotations

from typing import Any, Optional
from src.extraction.party_extractor import extract_parties_from_cells, fix_ocr_spacing


def extract_sender_and_purchaser(
    all_cells: list[tuple[int, dict[str, Any]]],
    fallback_consignor: Optional[str] = None,
    fallback_consignee: Optional[str] = None,
) -> dict[str, Optional[str]]:
    """Backward-compatible wrapper returning both canonical and legacy keys."""
    p1_cells = [c for pg, c in all_cells if pg == 1] or [c for _, c in all_cells]
    res = extract_parties_from_cells(
        p1_cells,
        ner_consignor=fallback_consignor,
        ner_consignee=fallback_consignee,
    )
    return {
        **res,
        "consignor": res.get("consignor_name"),
        "consignor address": res.get("consignor_address"),
        "consignee": res.get("consignee_name"),
        "consignee address": res.get("consignee_address"),
    }


__all__ = ["extract_parties_from_cells", "extract_sender_and_purchaser", "fix_ocr_spacing"]
