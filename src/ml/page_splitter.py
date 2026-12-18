"""Document and multi-invoice page segmentation with cached LightGBM splitter."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Optional
import lightgbm as lgb
import pandas as pd

from src.extraction.spatial_extractor import group_tokens_into_rows
from src.ml.model_manager import resolve_lightgbm_splitter

HEADER_KEYWORDS = re.compile(r"(commercial\s*invoice|tax\s*invoice|proforma\s*invoice|customs\s*invoice|发票|商业发票)", re.I)
FOOTER_KEYWORDS = re.compile(r"(total\s*amount|grand\s*total|amount\s*due|合计|总计)", re.I)
PACKING_LIST_RE = re.compile(r"\b(?:packing\s*list|detailed\s*packing|装箱单)\b", re.I)
SUPPORTING_DOC_RE = re.compile(
    r"\b(?:annexure|certificate\s+of\s+origin|air\s*waybill|bill\s+of\s+lading|delivery\s+note|packing\s+specification|msds|test\s+report)\b",
    re.I,
)
INVOICE_HEADER_RE = re.compile(r"\b(?:commercial\s+invoice|tax\s+invoice|customs\s+invoice|proforma\s+invoice|invoice\s*(?:no\.?|number|#))\b", re.I)
CONTINUATION_RE = re.compile(r"\b(?:page\s*[2-9]\s*(?:of|/)\s*\d+|continued(?:\s+from|\s+on)?)\b", re.I)

_SPLITTER_CACHE: dict[str, lgb.Booster] = {}


def _get_splitter(model_path: Optional[str | Path] = None) -> Optional[lgb.Booster]:
    resolved = Path(model_path) if model_path else resolve_lightgbm_splitter()
    if resolved is None or not resolved.is_file():
        return None
    key = str(resolved.resolve())
    if key not in _SPLITTER_CACHE:
        try:
            model_text = Path(key).read_text(encoding="utf-8").replace("\r\n", "\n")
            _SPLITTER_CACHE[key] = lgb.Booster(model_str=model_text)
        except Exception:
            return None
    return _SPLITTER_CACHE[key]


def extract_line_features(lines: list[list[dict[str, Any]]]) -> pd.DataFrame:
    """Compute line layout features compatible with lgbm_splitter.txt (7 features)."""
    rows = []
    prev_y1 = 0
    for idx, line in enumerate(lines):
        text = " ".join(t["text"] for t in line)
        boxes = [t.get("bbox") or t.get("box") for t in line if (t.get("bbox") or t.get("box"))]
        x0 = min(b[0] for b in boxes)
        y0 = min(b[1] for b in boxes)
        x1 = max(b[2] for b in boxes)
        y1 = max(b[3] for b in boxes)
        x_positions = sorted({b[0] for b in boxes})
        col_gaps = sum(1 for l, r in zip(x_positions, x_positions[1:]) if r - l > 35)
        v_gap = max(0, y0 - prev_y1)
        prev_y1 = y1
        rows.append({
            "line_idx": idx,
            "y0_norm": y0,
            "line_height": y1 - y0,
            "line_width": x1 - x0,
            "vertical_gap_above": v_gap,
            "has_header_kw": int(bool(HEADER_KEYWORDS.search(text))),
            "has_footer_kw": int(bool(FOOTER_KEYWORDS.search(text))),
            "token_count": len(line),
            "column_gap_count": col_gaps,
        })
    return pd.DataFrame(rows)


def split_invoices_on_page(
    tokens: list[dict[str, Any]],
    model_path: Optional[str | Path] = None,
) -> list[list[dict[str, Any]]]:
    """Split a single page that may contain multiple stacked invoices."""
    lines = group_tokens_into_rows(tokens)
    if not lines:
        return []

    df = extract_line_features(lines)
    feature_cols = [
        "y0_norm", "line_height", "line_width",
        "vertical_gap_above", "has_header_kw", "has_footer_kw", "token_count",
    ]
    positive_gaps = [g for g in df["vertical_gap_above"].tolist() if g > 0]
    median_gap = float(pd.Series(positive_gaps).median()) if positive_gaps else 0.0
    adaptive_gap = max(22, median_gap * 0.85)

    split_indices: set[int] = set()
    booster = _get_splitter(model_path)
    if booster is not None:
        try:
            preds = booster.predict(df[feature_cols])
            for i, p in enumerate(preds):
                if i > 0 and float(p) >= 0.82 and df.loc[i, "vertical_gap_above"] >= adaptive_gap:
                    split_indices.add(i)
        except Exception:
            pass

    for i, row in df.iterrows():
        if i > 0 and row["has_header_kw"] == 1 and row["vertical_gap_above"] >= adaptive_gap:
            split_indices.add(int(i))

    chunks: list[list[dict[str, Any]]] = []
    start = 0
    for split_idx in sorted(split_indices) + [len(lines)]:
        chunk = [tok for line in lines[start:split_idx] for tok in line]
        if chunk:
            chunks.append(chunk)
        start = split_idx
    return chunks


def classify_page_role(page_text: str, page_number: int) -> str:
    """Classify a page chunk as 'invoice', 'continuation', 'packing_list', or 'supporting'."""
    top = page_text[:600]
    has_inv_hdr = bool(INVOICE_HEADER_RE.search(top)) or bool(INVOICE_HEADER_RE.search(page_text[:1200]))
    has_pl = bool(PACKING_LIST_RE.search(top))
    has_supp = bool(SUPPORTING_DOC_RE.search(top))
    has_cont = bool(CONTINUATION_RE.search(top))

    if has_pl and not has_inv_hdr:
        return "packing_list"
    if has_supp and not has_inv_hdr:
        return "supporting"
    if has_cont and not has_inv_hdr:
        return "continuation"
    if has_inv_hdr:
        return "invoice"
    if page_number == 1:
        return "invoice"
    return "unknown"


def should_merge_with_previous(
    prev_invoice: dict[str, Any],
    curr_fields: dict[str, Any],
    curr_text: str,
    curr_role: str,
    curr_page: int,
) -> str:
    """Decide whether a page chunk starts a new invoice, merges into previous, or is skipped.

    Returns one of: `'merge'`, `'new'`, `'skip_supporting'`.
    """
    if curr_role in {"packing_list", "supporting"}:
        return "skip_supporting"

    c_inv = (curr_fields.get("invoice_number") or "").strip()
    p_inv = (prev_invoice["fields"].get("invoice_number") or "").strip()

    # Explicit continuation page (e.g. "Page 2 of 4") merges unless invoice_number clearly changed
    if curr_role == "continuation":
        if c_inv and p_inv and c_inv != p_inv:
            return "new"
        return "merge"

    if c_inv and p_inv:
        if c_inv == p_inv:
            return "merge"
        return "new"

    if c_inv and not p_inv:
        # If previous page had no invoice number and current page starts a new invoice header, start new unless same page
        if curr_page > prev_invoice["pages"][-1] and INVOICE_HEADER_RE.search(curr_text[:500]):
            return "new"
        return "merge"

    # Neither or only previous has invoice_number:
    # Do NOT blindly merge unrelated documents into previous invoice!
    # Merge only if there are line items or continuation/total cues AND no new consignor/invoice header boundary
    has_line_items = bool(curr_fields.get("line_items"))
    has_total_cue = bool(re.search(r"\b(?:grand\s*total|invoice\s*total|subtotal|amount\s*due|page\s*\d+)\b", curr_text, re.I))
    if curr_page == prev_invoice["pages"][-1] + 1 and (has_line_items or has_total_cue):
        return "merge"

    return "skip_supporting" if curr_role == "unknown" and not has_line_items else "new"
