"""2D spatial key-value pairing and multi-vendor line-item table extraction."""

from __future__ import annotations

import re
from typing import Any, Optional

from src.extraction.field_aliases import normalize_label, resolve_field_alias
from src.extraction.normalizer import (
    detect_currency_in_text,
    extract_date_candidates,
    normalize_country_of_origin,
    validate_candidate_for_field,
)
from src.utils.text_utils import parse_locale_number, strip_cjk
from src.validation.schema import UOM_MAP, is_valid_hs_code

HEADER_FIELD_SET = {
    "invoice_number", "po_number", "reference_number", "invoice_date", "due_date",
    "invoice_value", "subtotal", "tax_amount", "discount", "freight_charges",
    "currency", "incoterms", "gross_weight", "net_weight", "packages_count",
    "country_of_origin", "hs_code", "tracking_id", "container_number", "cbm", "eccn",
}

TABLE_COLUMN_PATTERNS: dict[str, re.Pattern[str]] = {
    "item_no": re.compile(r"\b(?:sr\.?|s/?no\.?|line|pos|item\s*(?:no\.?|#))\b", re.I),
    "product_code": re.compile(r"\b(?:part\s*(?:no\.?|number)|item\s*code|product\s*code|material(?:\s*no\.?)?|sku|model|catalog)\b", re.I),
    "item_description": re.compile(r"\b(?:item\s*description|description(?:\s+of\s+goods)?|product|goods|details|particulars|article)\b", re.I),
    "hs_code": re.compile(r"\b(?:h\.?s\.?\s*(?:code|no\.?|tariff)?|hsn|hts|commodity\s*code|tariff)\b", re.I),
    "country_of_origin": re.compile(r"\b(?:c\.?o\.?o\.?|origin|country\s*of\s*origin)\b", re.I),
    "quantity": re.compile(r"\b(?:qty|quantity|qnty|shipped\s*qty|invoiced\s*qty|nos)\b", re.I),
    "unit": re.compile(r"\b(?:uom|u/?m|unit(?:\s+of\s+measure)?)\b", re.I),
    "unit_price": re.compile(r"\b(?:unit\s*(?:price|cost|value)|u/?price|rate|net\s*price|price)\b", re.I),
    "tax": re.compile(r"\b(?:tax|vat|gst)\b", re.I),
    "amount": re.compile(r"\b(?:total\s*(?:value|amount|price)?|amount|net\s*amount|line\s*total|extended(?:\s*price)?)\b", re.I),
}

CHARGE_RE = re.compile(
    r"\b(freight|shipping|handling|insurance|duties?|customs|tax|vat|gst|discount|charge|fee|surcharge)\b",
    re.I,
)
UOM_INLINE_RE = re.compile(
    r"\b(\d+(?:\.\d+)?)\s*(EA|EAC|EACH|PCS|PC|SET|SETS|NOS|UNIT|UNITS|KG|KGS|G|LB|LBS|BOX|BOXES|CTN|CTNS|PLT|PKG|PKGS|MTR|LTR|ROLL)\b",
    re.I,
)


def _vertical_overlap(a: dict[str, Any], b: dict[str, Any]) -> float:
    overlap = min(a["y1"], b["y1"]) - max(a["y0"], b["y0"])
    if overlap <= 0:
        return 0.0
    smaller_h = max(1, min(a["y1"] - a["y0"], b["y1"] - b["y0"]))
    return overlap / smaller_h


def group_tokens_into_rows(tokens: list[dict[str, Any]], y_tolerance: int = 8) -> list[list[dict[str, Any]]]:
    """Group OCR/native tokens into visual horizontal lines."""
    clean: list[dict[str, Any]] = []
    for t in tokens:
        box = t.get("bbox") or t.get("box")
        txt = strip_cjk(str(t.get("text", "")))
        if box and len(box) == 4 and txt:
            x0, y0, x1, y1 = [int(v) for v in box]
            clean.append({
                "text": txt,
                "x0": x0, "y0": y0, "x1": x1, "y1": y1,
                "box": [x0, y0, x1, y1],
                "bbox": [x0, y0, x1, y1],
                "page": t.get("page", 1),
                "confidence": t.get("confidence", 0.95),
            })
    if not clean:
        return []

    clean.sort(key=lambda item: ((item["y0"] + item["y1"]) / 2.0, item["x0"]))
    rows: list[list[dict[str, Any]]] = []
    for tok in clean:
        tok_yc = (tok["y0"] + tok["y1"]) / 2.0
        candidates: list[tuple[int, float, float]] = []
        for idx, row in enumerate(rows):
            row_top = min(item["y0"] for item in row)
            row_bot = max(item["y1"] for item in row)
            row_h = max(1, row_bot - row_top)
            row_yc = (row_top + row_bot) / 2.0
            ov = max(
                (min(tok["y1"], item["y1"]) - max(tok["y0"], item["y0"]))
                / max(1, min(tok["y1"] - tok["y0"], item["y1"] - item["y0"]))
                for item in row
            )
            c_gap = abs(tok_yc - row_yc)
            if ov >= 0.55 or c_gap <= max(y_tolerance, row_h * 0.35):
                candidates.append((idx, ov, c_gap))
        if candidates:
            best_idx = min(candidates, key=lambda item: (item[2], -item[1]))[0]
            rows[best_idx].append(tok)
        else:
            rows.append([tok])

    for row in rows:
        row.sort(key=lambda item: item["x0"])
    rows.sort(key=lambda row: min(item["y0"] for item in row))
    return rows


def group_tokens_into_cells(tokens: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Merge adjacent tokens on the same visual line into logical cells."""
    cells: list[dict[str, Any]] = []
    for row in group_tokens_into_rows(tokens):
        row_h = max(1, max(t["y1"] for t in row) - min(t["y0"] for t in row))
        prev: Optional[dict[str, Any]] = None
        for tok in row:
            if prev is not None and prev.get("page") == tok.get("page") and _vertical_overlap(prev, tok) >= 0.55:
                gap = tok["x0"] - prev["x1"]
                prev_h = max(1, prev["y1"] - prev["y0"])
                both_words = not re.search(r"\d", prev["text"]) and not re.search(r"\d", tok["text"])
                max_gap = max(18 if both_words else 9, int(row_h * 0.12), int(prev_h * 0.12))
                if 0 <= gap <= max_gap:
                    prev["text"] += " " + tok["text"]
                    prev["x0"] = min(prev["x0"], tok["x0"])
                    prev["y0"] = min(prev["y0"], tok["y0"])
                    prev["x1"] = max(prev["x1"], tok["x1"])
                    prev["y1"] = max(prev["y1"], tok["y1"])
                    prev["box"] = [prev["x0"], prev["y0"], prev["x1"], prev["y1"]]
                    prev["bbox"] = prev["box"]
                    continue
            prev = dict(tok)
            cells.append(prev)
    return cells


def _score_pair(field: str, label_cell: dict, cand_cell: dict, cand_text: str, alias_score: float) -> float:
    ltxt = label_cell["text"].lower()
    score = alias_score * 0.35
    score += 30.0 if abs(cand_cell["y0"] - label_cell["y0"]) <= 14 else 12.0
    if cand_cell["x0"] > label_cell["x1"]:
        score += 12.0
    elif cand_cell["y0"] > label_cell["y1"]:
        score += 8.0

    if field == "invoice_number":
        if re.search(r"invoice\s*(?:no|number|num|#)", ltxt):
            score += 35.0
        if re.search(r"\b(date|po|order|tracking|reference)\b", cand_text, re.I):
            score -= 30.0
        if re.search(r"\d", cand_text):
            score += 12.0
    elif field == "invoice_value":
        if re.search(r"(grand|invoice|payable|amount\s*due|balance\s*due)", ltxt):
            score += 45.0
        if re.search(r"(subtotal|sub-total|tax|freight|insurance|discount)", ltxt):
            score -= 30.0
        num = parse_locale_number(cand_text)
        if num is not None:
            score += min(num / 1000.0, 20.0)
    elif field == "invoice_date":
        if re.search(r"(invoice\s*date|date\s+of\s+issue|dated)", ltxt):
            score += 35.0
    elif field in {"gross_weight", "net_weight"}:
        key_w = "gross" if field == "gross_weight" else "net"
        if key_w in ltxt:
            score += 35.0
        if re.search(r"\b(?:kg|kgs|lb|lbs|mt|g)\b", cand_text, re.I):
            score += 20.0
    return score


def spatial_extract_header_fields(
    cells: list[dict[str, Any]],
    source_pdf: str = "",
    page_number: int = 1,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Extract header fields using centralized aliases + 2D spatial proximity.

    Returns `(extracted_fields, alias_audit_rows)`.
    """
    best_by_field: dict[str, tuple[float, Any, str]] = {}
    audit_rows: list[dict[str, Any]] = []

    for c in cells:
        ltxt = c["text"].strip()
        if len(ltxt) < 2 or len(ltxt) > 90:
            continue

        # Split inline "Label: Value" first so label matching focuses on the label prefix
        label_part = ltxt
        inline_val = ""
        if ":" in ltxt:
            parts = ltxt.split(":", 1)
            label_part = parts[0].strip()
            inline_val = parts[1].strip()
        if len(label_part) > 45 or label_part.count(",") >= 2:
            continue

        alias_match = resolve_field_alias(label_part, nearby_value=inline_val, allowed_fields=HEADER_FIELD_SET)
        if alias_match is None and inline_val == "":
            # Handle inline label without colon, e.g. "Invoice No. 12345"
            m_split = re.match(
                r"^([A-Za-z .#()/&-]{3,35}?)\s+([A-Z0-9$€£¥₹].{1,40})$",
                ltxt,
            )
            if m_split:
                cand_lbl, cand_val = m_split.group(1).strip(), m_split.group(2).strip()
                alias_match = resolve_field_alias(cand_lbl, nearby_value=cand_val, allowed_fields=HEADER_FIELD_SET)
                if alias_match is not None:
                    inline_val = cand_val

        if alias_match is None:
            continue

        field = alias_match.canonical_field
        lx0, ly0, lx1, ly1 = c["x0"], c["y0"], c["x1"], c["y1"]
        max_dy = 220 if field == "country_of_origin" else 70
        x_pad = 40 if field == "country_of_origin" else 20

        candidates: list[tuple[dict[str, Any], str]] = []
        if inline_val:
            candidates.append((c, inline_val))

        for o in cells:
            if o is c:
                continue
            is_below = 2 <= (o["y0"] - ly1) <= max_dy and o["x1"] >= (lx0 - x_pad) and o["x0"] <= (lx1 + x_pad)
            is_right = abs(o["y0"] - ly0) <= 14 and 0 < (o["x0"] - lx1) <= 320
            if is_below or is_right:
                candidates.append((o, o["text"]))

        scored: list[tuple[float, dict[str, Any], str]] = []
        for cand_cell, cand_raw in candidates:
            cand_clean = cand_raw.strip(" ,")
            if not validate_candidate_for_field(field, cand_clean):
                continue
            sc = _score_pair(field, c, cand_cell, cand_clean, alias_match.score)
            scored.append((sc, cand_cell, cand_clean))

        if not scored:
            continue

        best_score, best_cell, best_raw = max(
            scored, key=lambda item: (item[0], -abs(item[1]["y0"] - ly0))
        )

        # Normalize extracted value by field
        normalized_val: Any = best_raw[:60]
        if field in {"invoice_date", "due_date"}:
            dates = extract_date_candidates(best_raw)
            normalized_val = dates[0] if dates else best_raw[:45]
        elif field == "hs_code":
            normalized_val = is_valid_hs_code(best_raw)
        elif field == "country_of_origin":
            normalized_val = normalize_country_of_origin(best_raw, strict_iso=True)
        elif field in {"gross_weight", "net_weight", "invoice_value", "subtotal", "tax_amount", "discount", "freight_charges", "cbm"}:
            normalized_val = parse_locale_number(best_raw)
        elif field == "packages_count":
            m_p = re.search(r"\b(\d{1,5})\b", best_raw)
            normalized_val = int(m_p.group(1)) if m_p else None
        elif field == "currency":
            normalized_val = detect_currency_in_text(best_raw)

        if normalized_val in (None, ""):
            continue

        audit_rows.append({
            "source_pdf": source_pdf,
            "page_number": page_number,
            "original_label": alias_match.original_label,
            "normalized_label": alias_match.normalized_label,
            "predicted_field": field,
            "extracted_value": str(normalized_val),
            "matching_method": alias_match.method,
            "matching_score": alias_match.score,
            "review_status": "AUTO_ACCEPTED" if alias_match.score >= 90 else "NEEDS_REVIEW",
        })

        if field not in best_by_field or best_score > best_by_field[field][0]:
            best_by_field[field] = (best_score, normalized_val, best_raw)

    extracted = {field: val for field, (_, val, _) in best_by_field.items()}
    return extracted, audit_rows


def _detect_table_header(rows: list[list[dict[str, Any]]]) -> tuple[Optional[int], list[tuple[str, float]], Optional[int]]:
    """Detect single-row or 2-row wrapped table headers."""
    for idx, row in enumerate(rows):
        # Try single row and combined (row + next_row) for wrapped headers like "Unit\nPrice"
        candidates_to_check = [(row, idx)]
        if idx + 1 < len(rows) and (rows[idx + 1][0]["y0"] - row[0]["y1"]) <= 18:
            candidates_to_check.append((row + rows[idx + 1], idx + 1))

        for header_cells, end_idx in candidates_to_check:
            matches: dict[str, float] = {}
            for kind, pat in TABLE_COLUMN_PATTERNS.items():
                hits = [c for c in header_cells if pat.search(c["text"])]
                if hits:
                    chosen = min(hits, key=lambda c: c["x0"])
                    matches[kind] = (chosen["x0"] + chosen["x1"]) / 2.0

            has_desc_or_amt = "item_description" in matches or "amount" in matches
            has_numeric_col = "quantity" in matches or "unit_price" in matches or "amount" in matches
            if has_desc_or_amt and has_numeric_col and len(matches) >= 2:
                headers = sorted(matches.items(), key=lambda kv: kv[1])
                header_y = min(c["y0"] for c in row)
                return end_idx, headers, header_y
    return None, [], None


def extract_line_items_from_cells(
    cells: list[dict[str, Any]],
    ml_line_tokens: Optional[list[dict[str, Any]]] = None,
    page_number: int = 1,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Extract structured line items and additional charges using table geometry and ML tokens."""
    if not cells:
        return [], []

    # Re-group cells into rows
    rows: list[list[dict[str, Any]]] = []
    for cell in sorted(cells, key=lambda c: (c["y0"], c["x0"])):
        cy = (cell["y0"] + cell["y1"]) / 2.0
        placed = False
        for row in rows:
            ry0 = min(item["y0"] for item in row)
            ry1 = max(item["y1"] for item in row)
            rh = max(1, ry1 - ry0)
            if abs(cy - ((ry0 + ry1) / 2.0)) <= max(7, rh * 0.35):
                row.append(cell)
                placed = True
                break
        if not placed:
            rows.append([cell])
    for row in rows:
        row.sort(key=lambda c: c["x0"])
    rows.sort(key=lambda r: min(c["y0"] for c in r))

    header_end_idx, column_headers, table_top = _detect_table_header(rows)
    if header_end_idx is None:
        return _assemble_from_ml_tokens(ml_line_tokens or [], page_number)

    table_bottom = max(c["y1"] for c in cells)
    for r_idx in range(header_end_idx + 1, len(rows)):
        line_low = " ".join(c["text"] for c in rows[r_idx]).lower()
        if re.search(r"\b(?:grand\s*total|invoice\s*total|subtotal|sub-total|amount\s*due|balance\s*due|bank\s+information|authorized\s+signature)\b", line_low):
            table_bottom = max(table_top or 0, rows[r_idx][0]["y0"] - 4)
            break

    def nearest_col(cell: dict[str, Any]) -> Optional[str]:
        if not column_headers:
            return None
        cx = (cell["x0"] + cell["x1"]) / 2.0
        return min(column_headers, key=lambda kv: abs(cx - kv[1]))[0]

    items: list[dict[str, Any]] = []
    charges: list[dict[str, Any]] = []

    for row in rows[header_end_idx + 1:]:
        ry0 = min(c["y0"] for c in row)
        ry1 = max(c["y1"] for c in row)
        if ry0 > table_bottom:
            break

        line = " ".join(c["text"] for c in row).strip()
        if not line:
            continue
        # Skip repeated table headers, package dimension/weight rows, or clear footer summaries
        if re.match(r"^(?:sr\.?|item\s*no\.?|description|qty|quantity|unit\s*price)\b", line, re.I) and not re.search(r"\d+[.,]\d{2}", line):
            continue
        if re.search(r"^(?:subtotal|sub-total|grand\s*total|total\s*(?:amount|value|invoice)|bank\s+details|payment\s+terms)\b", line, re.I):
            continue
        if items:
            m_hs_wrap = re.search(r"\b(?:HS|Tariff|Commodity)\s*(?:Code)?\s*:?\s*(\d{4}[.-]?\d{2}(?:[.-]?\d{2,4})?)\b", line, re.I)
            if m_hs_wrap and not items[-1].get("hs_code"):
                items[-1]["hs_code"] = is_valid_hs_code(m_hs_wrap.group(1))
            m_coo_wrap = re.search(r"\b(?:Country\s+of\s+Origin|Origin|CoO|Made\s+in)\s*:?\s*([A-Z]{2}|[A-Za-z ]{4,25})\b", line, re.I)
            if m_coo_wrap and not items[-1].get("country_of_origin"):
                items[-1]["country_of_origin"] = normalize_country_of_origin(m_coo_wrap.group(1), strict_iso=True)
        if re.search(r"(?:tot\.?\s*\(m3\)|\(m3\)/gross|\b\d+\s*[x×]\s*\d+\s*[x×]\s*\d+\b|\b(?:phs\s+sales\s+order|cust\s*po|h\.?s\.?\s*code|eccn|made\s+in)\b)", line, re.I):
            continue

        by_col: dict[str, list[dict[str, Any]]] = {}
        for c in row:
            col = nearest_col(c)
            if col:
                by_col.setdefault(col, []).append(c)

        qty: Optional[float] = None
        unit: Optional[str] = None
        unit_price: Optional[float] = None
        amount: Optional[float] = None
        tax: Optional[float] = None
        hs_code: Optional[str] = None
        coo: Optional[str] = None

        if "quantity" in by_col:
            q_txt = " ".join(c["text"] for c in by_col["quantity"])
            m_u = UOM_INLINE_RE.search(q_txt)
            if m_u:
                qty = parse_locale_number(m_u.group(1))
                unit = UOM_MAP.get(m_u.group(2).upper(), m_u.group(2).upper())
            else:
                qty = parse_locale_number(q_txt)

        if "unit" in by_col and not unit:
            u_raw = re.sub(r"[^A-Za-z]", "", " ".join(c["text"] for c in by_col["unit"])).upper()
            unit = UOM_MAP.get(u_raw, u_raw or None)

        if "unit_price" in by_col:
            for c in by_col["unit_price"]:
                val = parse_locale_number(c["text"])
                if val is not None:
                    unit_price = val
                    break

        if "amount" in by_col:
            vals = [parse_locale_number(c["text"]) for c in by_col["amount"]]
            vals = [v for v in vals if v is not None]
            if vals:
                amount = vals[-1]

        if "tax" in by_col:
            for c in by_col["tax"]:
                val = parse_locale_number(c["text"])
                if val is not None:
                    tax = val
                    break

        # Column-aligned HS code & strict case-sensitive CoO
        if "hs_code" in by_col:
            for c in by_col["hs_code"]:
                hs_cand = is_valid_hs_code(c["text"])
                if hs_cand:
                    hs_code = hs_cand
                    break
        if "country_of_origin" in by_col:
            for c in by_col["country_of_origin"]:
                coo_cand = normalize_country_of_origin(c["text"], strict_iso=True)
                if coo_cand:
                    coo = coo_cand
                    break

        # Fallback numeric parsing on row if columns shifted slightly
        right_nums = [
            parse_locale_number(c["text"])
            for c in row
            if re.search(r"\d+[.,]\d{2}\b", c["text"])
        ]
        right_nums = [v for v in right_nums if v is not None]
        if amount is None and right_nums:
            amount = right_nums[-1]
        if unit_price is None and len(right_nums) >= 2:
            unit_price = right_nums[-2]

        # Check additional charge row
        charge_m = CHARGE_RE.search(line)
        if charge_m and amount is not None and qty is None and unit_price is None:
            charges.append({
                "charge_type": charge_m.group(1).lower(),
                "amount": amount,
                "description": line,
                "page": page_number,
                "bbox": [min(c["x0"] for c in row), ry0, max(c["x1"] for c in row), ry1],
                "is_additional_charge": True,
            })
            continue

        desc = " ".join(c["text"] for c in by_col.get("item_description", [])).strip()
        item_no = " ".join(c["text"] for c in by_col.get("item_no", [])).strip() or None
        prod_code = " ".join(c["text"] for c in by_col.get("product_code", [])).strip() or None

        # Append wrapped continuation description lines if previous item had no description or continuation has no numbers
        if amount is None and unit_price is None and qty is None:
            if items and desc and not re.search(r"\d+[.,]\d{2}", line):
                prev_desc = items[-1].get("item_description") or ""
                items[-1]["item_description"] = f"{prev_desc} {line}".strip()
                # Also check wrapped HS / CoO labels like "HS Code: 85176290" or "Origin: CN"
                m_hs_wrap = re.search(r"\b(?:HS|Tariff|Commodity)\s*(?:Code)?\s*:?\s*(\d{4}[.-]?\d{2}(?:[.-]?\d{2,4})?)\b", line, re.I)
                if m_hs_wrap and not items[-1].get("hs_code"):
                    items[-1]["hs_code"] = is_valid_hs_code(m_hs_wrap.group(1))
                m_coo_wrap = re.search(r"\b(?:Country\s+of\s+Origin|Origin|CoO|Made\s+in)\s*:?\s*([A-Z]{2}|[A-Za-z ]{4,25})\b", line, re.I)
                if m_coo_wrap and not items[-1].get("country_of_origin"):
                    items[-1]["country_of_origin"] = normalize_country_of_origin(m_coo_wrap.group(1), strict_iso=True)
            continue

        if not desc:
            desc = " ".join(
                c["text"] for c in row
                if c not in by_col.get("amount", [])
                and c not in by_col.get("unit_price", [])
                and c not in by_col.get("quantity", [])
                and c not in by_col.get("item_no", [])
            ).strip()

        if not desc and amount is None:
            continue

        items.append({
            "item_no": item_no,
            "product_code": prod_code,
            "part_number": prod_code,
            "item_description": desc or line,
            "quantity": qty,
            "unit": unit,
            "unit_price": unit_price,
            "tax": tax,
            "amount": amount,
            "hs_code": hs_code,
            "country_of_origin": coo,
            "original_text": line,
            "bbox": [min(c["x0"] for c in row), ry0, max(c["x1"] for c in row), ry1],
            "page": page_number,
            "source": "spatial_table",
            "confidence": 0.85 if amount is not None else 0.65,
            "is_additional_charge": False,
        })

    if not items and ml_line_tokens:
        return _assemble_from_ml_tokens(ml_line_tokens, page_number)
    return items, charges


def _assemble_from_ml_tokens(
    ml_line_tokens: list[dict[str, Any]],
    page_number: int = 1,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Build structured line items from ML-predicted line-item tokens (fixing predict_invoice_json.py)."""
    if not ml_line_tokens:
        return [], []

    sorted_toks = sorted(ml_line_tokens, key=lambda t: (t.get("y0", 0), t.get("x0", 0)))
    rows: list[list[dict[str, Any]]] = []
    for tok in sorted_toks:
        ym = (tok.get("y0", 0) + tok.get("y1", 0)) / 2.0
        placed = False
        for row in rows:
            rym = sum((t.get("y0", 0) + t.get("y1", 0)) / 2.0 for t in row) / len(row)
            if abs(ym - rym) <= 14:
                row.append(tok)
                placed = True
                break
        if not placed:
            rows.append([tok])

    items: list[dict[str, Any]] = []
    for row in rows:
        row.sort(key=lambda t: t.get("x0", 0))
        grouped: dict[str, list[str]] = {}
        confs: list[float] = []
        for t in row:
            ent = str(t.get("entity", "")).upper()
            grouped.setdefault(ent, []).append(t["text"])
            if "score" in t:
                confs.append(float(t["score"]))

        amt = parse_locale_number(" ".join(grouped.get("ITEM_VALUE", []) or grouped.get("AMOUNT", [])))
        qty = parse_locale_number(" ".join(grouped.get("QUANTITY", []) or grouped.get("ITEM_QUANTITY", [])))
        up = parse_locale_number(" ".join(grouped.get("UNIT_PRICE", []) or grouped.get("ITEM_UNIT_PRICE", [])))
        desc = " ".join(grouped.get("ITEM_DESCRIPTION", [])).strip() or None
        code = " ".join(grouped.get("ITEM_CODE", []) or grouped.get("PRODUCT_CODE", [])).strip() or None
        uom_raw = " ".join(grouped.get("UOM", []) or grouped.get("UNIT", [])).strip()
        unit = UOM_MAP.get(re.sub(r"[^A-Za-z]", "", uom_raw).upper()) if uom_raw else None
        hs = is_valid_hs_code(" ".join(grouped.get("HS_CODE", [])))

        if not any([desc, amt is not None, qty is not None, code]):
            continue
        items.append({
            "item_no": " ".join(grouped.get("ITEM_NO", [])).strip() or None,
            "product_code": code,
            "part_number": code,
            "item_description": desc,
            "quantity": qty,
            "unit": unit,
            "unit_price": up,
            "amount": amt,
            "hs_code": hs,
            "page": page_number,
            "source": "ml_tokens",
            "confidence": round(sum(confs) / len(confs), 4) if confs else 0.6,
            "is_additional_charge": False,
        })
    return items, []
