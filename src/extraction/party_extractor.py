"""Column-aware party & address extraction separating consignor/seller and consignee/buyer."""

from __future__ import annotations

import re
from typing import Any, Optional

from src.extraction.normalizer import deduplicate_repeated_text

ORG_SUFFIX_RE = re.compile(
    r"\b(?:Pvt\.?\s*Ltd\.?|Private\s+Limited|Limited|Ltd\.?|Inc\.?|Incorporated|"
    r"Corp\.?|Corporation|LLC|LLP|GmbH|B\.?V\.?|N\.?V\.?|S\.?R\.?L\.?|Pty\.?\s*Ltd\.?|"
    r"AG|S\.?A\.?|Sarl|Co\.?,?\s*Ltd\.?|Technologies)\b",
    re.I,
)

CONSIGNOR_LABEL_RE = re.compile(
    r"^(?:(?:Seller|Shipper|Consignor|Exporter|Supplier|Vendor)\s*(?:or|/)\s*(?:Shipper|Exporter|Seller|Consignor|Supplier)|"
    r"Invo[il1]ce\s+from|Shipper(?:\s*/\s*Exporter)?|Exporter|Seller|Supplier|From|Consignor|Ship\s*From|Vendor|Beneficiary)"
    r"(?:\s+Tax\s*ID\s*:?)?\b",
    re.I,
)
CONSIGNEE_LABEL_RE = re.compile(
    r"^(?:Buyer\s*/\s*bi[ln]{1,2}\s*to|(?:Ultimate|Intermediate)?\s*Consignee(?:\s*(?:or|/)\s*(?:Ship|Bill)\s*To)?|"
    r"Billed\s*To|Bill\s*To|Bilto|3U1to|Sold\s*To|Ship\s*To|Deliver\s*To|Buyer|Importer|Invoice\s*To|Notify\s*Party)"
    r"(?:\s+Tax\s*ID\s*:?)?\b",
    re.I,
)

STOP_ADDRESS_LINE_RE = re.compile(
    r"^(?:Country\s+of\s+(?:origin|destination)|Company|Vendor|Supplier|Customer\s*No|"
    r"Contact(?:/Notify)?|Phone|Tel|Fax|Email|E-mail|For\s+inquir|Sold\s*To|Bill(?:ed)?\s*To|Buyer\s*/\s*bi[ln]{1,2}\s*to|"
    r"Ship\s*To|Invoice\s*to|(?:Ultimate|Intermediate)?\s*Consignee|Forwarding\s*Agent|"
    r"Seller(?:\s+or\s+Shipper)?|Shipper|Exporter|Buyer|Importer|Tax\s*ID|"
    r"Port\s+of\s+(?:Export|Unloading)|Letter\s+of\s+Credit|Flight\s*No|Mode\s+of\s+Transport|"
    r"Order\s*No|Contract\s*number|IMS\s*Code|Transportation\s*Method|Terms\s+of\s+(?:Delivery|Payment)|"
    r"Bank\s*detail|Please\s+remit|In\s*favour\s+of|A/C\s*No|Shipping\s*mark|"
    r"Item\b|Invoice\s*No|Reference|Customer\s*Order|DN\s*No|GST|IEC|PAN|CIN|VAT|EORI|"
    r"Account\s*Name|Payment\s*Term|Incoterms|Port\s*of|Currency|Certification)\b",
    re.I,
)

COUNTRY_END_RE = re.compile(
    r"\b(?:INDIA|HONG\s*KONG|CHINA|GERMANY|USA|U\.S\.A\.?|UNITED\s+STATES(?:\s+OF\s+AMERICA)?|"
    r"SINGAPORE|JAPAN|TAIWAN|SWITZERLAND|UK|UNITED\s+KINGDOM|MALAYSIA|VIETNAM|KOREA|\d{5,6})\b",
    re.I,
)

NOISE_PARTY_VALUES = {
    "buyer", "consignee", "ultimate consignee", "intermediate consignee", "forwarding agent",
    "shipper", "or shipper", "seller", "or seller", "exporter", "or exporter", "consignor",
    "contact", "attn", "phone", "tel", "fax", "list", "limited", "india", "city india",
    "address", "tax id", "port of export", "port of unloading", "order no", "contract number",
    "ims code", "bank detail", "transportation method", "terms of delivery", "payment terms",
    "invoice", "commercial invoice", "tax invoice", "see below", "seebelow", "as above",
    "same as", "n/a", "none", "to order", "billing address", "delivery address",
    "shipping address", "company", "billing address company delivery address",
}

OCR_JOIN_KEYWORDS = (
    "QUALCOMM", "INDIA", "PRIVATE", "LIMITED", "PVT", "LTD", "TECHNOLOGIES",
    "THERMO", "FISHER", "SCIENTIFIC", "DIONEX", "CHINA", "LOGISTICS",
    "PROPERTIES", "TOWER", "COMMERZONE", "RAIDURG", "VILLAGE", "MANDAL",
    "RANGA", "REDDY", "TELANGANA", "BHIWANDI", "THANE", "HONG", "KONG",
    "PHILIPS", "GBS", "LLP", "PLOT", "MIDC", "CHAKAN", "PUNE",
)


def fix_ocr_spacing(text: str) -> str:
    """Clean glued OCR words and strip document-header noise from party strings."""
    if not text:
        return ""
    s = re.sub(r"([a-z]{2,})([A-Z][a-z]{2,})", r"\1 \2", text)
    s = re.sub(r"([a-z])([A-Z]{2,})", r"\1 \2", s)
    s = re.sub(r"([A-Za-z])(\d)", r"\1 \2", s)
    s = re.sub(r"(\d)([A-Za-z]{2,})", r"\1 \2", s)
    for kw in OCR_JOIN_KEYWORDS:
        s = re.sub(rf"(?<=[A-Za-z0-9]){kw}|{kw}(?=[A-Za-z0-9])", lambda m: f" {m.group(0)} ", s, flags=re.I)
    s = re.sub(r"\b(?:Commercial|Customs|Tax|Proforma)\s+Invoice\b", "", s, flags=re.I)
    s = re.sub(r"\bLETTER\s+OF\s+CREDIT\s+NO\.?\b", "", s, flags=re.I)
    s = re.sub(r"^(?:Company\s+)?Name\s*:\s*", "", s, flags=re.I)
    return deduplicate_repeated_text(re.sub(r"\s+", " ", s)).strip(" ,-:")


def _looks_like_address_line(text: str) -> bool:
    if not text or ORG_SUFFIX_RE.search(text):
        return False
    low = text.strip().lower()
    if re.match(r"^(?:\d+\s*(?:st|nd|rd|th)?\s*(?:floor|flr|level|unit|suite|plot|block|bldg|building|room|no\.?)|units?\s+\d|level\s+\d|no\.?\s*\d|plot\s+no)", low):
        return True
    if re.search(r"\b(?:floor|wing|business\s+park|industrial\s+estate|street|road|rd\.|avenue|ave\.|lane|sector)\b", low) and "," in low:
        return True
    return False


def _is_valid_party_name(name: Optional[str]) -> bool:
    if not name:
        return False
    low = re.sub(r"\s+", " ", name).strip(" :.,-").lower()
    if low.startswith(("or ", "and ")):
        return False
    if len(low) < 4 or low in NOISE_PARTY_VALUES or low.isdigit():
        return False
    if any(bad in low for bad in ("tax id", "gstin", "invoice no", "invoice from", "involce from", "page 1", "packing list", "forwarder", "forwarding agent", "billing address", "delivery address", "port of ", "order no", "contract number", "ims code", "bank detail")):
        return False
    if re.fullmatch(r"(?:ex-?works|exw|fca|fas|fob|cfr|cif|cpt|cip|dap|dpu|ddp|dat|ddu)", low):
        return False
    if re.fullmatch(r"[A-Z]{1,6}[-\s/]?\d{4,}", name.strip(), re.I):
        return False
    if _looks_like_address_line(name):
        return False
    return bool(re.search(r"[A-Za-z]{3,}", low))


def _group_cells_by_column(cells: list[dict[str, Any]], max_y: int = 560) -> tuple[list[dict], list[dict]]:
    """Split header-area cells into independent left and right column streams."""
    top_cells = [c for c in cells if c["y0"] <= max_y and c["text"].strip()]
    left = sorted([c for c in top_cells if (c["x0"] + c["x1"]) / 2.0 < 500], key=lambda c: (c["y0"], c["x0"]))
    right = sorted([c for c in top_cells if (c["x0"] + c["x1"]) / 2.0 >= 500], key=lambda c: (c["y0"], c["x0"]))
    return left, right


def _collect_column_address(
    page_cells: list[dict[str, Any]],
    ax0: float,
    ay0: float,
    party_name: str,
) -> Optional[str]:
    party_key = re.sub(r"[^a-z0-9]+", " ", (party_name or "").lower()).strip()
    col_cells = [
        c for c in page_cells
        if ay0 < c["y0"] <= (ay0 + 170) and (ax0 - 40) <= c["x0"] <= (ax0 + 140)
    ]
    col_cells.sort(key=lambda c: (round(c["y0"] / 10), c["x0"]))

    # Merge tokens on the same visual row inside this column
    merged_lines: list[tuple[float, str]] = []
    for c in col_cells:
        if merged_lines and abs(c["y0"] - merged_lines[-1][0]) <= 10:
            merged_lines[-1] = (merged_lines[-1][0], merged_lines[-1][1] + " " + c["text"])
        else:
            merged_lines.append((float(c["y0"]), c["text"]))

    kept: list[str] = []
    for _, raw_line in merged_lines[:8]:
        ln = fix_ocr_spacing(raw_line)
        if not ln:
            continue
        if STOP_ADDRESS_LINE_RE.search(ln):
            break
        ln_norm = re.sub(r"[^a-z0-9]+", " ", ln.lower()).strip()
        if (
            ORG_SUFFIX_RE.search(ln)
            and not re.search(r"(?:logistics|properties|sustain|tower|commerzone|park|estate)", ln, re.I)
            and (not party_key or party_key[:10] not in ln_norm)
        ):
            break
        kept.append(ln)
        if COUNTRY_END_RE.search(ln) and len(kept) >= 2:
            break
    return ", ".join(kept) if kept else None


def _extract_from_label_stream(
    stream: list[dict[str, Any]],
    label_re: re.Pattern[str],
    opposite_re: re.Pattern[str],
) -> tuple[Optional[str], Optional[dict[str, Any]]]:
    for idx, c in enumerate(stream):
        txt = fix_ocr_spacing(c["text"])
        if not label_re.search(txt):
            continue
        if re.search(r"\bIntermediate\s+Consignee\b", txt, re.I):
            continue
        after = label_re.sub("", txt, count=1).strip(" :#-")
        after = re.sub(r"^(?:or|and|/)\s+(?:Shipper|Seller|Exporter|Consignor|Consignee)\b", "", after, flags=re.I).strip(" :#-")
        after = re.sub(r"\bTAX\s*ID\s*:?$", "", after, flags=re.I).strip(" :#-")
        if after and _is_valid_party_name(after) and not opposite_re.search(after):
            return after, c

        # 1. Check same-row horizontal right value first (bounded above by the previous label row's bottom)
        prev_label_y1 = max(
            (p["y1"] for p in stream[:idx] if p["y1"] <= c["y0"] + 2 and (p["x0"] <= c["x1"] + 30)),
            default=c["y0"] - 40,
        )
        c_yc = (c["y0"] + c["y1"]) / 2.0
        right_cands = [
            o for o in stream
            if o is not c
            and o["x0"] >= c["x1"] - 4
            and o["y0"] >= prev_label_y1 - 4
            and (
                abs(((o["y0"] + o["y1"]) / 2.0) - c_yc) <= 22
                or (o["y0"] <= c["y0"] and o["y1"] <= c["y1"] + 25)
            )
            and not opposite_re.search(fix_ocr_spacing(o["text"]))
            and not STOP_ADDRESS_LINE_RE.search(fix_ocr_spacing(o["text"]))
        ]
        right_cands.sort(key=lambda o: (o["y0"], o["x0"]))
        for cand_cell in right_cands:
            cand = fix_ocr_spacing(cand_cell["text"])
            if _is_valid_party_name(cand):
                return cand, cand_cell

        # 2. Otherwise look below within the same column
        for j, cand_cell in enumerate(stream[idx + 1: idx + 8], start=idx + 1):
            if cand_cell["y0"] <= c["y0"]:
                continue
            if (cand_cell["y0"] - c["y1"]) > 70:
                break
            if abs(cand_cell["x0"] - c["x0"]) > 130:
                continue
            cand = fix_ocr_spacing(cand_cell["text"])
            if opposite_re.search(cand) or STOP_ADDRESS_LINE_RE.search(cand):
                break
            if _is_valid_party_name(cand):
                anchor_cell = cand_cell
                if re.search(r"\b(?:o/b/o|on\s+behalf\s+of|c/o)\s*$", cand, re.I) and (j + 1) < len(stream):
                    nxt = stream[j + 1]
                    if 0 <= (nxt["y0"] - cand_cell["y1"]) <= 18 and abs(nxt["x0"] - cand_cell["x0"]) <= 80:
                        nxt_txt = fix_ocr_spacing(nxt["text"])
                        if _is_valid_party_name(nxt_txt) and not STOP_ADDRESS_LINE_RE.search(nxt_txt):
                            cand = f"{cand} {nxt_txt}"
                            anchor_cell = nxt
                return cand, anchor_cell
    return None, None


def _collect_grid_box_address(
    page_cells: list[dict[str, Any]],
    anchor_cell: dict[str, Any],
    is_left: bool,
    party_name: str,
) -> Optional[str]:
    """Extract address in a boxed table row (either below company or right of an 'Address' label)."""
    ay0 = anchor_cell["y0"]
    # Check if there's an explicit 'Address' label right below the Seller/Buyer label row
    x_min = 0 if is_left else 500
    x_max = 580 if is_left else 1000
    addr_labels = [
        c for c in page_cells
        if x_min <= (c["x0"] + c["x1"]) / 2.0 < x_max
        and re.fullmatch(r"address\s*:?", fix_ocr_spacing(c["text"]), re.I)
        and abs(c["y0"] - ay0) <= 95
    ]
    if addr_labels:
        lbl = min(addr_labels, key=lambda c: abs(c["y0"] - ay0))
        vx_min = lbl["x1"] + 5
        vx_max = 578 if is_left else 1000
        # Bound vertically below Seller/Buyer row and above the next label row (e.g. PaymentTerms)
        stop_ys = [
            c["y0"] for c in page_cells
            if c["y0"] > lbl["y0"] + 15
            and x_min <= (c["x0"] + c["x1"]) / 2.0 < x_max
            and STOP_ADDRESS_LINE_RE.search(fix_ocr_spacing(c["text"]))
        ]
        y_low = ay0 + 20 if lbl["y0"] >= ay0 else lbl["y0"] - 45
        y_high = min(lbl["y0"] + 75, min(stop_ys) - 6) if stop_ys else (lbl["y0"] + 75)
        box_cells = [
            c for c in page_cells
            if c["x0"] >= vx_min and c["x1"] <= vx_max and y_low <= c["y0"] <= y_high
            and not STOP_ADDRESS_LINE_RE.search(fix_ocr_spacing(c["text"]))
            and not re.match(r"^(?:TT\s*\d+\s*DAYS|Net\s+\d+\s*days|BY\s+SEA|BY\s+AIR|EX-?WORKS|FOB|CIF|FCA)\b", fix_ocr_spacing(c["text"]), re.I)
        ]
        if box_cells:
            box_cells.sort(key=lambda c: (round(c["y0"] / 12), c["x0"]))
            merged_lines: list[tuple[float, str]] = []
            for c in box_cells:
                if merged_lines and abs(c["y0"] - merged_lines[-1][0]) <= 10:
                    merged_lines[-1] = (merged_lines[-1][0], merged_lines[-1][1] + " " + c["text"])
                else:
                    merged_lines.append((float(c["y0"]), c["text"]))
            return ", ".join(fix_ocr_spacing(ln) for _, ln in merged_lines if fix_ocr_spacing(ln)) or None

    # Handle full-width boxed Consignee row (Consignee label on left, multi-line address to its right)
    if anchor_cell["x0"] >= 150:
        same_row_lbls = [
            c["y1"] for c in page_cells
            if c["x0"] < anchor_cell["x0"] - 20
            and anchor_cell["y0"] - 5 <= c["y0"] <= anchor_cell["y0"] + 45
            and CONSIGNEE_LABEL_RE.search(fix_ocr_spacing(c["text"]))
        ]
        lbl_bottom = max(same_row_lbls) if same_row_lbls else anchor_cell["y1"]
        stop_ys = [
            c["y0"] for c in page_cells
            if c["y0"] > max(anchor_cell["y0"] + 15, lbl_bottom + 4)
            and STOP_ADDRESS_LINE_RE.search(fix_ocr_spacing(c["text"]))
        ]
        max_y = min(stop_ys) - 6 if stop_ys else anchor_cell["y1"] + 75
        same_col_rows = [
            c for c in page_cells
            if anchor_cell["y1"] - 2 <= c["y0"] <= min(anchor_cell["y1"] + 75, max_y)
            and c["x0"] >= anchor_cell["x0"] - 30
            and not STOP_ADDRESS_LINE_RE.search(fix_ocr_spacing(c["text"]))
        ]
        same_col_rows.sort(key=lambda c: (round(c["y0"] / 12), c["x0"]))
        if same_col_rows:
            merged_lines = []
            for c in same_col_rows:
                if merged_lines and abs(c["y0"] - merged_lines[-1][0]) <= 10:
                    merged_lines[-1] = (merged_lines[-1][0], merged_lines[-1][1] + " " + c["text"])
                else:
                    merged_lines.append((float(c["y0"]), c["text"]))
            kept = [fix_ocr_spacing(ln) for _, ln in merged_lines if fix_ocr_spacing(ln)]
            if kept:
                return ", ".join(kept)
    return None


def extract_parties_from_cells(
    page_cells: list[dict[str, Any]],
    ner_consignor: Optional[str] = None,
    ner_consignee: Optional[str] = None,
) -> dict[str, Optional[str]]:
    """Extract consignor/consignee names and addresses independently across columns.

    Never copies consignor into consignee when consignee is missing.
    """
    left_stream, right_stream = _group_cells_by_column(page_cells, max_y=560)
    full_top = sorted([c for c in page_cells if c["y0"] <= 560], key=lambda c: (round(c["y0"] / 12), c["x0"]))

    consignor_name: Optional[str] = None
    consignor_cell: Optional[dict[str, Any]] = None
    consignee_name: Optional[str] = None
    consignee_cell: Optional[dict[str, Any]] = None

    # 1. Explicit labeled extraction within each column stream first
    # Scan streams; prefer explicit 'Consignee' over 'Buyer/bill to' when both appear separately
    for stream in (left_stream, right_stream):
        if not consignor_name:
            consignor_name, consignor_cell = _extract_from_label_stream(stream, CONSIGNOR_LABEL_RE, CONSIGNEE_LABEL_RE)
        c_cand, c_cell = _extract_from_label_stream(stream, CONSIGNEE_LABEL_RE, CONSIGNOR_LABEL_RE)
        if c_cand:
            if not consignee_name or (c_cell and c_cell["y0"] > (consignee_cell["y0"] if consignee_cell else -1) and c_cand.isupper()):
                consignee_name, consignee_cell = c_cand, c_cell

    # 2. NER predictions if valid and distinct
    if not consignor_name and _is_valid_party_name(ner_consignor):
        consignor_name = fix_ocr_spacing(ner_consignor or "")
    if not consignee_name and _is_valid_party_name(ner_consignee):
        cand_cnee = fix_ocr_spacing(ner_consignee or "")
        if not consignor_name or cand_cnee.lower()[:12] != consignor_name.lower()[:12]:
            consignee_name = cand_cnee

    # 3. Fallback: legal-suffix organizations per column (avoiding carrier/forwarding lines)
    org_candidates: list[tuple[str, dict[str, Any]]] = []
    for c in full_top:
        txt = fix_ocr_spacing(c["text"])
        if any(k in txt.lower() for k in ("dhl", "fedex", "ups ", "toll global", "forwarding")):
            continue
        if ORG_SUFFIX_RE.search(txt) and _is_valid_party_name(txt):
            # Strip leading label words if glued
            clean = CONSIGNOR_LABEL_RE.sub("", txt)
            clean = CONSIGNEE_LABEL_RE.sub("", clean).strip(" :,-")
            if _is_valid_party_name(clean):
                org_candidates.append((clean, c))

    if not consignor_name and org_candidates:
        # Prefer top-left organization as consignor/issuer
        left_orgs = [item for item in org_candidates if item[1]["x0"] < 480]
        chosen = left_orgs[0] if left_orgs else org_candidates[0]
        if not consignee_name or chosen[0].lower()[:12] != consignee_name.lower()[:12]:
            consignor_name, consignor_cell = chosen

    if not consignee_name and org_candidates:
        for name, cell in org_candidates:
            if consignor_name and name.lower()[:12] == consignor_name.lower()[:12]:
                continue
            consignee_name, consignee_cell = name, cell
            break

    # 4. Extract column-scoped addresses (without mixing left/right columns)
    consignor_addr: Optional[str] = None
    if consignor_name:
        if consignor_cell is None:
            for c in full_top:
                if consignor_name.lower()[:14] in fix_ocr_spacing(c["text"]).lower():
                    consignor_cell = c
                    break
        if consignor_cell is not None:
            is_left = (consignor_cell["x0"] + consignor_cell["x1"]) / 2.0 < 500
            col_cells = left_stream if is_left else right_stream
            consignor_addr = _collect_grid_box_address(full_top, consignor_cell, is_left=is_left, party_name=consignor_name)
            if not consignor_addr:
                consignor_addr = _collect_column_address(col_cells, consignor_cell["x0"], consignor_cell["y0"], consignor_name)

    consignee_addr: Optional[str] = None
    if consignee_name:
        if consignee_cell is None:
            for c in full_top:
                if consignee_name.lower()[:14] in fix_ocr_spacing(c["text"]).lower():
                    consignee_cell = c
                    break
        if consignee_cell is not None:
            is_left = (consignee_cell["x0"] + consignee_cell["x1"]) / 2.0 < 500
            col_cells = left_stream if is_left else right_stream
            consignee_addr = _collect_grid_box_address(full_top, consignee_cell, is_left=is_left, party_name=consignee_name)
            if not consignee_addr:
                consignee_addr = _collect_column_address(col_cells, consignee_cell["x0"], consignee_cell["y0"], consignee_name)

    return {
        "consignor_name": consignor_name if _is_valid_party_name(consignor_name) else None,
        "consignor_address": consignor_addr,
        "consignee_name": consignee_name if _is_valid_party_name(consignee_name) else None,
        "consignee_address": consignee_addr,
        "seller_name": consignor_name if _is_valid_party_name(consignor_name) else None,
        "buyer_name": consignee_name if _is_valid_party_name(consignee_name) else None,
    }
