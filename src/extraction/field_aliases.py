"""Centralized field alias resolution with regex, RapidFuzz, and context guards."""

from __future__ import annotations

import csv
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional
from rapidfuzz import fuzz, process

ABBREVIATION_MAP = {
    "inv": "invoice",
    "invc": "invoice",
    "no": "number",
    "nr": "number",
    "num": "number",
    "qty": "quantity",
    "qnty": "quantity",
    "uom": "unit",
    "u/m": "unit",
    "u/i": "unit",
    "po": "purchase order",
    "p.o": "purchase order",
    "p.o.": "purchase order",
    "gw": "gross weight",
    "g.w": "gross weight",
    "g/w": "gross weight",
    "wt": "weight",
    "nw": "net weight",
    "n.w": "net weight",
    "n/w": "net weight",
    "coo": "country of origin",
    "pkgs": "packages",
    "pkg": "packages",
    "ctns": "cartons",
    "ctn": "cartons",
    "plts": "pallets",
    "plt": "pallets",
    "amt": "amount",
    "val": "value",
    "desc": "description",
    "curr": "currency",
    "cur": "currency",
    "ref": "reference",
    "hsn": "hs code",
    "hts": "hs code",
    "taric": "hs code",
    "awb": "tracking number",
    "mawb": "tracking number",
    "hawb": "tracking number",
    "inco": "incoterms",
    "disc": "discount",
}

CANONICAL_ALIASES: dict[str, tuple[str, ...]] = {
    "invoice_number": (
        "invoice number", "invoice no", "inv no", "inv #", "invoice #", "bill no",
        "commercial invoice no", "commercial invoice number", "tax invoice no",
        "customs invoice no", "document number", "billing document", "billing no",
        "invoice doc no", "rechnung nr", "factura no", "proforma invoice no",
    ),
    "po_number": (
        "purchase order", "purchase order number", "po no", "po number", "p.o. number",
        "p.o. no", "customer po", "cust po", "order reference", "buyer reference",
        "buyers ref", "sto no", "customer order no", "po #",
    ),
    "reference_number": (
        "reference number", "ref no", "our reference", "shipment reference", "dn no",
        "delivery note no", "sales order no",
    ),
    "invoice_date": (
        "invoice date", "inv date", "date of issue", "bill date", "billing date",
        "date of invoice", "issue date", "invoice issue date", "dated",
        "tax point date", "document date",
    ),
    "due_date": (
        "due date", "payment due date", "maturity date", "pay by",
    ),
    "invoice_value": (
        "total amount", "grand total", "invoice total", "total payable", "amount due",
        "balance due", "total invoice value", "total invoice amount", "total net value",
        "net amount payable", "total price", "total value", "final amount",
    ),
    "subtotal": (
        "subtotal", "sub total", "total before tax", "net total", "goods value",
        "total ex works", "total fob value",
    ),
    "tax_amount": (
        "tax amount", "vat amount", "gst amount", "sales tax", "total tax",
        "value added tax", "cgst", "sgst", "igst",
    ),
    "discount": (
        "discount", "total discount", "trade discount", "less discount",
    ),
    "freight_charges": (
        "freight", "freight charges", "shipping charges", "carriage", "freight cost",
        "delivery charges", "shipping and handling",
    ),
    "currency": (
        "currency", "invoice currency", "curr", "cur", "total in", "currency code",
    ),
    "incoterms": (
        "incoterms", "inco terms", "terms of delivery", "delivery terms", "trade terms",
        "inco1", "shipping terms",
    ),
    "terms_of_payment": (
        "terms of payment", "payment terms", "payment term", "pay terms", "credit terms",
    ),
    "consignor_name": (
        "shipper", "exporter", "seller", "supplier", "consignor", "ship from",
        "from", "vendor", "beneficiary", "manufacturer", "issued by",
    ),
    "consignee_name": (
        "consignee", "ship to", "bill to", "billed to", "sold to", "buyer",
        "importer", "notify party", "invoice to", "deliver to", "recipient",
    ),
    "gross_weight": (
        "gross weight", "total gross weight", "gross wt", "g.w.", "g/w", "gw",
        "total g.w.", "brutto",
    ),
    "net_weight": (
        "net weight", "total net weight", "net wt", "n.w.", "n/w", "nw",
        "total n.w.", "netto",
    ),
    "packages_count": (
        "number of packages", "no of packages", "no of pkgs", "packages", "pkgs",
        "cartons", "pallets", "no of pallets", "total packages", "total cartons",
        "number and types of packages", "no of pack",
    ),
    "country_of_origin": (
        "country of origin", "origin of goods", "made in", "coo", "origin",
        "country of manufacture",
    ),
    "hs_code": (
        "hs code", "h.s. code", "hs tariff", "commodity code", "hsn", "hsn/sac",
        "export hs", "hts code", "tariff code", "taric", "harmonized code",
        "schedule b", "duty tariff code",
    ),
    "tracking_id": (
        "awb", "mawb", "hawb", "awb no", "tracking number", "tracking id",
        "waybill no", "air waybill", "bl no", "bill of lading",
    ),
    "container_number": (
        "container number", "container no", "cntr no", "container #",
    ),
    "cbm": (
        "cbm", "cubic meters", "volume", "measurement", "m3",
    ),
    "eccn": (
        "eccn", "export control classification number",
    ),
    # Line-item / table column aliases
    "item_description": (
        "description", "item description", "description of goods", "goods description",
        "product description", "details", "particulars", "article", "product",
    ),
    "product_code": (
        "product code", "item code", "part number", "part no", "sku", "material",
        "material no", "customer part no", "model no", "catalog no",
    ),
    "quantity": (
        "quantity", "qty", "qnty", "pcs", "shipped qty", "invoiced qty",
    ),
    "unit": (
        "unit", "uom", "u/m", "unit of measure", "measure",
    ),
    "unit_price": (
        "unit price", "price", "rate", "unit cost", "unit value", "u/price", "net price",
    ),
    "amount": (
        "amount", "line total", "extended price", "total value", "net amount", "item value",
    ),
}

# Exact regex patterns preserving multilingual & vendor-specific labels
REGEX_ALIAS_RULES: dict[str, re.Pattern[str]] = {
    "invoice_number": re.compile(
        r"\b(?:commercial\s+|customs\s+|tax\s+|proforma\s+)?(?:inv(?:oice)?|billing\s+doc(?:ument)?|document|rechnung|factura)\s*(?:\([^)]+\))?\s*(?:no\.?|number|nr|num|#)\b|\b(?:inv\.?\s*no\.?|发票号)\b",
        re.I,
    ),
    "po_number": re.compile(
        r"\b(?:purchase\s*order|customer\s*po|cust\s*po|p\.?\s*o\.?|sto|buyer'?s?\s*ref(?:erence)?)\s*(?:no\.?|number|#|n[°o])?\b",
        re.I,
    ),
    "reference_number": re.compile(
        r"\b(?:our\s*ref(?:erence)?|ref(?:erence)?\s*(?:no\.?|number)|dn\s*no\.?|sales\s*order(?:\s*no\.?)?)\b",
        re.I,
    ),
    "invoice_date": re.compile(
        r"\b(?:inv(?:oice)?(?:\s*\([^)]+\))?\s*date|date\s+of\s+(?:issue|invoice)|bill(?:ing)?\s*date|issue\s*date|dated)\b",
        re.I,
    ),
    "due_date": re.compile(
        r"\b(?:payment\s+)?due\s*date\b",
        re.I,
    ),
    "invoice_value": re.compile(
        r"\b(?:grand\s*total|invoice\s*(?:total|value|amount)|total\s*(?:invoice\s*)?(?:payable|amount|value|price)|amount\s*due|balance\s*due|final\s*amount|合计|总计)\b",
        re.I,
    ),
    "subtotal": re.compile(
        r"\b(?:sub\s*-?\s*total|net\s*total|total\s*before\s*tax|goods\s*value)\b",
        re.I,
    ),
    "tax_amount": re.compile(
        r"\b(?:total\s*tax|tax\s*amount|vat\s*amount|gst\s*amount|value\s*added\s*tax)\b",
        re.I,
    ),
    "freight_charges": re.compile(
        r"\b(?:freight(?:\s*charges|\s*cost)?|shipping\s*charges?)\b",
        re.I,
    ),
    "currency": re.compile(
        r"\b(?:invoice\s*currency|currency(?:\s*code)?|curr\.?|total\s*in|币种)\b",
        re.I,
    ),
    "incoterms": re.compile(
        r"\b(?:inco\s*terms?|terms\s+of\s+delivery|delivery\s+terms|trade\s+terms|inco1)\b",
        re.I,
    ),
    "terms_of_payment": re.compile(
        r"\b(?:terms\s+of\s+payment|payment\s*terms?|pay(?:ment)?\s+conditions?|credit\s*terms?)\b",
        re.I,
    ),
    "consignor_name": re.compile(
        r"\b(?:consignor|shipper|exporter|seller|supplier|ship\s*from|vendor|发货人)\b",
        re.I,
    ),
    "consignee_name": re.compile(
        r"\b(?:consignee|ship\s*to|bill(?:ed)?\s*to|sold\s*to|buyer|importer|invoice\s*to|deliver\s*to|收货人)\b",
        re.I,
    ),
    "gross_weight": re.compile(
        r"\b(?:total\s+)?(?:gross\s*(?:wt\.?|weight)|g\.?\s*/?\s*w\.?|毛重)(?:\s*\([^)]+\))?\b",
        re.I,
    ),
    "net_weight": re.compile(
        r"\b(?:total\s+)?(?:net\s*(?:wt\.?|weight)|n\.?\s*/?\s*w\.?|净重)(?:\s*\([^)]+\))?\b",
        re.I,
    ),
    "packages_count": re.compile(
        r"\b(?:number\s+and\s+types\s+of\s+packages|no\.?\s*of\s*(?:pack(?:age)?s?|pkgs|pallets|cartons)|total\s*(?:packages|cartons|pkgs)|件数)\b",
        re.I,
    ),
    "country_of_origin": re.compile(
        r"\b(?:country\s+of\s+origin|origin\s+of\s+goods|made\s+in|c\.?o\.?o\.?|原产国)\b",
        re.I,
    ),
    "hs_code": re.compile(
        r"\b(?:export\s+hs|hts(?:\s*code)?|taric|commodity\s*code|duty\s*tariff\s*code|hsn(?:/sac)?|h\.?\s*s\.?\s*(?:code|no\.?|tariff)?|tariff\s*(?:code|no\.?)?|schedule\s*b#?|海关编码)\b",
        re.I,
    ),
    "tracking_id": re.compile(
        r"\b(?:mawb|hawb|awb|air\s*waybill|tracking\s*(?:no\.?|number|id)|waybill\s*(?:no\.?|number))\b",
        re.I,
    ),
    "container_number": re.compile(
        r"\b(?:container\s*(?:no\.?|number|#)|cntr\s*no\.?)\b",
        re.I,
    ),
    "cbm": re.compile(
        r"\b(?:cbm|cubic\s*meters?|total\s*volume|measurement)\b",
        re.I,
    ),
    "eccn": re.compile(
        r"\b(?:eccn|export\s*control\s*classification\s*number)\b",
        re.I,
    ),
}

# Build flat reverse lookup for RapidFuzz
_ALIAS_TO_FIELD: dict[str, str] = {}
for _field, _aliases in CANONICAL_ALIASES.items():
    for _alias in _aliases:
        _ALIAS_TO_FIELD[_alias] = _field
_ALL_ALIAS_STRINGS = list(_ALIAS_TO_FIELD.keys())


@dataclass
class AliasMatch:
    """Result of resolving an invoice label to a canonical schema field."""

    canonical_field: str
    original_label: str
    normalized_label: str
    method: str  # exact | regex | fuzzy
    score: float


def normalize_label(label: str) -> str:
    """Normalize punctuation, camelCase/glued OCR words, casing, and abbreviations."""
    raw = str(label or "")
    raw = re.sub(r"([a-z])([A-Z])", r"\1 \2", raw)
    for glued, spaced in (
        (r"country\s*of\s*origin", "country of origin"),
        (r"terms\s*of\s*(delivery|payment)", r"terms of \1"),
        (r"payment\s*terms?", "payment terms"),
        (r"total\s*amount", "total amount"),
        (r"invoice\s*no", "invoice no"),
        (r"order\s*no", "order no"),
        (r"bill\s*to", "bill to"),
    ):
        raw = re.sub(glued, spaced, raw, flags=re.I)
    text = re.sub(r"[:#\[\]()]+", " ", raw.lower())
    text = re.sub(r"[._-]+", " ", text)
    words = [ABBREVIATION_MAP.get(w, w) for w in text.split()]
    return re.sub(r"\s+", " ", " ".join(words)).strip()


def _passes_context_guard(
    field: str,
    raw_label: str,
    norm_label: str,
    nearby_value: str = "",
) -> bool:
    """Prevent fuzzy/alias false positives on sensitive label pairs."""
    low = raw_label.lower()
    val_low = (nearby_value or "").lower().strip()

    # 1. Never confuse Ship From with Ship To
    if field == "consignor_name" and any(k in low for k in ("ship to", "bill to", "sold to", "consignee", "buyer", "deliver to")):
        return False
    if field == "consignee_name" and any(k in low for k in ("ship from", "shipper", "consignor", "seller", "exporter", "supplier")):
        return False

    # 2. Never treat line-item total/price/quantity headers as invoice_value
    if field == "invoice_value":
        if any(k in low for k in ("unit price", "item total", "line total", "item value", "extended", "subtotal", "sub-total", "freight", "tax")):
            return False
        if val_low and not re.search(r"\d", val_low):
            return False

    # 3. Order number must not become invoice_number; bare "invoice" title alone is not an invoice_number label
    if field == "invoice_number":
        if any(k in low for k in ("purchase order", "p.o", "customer po", "order no", "order ref", "po no", "po number", "awb", "tracking", "page")):
            return False
        if "#" not in low and not any(k in norm_label for k in ("number", "no", "document", "doc", "rechnung", "factura", "bill")):
            return False

    # 4. Generic "date" alone must not automatically become invoice_date unless context supports it
    if field == "invoice_date":
        if norm_label in {"date", "dated"} and not any(k in low for k in ("invoice", "inv", "issue", "bill", "tax point")):
            return False
        if any(k in low for k in ("due date", "delivery date", "ship date", "eta", "etd", "expiry")):
            return False
        if val_low and not re.search(r"\d", val_low):
            return False

    # 5. Generic "total" alone must not match invoice_value if nearby text is clearly weight/packages/qty
    if field == "invoice_value" and norm_label in {"total", "total value"}:
        if any(k in val_low for k in ("kg", "kgs", "lbs", "pcs", "ea", "pallet", "carton", "cbm")):
            return False

    # 6. Freight Term ("COLLECT"/"PREPAID") must not become numeric freight_charges
    if field == "freight_charges" and ("freight term" in low or "term" in norm_label):
        return False

    if field == "packages_count" and "weight" in low:
        return False

    return True


def resolve_field_alias(
    raw_label: str,
    nearby_value: str = "",
    fuzzy_threshold: float = 86.0,
    allowed_fields: Optional[set[str]] = None,
) -> Optional[AliasMatch]:
    """Resolve a vendor label to a canonical field using exact, regex, then RapidFuzz."""
    if not raw_label or len(raw_label.strip()) < 2:
        return None
    norm = normalize_label(raw_label)
    if not norm:
        return None

    # 1. Exact alias lookup
    exact_field = _ALIAS_TO_FIELD.get(norm) or _ALIAS_TO_FIELD.get(raw_label.strip().lower())
    if exact_field and (allowed_fields is None or exact_field in allowed_fields):
        if _passes_context_guard(exact_field, raw_label, norm, nearby_value):
            return AliasMatch(exact_field, raw_label, norm, "exact", 100.0)

    # 2. Regex rule matching
    for field, pattern in REGEX_ALIAS_RULES.items():
        if allowed_fields is not None and field not in allowed_fields:
            continue
        if pattern.search(raw_label) or pattern.search(norm):
            if _passes_context_guard(field, raw_label, norm, nearby_value):
                return AliasMatch(field, raw_label, norm, "regex", 95.0)

    # 3. Context-guarded RapidFuzz matching
    if len(norm) >= 4:
        match = process.extractOne(
            norm,
            _ALL_ALIAS_STRINGS,
            scorer=fuzz.token_sort_ratio,
            score_cutoff=fuzzy_threshold,
        )
        if match:
            best_alias, score, _ = match
            field = _ALIAS_TO_FIELD[best_alias]
            if (allowed_fields is None or field in allowed_fields) and _passes_context_guard(
                field, raw_label, norm, nearby_value
            ):
                return AliasMatch(field, raw_label, norm, "fuzzy", round(float(score), 2))

    return None


def write_alias_audit_csv(records: list[dict[str, Any]], out_path: Path) -> None:
    """Persist field alias audit records to CSV."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "source_pdf",
        "page_number",
        "original_label",
        "normalized_label",
        "predicted_field",
        "extracted_value",
        "matching_method",
        "matching_score",
        "review_status",
    ]
    with out_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in records:
            writer.writerow({k: row.get(k, "") for k in fieldnames})
