"""Canonical Pydantic v2 invoice schema, alias normalization, and validation."""

from __future__ import annotations

import json
import re
from datetime import datetime
from typing import Any, Optional
from pydantic import BaseModel, Field, field_validator, model_validator

from src.utils.text_utils import parse_locale_number

RECOGNIZED_CURRENCIES = {
    "AED", "AUD", "BRL", "CAD", "CHF", "CNY", "CZK", "DKK", "EUR", "GBP",
    "HKD", "HUF", "INR", "JPY", "KRW", "MXN", "MYR", "NOK", "NZD", "PLN",
    "RMB", "RON", "RUB", "SAR", "SEK", "SGD", "THB", "TRY", "TWD", "USD",
    "VND", "ZAR", "IDR", "PHP",
}

RECOGNIZED_INCOTERMS = {
    "EXW", "FCA", "FAS", "FOB", "CFR", "CIF", "CPT", "CIP", "DAP", "DPU", "DDP", "DAT", "DDU",
}

CURRENCY_ALIASES = {
    "RMB": "CNY",
    "US$": "USD",
    "USD$": "USD",
    "S$": "SGD",
    "SGD$": "SGD",
    "A$": "AUD",
    "AU$": "AUD",
    "HK$": "HKD",
    "NT$": "TWD",
    "C$": "CAD",
    "CA$": "CAD",
    "NZ$": "NZD",
    "€": "EUR",
    "£": "GBP",
    "₹": "INR",
    "RS": "INR",
    "INR": "INR",
}

UOM_MAP = {
    "EA": "EA", "EAC": "EA", "EACH": "EA",
    "PC": "PCS", "PCS": "PCS", "PIECE": "PCS", "PIECES": "PCS",
    "NO": "NOS", "NOS": "NOS", "NUM": "NOS", "NUMBER": "NOS", "NUMBERS": "NOS",
    "UNIT": "UNIT", "UNITS": "UNIT", "UNT": "UNIT",
    "KG": "KG", "KGS": "KG", "KILOGRAM": "KG", "KILOGRAMS": "KG",
    "G": "G", "GM": "G", "GMS": "G", "GRAM": "G", "GRAMS": "G",
    "LB": "LB", "LBS": "LB", "POUND": "LB", "POUNDS": "LB",
    "MT": "MT", "MTS": "MT", "TON": "MT", "TONS": "MT",
    "SET": "SET", "SETS": "SET",
    "BOX": "BOX", "BOXES": "BOX",
    "CTN": "CTN", "CTNS": "CTN", "CARTON": "CTN", "CARTONS": "CTN",
    "PLT": "PLT", "PLTS": "PLT", "PALLET": "PLT", "PALLETS": "PLT",
    "PKG": "PKG", "PKGS": "PKG", "PACKAGE": "PKG", "PACKAGES": "PKG",
    "LTR": "LTR", "L": "LTR", "LT": "LTR",
    "MTR": "MTR", "M": "MTR", "METERS": "MTR",
    "ROLL": "ROLL", "ROLLS": "ROLL",
    "PRS": "PRS", "PAIR": "PRS", "PAIRS": "PRS",
}

DATE_FORMATS = (
    "%Y-%m-%d", "%d-%m-%Y", "%d/%m/%Y", "%d.%m.%Y",
    "%m/%d/%Y", "%m-%d-%Y", "%d-%b-%Y", "%d-%B-%Y",
    "%d-%b-%y", "%d-%B-%y", "%d/%b/%Y", "%d/%b/%y",
    "%d %b %Y", "%d %B %Y", "%b %d, %Y", "%B %d, %Y",
    "%b %d %Y", "%B %d %Y", "%Y/%m/%d", "%Y.%m.%d", "%Y%m%d",
    "%d.%m.%y", "%d/%m/%y", "%d-%m-%y",
)


def parse_date_string(value: Any) -> Optional[str]:
    """Validate a date string and return ISO YYYY-MM-DD if parseable, else None."""
    if value is None:
        return None
    text = re.sub(r"\s+", " ", str(value).strip(" :#-"))
    if not text:
        return None
    for fmt in DATE_FORMATS:
        try:
            dt = datetime.strptime(text, fmt)
            if 1990 <= dt.year <= 2100:
                return dt.strftime("%Y-%m-%d")
        except ValueError:
            continue
    # Try normalized separator variants like "18-NOV-26" or "2026/09/17"
    text_title = re.sub(r"([A-Za-z]+)", lambda m: m.group(1).title(), text)
    if text_title != text:
        for fmt in DATE_FORMATS:
            try:
                dt = datetime.strptime(text_title, fmt)
                if 1990 <= dt.year <= 2100:
                    return dt.strftime("%Y-%m-%d")
            except ValueError:
                continue
    return None


def is_valid_hs_code(value: Any, allow_11: bool = False) -> Optional[str]:
    """Validate and normalize a 6..10 digit HS code (or 11-digit CCC code when labeled); reject dates/POs."""
    if value is None:
        return None
    raw = str(value).strip()
    if not raw:
        return None
    # Accept dotted forms like 8517.62.90 or 8517.62, or compact 6/8/10 digit strings
    m_dotted = re.search(r"\b(\d{4})\s*[.-]\s*(\d{2})(?:\s*[.-]\s*(\d{2,4}))?\b", raw)
    if m_dotted:
        digits = "".join(g for g in m_dotted.groups() if g)
    else:
        digits = re.sub(r"\D", "", raw)
    allowed_lens = (6, 8, 10, 11) if allow_11 else (6, 8, 10)
    if len(digits) not in allowed_lens:
        return None
    # Reject YYYYMMDD dates such as 20261120 or 20250519
    if len(digits) == 8 and digits.startswith(("19", "20")):
        mm, dd = int(digits[4:6]), int(digits[6:8])
        if 1 <= mm <= 12 and 1 <= dd <= 31:
            return None
    # Reject SAP PO prefixes if clearly 10 digits starting with 4500/4501/4502 etc. unless dotted
    if not m_dotted and len(digits) == 10 and digits.startswith(("450", "451", "452", "453", "454")):
        return None
    return digits


class LineItemSchema(BaseModel):
    """Canonical structured invoice line item."""

    item_no: Optional[str] = None
    item_description: Optional[str] = None
    product_code: Optional[str] = None
    part_number: Optional[str] = None
    hs_code: Optional[str] = None
    quantity: Optional[float] = None
    unit: Optional[str] = None
    unit_price: Optional[float] = None
    tax: Optional[float] = None
    amount: Optional[float] = None
    currency: Optional[str] = None
    country_of_origin: Optional[str] = None
    confidence: Optional[float] = None
    source: Optional[str] = None
    original_text: Optional[str] = None
    bbox: Optional[list[float]] = None
    page: Optional[int] = None
    is_additional_charge: bool = False

    @model_validator(mode="before")
    @classmethod
    def normalize_aliases(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        d = dict(data)
        if not d.get("item_description"):
            d["item_description"] = d.pop("description", None) or d.get("item description")
        if not d.get("product_code"):
            d["product_code"] = (
                d.pop("material_no", None)
                or d.pop("item_code", None)
                or d.get("item code")
            )
        if not d.get("part_number"):
            d["part_number"] = d.pop("part_no", None) or d.get("product_code")
        if not d.get("unit"):
            d["unit"] = (
                d.pop("UOM", None)
                or d.pop("uom", None)
                or d.pop("uom_units", None)
                or d.get("UOM units")
            )
        if d.get("amount") is None:
            d["amount"] = d.pop("item_value", None) or d.get("item value")
        if d.get("unit_price") is None and "unit price" in d:
            d["unit_price"] = d.get("unit price")
        if d.get("hs_code") is None and "hs/tariff no" in d:
            d["hs_code"] = d.get("hs/tariff no")
        if d.get("country_of_origin") is None and "country of origin" in d:
            d["country_of_origin"] = d.get("country of origin")
        return d

    @field_validator("quantity", "unit_price", "tax", "amount", mode="before")
    @classmethod
    def _parse_num(cls, v: Any) -> Optional[float]:
        return parse_locale_number(v)

    @field_validator("unit", mode="before")
    @classmethod
    def _norm_unit(cls, v: Any) -> Optional[str]:
        if not v:
            return None
        key = re.sub(r"[^A-Za-z]", "", str(v)).upper()
        return UOM_MAP.get(key, key or None)

    @field_validator("hs_code", mode="before")
    @classmethod
    def _norm_hs(cls, v: Any) -> Optional[str]:
        return is_valid_hs_code(v, allow_11=True)

    @field_validator("currency", mode="before")
    @classmethod
    def _norm_curr(cls, v: Any) -> Optional[str]:
        if not v:
            return None
        raw = str(v).strip().upper()
        if raw in CURRENCY_ALIASES:
            return CURRENCY_ALIASES[raw]
        alpha = re.sub(r"[^A-Z]", "", raw)
        alpha = CURRENCY_ALIASES.get(alpha, alpha)
        return alpha[:3] if len(alpha) >= 3 and alpha[:3] in RECOGNIZED_CURRENCIES else None


class CommercialInvoiceSchema(BaseModel):
    """Canonical structured commercial invoice schema."""

    invoice_number: Optional[str] = None
    invoice_date: Optional[str] = None
    due_date: Optional[str] = None
    po_number: Optional[str] = None
    reference_number: Optional[str] = None
    currency: Optional[str] = None
    invoice_value: Optional[float] = None
    subtotal: Optional[float] = None
    tax_amount: Optional[float] = None
    discount: Optional[float] = None
    freight_charges: Optional[float] = None
    incoterms: Optional[str] = None
    terms_of_payment: Optional[str] = None
    consignor_name: Optional[str] = None
    consignor_address: Optional[str] = None
    consignee_name: Optional[str] = None
    consignee_address: Optional[str] = None
    buyer_name: Optional[str] = None
    seller_name: Optional[str] = None
    country_of_origin: Optional[str] = None
    gross_weight: Optional[float] = None
    net_weight: Optional[float] = None
    packages_count: Optional[int] = None
    tracking_id: Optional[str] = None
    container_number: Optional[str] = None
    hs_code: Optional[str] = None
    hs_codes: list[str] = Field(default_factory=list)
    cbm: Optional[float] = None
    eccn: Optional[str] = None
    line_items: list[LineItemSchema] = Field(default_factory=list)
    additional_charges: list[dict[str, Any]] = Field(default_factory=list)
    confidence: Optional[float] = None
    field_sources: dict[str, str] = Field(default_factory=dict)
    field_confidences: dict[str, float] = Field(default_factory=dict)
    raw_extracted_values: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="before")
    @classmethod
    def normalize_old_field_names(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        d = dict(data)
        alias_map = {
            "purchase_order_number": "po_number",
            "number_of_packages": "packages_count",
            "consignor": "consignor_name",
            "consignor address": "consignor_address",
            "consignee": "consignee_name",
            "consignee address": "consignee_address",
            "invoice no": "invoice_number",
            "invoice date": "invoice_date",
            "invoice value": "invoice_value",
            "country of origin": "country_of_origin",
            "hs/tariff no": "hs_code",
            "line items": "line_items",
        }
        for old_k, new_k in alias_map.items():
            if old_k in d and not d.get(new_k):
                d[new_k] = d[old_k]

        if isinstance(d.get("hs_code"), list):
            hs_list = [h for h in (is_valid_hs_code(x, allow_11=True) for x in d["hs_code"]) if h]
            d["hs_codes"] = list(dict.fromkeys(hs_list))
            d["hs_code"] = d["hs_codes"][0] if d["hs_codes"] else None
        elif d.get("hs_code") and not d.get("hs_codes"):
            valid_hs = is_valid_hs_code(d["hs_code"], allow_11=True)
            d["hs_code"] = valid_hs
            if valid_hs:
                d["hs_codes"] = [valid_hs]
        return d

    @field_validator(
        "invoice_value", "subtotal", "tax_amount", "discount",
        "freight_charges", "gross_weight", "net_weight", "cbm",
        mode="before",
    )
    @classmethod
    def parse_float_field(cls, v: Any) -> Optional[float]:
        return parse_locale_number(v)

    @field_validator("packages_count", mode="before")
    @classmethod
    def parse_int_field(cls, v: Any) -> Optional[int]:
        if v in (None, ""):
            return None
        if isinstance(v, bool):
            return None
        if isinstance(v, (int, float)):
            iv = int(round(float(v)))
            return iv if 0 < iv < 100000 else None
        m = re.search(r"\b(\d{1,5})\b", str(v))
        if not m:
            return None
        iv = int(m.group(1))
        return iv if 0 < iv < 100000 else None

    @field_validator("incoterms", mode="before")
    @classmethod
    def clean_incoterms(cls, v: Any) -> Optional[str]:
        if not v:
            return None
        s = re.sub(r"[^A-Za-z]", "", str(v)).upper()
        if s.startswith("EXW"):
            return "EXW"
        code = s[:3]
        return code if code in RECOGNIZED_INCOTERMS else None

    @field_validator("currency", mode="before")
    @classmethod
    def clean_currency(cls, v: Any) -> Optional[str]:
        if not v:
            return None
        raw = str(v).strip().upper()
        if raw in CURRENCY_ALIASES:
            return CURRENCY_ALIASES[raw]
        s = re.sub(r"[^A-Z]", "", raw)
        s = CURRENCY_ALIASES.get(s, s)
        return s[:3] if len(s) >= 3 and s[:3] in RECOGNIZED_CURRENCIES else None

    @field_validator("hs_code", mode="before")
    @classmethod
    def clean_hs_code(cls, v: Any) -> Optional[str]:
        return is_valid_hs_code(v, allow_11=True)


def validate_invoice(raw_fields: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Validate and normalize an extracted invoice dict against the canonical schema."""
    cleaned = {
        k: (v.strip() if isinstance(v, str) else v)
        for k, v in raw_fields.items()
        if v not in (None, "")
    }
    try:
        invoice = CommercialInvoiceSchema(**cleaned)
    except Exception as exc:
        return {
            "status": "REVIEW_REQUIRED",
            "issues": [f"Schema validation failed: {exc}"],
            "missing_required": ["invoice_number", "invoice_date", "invoice_value", "currency"],
            "reconciliation": None,
            "confidence": 0.0,
        }, cleaned

    issues: list[str] = []
    missing_required: list[str] = []
    required_fields = ("invoice_number", "invoice_date", "invoice_value", "currency")

    for field_name in required_fields:
        if getattr(invoice, field_name) in (None, ""):
            missing_required.append(field_name)

    if invoice.invoice_number is not None:
        inv_s = str(invoice.invoice_number).strip()
        if not inv_s:
            issues.append("Invoice number is empty")
        elif parse_date_string(inv_s) is not None and not re.search(r"[A-Za-z]", inv_s):
            issues.append("Invoice number looks like a date")

    if invoice.invoice_date is not None and parse_date_string(invoice.invoice_date) is None:
        issues.append("Invoice date is invalid")

    if invoice.due_date is not None and parse_date_string(invoice.due_date) is None:
        issues.append("Due date is invalid")

    if invoice.invoice_value is not None and invoice.invoice_value <= 0:
        issues.append("Invoice value must be positive")

    if invoice.currency is not None and invoice.currency.upper() not in RECOGNIZED_CURRENCIES:
        issues.append("Currency is not recognized")

    if (
        invoice.gross_weight is not None
        and invoice.net_weight is not None
        and invoice.gross_weight > 0
        and invoice.net_weight > invoice.gross_weight * 1.01
    ):
        issues.append("Net weight exceeds gross weight")

    party_names = {
        re.sub(r"[^a-z0-9]", "", (invoice.consignor_name or "").lower()),
        re.sub(r"[^a-z0-9]", "", (invoice.consignee_name or "").lower()),
    }
    party_names.discard("")
    if invoice.consignor_name and invoice.consignee_name:
        cnor_n = re.sub(r"[^a-z0-9]", "", invoice.consignor_name.lower())
        cnee_n = re.sub(r"[^a-z0-9]", "", invoice.consignee_name.lower())
        if cnor_n and cnor_n == cnee_n:
            issues.append("Consignor and consignee names are identical")

    if invoice.country_of_origin:
        country_norm = re.sub(r"[^a-z0-9]", "", invoice.country_of_origin.lower())
        if (
            country_norm in party_names
            or country_norm in {"consignee", "consignor", "buyer", "seller", "madein", "items", "noclass"}
            or any(party_norm and len(party_norm) >= 6 and party_norm in country_norm for party_norm in party_names)
        ):
            issues.append("Country of origin is invalid or matches party name")

    line_amount_sum = 0.0
    found_numeric_line_amount = False
    for index, item in enumerate(invoice.line_items, start=1):
        if item.quantity is not None and item.quantity <= 0:
            issues.append(f"Line item {index} quantity must be positive")
        if item.amount is None:
            issues.append(f"Line item {index} amount is missing")
        else:
            found_numeric_line_amount = True
            line_amount_sum += item.amount

    charge_sum = 0.0
    for index, charge in enumerate(invoice.additional_charges, start=1):
        amt = parse_locale_number(charge.get("amount") if isinstance(charge, dict) else None)
        if amt is None:
            issues.append(f"Additional charge {index} amount is not numeric")
        else:
            charge_sum += amt

    reconciliation = None
    if invoice.invoice_value is not None and found_numeric_line_amount:
        tax = invoice.tax_amount or 0.0
        freight = invoice.freight_charges or 0.0
        discount = invoice.discount or 0.0
        expected = line_amount_sum + charge_sum + tax + freight - discount
        # Also allow direct line sum + charge_sum if tax/freight are already inside charges
        expected_alt = line_amount_sum + charge_sum
        diff_main = round(expected - invoice.invoice_value, 2)
        diff_alt = round(expected_alt - invoice.invoice_value, 2)
        if abs(diff_alt) < abs(diff_main):
            expected = expected_alt
            difference = diff_alt
        else:
            difference = diff_main

        tolerance = max(0.02, abs(invoice.invoice_value) * 0.01)
        reconciliation = {
            "line_amount_sum": round(line_amount_sum, 2),
            "charge_sum": round(charge_sum, 2),
            "tax_amount": round(tax, 2),
            "freight_charges": round(freight, 2),
            "discount": round(discount, 2),
            "expected_total": round(expected, 2),
            "invoice_total": round(invoice.invoice_value, 2),
            "difference": difference,
            "within_tolerance": abs(difference) <= tolerance,
            "tolerance": round(tolerance, 2),
        }
        if abs(difference) > tolerance:
            issues.append(
                f"Total reconciliation mismatch: expected {expected:.2f}, invoice total {invoice.invoice_value:.2f}"
            )

    # Compute overall invoice confidence from required fields, field confidences, and checks
    base_conf = (4 - len(missing_required)) / 4.0
    if invoice.field_confidences:
        avg_fc = sum(invoice.field_confidences.values()) / len(invoice.field_confidences)
        score = 0.6 * base_conf + 0.4 * avg_fc
    else:
        score = base_conf
    if issues:
        score *= 0.75
    if reconciliation and reconciliation["within_tolerance"]:
        score = min(1.0, score + 0.1)
    overall_conf = round(max(0.0, min(1.0, score)), 4)
    invoice.confidence = overall_conf

    if issues:
        status = "REVIEW_REQUIRED"
    elif missing_required:
        status = "PARTIAL"
    else:
        status = "VALID"

    report = {
        "status": status,
        "issues": issues,
        "missing_required": missing_required,
        "reconciliation": reconciliation,
        "confidence": overall_conf,
    }
    return report, json.loads(invoice.model_dump_json())


def normalize_and_validate(raw_fields: dict[str, Any]) -> str:
    """Serialize normalized and validated invoice JSON."""
    _, normalized = validate_invoice(raw_fields)
    try:
        return CommercialInvoiceSchema(**normalized).model_dump_json()
    except Exception:
        return "{}"


def _clean_num_or_empty(val: Any) -> Any:
    if val in (None, ""):
        return ""
    try:
        num = float(val)
    except (TypeError, ValueError):
        return ""
    return int(num) if num.is_integer() else round(num, 6)


def format_custom_invoice_json(inv_or_data: dict[str, Any]) -> dict[str, Any]:
    """Serialize one canonical invoice into the requested `{"invoice": {...}}` JSON structure."""
    d = inv_or_data.get("data", inv_or_data)
    conf = inv_or_data.get("confidence", d.get("confidence", 0.0)) or 0.0

    raw_dt = d.get("invoice_date") or ""
    formatted_date = ""
    if raw_dt:
        m_iso = re.fullmatch(r"(\d{4})-(\d{2})-(\d{2})", str(raw_dt).strip())
        formatted_date = f"{m_iso.group(3)}.{m_iso.group(2)}.{m_iso.group(1)}" if m_iso else str(raw_dt)

    items_out: list[dict[str, Any]] = []
    for it in (d.get("line_items") or []):
        uom_val = str(it.get("unit") or "").strip()
        items_out.append({
            "cntry_of_orig": it.get("country_of_origin") or "",
            "unit_price": _clean_num_or_empty(it.get("unit_price")),
            "item_description": it.get("item_description") or "",
            "quantity": _clean_num_or_empty(it.get("quantity")),
            "item_value": _clean_num_or_empty(it.get("amount")),
            "item_code": it.get("product_code") or it.get("part_number") or "",
            "uom": uom_val.lower() if uom_val else "",
            "hsn": it.get("hs_code") or "",
        })

    pkgs = d.get("packages_count")
    pkgs_out: Any = int(pkgs) if pkgs not in (None, "") else ""

    return {
        "invoice": {
            "invoice_number": d.get("invoice_number") or "",
            "consignor_address": d.get("consignor_address") or "",
            "invoice_value": _clean_num_or_empty(d.get("invoice_value")),
            "invoice_currency": d.get("currency") or "",
            "consignor_name": d.get("consignor_name") or "",
            "invoice_date": formatted_date,
            "Consignee_Name": d.get("consignee_name") or "",
            "Consignee_Address": d.get("consignee_address") or "",
            "total_no_of_pkgs": pkgs_out,
            "country_of_origin": d.get("country_of_origin") or "",
            "incoterms": d.get("incoterms") or "",
            "terms_of_payment": d.get("terms_of_payment") or "",
            "confidence_score": f"{float(conf):.2f}",
            "items": items_out,
        }
    }


def format_custom_pipeline_output(result: dict[str, Any]) -> Any:
    """Format pipeline result as `{"invoice": ...}` (single) or list of `{"invoice": ...}` (multi)."""
    invoices = result.get("invoices") or []
    if not invoices:
        return format_custom_invoice_json({})
    if len(invoices) == 1:
        return format_custom_invoice_json(invoices[0])
    return [format_custom_invoice_json(inv) for inv in invoices]
