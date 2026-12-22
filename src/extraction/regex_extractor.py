"""Clean UTF-8 multilingual and vendor-specific regex extractor."""

from __future__ import annotations

import re
from typing import Any, Optional

from src.extraction.normalizer import (
    detect_currency_in_text,
    normalize_country_of_origin,
    validate_candidate_for_field,
)
from src.utils.text_utils import clean_unicode_dashes, parse_locale_number
from src.validation.schema import CURRENCY_ALIASES, RECOGNIZED_INCOTERMS, is_valid_hs_code

FIELD_PATTERNS: dict[str, list[str]] = {
    "invoice_number": [
        r"(?:invoice|inv)[.\s]*(?:no|number|#)[.:;]?\s*([A-Z]{2,5}\s*-\s*[A-Z0-9]{4,14})",
        r"(?:invoice|billing\s*document|billing|shipment|doc|bill|tax\s*invoice|rechnung|factura|发票)\s*(?:no|number|nr|#|num|号)[.:;]?\s*(?:&?\s*date)?[.:;]?\s*[:#]?\s*((?=[A-Za-z0-9/-]*\d)[A-Za-z0-9][-A-Za-z0-9/]{3,24})",
        r"(?:inv[.\s]*no|document\s*number|ref[.\s]*no)[.:;]?\s*[:#]?\s*((?=[A-Za-z0-9/-]*\d)[A-Za-z0-9][-A-Za-z0-9/]{3,24})",
        r"^INVOICE\s+#?\s*((?=[A-Za-z0-9/-]*\d)[A-Za-z0-9][-A-Za-z0-9/]{3,24})",
        r"Intercompany\s+Billing[\s\S]{0,250}?Number/Date[\s\S]{0,200}?\b(\d{8,12})\b",
        r"Invoice\s+No\.[\s\S]{0,120}?\b(\d{8,12})\s+\d{7,12}\s+\d{8,12}\b",
        r"\b(?:Invoice|Billing)\s+(?:No|Doc|Document)\.?\b[^\d\n]{0,80}?(\d{7,12})\b",
    ],
    "invoice_date": [
        r"(?:date\s*(?:of\s+)?(?:issue|invoice|shipment|billing)|invoice\s*date|inv\.?\s*date)[:\s]+(\d{1,4}[-/.]\d{1,2}[-/.]\d{1,4})",
        r"(?:invoice\s*date|date\s*of\s*(?:invoice|issue)|issued?\s*on?)[:\s]*(\d{1,2}[/-][A-Za-z]{3,9}[/-]\d{2,4})",
        r"\b(\d{4}\s*年\s*\d{1,2}\s*月\s*\d{1,2}\s*日?)\b",
        r"\b(\d{1,2}[-/\s](?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*[-/,\s]+\d{2,4})\b",
        r"\b((?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+\d{1,2},?\s+\d{2,4})\b",
        r"(?:dated|date\s*of\s*issue)[:\s]*(\d{1,2}[-/.]\d{1,2}[-/.]\d{2,4})\b",
    ],
    "invoice_value": [
        r"(?:grand\s+total|invoice\s+(?:total|value|amount)|total\s+(?:net\s+)?(?:payable|value|amount|invoice)|amount\s+(?:due|payable)|final\s+amount|合计|总计)\s*(?:\([A-Z]{3}\))?[:\s]{0,15}(?:(?:US\$|USD|EUR|GBP|CNY|RMB|INR|SGD|AUD|HKD|TWD|[$€£¥₹])\s*){1,2}([\d.,']+[.,]\d{2})\b",
        r"(?:grand\s+total|invoice\s+(?:total|value|amount)|total\s+(?:net\s+)?(?:payable|value|amount|invoice)|amount\s+(?:due|payable)|final\s+amount|合计|总计)\s*(?:\([A-Z]{3}\))?[:\s]{0,10}([\d.,']+[.,]\d{2})\b",
        r"(?:total|final)\s*(?:price\s*net|amount|ext\.?\s*price)\s*(?:\[?[A-Z]{3}\]?)?[:\s$€£¥₹]{0,10}([\d.,']+[.,]\d{2})\b",
    ],
    "po_number": [
        r"(?:po|p\.?o\.?|customer\s*po|cust\s*po|purchase\s*order)\s*(?:#|number|no)?[.:;]?\s*[:#]?\s*((?=[A-Za-z0-9/-]*\d)[A-Za-z0-9][-A-Za-z0-9/]{2,24})",
        r"Order\s+No\.[\s\S]{0,120}?\b\d{8,12}\s+\d{7,12}\s+(\d{8,12})\b",
        r"(?:buyer'?s?\s*ref(?:erence)?)[:\s]+((?=[A-Za-z0-9/-]*\d)[A-Za-z0-9][-A-Za-z0-9/]{2,24})",
    ],
    "currency": [
        r"(?:currency|curr|cur|币种)[:\s]*([A-Za-z]{3}|[$€£¥₹]|RMB)",
    ],
    "packages_count": [
        r"(?:total\s+|no\.?\s*of\s*)?(?:packages?|cartons?|pallets?|pkgs?|ctn|件数)[:\s#]*(\d{1,5})\b",
        r"\b(\d{1,4})\s*(?:PALLETS|PACKAGES|CARTONS|PKGS|BOXES)\b",
    ],
    "gross_weight": [
        r"(?:total\s+)?(?:gross\s*(?:wt\.?|weight)|g\.?\s*/?\s*w\.?|毛重)(?:\s*\([^)]+\))?[:\s#]*([\d,]+(?:\.\d+)?)\s*(?:kgs?|lbs?|mt|g)?\b",
    ],
    "net_weight": [
        r"(?:total\s+)?(?:net\s*(?:wt\.?|weight)|n\.?\s*/?\s*w\.?|净重)(?:\s*\([^)]+\))?[:\s#]*([\d,]+(?:\.\d+)?)\s*(?:kgs?|lbs?|mt|g)?\b",
    ],
    "incoterms": [
        r"(?:inco\s*terms?|terms\s+of\s+delivery|delivery\s+terms)[:\s]*\b(EXW|FCA|FAS|FOB|CFR|CIF|CPT|CIP|DAP|DPU|DDP|DAT|DDU)\b",
        r"\b(EXW|FCA|FAS|FOB|CFR|CIF|CPT|CIP|DAP|DPU|DDP)\b",
    ],
    "terms_of_payment": [
        r"(?:terms\s+of\s+payment|payment\s*terms?)[:\s]+([A-Za-z0-9][A-Za-z0-9 /.,&-]{2,48})",
        r"\b(Payment\s+\d{1,3}\s+days|Net\s+\d{1,3}\s*(?:days)?|L/?C\s+at\s+sight|Cash\s+in\s+advance|No\s+Charge)\b",
    ],
    "country_of_origin": [
        r"(?:made\s*in|country\s*of\s*origin|origin\s+of\s+goods|c\.?o\.?o\.?|原产国)[:\s#-]+([A-Z]{2}|[A-Za-z][A-Za-z .'-]{2,40})",
    ],
    "eccn": [
        r"(?:ECCN|export\s*control\s*classification\s*number)[:\s]*((?=[A-Z0-9]*\d)[A-Z0-9]{5}|EAR99)\b",
    ],
    "container_number": [
        r"(?:container\s*(?:no\.?|number|#)|cntr\s*no\.?)[:\s#]*([A-Z]{4}\d{7})\b",
        r"\b([A-Z]{3}[UJZ]\d{7})\b",
    ],
    "hs_code": [
        r"(?:import\s+hs|export\s+hs|hts|hs\s*code|h\.?\s*s\.?\s*code|commodity\s*code|harmonized\s*code|tariff(?:\s*code)?|hsn(?:/sac)?|duty\s*tariff\s*code|海关编码)[:\s#-]*(\d{4}\s*[.-]?\s*\d{2}(?:\s*[.-]?\s*\d{2,5})?)",
    ],
    "cbm": [
        r"(?:cbm|cubic\s*meters?)[:\s]*([\d.]+)",
        r"GROSS\s*:?\s*([\d.]+)\s*/\s*[\d.]+",
    ],
    "freight_charges": [
        r"(?:freight(?:\s*charges|\s*cost)?|shipping\s*charges?)[:\s]*(?:USD|EUR|GBP|INR|CNY)?\s*[$€£¥₹]?\s*([\d,]+(?:\.\d{2})?)",
    ],
    "tracking_id": [
        r"(?:MAWB|HAWB|AWB|air\s*waybill|tracking)\s*(?:no|number|#)?[.:;]?\s*[:#]?\s*((?=[A-Z0-9-]*\d)[A-Z0-9 -]{6,20})",
    ],
}


def _apply_extra_vendor_rules(text: str, result: dict[str, Any]) -> None:
    """Apply multilingual and vendor-specific rules preserved from _regex_fallback.py."""
    if "invoice_number" not in result:
        m_osc = re.search(r"INVOICE\s+NO[^A-Z0-9]{1,8}([A-Z]{2,5}\s*-\s*[A-Z0-9]{4,14})", text[:1500], re.I)
        if m_osc:
            result["invoice_number"] = re.sub(r"\s+", "", m_osc.group(1))
        else:
            m_fvi = re.search(r"\b(FVI\d{2}\s*-\s*\d{3,6})\b", text[:2000], re.I)
            if m_fvi:
                result["invoice_number"] = re.sub(r"\s+", "", m_fvi.group(1))
            else:
                m_eu = re.search(r"(?:Rechnung|Beleg|Factura)\s*(?:Nr\.?|No\.?)?\s*[:#]?\s*([A-Z0-9/-]*\d{5,12})\b", text[:2500], re.I)
                if m_eu:
                    result["invoice_number"] = m_eu.group(1)

    if "invoice_date" not in result:
        m_cn = re.search(r"(\d{4})\s*年\s*(\d{1,2})\s*月\s*(\d{1,2})\s*日?", text[:2500])
        if m_cn:
            result["invoice_date"] = f"{m_cn.group(1)}-{int(m_cn.group(2)):02d}-{int(m_cn.group(3)):02d}"

    # Packing list case-weight pattern e.g. "1. Case 12.5 / 10.0 KG"
    case_weights = re.findall(r"\b\d+\.\s*Case\s+(\d+(?:\.\d+)?)\s*/\s*(\d+(?:\.\d+)?)\s*KG\b", text, re.I)
    if case_weights:
        result.setdefault("packages_count", str(len(case_weights)))
        result.setdefault("gross_weight", str(round(sum(float(g) for g, _ in case_weights), 3)))
        result.setdefault("net_weight", str(round(sum(float(n) for _, n in case_weights), 3)))

    # "GROSS : <cbm> / <gross_weight>" layout
    m_gross = re.search(r"GROSS\s*:?\s*([\d.]+)\s*/\s*([\d.]+)", text, re.I)
    if m_gross:
        result.setdefault("cbm", m_gross.group(1))
        result.setdefault("gross_weight", m_gross.group(2))

    if "invoice_value" not in result:
        m_yen_tot = re.search(r"TOTAL\s+AMOUNT[\s\S]{0,40}?[¥￥$€£]\s*([\d,]{1,12}\.\d{2})", text, re.I)
        if m_yen_tot:
            result["invoice_value"] = m_yen_tot.group(1)


def extract_regex_fields(text: str) -> dict[str, Any]:
    """Run clean UTF-8 regex and vendor rules to fill missing invoice fields."""
    norm_text = clean_unicode_dashes(text or "").replace("\uffe5", "¥")
    if not norm_text.strip():
        return {}

    sections = {
        "invoice_number": norm_text[:2000],
        "invoice_date": norm_text[:1800],
        "po_number": norm_text[:2000],
        "currency": norm_text[:2000],
        "country_of_origin": norm_text[:2500],
    }

    result: dict[str, Any] = {}
    for field, patterns in FIELD_PATTERNS.items():
        haystack = sections.get(field, norm_text)
        for pat in patterns:
            m = re.search(pat, haystack, re.I | re.M)
            if not m:
                continue
            val = re.sub(r"\s+", " ", m.group(1)).strip(" :#-")
            if field == "invoice_number":
                val = re.sub(r"\s*-\s*", "-", val)
            if field == "hs_code":
                val = is_valid_hs_code(val, allow_11=True) or ""
            elif field == "country_of_origin":
                val = normalize_country_of_origin(val, strict_iso=True) or ""
            elif field == "currency":
                val = CURRENCY_ALIASES.get(val.upper(), val.upper())
            elif field == "incoterms":
                val = val.upper() if val.upper() in RECOGNIZED_INCOTERMS else ""
            elif field == "tracking_id":
                val = re.sub(r"\s+", "", val)

            if val and validate_candidate_for_field(field, val):
                result[field] = val
                break

    _apply_extra_vendor_rules(norm_text, result)

    if "currency" not in result:
        detected = detect_currency_in_text(norm_text)
        if detected:
            result["currency"] = detected

    # Final validation pass
    for key in list(result.keys()):
        val_str = str(result[key])
        if key in {"invoice_value", "gross_weight", "net_weight", "cbm", "freight_charges"}:
            if parse_locale_number(val_str) is None:
                del result[key]
        elif not validate_candidate_for_field(key, val_str):
            del result[key]

    return result
