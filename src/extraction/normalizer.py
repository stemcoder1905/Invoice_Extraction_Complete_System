"""Field validation, disambiguation, and normalization utilities."""

from __future__ import annotations

import re
from typing import Optional

from src.utils.text_utils import parse_locale_number
from src.validation.schema import (
    CURRENCY_ALIASES,
    RECOGNIZED_CURRENCIES,
    RECOGNIZED_INCOTERMS,
    is_valid_hs_code,
    parse_date_string,
)

COUNTRY_NAME_MAP: dict[str, str] = {
    "cn": "CN", "prc": "CN", "china": "CN", "peoples republic of china": "CN",
    "tw": "TW", "taiwan": "TW",
    "us": "US", "usa": "US", "u.s.a": "US", "u.s.a.": "US", "united states": "US",
    "united states of america": "US",
    "gb": "GB", "uk": "GB", "united kingdom": "GB", "great britain": "GB",
    "de": "DE", "germany": "DE",
    "in": "IN", "india": "IN",
    "jp": "JP", "japan": "JP",
    "kr": "KR", "south korea": "KR", "korea": "KR", "republic of korea": "KR",
    "sg": "SG", "singapore": "SG",
    "hk": "HK", "hong kong": "HK",
    "vn": "VN", "vietnam": "VN",
    "my": "MY", "malaysia": "MY",
    "th": "TH", "thailand": "TH",
    "id": "ID", "indonesia": "ID",
    "ph": "PH", "philippines": "PH",
    "fr": "FR", "france": "FR",
    "it": "IT", "italy": "IT",
    "es": "ES", "spain": "ES",
    "nl": "NL", "netherlands": "NL",
    "ch": "CH", "switzerland": "CH",
    "be": "BE", "belgium": "BE",
    "at": "AT", "austria": "AT",
    "se": "SE", "sweden": "SE",
    "no": "NO", "norway": "NO",
    "dk": "DK", "denmark": "DK",
    "fi": "FI", "finland": "FI",
    "pl": "PL", "poland": "PL",
    "cz": "CZ", "czech republic": "CZ", "czechia": "CZ",
    "sk": "SK", "slovakia": "SK",
    "hu": "HU", "hungary": "HU",
    "ie": "IE", "ireland": "IE",
    "pt": "PT", "portugal": "PT",
    "bg": "BG", "bulgaria": "BG",
    "ro": "RO", "romania": "RO",
    "mx": "MX", "mexico": "MX",
    "ca": "CA", "canada": "CA",
    "br": "BR", "brazil": "BR",
    "au": "AU", "australia": "AU",
    "nz": "NZ", "new zealand": "NZ",
    "ae": "AE", "uae": "AE", "united arab emirates": "AE",
    "sa": "SA", "saudi arabia": "SA",
    "za": "ZA", "south africa": "ZA",
    "tr": "TR", "turkey": "TR",
}

VALID_ISO2_COUNTRIES = set(COUNTRY_NAME_MAP.values())

BAD_COUNTRY_TOKENS = {
    "of", "goods", "origin", "country", "item", "items", "destination",
    "code", "unknown", "madein", "noclass", "only", "temdetail", "ea", "each",
    "no", "po", "ship", "via", "point", "port", "from", "to", "see", "below",
    "consignee", "consignor", "buyer", "seller", "quantity",
}

HEADER_NOISE_RE = re.compile(
    r"^(?:original|copy|invoice|shipment|date|no\.?|number|num|mawb|hawb|tracking|"
    r"bill\s+of|weight|net|gross|quantity|uom|unit|price|value|amount|tax\s+point|"
    r"of\s+goods|reference|seller|buyer|inco1|inco2|sales\s+no|\([a-z\s]+\))$",
    re.I,
)


def extract_date_candidates(value: str) -> list[str]:
    """Extract plausible date tokens from text."""
    text = (value or "").strip(" :#")
    patterns = (
        r"\b\d{4}[-/.]\d{1,2}[-/.]\d{1,2}\b",
        r"\b\d{1,2}[-/.]\d{1,2}[-/.]\d{2,4}\b",
        r"\b\d{1,2}[-/. ][A-Za-z]{3,9}[-/. ,]+\d{2,4}\b",
        r"\b[A-Za-z]{3,9}[-/. ]+\d{1,2},?\s+\d{2,4}\b",
        r"\b\d{8}\b",
    )
    found: list[str] = []
    for pat in patterns:
        for match in re.findall(pat, text, re.I):
            if parse_date_string(match) is not None:
                found.append(match)
    return list(dict.fromkeys(found))


def normalize_country_of_origin(value: str, strict_iso: bool = True) -> Optional[str]:
    """Normalize explicit country names or uppercase 2-letter ISO codes."""
    if not value:
        return None
    text = re.sub(r"[:#'`\u2019]", "", re.sub(r"[:#]", " ", str(value))).strip(" .,-")
    if not text or len(text) > 60:
        return None
    low = re.sub(r"\s+", " ", text.lower()).strip(" .")
    if low in BAD_COUNTRY_TOKENS:
        return None
    if low in COUNTRY_NAME_MAP:
        if len(low) == 2 and strict_iso and text != text.upper():
            return None
        return COUNTRY_NAME_MAP[low]
    if strict_iso:
        if re.fullmatch(r"[A-Z]{2}", text) and text in VALID_ISO2_COUNTRIES:
            return text
    return None


def detect_currency_in_text(text: str, priority_snippets: Optional[list[str]] = None) -> Optional[str]:
    """Detect invoice currency from prioritized total/header snippets before document-wide text.

    Explicitly distinguishes USD vs SGD, AUD, HKD, TWD, CAD, NZD instead of treating every `$` as USD.
    """
    snippets = [s for s in (priority_snippets or []) if s] + [text]
    for idx, chunk in enumerate(snippets):
        # 1. Check explicit 3-letter ISO currency codes first
        m_iso = re.search(
            r"\b(USD|EUR|GBP|INR|CNY|RMB|JPY|SGD|AUD|HKD|TWD|CAD|CHF|AED|SAR|MYR|THB|KRW|VND|NZD|SEK|NOK|DKK|PLN|CZK|ZAR|BRL|MXN)\b",
            chunk,
        )
        if m_iso:
            code = m_iso.group(1).upper()
            return CURRENCY_ALIASES.get(code, code)

        # 2. Check prefixed dollar symbols before bare `$`
        for pat, curr in (
            (r"\bS\$\s*\d|\bSGD\b", "SGD"),
            (r"\bA(?:U)?\$\s*\d|\bAUD\b", "AUD"),
            (r"\bHK\$\s*\d|\bHKD\b", "HKD"),
            (r"\bNT\$\s*\d|\bTWD\b", "TWD"),
            (r"\bC(?:A)?\$\s*\d|\bCAD\b", "CAD"),
            (r"\bNZ\$\s*\d|\bNZD\b", "NZD"),
            (r"\bUS\$\s*\d|\bUSD\b", "USD"),
            (r"\u20ac|\bEuro\b", "EUR"),
            (r"\u00a3|\bSterling\b", "GBP"),
            (r"\u20b9|\bRs\.?\s*\d|\bRupees\b", "INR"),
            (r"\uffe5|\bRMB\b", "CNY"),
        ):
            if re.search(pat, chunk, re.I):
                return curr

        # 3. Bare `$` only if followed/preceded by an amount and not matched above
        if idx == 0 and re.search(r"(?<![A-Za-z])\$\s*\d[\d,.]*", chunk):
            return "USD"

    if re.search(r"(?<![A-Za-z])\$\s*\d[\d,.]*", text):
        return "USD"
    return None


def validate_candidate_for_field(field: str, val: str) -> bool:
    """Validate whether a candidate value matches expected syntax for a canonical field."""
    v = (val or "").strip(" :#-()")
    vl = v.lower()
    if len(v) < 1 or HEADER_NOISE_RE.match(vl):
        return False

    reject_substrings = (
        "mawb", "hawb", "tracking", "weight per", "quantity", "tax point",
        "of goods", "reference", "license", "exception", "decision",
        "destination", "item used", "page", "insurance", "terms", "inco1", "inco2",
        "contract number", "ims code", "order no", "bank detail",
    )
    if field not in {"tracking_id"} and any(k in vl for k in reject_substrings):
        return False

    if field in {"invoice_date", "due_date"}:
        return bool(extract_date_candidates(v))

    if field in {"invoice_number", "po_number", "reference_number"}:
        if not re.search(r"[A-Za-z0-9]", v):
            return False
        if parse_date_string(v) is not None and not re.search(r"[A-Za-z]", v):
            return False
        if "," in v or re.search(r"\d\.\d{1,2}$", v):
            return False
        if field == "po_number" and any(
            w in vl for w in ("unit", "level", "tower", "floor", "road", "street", "plot", "block")
        ):
            return False
        if re.fullmatch(r"[\d/-]+", v):
            return 4 <= len(v) <= 32
        return bool(re.search(r"\d", v)) and "." not in v and 3 <= len(v) <= 32

    if field == "tracking_id":
        return bool(re.search(r"\d{5,}", v)) and "page" not in vl

    if field in {"invoice_value", "subtotal", "tax_amount", "discount", "freight_charges"}:
        num = parse_locale_number(v)
        # Reject pure 8-12 digit tracking/ID integers mistaken for monetary amounts when unformatted
        if re.fullmatch(r"\d{8,}", v):
            return False
        return num is not None and num > 0 and bool(re.search(r"\d", v))

    if field == "packages_count":
        m_num = re.search(r"\b(\d{1,5})\b", v)
        return bool(m_num) and 1 <= int(m_num.group(1)) < 50000 and "." not in v and "x" not in vl

    if field in {"gross_weight", "net_weight"}:
        num = parse_locale_number(v)
        return num is not None and num > 0

    if field == "country_of_origin":
        return ":" not in val and normalize_country_of_origin(v, strict_iso=True) is not None

    if field == "hs_code":
        return is_valid_hs_code(v) is not None

    if field == "currency":
        norm_c = CURRENCY_ALIASES.get(v.upper(), re.sub(r"[^A-Z]", "", v.upper()))
        return norm_c in RECOGNIZED_CURRENCIES

    if field == "container_number":
        return bool(re.fullmatch(r"[A-Z]{3}[UJZ]\d{7}", re.sub(r"\s+", "", v.upper())))

    if field == "terms_of_payment":
        if any(bad in vl for bad in ("freight term", "delivery term", "incoterm", "transaction type", "bill of lading")):
            return False
        return 3 <= len(v) <= 60 and bool(re.search(r"[A-Za-z]", v))

    if field == "incoterms":
        code = re.sub(r"[^A-Za-z]", "", v).upper()[:3]
        return code in RECOGNIZED_INCOTERMS

    return True


def deduplicate_repeated_text(text: str) -> str:
    """Collapse repeated n-grams (e.g., 'ACME LTD ACME LTD ACME LTD') caused by multi-page joins."""
    if not text:
        return ""
    cleaned = re.sub(r"\s+", " ", text).strip(" ,-:")
    words = cleaned.split()
    if len(words) >= 4:
        # Try collapsing exact contiguous half-repeats or shorter phrase repeats
        for span in range(len(words) // 2, 1, -1):
            phrase = " ".join(words[:span])
            if phrase and cleaned.lower().count(phrase.lower()) >= 2:
                # Keep first occurrence if the whole string is mainly repeats of this phrase
                stripped = re.sub(re.escape(phrase), "", cleaned, flags=re.I).strip(" ,.-:")
                if len(stripped) < len(phrase) * 0.5:
                    return phrase
    return cleaned
