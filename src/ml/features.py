"""Engineered token, spatial, layout, and context features for traditional ML models."""

from __future__ import annotations

import re
from typing import Any
import numpy as np

RE_HS = re.compile(r"^\d{4}(?:\.\d{2}){1,2}$|^\d{6,10}$")
RE_CONTAINER = re.compile(r"^[A-Z]{4}\d{7}$", re.I)
RE_ECCN = re.compile(r"^[0-9][A-E][0-9]{3}$|^EAR99$", re.I)
RE_INCOTERM = re.compile(r"^(EXW|FCA|FAS|FOB|CFR|CIF|CPT|CIP|DAP|DPU|DDP)$", re.I)
RE_UOM = re.compile(r"^(PCS|NOS|KGS|KG|MTS|MT|BOX|CTN|CTNS|PLT|SET|SETS|LTR|MTR|EA|UNIT|UNITS)$", re.I)
RE_CURRENCY = re.compile(r"^(USD|EUR|CNY|RMB|INR|GBP|JPY|SGD|AUD|HKD|TWD|CAD|AED|\$|€|£|₹|¥)$", re.I)
RE_DATE = re.compile(r"^(\d{4}[-/.]\d{1,2}[-/.]\d{1,2}|\d{1,2}[-/.]\d{1,2}[-/.]\d{2,4}|\d{1,2}[-/][A-Za-z]{3}[-/]\d{2,4})$")
RE_NUMERIC = re.compile(r"^[$€£₹¥]?[\d.,]+$")
RE_DECIMAL = re.compile(r"^[$€£₹¥]?\d[\d.,]*[.,]\d{2}$")

ANCHOR_KEYWORDS = [
    "invoice", "inv", "commercial", "date", "total", "amount", "value", "po", "order",
    "currency", "consignor", "shipper", "exporter", "from", "consignee", "buyer",
    "bill", "sold", "ship", "importer", "address", "packages", "pack", "pkgs", "cartons",
    "gross", "net", "weight", "incoterms", "origin", "country", "eccn", "container",
    "hs", "hsn", "tariff", "cbm", "volume", "freight", "tracking", "awb", "bl",
    "item", "code", "part", "material", "description", "qty", "quantity",
    "uom", "unit", "price", "disc", "discount",
]

FEATURE_VERSION = "1.0"


def _kw_flags(text: str) -> list[float]:
    low = re.sub(r"[^a-z0-9]", "", (text or "").lower())
    return [1.0 if kw in low else 0.0 for kw in ANCHOR_KEYWORDS]


def extract_token_features(words: list[str], bboxes: list[list[int]]) -> np.ndarray:
    """Extract the 354-dim engineered feature vector per token (compatible with lgbm_booster.txt)."""
    n = len(words)
    if n == 0:
        return np.zeros((0, 354), dtype=np.float32)

    dec_flags = [bool(RE_DECIMAL.match(w)) for w in words]
    num_flags = [bool(RE_NUMERIC.match(w)) for w in words]

    rows: list[list[float]] = []
    for i in range(n):
        w = words[i]
        x0, y0, x1, y1 = bboxes[i]
        bw, bh = max(1, x1 - x0), max(1, y1 - y0)
        xc, yc = (x0 + x1) / 2.0, (y0 + y1) / 2.0

        prev_w = words[i - 1] if i > 0 else ""
        prev2_w = words[i - 2] if i > 1 else ""
        next_w = words[i + 1] if i + 1 < n else ""

        if i > 0:
            px0, py0, px1, py1 = bboxes[i - 1]
            prev_dx, prev_dy = float(x0 - px1), abs(yc - ((py0 + py1) / 2.0))
        else:
            prev_dx, prev_dy = 999.0, 999.0

        same_row_nums = [
            j for j in range(max(0, i - 15), min(n, i + 15))
            if abs(((bboxes[j][1] + bboxes[j][3]) / 2.0) - yc) <= 14 and num_flags[j]
        ]
        num_rank = float(same_row_nums.index(i)) if i in same_row_nums else -1.0
        row_num_count = float(len(same_row_nums))

        above_w, col_header_w, best_dy = "", "", 999.0
        for j in range(max(0, i - 80), i):
            bx0, by0, bx1, by1 = bboxes[j]
            dy = float(y0 - by1)
            if 0 <= dy < best_dy and abs(((bx0 + bx1) / 2.0) - xc) < 75:
                best_dy = dy
                above_w = words[j]
            if 10 <= dy <= 350 and abs(((bx0 + bx1) / 2.0) - xc) < 65:
                if any(k in words[j].lower() for k in ("qty", "price", "amount", "total", "hs", "desc", "item", "unit", "gross", "net", "pack")):
                    col_header_w = words[j]

        digits = sum(c.isdigit() for c in w)
        alphas = sum(c.isalpha() for c in w)
        length = max(1, len(w))

        base_feats = [
            x0 / 1000.0, y0 / 1000.0, x1 / 1000.0, y1 / 1000.0,
            xc / 1000.0, yc / 1000.0, bw / 1000.0, bh / 1000.0,
            i / max(1.0, float(n)), float(len(w)),
            digits / length, alphas / length,
            1.0 if w.isupper() else 0.0,
            1.0 if "." in w else 0.0,
            1.0 if "," in w else 0.0,
            1.0 if "-" in w or "/" in w else 0.0,
            1.0 if RE_HS.match(w) else 0.0,
            1.0 if RE_CONTAINER.match(w) else 0.0,
            1.0 if RE_ECCN.match(w) else 0.0,
            1.0 if RE_INCOTERM.match(w) else 0.0,
            1.0 if RE_UOM.match(w) else 0.0,
            1.0 if RE_CURRENCY.match(w) else 0.0,
            1.0 if RE_DATE.match(w) else 0.0,
            1.0 if num_flags[i] else 0.0,
            1.0 if dec_flags[i] else 0.0,
            num_rank, row_num_count,
            prev_dx / 1000.0, prev_dy / 1000.0, best_dy / 1000.0,
        ]
        rows.append(
            base_feats
            + _kw_flags(w)
            + _kw_flags(prev_w)
            + _kw_flags(prev2_w)
            + _kw_flags(next_w)
            + _kw_flags(above_w)
            + _kw_flags(col_header_w)
        )
    return np.array(rows, dtype=np.float32)


def token_to_crf_dict(words: list[str], bboxes: list[list[int]], i: int) -> dict[str, Any]:
    """Build rich string/boolean feature dict for CRF sequence tagging."""
    w = words[i]
    x0, y0, x1, y1 = bboxes[i]
    prev_w = words[i - 1] if i > 0 else "<BOS>"
    next_w = words[i + 1] if i + 1 < len(words) else "<EOS>"
    return {
        "bias": 1.0,
        "word.lower": w.lower(),
        "word.prefix3": w[:3].lower(),
        "word.suffix3": w[-3:].lower(),
        "word.isupper": w.isupper(),
        "word.isdigit": w.isdigit(),
        "word.has_digit": any(c.isdigit() for c in w),
        "word.len": len(w),
        "word.is_date": bool(RE_DATE.match(w)),
        "word.is_decimal": bool(RE_DECIMAL.match(w)),
        "word.is_hs": bool(RE_HS.match(w)),
        "word.is_curr": bool(RE_CURRENCY.match(w)),
        "word.is_uom": bool(RE_UOM.match(w)),
        "pos.x0_bin": round(x0 / 100),
        "pos.y0_bin": round(y0 / 100),
        "pos.w_bin": round((x1 - x0) / 50),
        "prev.lower": prev_w.lower(),
        "next.lower": next_w.lower(),
    }
