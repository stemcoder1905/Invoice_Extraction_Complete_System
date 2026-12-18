"""Shared text, number, and bounding-box normalization utilities."""

from __future__ import annotations

import re
from typing import Any, Optional

CJK_RE = re.compile(r"[\u4e00-\u9fff\u3400-\u4dbf\u3000-\u303f\uff00-\uffef]+")
DASH_TRANSLATION = str.maketrans({
    "\u2010": "-",
    "\u2011": "-",
    "\u2012": "-",
    "\u2013": "-",
    "\u2014": "-",
    "\u2015": "-",
    "\uff0d": "-",
})


def clean_unicode_dashes(text: str) -> str:
    """Normalize Unicode dashes and non-breaking spaces."""
    return (text or "").translate(DASH_TRANSLATION).replace("\xa0", " ")


def strip_cjk(text: str) -> str:
    """Remove CJK characters while normalizing full-width punctuation."""
    cleaned = clean_unicode_dashes(text)
    cleaned = cleaned.replace("\uff1a", ":").replace("\uffe5", "¥")
    return CJK_RE.sub("", cleaned).strip()


def clamp_coord(value: float | int, high: int = 1000) -> int:
    """Clamp a normalized coordinate into [0, high]."""
    return max(0, min(high, int(round(float(value)))))


def normalize_bbox(box: Any, width: float, height: float) -> list[int]:
    """Convert 2-point, 4-element, or 4-vertex polygon coordinates to 0..1000 bbox."""
    w = max(1.0, float(width))
    h = max(1.0, float(height))

    if isinstance(box, (list, tuple)):
        if len(box) == 4 and all(isinstance(v, (int, float)) for v in box):
            x0, y0, x1, y1 = [float(v) for v in box]
        elif len(box) == 2 and all(isinstance(p, (list, tuple)) and len(p) >= 2 for p in box):
            xs = [float(box[0][0]), float(box[1][0])]
            ys = [float(box[0][1]), float(box[1][1])]
            x0, y0, x1, y1 = min(xs), min(ys), max(xs), max(ys)
        elif len(box) == 2 and all(isinstance(v, (int, float)) for v in box):
            x0 = x1 = float(box[0])
            y0 = y1 = float(box[1])
        else:
            xs = [float(pt[0]) for pt in box]
            ys = [float(pt[1]) for pt in box]
            x0, y0, x1, y1 = min(xs), min(ys), max(xs), max(ys)
    else:
        raise TypeError(f"Unsupported bbox format: {type(box).__name__}")

    nx0 = clamp_coord((x0 / w) * 1000.0)
    ny0 = clamp_coord((y0 / h) * 1000.0)
    nx1 = max(nx0, clamp_coord((x1 / w) * 1000.0))
    ny1 = max(ny0, clamp_coord((y1 / h) * 1000.0))
    return [nx0, ny0, nx1, ny1]


def parse_locale_number(value: Any) -> Optional[float]:
    """Parse US, European (comma decimal), or Swiss apostrophe formatted numbers."""
    if value is None or value == "":
        return None
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)

    raw = clean_unicode_dashes(str(value)).strip()
    if not raw:
        return None
    # Fix OCR colon-before-cents artifact like "1,234:56"
    raw = re.sub(r"(\d),(\d{3}):(\d{2})\b", r"\1,\2.\3", raw)
    # Never merge multiple numbers separated by '/', 'x', '×', or spaces (e.g. "0.034/2.62", "34x28x9")
    if re.search(r"\d\s*[x×/]\s*\d", raw, re.I):
        return None
    m_first = re.search(r"-?\d[\d.,']*", raw)
    if not m_first:
        return None
    cleaned = m_first.group(0).replace("'", "")
    if not cleaned or cleaned in {"-", ".", ","}:
        return None

    # Handle multiple dots/commas cleanly
    if "," in cleaned and "." in cleaned:
        if cleaned.rfind(",") > cleaned.rfind("."):
            # European 1.234,56
            cleaned = cleaned.replace(".", "").replace(",", ".")
        else:
            # US 1,234.56
            cleaned = cleaned.replace(",", "")
    elif "," in cleaned:
        parts = cleaned.split(",")
        if len(parts[-1]) in (1, 2) and len(parts) <= 2:
            cleaned = parts[0] + "." + parts[1]
        elif len(parts[-1]) == 2 and all(len(p) == 3 for p in parts[1:-1]):
            cleaned = "".join(parts[:-1]) + "." + parts[-1]
        else:
            cleaned = "".join(parts)
    elif cleaned.count(".") > 1:
        parts = cleaned.split(".")
        if len(parts[-1]) <= 2:
            cleaned = "".join(parts[:-1]) + "." + parts[-1]
        else:
            cleaned = "".join(parts)

    try:
        return float(cleaned)
    except ValueError:
        return None
