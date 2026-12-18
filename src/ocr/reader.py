"""Unified, lazy-OCR, rotated-page-aware PDF and image token reader."""

from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
from typing import Any, Optional
import numpy as np
import pymupdf
from PIL import Image, ImageOps

from src.utils.text_utils import clamp_coord, normalize_bbox, strip_cjk

SUPPORTED_IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}
CACHE_VERSION = 2
DEFAULT_CACHE_ROOT = Path(__file__).resolve().parents[2] / "training_data" / "ocr_cache"

_OCR_ENGINE: Any = None
_OCR_INIT_FAILED = False


def get_ocr_engine() -> Any:
    """Lazy-initialize RapidOCR only when OCR is actually needed."""
    global _OCR_ENGINE, _OCR_INIT_FAILED
    if _OCR_ENGINE is not None or _OCR_INIT_FAILED:
        return _OCR_ENGINE
    try:
        from rapidocr_onnxruntime import RapidOCR
        _OCR_ENGINE = RapidOCR()
    except Exception:
        try:
            from rapidocr import RapidOCR
            _OCR_ENGINE = RapidOCR()
        except Exception:
            _OCR_INIT_FAILED = True
            _OCR_ENGINE = None
    return _OCR_ENGINE


def _pdf_cache_key(path: Path) -> str:
    """Return a SHA-256 content hash so changed PDFs never reuse stale OCR results."""
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _is_valid_cached_page(data: Any) -> bool:
    if not isinstance(data, dict):
        return False
    if data.get("cache_version") not in (1, CACHE_VERSION):
        return False
    tokens = data.get("tokens")
    if not isinstance(tokens, list):
        return False
    for tok in tokens[:5]:
        if not isinstance(tok, dict) or "text" not in tok:
            return False
        box = tok.get("bbox") or tok.get("box")
        if not isinstance(box, list) or len(box) != 4:
            return False
    return True


def _load_page_cache(cache_file: Path) -> Optional[dict[str, Any]]:
    try:
        data = json.loads(cache_file.read_text(encoding="utf-8"))
        if not _is_valid_cached_page(data):
            return None
        return data
    except (OSError, ValueError, TypeError):
        return None


def _save_page_cache(cache_file: Path, page_data: dict[str, Any]) -> None:
    """Atomically persist OCR tokens and page metadata."""
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "cache_version": CACHE_VERSION,
        "source": page_data["source"],
        "tokens": page_data["tokens"],
        "text_quality": page_data.get("text_quality", {}),
        "width": page_data["width"],
        "height": page_data["height"],
        "rotation": page_data.get("rotation", 0),
    }
    temp_file = cache_file.with_suffix(cache_file.suffix + ".tmp")
    temp_file.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    temp_file.replace(cache_file)


def _ocr_result_items(result: Any) -> list[tuple[Any, str, float]]:
    if result is None:
        return []
    if hasattr(result, "boxes") and hasattr(result, "txts"):
        boxes = result.boxes if result.boxes is not None else []
        texts = result.txts if result.txts is not None else []
        scores = result.scores if result.scores is not None else []
        return [
            (boxes[i], str(texts[i]), float(scores[i]) if i < len(scores) else 0.9)
            for i in range(len(texts))
            if i < len(boxes)
        ]
    if isinstance(result, tuple):
        result = result[0]
    if not result:
        return []
    items = []
    for item in result:
        if not isinstance(item, (list, tuple)) or len(item) < 2:
            continue
        score = float(item[2]) if len(item) > 2 else 0.9
        items.append((item[0], str(item[1]), score))
    return items


def _run_ocr(image: np.ndarray) -> list[tuple[Any, str, float]]:
    engine = get_ocr_engine()
    if engine is None:
        return []
    try:
        return _ocr_result_items(engine(image))
    except Exception as exc:
        print(f"[OCR] RapidOCR error: {type(exc).__name__}: {exc}", flush=True)
        return []


def _split_ocr_text(text: str, box: list[int]) -> list[dict[str, Any]]:
    sub_words = text.split()
    if not sub_words:
        return []
    if len(sub_words) == 1:
        return [{"text": sub_words[0], "box": box, "bbox": box}]

    total_chars = sum(len(word) + (1 if idx < len(sub_words) - 1 else 0) for idx, word in enumerate(sub_words))
    curr_x = box[0]
    box_width = max(1, box[2] - box[0])
    tokens: list[dict[str, Any]] = []
    consumed = 0
    for idx, word in enumerate(sub_words):
        if idx == len(sub_words) - 1:
            word_end = box[2]
        else:
            consumed += len(word) + 1
            word_end = min(1000, box[0] + int(box_width * (consumed / max(1, total_chars))))
            word_end = max(curr_x + 1, word_end)
        word_box = [curr_x, box[1], word_end, box[3]]
        tokens.append({"text": word, "box": word_box, "bbox": word_box})
        curr_x = word_end
    return tokens


def _boxes_overlap(a: list[int], b: list[int], min_ratio: float = 0.45) -> bool:
    if not a or not b:
        return False
    ax_overlap = min(a[2], b[2]) - max(a[0], b[0])
    ay_overlap = min(a[3], b[3]) - max(a[1], b[1])
    if ax_overlap <= 0 or ay_overlap <= 0:
        return False
    overlap_area = ax_overlap * ay_overlap
    smaller_area = min(
        max(1, (a[2] - a[0]) * (a[3] - a[1])),
        max(1, (b[2] - b[0]) * (b[3] - b[1])),
    )
    return (overlap_area / smaller_area) >= min_ratio


def _deduplicate_tokens(native_tokens: list[dict], ocr_tokens: list[dict]) -> list[dict]:
    """Merge OCR tokens onto native tokens without duplicating overlapping words."""
    combined = list(native_tokens)
    for token in ocr_tokens:
        box = token["bbox"]
        txt_norm = strip_cjk(token["text"]).lower()
        overlaps_native = any(
            _boxes_overlap(box, native["bbox"], min_ratio=0.55)
            and (
                strip_cjk(native["text"]).lower() == txt_norm
                or txt_norm in strip_cjk(native["text"]).lower()
                or strip_cjk(native["text"]).lower() in txt_norm
            )
            for native in native_tokens
        )
        if overlaps_native:
            continue
        combined.append(token)
    return combined


def calculate_page_text_quality(
    tokens: list[dict],
    width: float,
    height: float,
    drawing_count: int = 0,
) -> dict[str, Any]:
    if not tokens:
        return {
            "score": 0.0,
            "word_count": 0,
            "character_count": 0,
            "coverage": 0.0,
            "line_count": 0,
            "printable_ratio": 0.0,
            "low_confidence_ratio": 1.0,
            "drawing_count": drawing_count,
        }

    texts = [strip_cjk(str(token.get("text", ""))) for token in tokens]
    texts = [text for text in texts if text]
    character_count = sum(len(text) for text in texts)
    word_count = len(texts)
    printable_chars = sum(
        1 for text in texts for ch in text
        if ch.isalnum() or ch.isspace() or ch in "/-.,:#%&()@$€£¥₹"
    )
    total_chars = max(1, sum(len(text) for text in texts))
    printable_ratio = printable_chars / total_chars

    line_rows = set()
    occupied = set()
    confidences = []
    for token in tokens:
        box = token.get("bbox") or token.get("box")
        if not box or len(box) != 4:
            continue
        x0, y0, x1, y1 = box
        line_rows.add(round((y0 + y1) / 20))
        gx0, gy0 = clamp_coord(x0 / 10, 99), clamp_coord(y0 / 10, 99)
        gx1, gy1 = max(gx0, clamp_coord(x1 / 10, 99)), max(gy0, clamp_coord(y1 / 10, 99))
        for gy in range(gy0, gy1 + 1):
            for gx in range(gx0, gx1 + 1):
                occupied.add((gx, gy))
        conf = token.get("confidence")
        if conf is not None:
            confidences.append(float(conf))

    coverage = len(occupied) / 10000.0
    line_count = len(line_rows)
    character_score = min(character_count / 500.0, 1.0)
    word_score = min(word_count / 25.0, 1.0)
    coverage_score = min(coverage / 0.12, 1.0)
    line_score = min(line_count / 8.0, 1.0)
    confidence_score = sum(confidences) / len(confidences) if confidences else 0.95
    low_confidence_ratio = (
        sum(c < 0.75 for c in confidences) / len(confidences) if confidences else 0.0
    )

    score = (
        0.24 * character_score
        + 0.20 * word_score
        + 0.18 * coverage_score
        + 0.16 * line_score
        + 0.14 * printable_ratio
        + 0.08 * confidence_score
    )
    if drawing_count >= 8 and coverage < 0.08:
        score *= 0.75
    if low_confidence_ratio >= 0.30:
        score *= 0.85

    return {
        "score": round(max(0.0, min(1.0, score)), 4),
        "word_count": word_count,
        "character_count": character_count,
        "coverage": round(coverage, 4),
        "line_count": line_count,
        "printable_ratio": round(printable_ratio, 4),
        "low_confidence_ratio": round(low_confidence_ratio, 4),
        "drawing_count": drawing_count,
    }


def _is_visually_blank(image: Image.Image) -> bool:
    gray = np.asarray(image.convert("L"))
    if gray.size == 0:
        return True
    dark_ratio = float(np.count_nonzero(gray < 235)) / float(gray.size)
    contrast = float(gray.std())
    return dark_ratio < 0.0005 and contrast < 2.0


def _render_page_image(page: pymupdf.Page, dpi: int = 100) -> Image.Image:
    """Render a PyMuPDF page image cleanly (PyMuPDF already honors page.rotation)."""
    pix = page.get_pixmap(dpi=dpi, alpha=False)
    return Image.open(io.BytesIO(pix.tobytes("png"))).convert("RGB")


def _extract_image_tokens(image: Image.Image, page_number: int = 1) -> tuple[list[dict], Image.Image]:
    image = ImageOps.exif_transpose(image).convert("RGB")
    img_array = np.asarray(image)
    tokens: list[dict[str, Any]] = []
    height, width = image.height, image.width
    for box, text, confidence in _run_ocr(img_array):
        if float(confidence) < 0.35:
            continue
        clean_txt = strip_cjk(text)
        if not clean_txt:
            continue
        try:
            norm_box = normalize_bbox(box, width, height)
        except (IndexError, TypeError, ValueError):
            continue
        for token in _split_ocr_text(clean_txt, norm_box):
            token["confidence"] = round(max(0.0, min(1.0, float(confidence))), 4)
            token["page"] = page_number
            tokens.append(token)
    tokens.sort(key=lambda t: (t["bbox"][1], t["bbox"][0]))
    return tokens, image


def extract_document_tokens(
    file_path: str | Path,
    use_cache: bool = True,
    render_images: bool = False,
    preview_dpi: int = 100,
    ocr_dpi: int = 220,
    cache_root: Path = DEFAULT_CACHE_ROOT,
) -> list[dict[str, Any]]:
    """Extract normalized tokens for each page of a PDF or image.

    - Uses lazy RapidOCR initialization (no startup cost on digital PDFs or cache hits).
    - Avoids rendering preview PNGs unless `render_images=True` or OCR is triggered.
    - Uses SHA-256 content-addressed page caching under `cache_root`.
    """
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Invoice file not found: {file_path}")

    if path.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS:
        with Image.open(path) as source_image:
            tokens, page_image = _extract_image_tokens(source_image, page_number=1)
        return [{
            "page": 1,
            "source": "rapidocr" if tokens else "ocr_no_text",
            "tokens": tokens,
            "image": page_image if render_images else None,
            "width": page_image.width,
            "height": page_image.height,
            "rotation": 0,
        }]

    cache_dir: Optional[Path] = None
    if use_cache:
        cache_dir = cache_root / _pdf_cache_key(path)

    doc = pymupdf.open(str(path))
    pages_data: list[dict[str, Any]] = []
    try:
        for page_num, page in enumerate(doc):
            page_number = page_num + 1
            cache_file = cache_dir / f"page_{page_number:04d}.json" if cache_dir else None
            cached = _load_page_cache(cache_file) if cache_file else None

            if cached is not None:
                page_image = _render_page_image(page, dpi=preview_dpi) if render_images else None
                pages_data.append({
                    "page": page_number,
                    "source": cached.get("source", "cache"),
                    "tokens": cached.get("tokens", []),
                    "image": page_image,
                    "width": page_image.width if page_image else cached.get("width", int(page.rect.width or 1)),
                    "height": page_image.height if page_image else cached.get("height", int(page.rect.height or 1)),
                    "rotation": cached.get("rotation", int(getattr(page, "rotation", 0) or 0)),
                    "text_quality": cached.get("text_quality", {}),
                })
                continue

            width, height = float(page.rect.width or 1), float(page.rect.height or 1)
            native_tokens: list[dict[str, Any]] = []
            for word in page.get_text("words"):
                if len(word) < 5:
                    continue
                x0, y0, x1, y1, text = word[:5]
                clean_txt = strip_cjk(str(text))
                if not clean_txt:
                    continue
                norm_bbox = normalize_bbox([x0, y0, x1, y1], width, height)
                native_tokens.append({
                    "text": clean_txt,
                    "box": norm_bbox,
                    "bbox": norm_bbox,
                    "confidence": 0.95,
                    "page": page_number,
                })
            native_tokens.sort(key=lambda t: (t["bbox"][1], t["bbox"][0]))

            try:
                drawing_count = len(page.get_drawings())
            except (AttributeError, TypeError, ValueError):
                drawing_count = 0

            text_quality = calculate_page_text_quality(
                native_tokens, width, height, drawing_count=drawing_count
            )

            page_image: Optional[Image.Image] = None
            if text_quality["score"] < 0.58:
                preview_img = _render_page_image(page, dpi=preview_dpi)
                if _is_visually_blank(preview_img):
                    tokens = native_tokens
                    source = "blank_page" if not native_tokens else "pymupdf"
                    text_quality["blank_page_skipped"] = True
                else:
                    ocr_image = _render_page_image(page, dpi=ocr_dpi)
                    img_array = np.asarray(ocr_image)
                    ocr_tokens: list[dict[str, Any]] = []
                    for box, text, confidence in _run_ocr(img_array):
                        if float(confidence) < 0.35:
                            continue
                        clean_txt = strip_cjk(text)
                        if not clean_txt:
                            continue
                        try:
                            norm_box = normalize_bbox(box, ocr_image.width, ocr_image.height)
                        except (IndexError, TypeError, ValueError):
                            continue
                        for token in _split_ocr_text(clean_txt, norm_box):
                            token["confidence"] = round(max(0.0, min(1.0, float(confidence))), 4)
                            token["page"] = page_number
                            ocr_tokens.append(token)
                    tokens = _deduplicate_tokens(native_tokens, ocr_tokens)
                    source = "pymupdf+rapidocr" if native_tokens else "rapidocr"
                    text_quality["blank_page_skipped"] = False
                if render_images:
                    page_image = preview_img
            else:
                tokens = native_tokens
                source = "pymupdf"
                if render_images:
                    page_image = _render_page_image(page, dpi=preview_dpi)

            tokens.sort(key=lambda t: (t["bbox"][1], t["bbox"][0]))
            text_quality["ocr_triggered"] = text_quality["score"] < 0.58
            text_quality["ocr_confidence"] = round(
                sum(t.get("confidence", 0.0) for t in tokens) / max(1, len(tokens)), 4
            )
            page_data = {
                "page": page_number,
                "source": source,
                "tokens": tokens,
                "image": page_image,
                "width": page_image.width if page_image else int(round(width)),
                "height": page_image.height if page_image else int(round(height)),
                "rotation": int(getattr(page, "rotation", 0) or 0),
                "text_quality": text_quality,
            }
            pages_data.append(page_data)
            if cache_file:
                _save_page_cache(cache_file, page_data)

        return pages_data
    finally:
        doc.close()
