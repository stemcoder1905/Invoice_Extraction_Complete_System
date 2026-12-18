"""Consistent model registry, weight validation, and versioning under models/."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODELS_ROOT = PROJECT_ROOT / "models"
LAYOUTLMV3_DIR = MODELS_ROOT / "layoutlmv3"
LIGHTGBM_DIR = MODELS_ROOT / "lightgbm"
CRF_DIR = MODELS_ROOT / "crf"
METADATA_DIR = MODELS_ROOT / "metadata"


class MissingModelWeightsError(FileNotFoundError):
    """Raised when a model directory exists (e.g. configs only) without actual weights."""


def ensure_model_dirs() -> None:
    for d in (MODELS_ROOT, LAYOUTLMV3_DIR, LIGHTGBM_DIR, CRF_DIR, METADATA_DIR):
        d.mkdir(parents=True, exist_ok=True)


def has_pytorch_weights(model_dir: Path) -> bool:
    if not model_dir.is_dir():
        return False
    return any(
        (model_dir / fname).is_file() and (model_dir / fname).stat().st_size > 0
        for fname in ("model.safetensors", "pytorch_model.bin")
    )


def has_onnx_weights(model_dir: Path) -> bool:
    if not model_dir.is_dir():
        return False
    return any(
        (model_dir / fname).is_file() and (model_dir / fname).stat().st_size > 0
        for fname in ("model_quantized.onnx", "model.onnx")
    )


def resolve_layoutlmv3_model(prefer_onnx: bool = False) -> tuple[Optional[Path], str]:
    """Find a loadable LayoutLMv3 checkpoint with verified weights on disk.

    Returns `(path, backend)` where backend is `'onnx'`, `'pytorch'`, or `'none'`.
    Never treats config-only directories as loadable models.
    """
    candidates_onnx = [
        LAYOUTLMV3_DIR / "onnx_int8",
        LAYOUTLMV3_DIR / "onnx_fp32",
        PROJECT_ROOT / "layoutlmv3_onnx_int8",
        PROJECT_ROOT / "layoutlmv3_onnx_fp32",
        PROJECT_ROOT / "layoutlmv3_customs_onnx_fp32",
    ]
    candidates_pt = [
        LAYOUTLMV3_DIR / "best_model",
        LAYOUTLMV3_DIR,
        PROJECT_ROOT / "layoutlmv3_customs_cpu_ckpt" / "best_model",
    ]

    if prefer_onnx:
        for p in candidates_onnx:
            if has_onnx_weights(p):
                return p, "onnx"
        for p in candidates_pt:
            if has_pytorch_weights(p):
                return p, "pytorch"
    else:
        for p in candidates_pt:
            if has_pytorch_weights(p):
                return p, "pytorch"
        for p in candidates_onnx:
            if has_onnx_weights(p):
                return p, "onnx"

    return None, "none"


def resolve_lightgbm_extractor() -> tuple[Optional[Path], Optional[Path]]:
    """Resolve consistent LightGBM booster (.txt) and metadata (.json) paths."""
    pairs = [
        (LIGHTGBM_DIR / "token_extractor.txt", LIGHTGBM_DIR / "token_extractor_meta.json"),
        (MODELS_ROOT / "lgbm_booster.txt", MODELS_ROOT / "lgbm_meta.json"),
    ]
    for model_path, meta_path in pairs:
        if model_path.is_file() and model_path.stat().st_size > 0 and meta_path.is_file():
            return model_path, meta_path
    return None, None


def resolve_lightgbm_splitter() -> Optional[Path]:
    """Resolve LightGBM page-splitter booster (.txt)."""
    for p in (LIGHTGBM_DIR / "page_splitter.txt", PROJECT_ROOT / "lgbm_splitter.txt"):
        if p.is_file() and p.stat().st_size > 0:
            return p
    return None


def resolve_crf_model() -> Optional[Path]:
    """Resolve CRF model file if trained."""
    p = CRF_DIR / "invoice_crf.joblib"
    if p.is_file() and p.stat().st_size > 0:
        return p
    return None


def save_model_metadata(name: str, payload: dict[str, Any]) -> Path:
    """Save versioned model training/evaluation metadata under models/metadata/."""
    METADATA_DIR.mkdir(parents=True, exist_ok=True)
    record = {
        "model_name": name,
        "updated_at_utc": datetime.now(timezone.utc).isoformat(),
        **payload,
    }
    out_path = METADATA_DIR / f"{name}.json"
    out_path.write_text(json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8")
    return out_path


def get_model_inventory() -> dict[str, Any]:
    """Return a diagnostic inventory of all available/missing model weights."""
    lm_path, lm_backend = resolve_layoutlmv3_model(prefer_onnx=False)
    lm_onnx_path, lm_onnx_backend = resolve_layoutlmv3_model(prefer_onnx=True)
    lgb_model, lgb_meta = resolve_lightgbm_extractor()
    splitter = resolve_lightgbm_splitter()
    crf_path = resolve_crf_model()

    return {
        "layoutlmv3_pytorch": str(lm_path) if lm_backend == "pytorch" and lm_path else None,
        "layoutlmv3_onnx": str(lm_onnx_path) if lm_onnx_backend == "onnx" and lm_onnx_path else None,
        "lightgbm_extractor": str(lgb_model) if lgb_model else None,
        "lightgbm_extractor_meta": str(lgb_meta) if lgb_meta else None,
        "lightgbm_splitter": str(splitter) if splitter else None,
        "crf_extractor": str(crf_path) if crf_path else None,
    }
