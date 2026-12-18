"""LayoutLMv3 extractor wrapper (delegates to src.ml.layoutlmv3)."""

from __future__ import annotations

from pathlib import Path
from typing import Optional
from PIL import Image

from src.ml.layoutlmv3 import LayoutLMv3InvoiceExtractor as _CoreLayoutLMv3


class LayoutLMv3InvoiceExtractor(_CoreLayoutLMv3):
    """Backward-compatible wrapper supporting sliding windows and PyTorch/ONNX backends."""

    def __init__(self, model_dir: Optional[str | Path] = None, use_gpu: bool = False):
        super().__init__(model_dir=model_dir, prefer_onnx=True, require_weights=False)

    def extract_entities(self, tokens: list[dict], page_image: Image.Image) -> dict[str, str]:
        if not self.available:
            return {}
        fields, _, _ = super().extract_entities(tokens, page_image)
        return {k: str(v) for k, v in fields.items()}
