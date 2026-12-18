"""Universal extractor combining LayoutLMv3 (when weights exist) and spatial aliases."""

from __future__ import annotations

from pathlib import Path
from typing import Optional
from PIL import Image

from src.extraction.spatial_extractor import group_tokens_into_cells, spatial_extract_header_fields
from src.ml.layoutlmv3 import LayoutLMv3InvoiceExtractor


class UniversalInvoiceExtractor:
    """Unified extractor wrapper preserving step3_universal_extractor API."""

    def __init__(self, model_dir: Optional[str | Path] = None, use_gpu: bool = False):
        self.lm_extractor = LayoutLMv3InvoiceExtractor(
            model_dir=model_dir, prefer_onnx=True, require_weights=False
        )

    def extract_entities(self, tokens: list[dict], page_image: Optional[Image.Image] = None) -> dict[str, str]:
        cells = group_tokens_into_cells(tokens)
        spatial_fields, _ = spatial_extract_header_fields(cells)
        out = {k: str(v) for k, v in spatial_fields.items()}
        if self.lm_extractor.available and page_image is not None:
            lm_fields, _, _ = self.lm_extractor.extract_entities(tokens, page_image)
            for k, v in lm_fields.items():
                if v and k not in out:
                    out[k] = str(v)
        return out
