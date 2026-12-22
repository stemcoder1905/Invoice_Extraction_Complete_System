"""FastAPI invoice upload & extraction service (replaces insecure upload_app.py)."""

from __future__ import annotations

import shutil
import tempfile
from pathlib import Path
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse

from src.pipeline.hybrid_pipeline import HybridInvoicePipeline
from src.validation.schema import format_custom_pipeline_output

app = FastAPI(title="Invoice Extraction System", version="2.0.0")
_PIPELINE: HybridInvoicePipeline | None = None


def get_pipeline() -> HybridInvoicePipeline:
    global _PIPELINE
    if _PIPELINE is None:
        _PIPELINE = HybridInvoicePipeline()
    return _PIPELINE


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    return """<!doctype html>
<html><head><title>Invoice Extraction API</title></head>
<body style="font-family:Segoe UI,sans-serif;max-width:760px;margin:40px auto">
<h2>Commercial Invoice PDF / Image Extractor</h2>
<form action="/extract" method="post" enctype="multipart/form-data">
  <input type="file" name="file" accept=".pdf,.png,.jpg,.jpeg,.tif,.tiff" required />
  <button type="submit">Extract JSON</button>
</form>
</body></html>"""


@app.post("/extract")
async def extract_invoice(
    file: UploadFile = File(...),
    per_page: bool = False,
    canonical: bool = False,
) -> JSONResponse:
    suffix = Path(file.filename or "invoice.pdf").suffix.lower()
    if suffix not in {".pdf", ".png", ".jpg", ".jpeg", ".tif", ".tiff"}:
        raise HTTPException(status_code=400, detail=f"Unsupported file extension: {suffix}")

    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        shutil.copyfileobj(file.file, tmp)
        tmp_path = Path(tmp.name)

    try:
        result = get_pipeline().process_file(tmp_path, per_page=per_page)
        result["file_name"] = Path(file.filename or tmp_path.name).name
        payload = result if canonical else format_custom_pipeline_output(result)
        return JSONResponse(content=payload)
    finally:
        tmp_path.unlink(missing_ok=True)
