"""FastAPI invoice upload UI & JSON API server."""

from __future__ import annotations

import uvicorn

if __name__ == "__main__":
    uvicorn.run("src.pipeline.api:app", host="127.0.0.1", port=8080, reload=False)
