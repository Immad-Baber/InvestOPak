"""Standalone FastAPI application for InvestOPak Module 2: News Intelligence & Sentiment Analysis.

Runs completely independently of the main InvestOPak backend:
    uvicorn api.app:app --reload --port 8002
"""

from __future__ import annotations

import sys
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

# Ensure module root is importable when launched via `uvicorn api.app:app`
_MODULE_ROOT = str(Path(__file__).resolve().parent.parent)
if _MODULE_ROOT not in sys.path:
    sys.path.insert(0, _MODULE_ROOT)

from api.router import router as module2_router  # noqa: E402


def create_app() -> FastAPI:
    application = FastAPI(
        title="InvestOPak Module 2 — PSX News Intelligence & Sentiment Analysis API",
        version="1.0.0",
        description=(
            "Standalone, read-only-source financial NLP service providing PSX company linking, "
            "FinBERT financial sentiment, company-specific sentiment, multilabel financial event "
            "detection, and point-in-time aggregated sentiment signals."
        ),
    )
    application.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["GET", "POST"],
        allow_headers=["*"],
    )
    application.include_router(module2_router)
    return application


app = create_app()
