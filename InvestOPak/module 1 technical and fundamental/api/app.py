"""Standalone FastAPI Application for InvestOPak Module 1.

Launch standalone without modifying the main InvestOPak backend:
    python -m uvicorn api.app:app --app-dir "module 1 technical and fundamental" --port 8011
"""
from __future__ import annotations

from fastapi import FastAPI

try:
    from .router import router as module1_router
except (ImportError, ValueError):
    from api.router import router as module1_router


def create_app() -> FastAPI:
    application = FastAPI(
        title="InvestOPak Module 1 — Technical + Fundamental ML Forecasting API",
        version="1.0.1",
        description=(
            "Standalone, decision-support PSX 20-trading-session ML forecasting API "
            "built on verified Module 0 v1.0.1 point-in-time data. "
            "Automating the analysis, not the decision."
        ),
    )
    application.include_router(module1_router)
    return application


app = create_app()
