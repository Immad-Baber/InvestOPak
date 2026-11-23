"""FastAPI Decision-Support Endpoints for InvestOPak Production Engine.

Exposes:
- GET /api/rankings
- POST /api/predict
- GET /api/production/status
- GET /api/production/metadata
"""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional
from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, Field

from .service import InferenceService

logger = logging.getLogger("production.api")

router = APIRouter(tags=["Production Decision Support"])


class CandleItem(BaseModel):
    trading_date: str
    close: float
    volume: float
    high: Optional[float] = None
    low: Optional[float] = None
    open: Optional[float] = None


class PredictRequest(BaseModel):
    ticker: Optional[str] = Field(None, description="PSX stock ticker (e.g. OGDC, PPL, SYS)")
    as_of_date: Optional[str] = Field(None, description="Historical date in YYYY-MM-DD format (defaults to latest)")
    features: Optional[Dict[str, float]] = Field(None, description="Direct technical feature dictionary (14 features)")
    candles: Optional[List[CandleItem]] = Field(None, description="Recent historical candles for online feature extraction")


@router.get("/api/rankings")
def get_stock_rankings(
    as_of_date: Optional[str] = Query(None, description="Date in YYYY-MM-DD format (defaults to most recent available)"),
    view: str = Query("all", pattern="^(all|top|bottom)$", description="Ranking filter view: 'all', 'top' (top quintile), or 'bottom' (bottom quintile)"),
    limit: Optional[int] = Query(None, ge=1, le=200, description="Maximum number of stocks to return"),
) -> Dict[str, Any]:
    """Retrieve daily cross-sectional stock rankings based on P(Bullish) - P(Bearish).
    
    Supports institutional screening into Top Quintile (strongest expected alpha)
    and Bottom Quintile (weakest / high risk).
    """
    try:
        service = InferenceService.get_instance()
        return service.get_rankings(as_of_date=as_of_date, view=view, limit=limit)
    except Exception as e:
        logger.error("Error generating rankings: %s", e, exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/api/predict")
def predict_stock_direction(payload: PredictRequest) -> Dict[str, Any]:
    """Generate probabilistic three-class forecast and selective confidence assessment for a stock.
    
    Returns:
    - Probabilities for Bearish, Sideways, Bullish
    - Maximum class confidence
    - Confidence threshold evaluation (tau=0.40)
    - Abstention recommendation if confidence is below threshold
    """
    try:
        service = InferenceService.get_instance()
        candles_dicts = [c.dict() for c in payload.candles] if payload.candles else None
        return service.predict(
            ticker=payload.ticker,
            features=payload.features,
            candles=candles_dicts,
            as_of_date=payload.as_of_date,
        )
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))
    except Exception as e:
        logger.error("Error executing prediction: %s", e, exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/api/production/status")
def get_production_engine_status() -> Dict[str, Any]:
    """Return health, model provenance, and version status of the production reference engine."""
    service = InferenceService.get_instance()
    meta = service.artifact.metadata
    return {
        "status": "OPERATIONAL",
        "mode": "SHADOW_VALIDATED",
        "model_name": meta.get("model_name"),
        "version": meta.get("version"),
        "model_type": meta.get("model_type"),
        "training_cutoff_date": meta.get("training_cutoff_date"),
        "confidence_threshold": meta.get("confidence_threshold"),
        "feature_count": meta.get("n_features"),
        "model_sha256": meta.get("model_sha256"),
    }


@router.get("/api/production/metadata")
def get_production_metadata() -> Dict[str, Any]:
    """Return complete training provenance, evaluation metrics, and feature importance."""
    service = InferenceService.get_instance()
    return service.artifact.metadata
