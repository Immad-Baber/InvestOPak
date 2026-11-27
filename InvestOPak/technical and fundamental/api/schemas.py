"""API Schemas for InvestOPak Module 1 (Module 0 v1.0.1)."""
from __future__ import annotations

from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class DirectionProbabilitiesUnit(BaseModel):
    BULLISH: float = Field(..., ge=0.0, le=1.0)
    SIDEWAYS: float = Field(..., ge=0.0, le=1.0)
    BEARISH: float = Field(..., ge=0.0, le=1.0)


class SubscoresData(BaseModel):
    technical_score: Optional[float] = Field(None, ge=0, le=100)
    technical_stance: str
    fundamental_score: Optional[float] = Field(None, ge=0, le=100)
    fundamental_stance: str


class PredictionResponse(BaseModel):
    ticker: str
    status: str = Field(..., description="'active' or 'inactive'")
    message: Optional[str] = None
    prediction_timestamp: Optional[str] = None
    trading_date: Optional[str] = None
    current_price: Optional[float] = None
    horizon_trading_sessions: int = 20
    target_price_basis: Optional[str] = "RAW_PRICE_RETURN"
    direction: Optional[str] = None
    probabilities: Optional[DirectionProbabilitiesUnit] = None
    expected_return_20d_pct: Optional[float] = None
    confidence_category: Optional[str] = None
    confidence_rationale: Optional[str] = None
    calibration_info: Optional[Dict[str, Any]] = None
    model_version: Optional[str] = None
    requested_model_version: Optional[str] = None
    data_version: str = "v1.0.1"
    subscores: Optional[SubscoresData] = None
    explanations: List[Dict[str, Any]] = Field(default_factory=list)
    technical_vs_fundamental: Optional[Dict[str, Any]] = None
    top_technical_contributors: Optional[List[Dict[str, Any]]] = None
    top_fundamental_contributors: Optional[List[Dict[str, Any]]] = None
    top_positive_drivers: Optional[List[Dict[str, Any]]] = None
    top_negative_drivers: Optional[List[Dict[str, Any]]] = None
    factor_category_breakdown: Optional[List[Dict[str, Any]]] = None
    narrative: Optional[Dict[str, Any]] = None
    shap_additivity_error: Optional[float] = None
    forecast: Optional[Dict[str, Any]] = None
    ood_features: List[Dict[str, Any]] = Field(default_factory=list)
    warnings: List[str] = Field(default_factory=list)
    disclaimer: Optional[str] = None
