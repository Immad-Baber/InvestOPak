"""Standalone FastAPI Router for InvestOPak Module 1 (Module 0 v1.0.1).

Exposes all Section 16 endpoints strictly inside Module 1 without modifying
the main InvestOPak backend:
- GET /api/module1/health
- GET /api/module1/predict/{ticker}
- GET /api/module1/explain/{ticker}
- GET /api/module1/models
- GET /api/module1/evaluation
- GET /api/module1/experiments (backwards-compatible alias for /evaluation)
"""
from __future__ import annotations

import json
from typing import Any, Dict, Optional
from fastapi import APIRouter, HTTPException, Query

try:
    from ..config import settings
    from ..models.model_registry import ModelRegistry
    from ..models.predict import predict_stock
    from .schemas import PredictionResponse
except (ImportError, ValueError):
    from config import settings
    from models.model_registry import ModelRegistry
    from models.predict import predict_stock
    from api.schemas import PredictionResponse

router = APIRouter(prefix="/api/module1", tags=["Module 1: Technical + Fundamental ML"])


@router.get("/health")
def get_module_health() -> Dict[str, Any]:
    """Module 1 Health, Model Readiness, and Data Version Check."""
    reg = ModelRegistry(artifacts_dir=settings.MODELS_V101_DIR)
    bundles = reg.list_bundles()
    default_ready = (settings.MODELS_V101_DIR / settings.DEFAULT_V101_MODEL_VERSION / "metadata.json").exists()
    eval_ready = (settings.METRICS_DIR / "module1_v101_evaluation_summary.json").exists()
    return {
        "module": "Module 1: Technical + Fundamental ML Forecasting Engine",
        "status": "healthy",
        "data_version": settings.MODULE0_DATA_VERSION,
        "default_model_version": settings.DEFAULT_V101_MODEL_VERSION,
        "production_model_ready": default_ready,
        "evaluation_report_ready": eval_ready,
        "available_models_count": len(bundles),
        "timezone": str(settings.TIMEZONE),
        "prediction_horizon_days": settings.PREDICTION_HORIZON_DAYS,
        "disclaimer": settings.DISCLAIMER_TEXT,
    }


@router.get("/predict/{ticker}", response_model=PredictionResponse)
def get_prediction(
    ticker: str,
    as_of: Optional[str] = Query(
        None,
        description="Optional ISO historical prediction date/timestamp (e.g. 2026-06-15 or 2026-06-15T15:30:00+05:00)",
    ),
    model_version: str = Query(
        settings.DEFAULT_V101_MODEL_VERSION,
        description="Saved Module 1 model version (e.g. exp_c_combined_v101, exp_a_technical_v101, exp_b_fundamental_v101)",
    ),
    price: Optional[float] = Query(None, description="Optional price override for display"),
) -> Dict[str, Any]:
    """Generate point-in-time 20-session ML forecast with calibration and safety warnings."""
    try:
        return predict_stock(
            ticker=ticker,
            as_of_timestamp=as_of,
            model_version=model_version,
            current_price=price,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Prediction error: {exc}")


@router.get("/explain/{ticker}")
def get_explanation(
    ticker: str,
    as_of: Optional[str] = Query(
        None,
        description="Optional ISO historical prediction date/timestamp",
    ),
    model_version: str = Query(
        settings.DEFAULT_V101_MODEL_VERSION,
        description="Saved Module 1 model version",
    ),
) -> Dict[str, Any]:
    """Return dedicated faithful SHAP explainability breakdown for a PSX ticker."""
    res = predict_stock(
        ticker=ticker,
        as_of_timestamp=as_of,
        model_version=model_version,
    )
    if res.get("status") != "active":
        return res
    return {
        "ticker": res["ticker"],
        "status": "active",
        "prediction_timestamp": res["prediction_timestamp"],
        "model_version": res["model_version"],
        "data_version": res["data_version"],
        "direction": res["direction"],
        "probabilities": res["probabilities"],
        "expected_return_20d_pct": res["expected_return_20d_pct"],
        "confidence_category": res["confidence_category"],
        "shap_additivity_error": res["shap_additivity_error"],
        "technical_vs_fundamental": res["technical_vs_fundamental"],
        "factor_category_breakdown": res["factor_category_breakdown"],
        "top_technical_contributors": res["top_technical_contributors"],
        "top_fundamental_contributors": res["top_fundamental_contributors"],
        "top_positive_drivers": res["top_positive_drivers"],
        "top_negative_drivers": res["top_negative_drivers"],
        "narrative": res["narrative"],
        "subscores": res["subscores"],
        "warnings": res["warnings"],
        "disclaimer": res["disclaimer"],
    }


@router.get("/models")
def list_models() -> Dict[str, Any]:
    """List all saved versioned Module 1 model bundles and their metadata summaries."""
    reg = ModelRegistry(artifacts_dir=settings.MODELS_V101_DIR)
    bundles = reg.list_bundles()
    return {
        "data_version": settings.MODULE0_DATA_VERSION,
        "default_model_version": settings.DEFAULT_V101_MODEL_VERSION,
        "models_dir": str(settings.MODELS_V101_DIR),
        "count": len(bundles),
        "models": bundles,
    }


@router.get("/evaluation")
def get_evaluation_summary() -> Dict[str, Any]:
    """Retrieve complete Module 1 v1.0.1 chronological evaluation, ablation, and walk-forward report."""
    eval_path = settings.METRICS_DIR / "module1_v101_evaluation_summary.json"
    if not eval_path.exists():
        raise HTTPException(
            status_code=404,
            detail="Module 1 v1.0.1 evaluation report not found. Run: python run_experiments.py",
        )
    with open(eval_path, "r", encoding="utf-8") as f:
        return json.load(f)


@router.get("/experiments")
def get_experiment_benchmark() -> Dict[str, Any]:
    """Backwards-compatible endpoint returning v1.0.1 evaluation summary (or legacy comparison report)."""
    v101_path = settings.METRICS_DIR / "module1_v101_evaluation_summary.json"
    if v101_path.exists():
        with open(v101_path, "r", encoding="utf-8") as f:
            return json.load(f)
    legacy_path = settings.METRICS_DIR / "model_comparison_report.json"
    if legacy_path.exists():
        with open(legacy_path, "r", encoding="utf-8") as f:
            return json.load(f)
    raise HTTPException(status_code=404, detail="Evaluation report not found.")
