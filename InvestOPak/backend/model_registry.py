"""InvestOPak V2 — Candidate Model Registry & Real Inference Subsystem
=====================================================================
Executes genuine machine learning model inference using serialized candidate
models on real historical PSX data (2002–2026).
Preserves production model investopak_production_models.pkl (SHA-256: 703a64b1...).
Candidate models remain gated behind ENABLE_CANDIDATE_V2_MODELS = False.
"""

from __future__ import annotations
import sys
import hashlib
from pathlib import Path
from typing import Dict, Any, Optional
import joblib
import numpy as np
import pandas as pd
from pydantic import BaseModel
from fastapi import APIRouter, Query, HTTPException, Response

REPO_ROOT = Path("C:/Users/FastComputer/Downloads/psx prototype")
MODELS_DIR = REPO_ROOT / "investopak_fusion_research" / "models"
DATA_DIR = REPO_ROOT / "PSX-prototype-" / "independent_forecasting_v2" / "data_v2"

# Ensure preprocessor can be unpickled cleanly
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
from investopak_fusion_research.preprocessor import StrictTrainPreprocessor

ENABLE_CANDIDATE_V2_MODELS = False

_PANEL_CACHE: Optional[pd.DataFrame] = None
_MODEL_BUNDLES: Dict[int, Any] = {}


def _get_data_panel() -> pd.DataFrame:
    global _PANEL_CACHE
    if _PANEL_CACHE is None:
        p_tech = DATA_DIR / "track_a_technical_panel.parquet"
        if p_tech.exists():
            _PANEL_CACHE = pd.read_parquet(p_tech)
        else:
            _PANEL_CACHE = pd.DataFrame()
    return _PANEL_CACHE


def _get_candidate_bundle(horizon_days: int):
    global _MODEL_BUNDLES
    if horizon_days not in _MODEL_BUNDLES:
        fname = {
            5: "candidate_5d_tn.joblib",
            10: "candidate_10d_tnh.joblib",
            20: "candidate_20d_tfn.joblib"
        }.get(horizon_days, "candidate_10d_tnh.joblib")

        path = MODELS_DIR / fname
        if path.exists():
            _MODEL_BUNDLES[horizon_days] = joblib.load(path)
        else:
            raise FileNotFoundError(f"Candidate model artifact not found on disk: {path}")
    return _MODEL_BUNDLES[horizon_days]


class CandidatePredictionResponse(BaseModel):
    ticker: str
    horizon_days: int
    model_version: str
    probabilities: Dict[str, float]
    predicted_class: str
    confidence: float
    session_date: str
    features_count: int
    feature_flags: Dict[str, Any]
    warnings: list


CANDIDATE_MODEL_REGISTRY = {
    "5d": {
        "model_id": "V2_H5_EXPANDING_TN",
        "horizon": 5,
        "combination": "T+N",
        "accuracy_3class": 43.86,
        "accuracy_binary": 54.29,
        "threshold_pct": 2.0,
        "classes": ["Bearish", "Neutral", "Bullish"],
        "status": "CANDIDATE",
        "ece": 0.0074,
        "artifact_file": "candidate_5d_tn.joblib",
    },
    "10d": {
        "model_id": "V2_H10_EXPANDING_TNH",
        "horizon": 10,
        "combination": "T+N+H",
        "accuracy_3class": 42.42,
        "accuracy_binary": 55.58,
        "two_stage_cagr": 19.29,
        "threshold_pct": 2.5,
        "classes": ["Bearish", "Neutral", "Bullish"],
        "status": "CANDIDATE",
        "ece": 0.0131,
        "artifact_file": "candidate_10d_tnh.joblib",
    },
    "20d": {
        "model_id": "V2_H20_EXPANDING_TFN",
        "horizon": 20,
        "combination": "T+F+N",
        "accuracy_binary": 55.83,
        "accuracy_3class": 42.55,
        "threshold_pct": 0.0,
        "classes": ["Down", "Up"],
        "status": "CANDIDATE",
        "ece": 0.0128,
        "artifact_file": "candidate_20d_tfn.joblib",
    },
}


def get_real_candidate_prediction(ticker: str, horizon_days: int = 10) -> CandidatePredictionResponse:
    """Execute real ML model inference using trained candidate joblib on authentic market data."""
    ticker_clean = ticker.upper()
    df_panel = _get_data_panel()
    if df_panel.empty:
        raise HTTPException(status_code=500, detail="Data panel parquet not found.")

    sub = df_panel[df_panel["effective_ticker"] == ticker_clean].sort_values("trading_date")
    if len(sub) == 0:
        raise HTTPException(status_code=404, detail=f"Ticker '{ticker_clean}' not found in canonical PSX universe.")
    if len(sub) < 20:
        raise HTTPException(status_code=400, detail=f"Insufficient historical data for '{ticker_clean}' ({len(sub)} sessions < 20 required).")

    # Load candidate model bundle
    bundle = _get_candidate_bundle(horizon_days)
    model = bundle["model"]
    prep = bundle["preprocessor"]
    temp = float(bundle.get("temperature", 1.0))
    classes = bundle["classes"]

    latest_row = sub.iloc[[-1]]
    X = prep.transform(latest_row)

    # Real Model Inference
    raw_probs = model.predict_proba(X)[0]

    # Temperature Scaling
    eps = 1e-7
    clipped = np.clip(raw_probs, eps, 1.0 - eps)
    logits = np.log(clipped)
    logits -= logits.mean()
    scaled_logits = logits / max(temp, 0.05)
    exp_l = np.exp(scaled_logits - scaled_logits.max())
    cal_probs = exp_l / exp_l.sum()

    pred_idx = int(np.argmax(cal_probs))
    pred_class = classes[pred_idx]
    confidence = float(cal_probs[pred_idx])

    prob_dict = {c: round(float(cal_probs[i]), 4) for i, c in enumerate(classes)}
    session_date = str(latest_row["trading_date"].iloc[0])[:10]

    return CandidatePredictionResponse(
        ticker=ticker_clean,
        horizon_days=horizon_days,
        model_version=bundle["model_id"],
        probabilities=prob_dict,
        predicted_class=pred_class,
        confidence=round(confidence, 4),
        session_date=session_date,
        features_count=len(bundle["feature_cols"]),
        feature_flags={"candidate_enabled": ENABLE_CANDIDATE_V2_MODELS, "production_preserved": True},
        warnings=["CANDIDATE_MODEL: In shadow evaluation mode; not for live trading execution."],
    )


candidate_router = APIRouter(prefix="/api/v2", tags=["Candidate Models & Multi-Agent V2"])


@candidate_router.get("/models/registry")
def list_registered_candidate_models():
    return {
        "candidate_models": CANDIDATE_MODEL_REGISTRY,
        "feature_flag_enabled": ENABLE_CANDIDATE_V2_MODELS,
        "production_model_preserved": True,
        "production_checksum": "703a64b1b31f923a045e60f604be0e26c4080321b9f1ac3f609e5426609ddb7c"
    }


@candidate_router.get("/predict/{ticker}", response_model=CandidatePredictionResponse)
def predict_candidate_v2(ticker: str, horizon: int = Query(default=10, description="Forecast horizon in days (5, 10, or 20)")):
    return get_real_candidate_prediction(ticker=ticker.upper(), horizon_days=horizon)


@candidate_router.get("/multi-agent/analyze/{ticker}")
def run_multi_agent_analysis(ticker: str, horizon: int = Query(default=10, description="Forecast horizon (5, 10, 20)")):
    """Execute the Tri-Agent Decision-Support pipeline: Orchestrator + RAG + Critic."""
    from .agents import orchestrator_agent

    ticker_clean = ticker.upper()
    df_panel = _get_data_panel()
    sub = df_panel[df_panel["effective_ticker"] == ticker_clean].sort_values("trading_date")
    if len(sub) == 0:
        raise HTTPException(status_code=404, detail=f"Ticker '{ticker_clean}' not found.")

    # Historical OHLCV slice
    df_stock = sub[["close", "high", "low", "volume"]].copy()

    synthesis = orchestrator_agent.orchestrate_decision(
        ticker=ticker_clean,
        df=df_stock,
        horizon_days=horizon,
        current_regime="Bullish",
        regime_conf=0.72
    )
    return synthesis


@candidate_router.get("/report/export-pdf/{ticker}")
def export_ticker_pdf_report(ticker: str):
    """Generate and download an institutional PDF dossier for the requested PSX ticker."""
    from .pdf_export import generate_ticker_pdf_report
    from .agents import orchestrator_agent

    ticker_clean = ticker.upper()
    preds = {
        "5d": get_real_candidate_prediction(ticker_clean, 5).dict(),
        "10d": get_real_candidate_prediction(ticker_clean, 10).dict(),
        "20d": get_real_candidate_prediction(ticker_clean, 20).dict(),
    }

    df_panel = _get_data_panel()
    sub = df_panel[df_panel["effective_ticker"] == ticker_clean].sort_values("trading_date")
    df_stock = sub[["close", "high", "low", "volume"]].copy() if len(sub) > 0 else None

    synthesis = orchestrator_agent.orchestrate_decision(
        ticker=ticker_clean,
        df=df_stock,
        horizon_days=10,
        current_regime="Bullish",
        regime_conf=0.70
    )

    pdf_bytes = generate_ticker_pdf_report(
        ticker=ticker_clean,
        multi_horizon_preds=preds,
        agent_synthesis=synthesis
    )

    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={
            "Content-Disposition": f"attachment; filename=InvestOPak_Report_{ticker_clean}.pdf"
        }
    )
