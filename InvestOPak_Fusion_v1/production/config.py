"""Production Configuration for InvestOPak Technical Reference Model.

Specifies model versioning, feature schema, prediction horizons, confidence thresholds,
and decision-support parameters.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List

# Production Directory Paths
PROD_DIR = Path(__file__).resolve().parent
ARTIFACTS_DIR = PROD_DIR / "artifacts" / "model_v1.0.0"
REPO_ROOT = PROD_DIR.parent.parent

# Model Identification & Versioning
MODEL_NAME = "InvestOPak_Technical_Reference"
MODEL_VERSION = "v1.0.0-tech-ref"
TRAINING_CUTOFF_DATE = "2024-12-31"
TARGET_NAME = "target_fixed_cls_20d"
PREDICTION_HORIZON_SESSIONS = 20

# Feature Schema: 14 Causal Technical & Cross-Sectional Features
FEATURE_NAMES: List[str] = [
    "ret_1d",
    "ret_5d",
    "ret_20d",
    "vol_20d",
    "dist_sma_20",
    "dist_sma_50",
    "dist_sma_200",
    "vol_ratio_20d",
    "rel_ret_20d_vs_kse100",
    "rolling_beta_60d",
    "cs_rank_ret_20d",
    "cs_rank_volume",
    "cs_rank_volatility",
    "cs_rank_rel_ret",
]

# Classification Target Definition
CLASS_MAPPING: Dict[int, str] = {
    0: "Bearish",
    1: "Sideways",
    2: "Bullish",
}

CLASS_THRESHOLDS = {
    "bearish_cutoff": -3.0,
    "bullish_cutoff": 3.0,
}

# Decision Support & Risk Management Parameters
# Confidence threshold tau=0.40 derived from Phase 3 empirical calibration
# At tau=0.40, accepted trades achieve 40.01% accuracy across out-of-sample data
CONFIDENCE_THRESHOLD = 0.40

# Ranking & Screening Parameters
QUINTILE_CUTOFF = 0.20  # Top 20% and Bottom 20%

# Default XGBoost Hyperparameters matching Phase 2/3/5 Reference M1
XGB_PARAMS = {
    "n_estimators": 100,
    "max_depth": 4,
    "learning_rate": 0.04,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "reg_alpha": 1.0,
    "reg_lambda": 3.0,
    "objective": "multi:softprob",
    "eval_metric": "mlogloss",
    "random_state": 42,
    "n_jobs": -1,
}
