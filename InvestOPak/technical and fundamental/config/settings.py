"""InvestOPak Module 1: Combined Technical + Fundamental ML Prediction Engine.

Central Configuration & Settings.
All paths are resolved relative to this isolated module directory.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, List
import zoneinfo

# Root of this isolated module
MODULE_DIR = Path(__file__).resolve().parent.parent

# Sibling directories inside module
CONFIG_DIR = MODULE_DIR / "config"
DATA_DIR = MODULE_DIR / "data"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
METADATA_DIR = DATA_DIR / "metadata"
ARTIFACTS_DIR = MODULE_DIR / "artifacts"
TRAINED_MODELS_DIR = ARTIFACTS_DIR / "trained_models"
MODELS_V101_DIR = ARTIFACTS_DIR / "models"
MANIFESTS_DIR = ARTIFACTS_DIR / "manifests"
PREDICTIONS_DIR = ARTIFACTS_DIR / "predictions"
REPORTS_ARTIFACTS_DIR = ARTIFACTS_DIR / "reports"
METRICS_DIR = ARTIFACTS_DIR / "metrics"
PLOTS_DIR = ARTIFACTS_DIR / "plots"

# Reference to the main InvestOPak parent workspace (READ-ONLY)
# Handle symlink/junction where MODULE_DIR may resolve under InvestOPak/ while Module 0 sits at repo root
INVESTOPAK_ROOT = MODULE_DIR.parent
_M0_CANDIDATES = [
    MODULE_DIR.parent / "module 0 data preparation and quality",
    MODULE_DIR.parent.parent / "module 0 data preparation and quality",
    Path(__file__).absolute().parent.parent.parent / "module 0 data preparation and quality",
]
MODULE0_DIR = next((p for p in _M0_CANDIDATES if p.exists()), _M0_CANDIDATES[0])
MODULE0_ARTIFACTS_DIR = MODULE0_DIR / "artifacts"
MODULE0_DATA_VERSION = "v1.0.1"
BACKEND_DIR = INVESTOPAK_ROOT / "backend"
STOCKS_CSV_DIR = BACKEND_DIR / "data" / "stocks"

# Timezone standard for Pakistan Stock Exchange
PSX_TIMEZONE_STR = "Asia/Karachi"
try:
    PSX_TIMEZONE = zoneinfo.ZoneInfo(PSX_TIMEZONE_STR)
except Exception:
    import datetime
    PSX_TIMEZONE = datetime.timezone(datetime.timedelta(hours=5), name="PKT")
TIMEZONE = PSX_TIMEZONE

# Database Configuration (Read-Only)
DEFAULT_DB_URL = "postgresql+psycopg2://postgres:Invest%26Pak_db.@localhost:5432/investopak"
DATABASE_URL = os.getenv("DATABASE_URL", DEFAULT_DB_URL).strip()
DB_CONNECT_TIMEOUT = int(os.getenv("DB_CONNECT_TIMEOUT", "5"))

# Optional pyPSX API credentials
PYPSX_API_KEY_ID = os.getenv("PYPSX_API_KEY_ID", "").strip()
PYPSX_API_SECRET_KEY = os.getenv("PYPSX_API_SECRET_KEY", "").strip()

# Target and horizon definitions
PREDICTION_HORIZON_DAYS: int = 20
BULLISH_THRESHOLD_PCT: float = 3.0
BEARISH_THRESHOLD_PCT: float = -3.0

DIRECTION_LABELS: List[str] = ["BEARISH", "SIDEWAYS", "BULLISH"]
DIRECTION_MAP: Dict[str, int] = {"BEARISH": 0, "SIDEWAYS": 1, "BULLISH": 2}
REVERSE_DIRECTION_MAP: Dict[int, str] = {0: "BEARISH", 1: "SIDEWAYS", 2: "BULLISH"}

# Core representative benchmark stocks with authentic quarterly financials in PSX DB
BENCHMARK_TICKERS: List[str] = [
    "OGDC", "SYS", "ENGRO", "LUCK", "MCB", "HUBC", "FFC"
]
DEFAULT_TRAINING_UNIVERSE: List[str] = BENCHMARK_TICKERS

# Random reproducibility seed
RANDOM_STATE: int = 42

# Time-series walk-forward validation settings
TRAIN_RATIO: float = 0.70
VAL_RATIO: float = 0.15
TEST_RATIO: float = 0.15
PURGE_WINDOW_DAYS: int = 20  # purge overlapping 20-day returns between splits
EMBARGO_DAYS: int = 5        # additional embargo buffer after purge
MAX_FUNDAMENTAL_STALENESS_DAYS: int = 365
MAX_20D_CALENDAR_SPAN_DAYS: int = 60
DISCONTINUITY_DAILY_RETURN_PCT: float = 25.0
DEFAULT_V101_MODEL_VERSION: str = "exp_c_combined_v101"

# XGBoost Model Hyperparameters
XGB_CLASSIFIER_PARAMS = {
    "n_estimators": 150,
    "max_depth": 4,
    "learning_rate": 0.05,
    "subsample": 0.85,
    "colsample_bytree": 0.85,
    "objective": "multi:softprob",
    "num_class": 3,
    "eval_metric": "mlogloss",
    "random_state": RANDOM_STATE,
    "n_jobs": -1
}

XGB_REGRESSOR_PARAMS = {
    "n_estimators": 150,
    "max_depth": 4,
    "learning_rate": 0.05,
    "subsample": 0.85,
    "colsample_bytree": 0.85,
    "objective": "reg:squarederror",
    "eval_metric": "rmse",
    "random_state": RANDOM_STATE,
    "n_jobs": -1
}

# Transaction simulation assumptions for backtesting
DEFAULT_TRANSACTION_COST_BPS: float = 25.0  # 0.25% broker + PSX / CDC fees
SLIPPAGE_BPS: float = 10.0                 # 0.10% conservative slippage
ANNUALIZING_FACTOR: float = 252.0           # 252 trading sessions per annum

# Metadata
MODEL_VERSION = "combined_v1.0"
DISCLAIMER_TEXT = (
    "InvestOPak Module 1 decision-support analytical forecast. "
    "Quantitative estimate only; not guaranteed financial or brokerage advice."
)
