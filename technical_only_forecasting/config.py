"""Configuration for Independent Technical-Only Forecasting Model."""
from __future__ import annotations

import hashlib
import json
import platform
import sys
from pathlib import Path
from typing import Any, Dict, List

# Directory Paths
MODULE_ROOT = Path(__file__).resolve().parent
REPO_ROOT = MODULE_ROOT.parent
WORKSPACE_ROOT = REPO_ROOT.parent

# Read-only Upstream Paths
MODULE0_CLEANED_DIR = REPO_ROOT / "module 0 data preparation and quality" / "artifacts" / "cleaned" / "v1.0.1"
RAW_MARKET_DIR = WORKSPACE_ROOT / "psx all data" / "1_market_and_prices"
PAYOUTS_CSV = WORKSPACE_ROOT / "psx all data" / "4_corporate_payouts" / "kse100_corporate_payouts_2001_2026.csv"
ANOMALIES_PARQUET = REPO_ROOT / "module 0 data preparation and quality" / "artifacts" / "quarantined" / "v1.0.1" / "market_anomalies_classified.parquet"
INVESTOPAK_BACKEND = REPO_ROOT / "InvestOPak" / "backend"

# Isolated Technical-Only Output Directories
DATA_DIR = MODULE_ROOT / "data"
ARTIFACTS_DIR = MODULE_ROOT / "artifacts"
MODELS_DIR = ARTIFACTS_DIR / "models"
CHECKPOINTS_DIR = ARTIFACTS_DIR / "checkpoints"
REPORTS_DIR = MODULE_ROOT / "reports"

# Core Experiment Parameters
RANDOM_SEED = 42
PRIMARY_HORIZON_SESSIONS = 20
EMBARGO_SESSIONS = 5
BEARISH_THRESHOLD_PCT = -3.0
BULLISH_THRESHOLD_PCT = 3.0

# Initial Training and Evaluation Periods
FIXED_TRAIN_YEARS = list(range(2002, 2007))  # 2002 - 2006
EVAL_YEARS = list(range(2007, 2027))        # 2007 - 2026 (20 evaluation years)

# Corporate Action & Discontinuity Thresholds
DISCONTINUITY_DAILY_RET_PCT = 25.0
MAX_CALENDAR_SPAN_DAYS = 60  # max calendar days for 20 sessions to guard against prolonged halts

# Transaction Cost & Slippage for Financial Evaluation
TRANSACTION_COST_BPS = 15.0  # 15 basis points (0.15%) per trade
SLIPPAGE_BPS = 5.0           # 5 basis points (0.05%)

def get_env_manifest() -> Dict[str, Any]:
    pkgs = {}
    for name in ["numpy", "pandas", "pyarrow", "scipy", "sklearn", "xgboost", "lightgbm", "shap", "joblib"]:
        try:
            mod = __import__(name)
            pkgs[name] = getattr(mod, "__version__", "installed")
        except Exception:
            pkgs[name] = "NOT_INSTALLED"
            
    cfg_dict = {
        "python_version": sys.version,
        "platform": platform.platform(),
        "random_seed": RANDOM_SEED,
        "primary_horizon": PRIMARY_HORIZON_SESSIONS,
        "thresholds": [BEARISH_THRESHOLD_PCT, BULLISH_THRESHOLD_PCT],
        "fixed_train_years": FIXED_TRAIN_YEARS,
        "eval_years": EVAL_YEARS,
        "embargo_sessions": EMBARGO_SESSIONS,
        "packages": pkgs
    }
    cfg_hash = hashlib.sha256(json.dumps(cfg_dict, sort_keys=True).encode("utf-8")).hexdigest()
    cfg_dict["config_sha256"] = cfg_hash
    return cfg_dict
