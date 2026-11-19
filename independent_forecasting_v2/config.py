"""Central Configuration for Isolated `independent_forecasting_v2` Research Phase.

Preserves ALL upstream modules (Module 0 v1.0.1, Module 1 v1.0.1, combined_v2,
combined_v3, Module 2, InvestOPak backend, and psx all data) strictly READ-ONLY.
"""
from __future__ import annotations

import hashlib
import json
import platform
import sys
from pathlib import Path
from typing import Any, Dict

# Isolated new root directory at repository root
V2_ROOT = Path(__file__).resolve().parent
REPO_ROOT = V2_ROOT.parent
WORKSPACE_ROOT = REPO_ROOT.parent

# Read-only upstream paths (NEVER written to)
MODULE0_DIR = REPO_ROOT / "module 0 data preparation and quality"
MODULE0_ART = MODULE0_DIR / "artifacts"
MODULE1_DIR = REPO_ROOT / "module 1 technical and fundamental"
MODULE2_DIR = REPO_ROOT / "module 2 news sentiment analysis"
ALL_DATA_DIR = WORKSPACE_ROOT / "psx all data"
PDF_DOCS_DIR = ALL_DATA_DIR / "6_audited_filing_documents"
PAYOUTS_DIR = ALL_DATA_DIR / "4_corporate_payouts"
ANNOUNCEMENTS_DIR = ALL_DATA_DIR / "5_corporate_announcements"

# Isolated output directories inside independent_forecasting_v2
DATA_V2_DIR = V2_ROOT / "data_v2"
ARTIFACTS_DIR = V2_ROOT / "artifacts"
TRACK_A_DIR = ARTIFACTS_DIR / "track_a_technical"
TRACK_B_DIR = ARTIFACTS_DIR / "track_b_fundamental"
TRACK_C_DIR = ARTIFACTS_DIR / "track_c_news"
LEDGER_DIR = ARTIFACTS_DIR / "paper_trading_ledger"
MANIFESTS_DIR = ARTIFACTS_DIR / "manifests"
CHECKPOINTS_DIR = ARTIFACTS_DIR / "checkpoints"
REPORTS_DIR = V2_ROOT / "reports"

# Versioning & Reproducibility
DATA_VERSION_UPSTREAM = "v1.0.1"
DATA_VERSION_V2 = "v2.0.0-independent"
FEATURE_VERSION = "v2.0.0"
RANDOM_SEED = 42
EMBARGO_SESSIONS = 5

# Primary benchmark definition (exact match to Module 1 v1.0.1 & combined_v3)
PRIMARY_HORIZON = 20
PRIMARY_BEARISH_PCT = -3.0
PRIMARY_BULLISH_PCT = 3.0

# Alternative horizon definitions (Part 6.2) with symmetric label thresholds
HORIZON_THRESHOLDS: Dict[int, tuple[float, float]] = {
    1: (-1.0, 1.0),
    5: (-2.0, 2.0),
    10: (-2.5, 2.5),
    20: (-3.0, 3.0),
    60: (-5.0, 5.0),
    120: (-8.0, 8.0),
}

# Corporate-action discontinuity & suspension filters
DISCONTINUITY_DAILY_RET_PCT = 25.0
MAX_CALENDAR_SPAN_MULTIPLIER = 3.0  # e.g., 20 sessions -> max 60 cal days; 60 sessions -> max 180 cal days


def ensure_output_dirs() -> None:
    for d in [
        DATA_V2_DIR,
        ARTIFACTS_DIR,
        TRACK_A_DIR,
        TRACK_B_DIR,
        TRACK_C_DIR,
        LEDGER_DIR,
        MANIFESTS_DIR,
        CHECKPOINTS_DIR,
        REPORTS_DIR,
    ]:
        d.mkdir(parents=True, exist_ok=True)


def get_environment_manifest() -> Dict[str, Any]:
    """Capture exact package versions, OS, Python version, seeds, and config hash."""
    pkgs = {}
    for name in ["numpy", "pandas", "pyarrow", "scipy", "sklearn", "xgboost", "shap", "pypdf", "joblib", "pytest"]:
        try:
            mod = __import__(name)
            pkgs[name] = getattr(mod, "__version__", "installed")
        except Exception:
            pkgs[name] = "NOT_INSTALLED"
    for opt in ["optuna", "lightgbm", "catboost"]:
        try:
            mod = __import__(opt)
            pkgs[opt] = getattr(mod, "__version__", "installed")
        except Exception:
            pkgs[opt] = "NOT_INSTALLED"

    cfg_core = {
        "data_version_upstream": DATA_VERSION_UPSTREAM,
        "data_version_v2": DATA_VERSION_V2,
        "feature_version": FEATURE_VERSION,
        "random_seed": RANDOM_SEED,
        "embargo_sessions": EMBARGO_SESSIONS,
        "primary_horizon": PRIMARY_HORIZON,
        "primary_thresholds": [PRIMARY_BEARISH_PCT, PRIMARY_BULLISH_PCT],
        "horizon_thresholds": {str(k): list(v) for k, v in HORIZON_THRESHOLDS.items()},
    }
    cfg_hash = hashlib.sha256(json.dumps(cfg_core, sort_keys=True).encode("utf-8")).hexdigest()
    return {
        "python_version": sys.version,
        "platform": platform.platform(),
        "packages": pkgs,
        "config": cfg_core,
        "config_sha256": cfg_hash,
    }
