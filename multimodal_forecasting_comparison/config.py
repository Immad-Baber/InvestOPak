"""Configuration for Financial, News, and Multimodal Combined Model Experiments."""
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
V2_DATA_DIR = REPO_ROOT / "independent_forecasting_v2" / "data_v2"
MODULE0_CLEANED_DIR = REPO_ROOT / "module 0 data preparation and quality" / "artifacts" / "cleaned" / "v1.0.1"
TECH_ONLY_DIR = REPO_ROOT / "technical_only_forecasting"

# Multimodal Experiment Output Directories
DATA_DIR = MODULE_ROOT / "data"
ARTIFACTS_DIR = MODULE_ROOT / "artifacts"
CHECKPOINTS_DIR = ARTIFACTS_DIR / "checkpoints"
REPORTS_DIR = MODULE_ROOT / "reports"

# Core Experiment Parameters
RANDOM_SEED = 42
PRIMARY_HORIZON_SESSIONS = 20
EMBARGO_SESSIONS = 5
BEARISH_THRESHOLD_PCT = -3.0
BULLISH_THRESHOLD_PCT = 3.0

# Common Evaluation Period
COMMON_EVAL_YEARS = [2023, 2024, 2025, 2026]

# ---------------------------------------------------------------------------
# Feature Definitions
# ---------------------------------------------------------------------------
TECH_FEATURES: List[str] = [
    # Trend (20)
    "ret_1d", "ret_5d", "ret_10d", "ret_20d", "ret_60d", "ret_120d",
    "dist_sma_10_pct", "dist_sma_20_pct", "dist_sma_50_pct", "dist_sma_100_pct", "dist_sma_200_pct",
    "dist_ema_12_pct", "dist_ema_26_pct", "dist_ema_50_pct",
    "sma_20_slope_5d_pct", "sma_50_200_spread_pct", "ema_12_26_spread_pct",
    "macd_rel_pct", "macd_signal_rel_pct", "macd_diff_rel_pct",
    # Momentum (6)
    "rsi_14", "roc_10d", "stoch_k_14", "stoch_d_3",
    "close_pct_rank_60d", "close_pct_rank_200d",
    # Volatility (9)
    "vol_10d", "vol_20d", "vol_60d", "vol_ratio_10_60",
    "downside_vol_20d", "atr_14_pct", "bb_position", "bb_width_pct", "hl_range_pct",
    # Volume (5)
    "rel_vol_20d", "rel_vol_60d", "obv_slope_20d", "vol_momentum_5_20", "vol_std_20d_ratio",
    # Market Context (10)
    "mkt_kse100_ret_5d", "mkt_kse100_ret_20d", "mkt_kse100_ret_60d",
    "mkt_kse100_dist_sma50_pct", "mkt_kse100_dist_sma200_pct", "mkt_kse100_vol_20d",
    "rel_ret_20d_vs_kse100", "rel_ret_60d_vs_kse100", "rolling_beta_60d",
    "mkt_breadth_above_sma50",
]

FUND_FEATURES: List[str] = [
    # Profitability (6)
    "fund_roa_v2", "fund_roe_v2", "fund_net_profit_margin_v2",
    "fund_operating_margin_v2", "fund_gross_margin_v2", "fund_is_loss_making",
    # Growth (6)
    "fund_revenue_growth_yoy", "fund_earnings_growth_yoy",
    "fund_eps_growth_yoy_v2", "fund_asset_growth_yoy_v2",
    "fund_ocf_growth_yoy_v2", "fund_net_income_seq_growth_v2",
    # Financial Health & Capital Structure (5)
    "fund_debt_to_assets_v2", "fund_debt_to_equity_v2", "fund_equity_ratio_v2",
    "fund_ocf_to_liabilities_v2", "fund_is_negative_equity_v2",
    # Cash Flow Quality (3)
    "fund_operating_cash_flow_pkr_millions", "fund_ocf_to_net_income_v2", "fund_fcf_to_revenue_v2",
    # Valuation Multiples with price at prediction time (2)
    "fund_pe_ratio", "fund_earnings_yield_pct",
    # Scale, Freshness & Filings (7)
    "fund_eps", "fund_revenue_pkr_millions", "fund_net_income_pkr_millions",
    "fund_total_assets_pkr_millions", "fund_shareholders_equity_v2_pkr_millions",
    "fund_statement_age_days", "fund_company_verified_filing_count",
    # Missingness Indicator Flags (4)
    "fund_missing_equity_v2", "fund_missing_ocf", "fund_missing_rev_growth", "fund_missing_earn_growth",
]

NEWS_FEATURES: List[str] = [
    # Market-Level Sentiment & News Flow (11)
    "news_mkt_count_1d", "news_mkt_count_7d", "news_mkt_novelty_7v30",
    "news_mkt_sent_1d", "news_mkt_sent_3d", "news_mkt_sent_7d", "news_mkt_sent_30d",
    "news_mkt_pos_ratio_7d", "news_mkt_neg_ratio_7d",
    "news_mkt_sent_change_7v30", "news_mkt_sent_dispersion_7d",
    # Company-Specific Sentiment, Volume & Recency (18)
    "news_comp_latest_sent", "news_comp_sent_1d", "news_comp_sent_3d", "news_comp_sent_7d", "news_comp_sent_30d",
    "news_comp_pos_ratio_7d", "news_comp_neg_ratio_7d", "news_comp_pos_ratio_30d", "news_comp_neg_ratio_30d",
    "news_comp_sent_change_7v30", "news_comp_sent_dispersion_30d",
    "news_comp_count_1d", "news_comp_count_7d", "news_comp_count_30d", "news_comp_novelty_7v30",
    "news_comp_has_coverage_7d", "news_comp_has_coverage_30d", "news_comp_days_since_article",
]

TECH_PLUS_FUND_FEATURES: List[str] = TECH_FEATURES + FUND_FEATURES
TECH_PLUS_NEWS_FEATURES: List[str] = TECH_FEATURES + NEWS_FEATURES
ALL_THREE_FEATURES: List[str] = TECH_FEATURES + FUND_FEATURES + NEWS_FEATURES

def get_env_manifest() -> Dict[str, Any]:
    pkgs = {}
    for name in ["numpy", "pandas", "pyarrow", "scipy", "sklearn", "xgboost", "lightgbm", "joblib"]:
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
        "common_eval_years": COMMON_EVAL_YEARS,
        "embargo_sessions": EMBARGO_SESSIONS,
        "packages": pkgs,
        "feature_counts": {
            "tech": len(TECH_FEATURES),
            "fund": len(FUND_FEATURES),
            "news": len(NEWS_FEATURES),
            "tech_fund": len(TECH_PLUS_FUND_FEATURES),
            "tech_news": len(TECH_PLUS_NEWS_FEATURES),
            "all_three": len(ALL_THREE_FEATURES),
        }
    }
    cfg_hash = hashlib.sha256(json.dumps(cfg_dict, sort_keys=True).encode("utf-8")).hexdigest()
    cfg_dict["config_sha256"] = cfg_hash
    return cfg_dict
