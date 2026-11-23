"""Enhanced Panel Data Builder for Independent Forecasting V3.

Constructs:
1. Target Formulations:
   - Target 0 (Baseline): Raw-price 3-class return vs +/-3% (`target_raw_cls_20d`)
   - Target 1: KSE-100 Excess return vs +/-3% (`target_excess_cls_20d`)
   - Target 2: Volatility-scaled 3-class target vs +/- k * trailing_vol_20d (`target_vol_scaled_cls_20d`)
               (k calibrated on initial pre-2018 training window and frozen permanently)
   - Target 3: Cross-sectional quantile rank tercile target on each date (`target_rank_tercile_cls_20d`)

2. Feature Groups:
   - `TRACK_A_STOCK_ONLY_FEATURES`: 40 stock-specific technical features (no market index)
   - `TRACK_A_ALL_FEATURES`: 50 stock + existing market features
   - `NEW_MARKET_FEATURES`: `mkt_kse100_drawdown_252d`, `mkt_kse100_realized_vol_60d`, `mkt_breadth_above_sma200`
   - `CROSS_SECTIONAL_RANK_FEATURES`: `cs_rank_rsi_14`, `cs_rank_ret_20d`, `cs_rank_vol_ratio_20d`, `cs_rank_volatility_20d`
   - `HMM_REGIME_FEATURES`: `hmm_p_bearish`, `hmm_p_sideways`, `hmm_p_bullish`, `hmm_regime_state`
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger("v3.data_builder")

NEW_MARKET_FEATURES = [
    "mkt_kse100_drawdown_252d",
    "mkt_kse100_realized_vol_60d",
    "mkt_breadth_above_sma200",
]

CROSS_SECTIONAL_RANK_FEATURES = [
    "cs_rank_rsi_14",
    "cs_rank_ret_20d",
    "cs_rank_vol_20d",
    "cs_rank_volume",
]

HMM_REGIME_FEATURES = [
    "hmm_p_bearish",
    "hmm_p_sideways",
    "hmm_p_bullish",
    "hmm_regime_state",
]


def build_enhanced_v3_panel(
    panel_path: Path,
    kse100_path: Path,
) -> Tuple[pd.DataFrame, float]:
    """Build enhanced panel dataframe with all 4 targets and new feature groups."""
    logger.info("Loading technical panel from %s", panel_path)
    df = pd.read_parquet(panel_path)
    
    # Filter to primary clean 20-session base (post 200d warmup + clean labels)
    base = df[df["is_warmup_200d_v2"] & df["target_clean_20d"]].copy().reset_index(drop=True)
    base["target_end_date"] = base["target_end_date_20d"]
    base["fwd_ret_20d"] = base["target_ret_20d_pct"]
    logger.info("Clean base panel rows: %d", len(base))

    # 1. Load KSE-100 Index & compute new market features
    logger.info("Loading KSE-100 index from %s", kse100_path)
    kse = pd.read_parquet(kse100_path).sort_values("trading_date").reset_index(drop=True)
    kse["ret_1d"] = kse["close"].pct_change()
    kse["mkt_kse100_realized_vol_60d"] = (kse["ret_1d"].rolling(60, min_periods=30).std() * np.sqrt(252)).fillna(0.15)
    kse["kse_peak252"] = kse["close"].rolling(252, min_periods=50).max()
    kse["mkt_kse100_drawdown_252d"] = (kse["close"] / kse["kse_peak252"] - 1.0).fillna(0.0)

    # 2. Market Breadth (% stocks above SMA200)
    logger.info("Computing market breadth across active stocks...")
    base["stock_sma200"] = base.groupby("effective_ticker")["close"].transform(lambda s: s.rolling(200, min_periods=50).mean())
    base["above_sma200"] = (base["close"] > base["stock_sma200"]).astype(float)

    breadth = base.groupby("trading_date")[["above_sma200"]].mean().reset_index()
    breadth.rename(columns={"above_sma200": "mkt_breadth_above_sma200"}, inplace=True)

    # Merge only new market features
    kse_new_cols = [
        "trading_date",
        "mkt_kse100_realized_vol_60d",
        "mkt_kse100_drawdown_252d",
    ]
    base = pd.merge(base, kse[kse_new_cols], on="trading_date", how="left")
    base = pd.merge(base, breadth, on="trading_date", how="left")
    for col in NEW_MARKET_FEATURES:
        base[col] = base[col].ffill().fillna(0.0)

    # 3. Cross-Sectional Rank Features (percentile rank per date across stocks)
    logger.info("Computing cross-sectional rank features per trading date...")
    base["cs_rank_rsi_14"] = base.groupby("trading_date")["rsi_14"].rank(pct=True).fillna(0.5)
    base["cs_rank_ret_20d"] = base.groupby("trading_date")["ret_20d"].rank(pct=True).fillna(0.5)
    base["cs_rank_vol_20d"] = base.groupby("trading_date")["vol_20d"].rank(pct=True).fillna(0.5)
    base["cs_rank_volume"] = base.groupby("trading_date")["volume"].rank(pct=True).fillna(0.5)

    # 4. Target Formulations
    logger.info("Building target formulations (Baseline, Excess, Vol-Scaled, Rank Tercile)...")
    
    # Target 0: Raw price return 3-class (+/-3%)
    base["target_raw_cls_20d"] = base["target_cls_20d"].astype(int)

    # Target 1: KSE-100 Excess return 3-class (+/-3%)
    excess_ret = base["target_excess_20d_pct"].fillna(0.0)
    base["target_excess_cls_20d"] = np.where(
        excess_ret < -3.0, 0, np.where(excess_ret > 3.0, 2, 1)
    ).astype(int)

    # Target 2: Volatility-Scaled 3-Class Target
    # Calibrate multiplier k on initial pre-2018 training history once
    initial_train_mask = pd.to_datetime(base["trading_date"]).dt.year < 2018
    init_ret = base.loc[initial_train_mask, "target_ret_20d_pct"].abs()
    init_vol = base.loc[initial_train_mask, "vol_20d"].clip(lower=1.0, upper=25.0)
    # Find k such that P(|R_20d| > k * vol_20d) ≈ 66.7% (so Flat is ~33.3%)
    ratios = (init_ret / init_vol).dropna()
    k_vol = float(np.quantile(ratios, 0.3333)) if len(ratios) > 100 else 0.5
    k_vol = round(float(np.clip(k_vol, 0.25, 1.25)), 4)
    logger.info("Calibrated fixed volatility multiplier k = %.4f on pre-2018 history", k_vol)

    vol_thresh = (k_vol * base["vol_20d"]).clip(lower=1.5, upper=20.0)
    base["target_vol_scaled_cls_20d"] = np.where(
        base["target_ret_20d_pct"] < -vol_thresh, 0,
        np.where(base["target_ret_20d_pct"] > vol_thresh, 2, 1)
    ).astype(int)

    # Target 3: Cross-Sectional Quantile Rank Tercile Target
    def _rank_terciles(s: pd.Series) -> pd.Series:
        if len(s) >= 6:
            ranks = s.rank(method="first", pct=True)
            return np.where(ranks <= 0.3333, 0, np.where(ranks >= 0.6667, 2, 1))
        return np.ones(len(s), dtype=int)

    base["target_rank_tercile_cls_20d"] = base.groupby("trading_date")["target_ret_20d_pct"].transform(_rank_terciles).astype(int)

    logger.info("Target distribution summary:")
    for t_col in ["target_raw_cls_20d", "target_excess_cls_20d", "target_vol_scaled_cls_20d", "target_rank_tercile_cls_20d"]:
        cnts = base[t_col].value_counts(normalize=True).to_dict()
        logger.info("  %s: Down=%.3f, Flat=%.3f, Up=%.3f", t_col, cnts.get(0, 0), cnts.get(1, 0), cnts.get(2, 0))

    return base, k_vol
