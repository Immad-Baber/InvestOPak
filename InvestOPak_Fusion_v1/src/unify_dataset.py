"""Central Dataset Unifier: Integrates the 5 Component Streams into Unified Dataset.

Builds the unified 5-component research dataset for all 102 PSX stocks (2021-2026):
1. Reuses cleaned V3 price panel (CRSP split-adjusted, Oct 2026 replay excised).
2. Integrates Causal HMM Stream (market regime probabilities).
3. Integrates GA Indicator Stream (multi-horizon indicator family).
4. Integrates Technical & Cross-Sectional Ranking Stream (relative returns, beta, ranks).
5. Integrates Fundamental Stream (point-in-time valuation, margins, growth).
6. Integrates News & Sentiment Stream (market & company FinBERT sentiment + coverage flags).
7. Incorporates AlphaFactorRegistry (ready for AlphaGen).
8. Exports unified parquet and json manifest.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

from .alpha_registry import AlphaFactorRegistry
from .fundamental_stream import load_point_in_time_fundamentals
from .ga_stream import generate_ga_technical_features
from .hmm_stream import generate_causal_hmm_features
from .news_stream import load_news_and_sentiment_features
from .technical_stream import generate_technical_and_cross_sectional_features

logger = logging.getLogger("fusion.unify")

KNOWN_SPLITS = [
    ("SYS", "2022-03-31", 0.50),
    ("SYS", "2025-06-02", 0.25),
    ("MARI", "2024-09-16", 0.1111),
]


def adjust_corporate_actions(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Apply CRSP backward adjustments and excise the 658 Oct 2026 synthetic duplicate bars."""
    df = raw_df.copy().sort_values(["effective_ticker", "trading_date"]).reset_index(drop=True)

    # 1. Excise synthetic duplicate replay window (2026-10-14 to 2026-10-22)
    oct_mask = (df["trading_date"] >= "2026-10-14") & (df["trading_date"] <= "2026-10-22")
    df = df[~oct_mask].reset_index(drop=True)

    # 2. Apply split adjustments
    df["adj_close"] = df["close"].astype(float)
    df["adj_open"] = df["open"].astype(float)
    df["adj_high"] = df["high"].astype(float)
    df["adj_low"] = df["low"].astype(float)

    for sym, ex_date, factor in KNOWN_SPLITS:
        mask = (df["effective_ticker"] == sym) & (df["trading_date"] < ex_date)
        if mask.any():
            df.loc[mask, "adj_close"] *= factor
            df.loc[mask, "adj_open"] *= factor
            df.loc[mask, "adj_high"] *= factor
            df.loc[mask, "adj_low"] *= factor

    # Recompute forward 20-session return across gap
    df["fwd_close_20d"] = df.groupby("effective_ticker")["adj_close"].shift(-20)
    df["fwd_ret_20d"] = ((df["fwd_close_20d"] - df["adj_close"]) / df["adj_close"]) * 100.0

    # 3-class target: 0 (Bearish < -3%), 1 (Sideways [-3%, +3%]), 2 (Bullish > +3%)
    df["target_raw_cls_20d"] = np.where(
        df["fwd_ret_20d"] < -3.0,
        0,
        np.where(df["fwd_ret_20d"] > 3.0, 2, 1),
    )
    # Set to NaN where fwd_ret_20d is NaN (the last 20 sessions of history)
    df.loc[df["fwd_ret_20d"].isna(), "target_raw_cls_20d"] = np.nan

    return df


def build_unified_fusion_dataset(
    repo_root: Path,
    output_parquet_path: Path,
    output_manifest_path: Path,
    start_year: int = 2021,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Build and save the complete unified 5-component dataset."""
    logger.info("==================================================================")
    logger.info("   BUILDING UNIFIED 5-COMPONENT DATASET (InvestOPak_Fusion_v1)    ")
    logger.info("==================================================================")

    data_v2_dir = repo_root / "independent_forecasting_v2/data_v2"
    panel_a_path = data_v2_dir / "track_a_technical_panel.parquet"
    panel_b_path = data_v2_dir / "track_b_fundamental_panel.parquet"
    panel_c_path = data_v2_dir / "track_c_news_panel.parquet"
    kse_path = data_v2_dir / "market_index_kse100_v2.parquet"

    # Step 1: Load and clean price panel
    logger.info("1/7 Loading Track A panel and applying CRSP split adjustments...")
    raw_a = pd.read_parquet(panel_a_path)
    adj_a = adjust_corporate_actions(raw_a)

    kse_df = pd.read_parquet(kse_path)

    # Step 2: Causal HMM Stream
    hmm_cache_path = output_parquet_path.parent / "hmm_kse100_cache.parquet"
    if hmm_cache_path.exists():
        logger.info("2/7 Loading cached Causal HMM market regime probabilities from %s...", hmm_cache_path.name)
        hmm_df = pd.read_parquet(hmm_cache_path)
    else:
        logger.info("2/7 Generating Causal Gaussian HMM market regime probabilities...")
        hmm_df = generate_causal_hmm_features(kse_df)
        hmm_df.to_parquet(hmm_cache_path, index=False)
        logger.info("Cached causal HMM features to %s.", hmm_cache_path.name)

    # Step 3: GA Technical Stream
    logger.info("3/7 Generating GA multi-horizon technical indicators...")
    ga_dfs = []
    for tk, grp in adj_a.groupby("effective_ticker"):
        ga_dfs.append(generate_ga_technical_features(grp))
    ga_df = pd.concat(ga_dfs, ignore_index=True)

    # Step 4: Technical & Cross-Sectional Ranking Stream
    logger.info("4/7 Generating Technical, Relative Beta, and Cross-Sectional Ranks...")
    tech_df = generate_technical_and_cross_sectional_features(adj_a, kse_df)

    # Step 5: Fundamental Stream
    logger.info("5/7 Loading Point-in-Time Fundamental Features...")
    fund_df = load_point_in_time_fundamentals(panel_b_path)

    # Step 6: News & Sentiment Stream
    logger.info("6/7 Loading News, FinBERT Sentiment & Coverage Flags...")
    news_df = load_news_and_sentiment_features(panel_c_path)

    # Step 7: Merge all 5 streams
    logger.info("7/7 Merging 5 streams on [effective_ticker, trading_date]...")
    keys = ["effective_ticker", "trading_date"]

    base = adj_a[keys + ["open", "high", "low", "close", "volume", "adj_close", "fwd_ret_20d", "target_raw_cls_20d"]].copy()
    base["year"] = base["trading_date"].str[:4].astype(int)

    # Filter to requested evaluation scope (e.g. 2021-2026)
    base = base[base["year"] >= start_year].reset_index(drop=True)

    # Merge HMM (date-level)
    merged = pd.merge(base, hmm_df, on="trading_date", how="left")

    # Merge GA stream
    merged = pd.merge(merged, ga_df, on=keys, how="left")

    # Merge Technical & Cross-Sectional stream
    tech_only_cols = [c for c in tech_df.columns if c not in keys]
    merged = pd.merge(merged, tech_df[keys + tech_only_cols], on=keys, how="left")

    # Merge Fundamental stream
    fund_only_cols = [c for c in fund_df.columns if c not in keys]
    merged = pd.merge(merged, fund_df[keys + fund_only_cols], on=keys, how="left")

    # Merge News stream
    news_only_cols = [c for c in news_df.columns if c not in keys]
    merged = pd.merge(merged, news_df[keys + news_only_cols], on=keys, how="left")

    # Plug in AlphaFactorRegistry factors (if any registered)
    alpha_df = AlphaFactorRegistry.compute_all(merged)
    if len(alpha_df.columns) > 0:
        merged = pd.concat([merged, alpha_df], axis=1)

    # Filter out rows with unresolvable future returns (the last 20 trading sessions of 2026)
    merged_clean = merged[merged["target_raw_cls_20d"].notna()].copy().reset_index(drop=True)
    merged_clean["target_raw_cls_20d"] = merged_clean["target_raw_cls_20d"].astype(int)

    # Save artifact
    output_parquet_path.parent.mkdir(parents=True, exist_ok=True)
    merged_clean.to_parquet(output_parquet_path, index=False)
    logger.info("Saved unified dataset (%d rows, %d columns) to %s", len(merged_clean), len(merged_clean.columns), output_parquet_path.name)

    # Feature categorization for manifest
    feature_categories = {
        "HMM_Stream": [c for c in hmm_df.columns if c != "trading_date"],
        "GA_Technical_Stream": [c for c in ga_df.columns if c not in keys],
        "Technical_and_Cross_Sectional": tech_only_cols,
        "Fundamental_Stream": fund_only_cols,
        "News_Sentiment_Stream": news_only_cols,
        "AlphaGen_Modular_Factors": AlphaFactorRegistry.list_factors(),
    }
    all_feature_cols = []
    for cols in feature_categories.values():
        all_feature_cols.extend(cols)

    manifest = {
        "dataset_name": "InvestOPak_Fusion_v1_Unified_Dataset",
        "total_rows": len(merged_clean),
        "total_columns": len(merged_clean.columns),
        "feature_count": len(all_feature_cols),
        "evaluation_period": f"{start_year}-2026",
        "unique_tickers": int(merged_clean["effective_ticker"].nunique()),
        "unique_dates": int(merged_clean["trading_date"].nunique()),
        "earliest_date": str(merged_clean["trading_date"].min()),
        "latest_date": str(merged_clean["trading_date"].max()),
        "feature_categories": feature_categories,
        "all_feature_columns": all_feature_cols,
        "target_distribution": merged_clean["target_raw_cls_20d"].value_counts().to_dict(),
    }

    with open(output_manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    logger.info("Saved dataset manifest to %s", output_manifest_path.name)

    return merged_clean, manifest
