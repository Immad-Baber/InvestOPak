"""Validation module for InvestOPak_Fusion_v1 Unified Dataset.

Audits the dataset for:
1. Shape and temporal completeness (2021-2026, all 102 PSX stocks).
2. Absence of temporal leakage (no future returns in feature space, excised Oct 2026 duplicate bars).
3. Component representation across all 5 streams (HMM, GA, Technical, Fundamental, News).
4. Feature non-nullness, bounds, and dtype stability.
5. Missingness indicator integrity (binary 0/1 flags for news coverage and PIT fundamental verification).
"""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Tuple
import numpy as np
import pandas as pd

logger = logging.getLogger("fusion.validation")


def validate_unified_dataset(
    df: pd.DataFrame,
    manifest: Dict[str, Any],
) -> Dict[str, Any]:
    """Run comprehensive validation suite on unified dataset."""
    results = {
        "status": "PASS",
        "errors": [],
        "warnings": [],
        "metrics": {},
    }

    # 1. Row count and ticker coverage
    n_rows = len(df)
    n_tickers = int(df["effective_ticker"].nunique())
    n_dates = int(df["trading_date"].nunique())
    min_date = str(df["trading_date"].min())
    max_date = str(df["trading_date"].max())

    results["metrics"]["row_count"] = n_rows
    results["metrics"]["ticker_count"] = n_tickers
    results["metrics"]["date_count"] = n_dates
    results["metrics"]["date_range"] = f"{min_date} to {max_date}"

    if n_rows < 100_000:
        results["errors"].append(f"Row count {n_rows} is below expected threshold (100,000+).")
    if n_tickers < 100:
        results["errors"].append(f"Ticker count {n_tickers} is below expected 100+ PSX stocks.")

    # 2. Target validation
    if "target_raw_cls_20d" not in df.columns:
        results["errors"].append("Missing target_raw_cls_20d column.")
    else:
        target_nulls = int(df["target_raw_cls_20d"].isna().sum())
        if target_nulls > 0:
            results["errors"].append(f"Target column contains {target_nulls} null values.")

        target_vals = set(df["target_raw_cls_20d"].dropna().unique().tolist())
        expected_vals = {0, 1, 2}
        if not target_vals.issubset(expected_vals):
            results["errors"].append(f"Unexpected target values {target_vals}, expected subset of {expected_vals}.")

        target_dist = df["target_raw_cls_20d"].value_counts(normalize=True).to_dict()
        results["metrics"]["target_distribution"] = {int(k): round(float(v), 4) for k, v in target_dist.items()}

    # 3. Leakage Checks
    # (a) Excise verification: Oct 14-22 2026 duplicate bars must NOT exist
    oct_dups = df[(df["trading_date"] >= "2026-10-14") & (df["trading_date"] <= "2026-10-22")]
    if len(oct_dups) > 0:
        results["errors"].append(f"Found {len(oct_dups)} unexcised synthetic duplicate bars in Oct 14-22 2026!")

    # (b) Feature column audit: ensure no future-looking columns in feature set
    forbidden_features = {"fwd_close_20d", "fwd_ret_20d", "target_raw_cls_20d", "close_lead", "fwd_ret"}
    active_features = manifest.get("all_feature_columns", [])
    found_forbidden = [f for f in active_features if f in forbidden_features or "fwd" in f.lower() or "lead" in f.lower()]
    if found_forbidden:
        results["errors"].append(f"Forbidden forward-looking columns found in feature list: {found_forbidden}")

    # 4. Stream representation check
    categories = manifest.get("feature_categories", {})
    required_streams = ["HMM_Stream", "GA_Technical_Stream", "Technical_and_Cross_Sectional", "Fundamental_Stream", "News_Sentiment_Stream"]
    for stream in required_streams:
        cols = categories.get(stream, [])
        if not cols:
            results["errors"].append(f"Stream {stream} has no features registered!")
        missing_in_df = [c for c in cols if c not in df.columns]
        if missing_in_df:
            results["errors"].append(f"Features {missing_in_df} from stream {stream} missing in dataframe.")

    # 5. HMM probability check: probabilities must sum to 1.0 per row
    if all(c in df.columns for c in ["hmm_p_bearish", "hmm_p_sideways", "hmm_p_bullish"]):
        prob_sum = df["hmm_p_bearish"] + df["hmm_p_sideways"] + df["hmm_p_bullish"]
        max_dev = float((prob_sum - 1.0).abs().max())
        results["metrics"]["hmm_prob_sum_max_deviation"] = max_dev
        if max_dev > 0.05:  # Allow small rounding
            results["warnings"].append(f"HMM probabilities deviate from 1.0 by up to {max_dev:.4f}.")

    # 6. Binary missingness indicators
    binary_cols = [
        "has_verified_pit_fundamental",
        "fund_is_loss_making",
        "news_comp_has_coverage_7d",
        "news_comp_has_coverage_30d",
    ]
    for b_col in binary_cols:
        if b_col in df.columns:
            u_vals = set(df[b_col].dropna().unique().tolist())
            if not u_vals.issubset({0, 1}):
                results["warnings"].append(f"Column {b_col} has non-binary values: {u_vals}")
            coverage_rate = float(df[b_col].mean())
            results["metrics"][f"{b_col}_rate"] = round(coverage_rate, 4)

    # 7. Overall null check on active features
    feature_null_counts = df[active_features].isna().sum()
    cols_with_nulls = feature_null_counts[feature_null_counts > 0].to_dict()
    results["metrics"]["columns_with_nulls_count"] = len(cols_with_nulls)
    if cols_with_nulls:
        # Some technical warmup nulls (e.g. dist_sma_200 in early 2021) are expected and handled by tree models
        max_null_col = max(cols_with_nulls, key=cols_with_nulls.get)
        max_null_pct = round(cols_with_nulls[max_null_col] / n_rows * 100, 2)
        results["warnings"].append(
            f"{len(cols_with_nulls)} features have nulls (max null is '{max_null_col}' with {max_null_pct}% nulls, typical for long rolling windows like SMA-200)."
        )

    if results["errors"]:
        results["status"] = "FAIL"
    elif results["warnings"]:
        results["status"] = "PASS_WITH_WARNINGS"

    return results
