"""Same-Cohort Comparator: Raw Prices vs CRSP Backward-Adjusted Prices on Identical Rows.

Implements Item 3:
- Joins raw and adjusted price Track A OOF predictions on the exact intersection of (ticker, trading_date).
- Evaluates metrics on identical rows.
- Executes paired date-block bootstrap hypothesis tests on Delta Log Loss, Delta IC, and Delta Macro F1.
- Determines whether price adjustments produce statistically significant metric shifts.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, log_loss

from v3_src.evaluator import compute_full_eval_metrics
from v3_src.significance_engine import (
    compute_ic_date_block_bootstrap_ci,
    compute_newey_west_ic_stats,
    compute_non_overlapping_ic_stats,
)


def run_same_cohort_raw_vs_adj_comparison(
    raw_oof_path: str | pd.DataFrame,
    adj_oof_path: str | pd.DataFrame,
    n_bootstrap: int = 2500,
    block_size_days: int = 20,
    seed: int = 42,
) -> Dict[str, Any]:
    """Execute rigorous same-cohort paired evaluation between Raw and Adjusted Price Track A."""
    df_raw = pd.read_parquet(raw_oof_path) if isinstance(raw_oof_path, str) else raw_oof_path.copy()
    df_adj = pd.read_parquet(adj_oof_path) if isinstance(adj_oof_path, str) else adj_oof_path.copy()

    # Suffix columns
    r_cols = {
        "y_true": "y_true_raw",
        "p_bearish": "p_raw_0",
        "p_sideways": "p_raw_1",
        "p_bullish": "p_raw_2",
        "pred_score": "pred_score_raw",
        "fwd_ret_20d": "ret_raw",
    }
    a_cols = {
        "y_true": "y_true_adj",
        "p_bearish": "p_adj_0",
        "p_sideways": "p_adj_1",
        "p_bullish": "p_adj_2",
        "pred_score": "pred_score_adj",
        "fwd_ret_20d": "ret_adj",
    }

    sub_r = df_raw[["effective_ticker", "trading_date"] + list(r_cols.keys())].rename(columns=r_cols)
    sub_a = df_adj[["effective_ticker", "trading_date"] + list(a_cols.keys())].rename(columns=a_cols)

    # Exact inner join on identical rows
    merged = pd.merge(sub_r, sub_a, on=["effective_ticker", "trading_date"], how="inner").sort_values(["trading_date", "effective_ticker"]).reset_index(drop=True)
    N = len(merged)

    # 1. Raw Metrics on Identical Rows
    y_raw = merged["y_true_raw"].to_numpy().astype(int)
    p_raw = merged[["p_raw_0", "p_raw_1", "p_raw_2"]].to_numpy()
    p_raw = np.clip(p_raw / np.maximum(p_raw.sum(axis=1, keepdims=True), 1e-12), 1e-6, 1.0 - 1e-6)
    p_raw /= p_raw.sum(axis=1, keepdims=True)

    m_raw = compute_full_eval_metrics(y_raw, p_raw)

    # 2. Adjusted Metrics on Identical Rows
    y_adj = merged["y_true_adj"].to_numpy().astype(int)
    p_adj = merged[["p_adj_0", "p_adj_1", "p_adj_2"]].to_numpy()
    p_adj = np.clip(p_adj / np.maximum(p_adj.sum(axis=1, keepdims=True), 1e-12), 1e-6, 1.0 - 1e-6)
    p_adj /= p_adj.sum(axis=1, keepdims=True)

    m_adj = compute_full_eval_metrics(y_adj, p_adj)

    # 3. Daily Cross-Sectional ICs per date
    raw_ic_by_date = {}
    adj_ic_by_date = {}
    for dt, grp in merged.groupby("trading_date"):
        if len(grp) >= 5:
            r1, _ = spearmanr(grp["pred_score_raw"], grp["ret_raw"])
            r2, _ = spearmanr(grp["pred_score_adj"], grp["ret_adj"])
            if not np.isnan(r1):
                raw_ic_by_date[dt] = r1
            if not np.isnan(r2):
                adj_ic_by_date[dt] = r2

    common_ic_dates = sorted(list(set(raw_ic_by_date.keys()).intersection(set(adj_ic_by_date.keys()))))
    raw_ics = np.array([raw_ic_by_date[d] for d in common_ic_dates])
    adj_ics = np.array([adj_ic_by_date[d] for d in common_ic_dates])

    raw_nw = compute_newey_west_ic_stats(raw_ics, max_lag=20)
    adj_nw = compute_newey_west_ic_stats(adj_ics, max_lag=20)

    # Non-overlapping
    raw_sub_df = pd.DataFrame({"trading_date": common_ic_dates, "pred_score": [merged[merged["trading_date"] == d]["pred_score_raw"].iloc[0] for d in common_ic_dates], "fwd_ret_20d": [merged[merged["trading_date"] == d]["ret_raw"].iloc[0] for d in common_ic_dates]})
    adj_sub_df = pd.DataFrame({"trading_date": common_ic_dates, "pred_score": [merged[merged["trading_date"] == d]["pred_score_adj"].iloc[0] for d in common_ic_dates], "fwd_ret_20d": [merged[merged["trading_date"] == d]["ret_adj"].iloc[0] for d in common_ic_dates]})

    # 4. Paired Date-Block Bootstrap
    dates = sorted(merged["trading_date"].unique())
    blocks = [dates[i : i + block_size_days] for i in range(0, len(dates), block_size_days)]
    n_b = len(blocks)
    blk_idx_map = {b: merged.index[merged["trading_date"].isin(blocks[b])].to_numpy() for b in range(n_b)}

    rng = np.random.default_rng(seed)
    boot_delta_ll = []
    boot_delta_ic = []
    boot_delta_f1 = []

    # One-hot representations for fast bootstrap
    oh_raw = np.eye(3)[y_raw]
    oh_adj = np.eye(3)[y_adj]

    for _ in range(n_bootstrap):
        sampled_b = rng.integers(0, n_b, size=n_b)
        idx = np.concatenate([blk_idx_map[b] for b in sampled_b if len(blk_idx_map[b]) > 0])

        # Delta Log Loss = LL_adj - LL_raw (Negative means adjusted is better)
        ll_r = float(-np.mean(np.sum(oh_raw[idx] * np.log(p_raw[idx]), axis=1)))
        ll_a = float(-np.mean(np.sum(oh_adj[idx] * np.log(p_adj[idx]), axis=1)))
        boot_delta_ll.append(ll_a - ll_r)

        # Delta Macro F1 = F1_adj - F1_raw (Positive means adjusted is better)
        yp_r = np.argmax(p_raw[idx], axis=1)
        yp_a = np.argmax(p_adj[idx], axis=1)
        f1_r = f1_score(y_raw[idx], yp_r, average="macro", zero_division=0)
        f1_a = f1_score(y_adj[idx], yp_a, average="macro", zero_division=0)
        boot_delta_f1.append(f1_a - f1_r)

        # Delta IC on sampled dates
        sampled_dts = [d for b in sampled_b for d in blocks[b]]
        ic_r_s = [raw_ic_by_date[d] for d in sampled_dts if d in raw_ic_by_date]
        ic_a_s = [adj_ic_by_date[d] for d in sampled_dts if d in adj_ic_by_date]
        if ic_r_s and ic_a_s:
            boot_delta_ic.append(float(np.mean(ic_a_s) - np.mean(ic_r_s)))

    ci_ll = (round(float(np.percentile(boot_delta_ll, 2.5)), 5), round(float(np.percentile(boot_delta_ll, 97.5)), 5))
    ci_ic = (round(float(np.percentile(boot_delta_ic, 2.5)), 5), round(float(np.percentile(boot_delta_ic, 97.5)), 5))
    ci_f1 = (round(float(np.percentile(boot_delta_f1, 2.5)), 5), round(float(np.percentile(boot_delta_f1, 97.5)), 5))

    p_val_ll = 2.0 * min(float((np.array(boot_delta_ll) >= 0).mean()), float((np.array(boot_delta_ll) <= 0).mean()))
    p_val_ic = 2.0 * min(float((np.array(boot_delta_ic) >= 0).mean()), float((np.array(boot_delta_ic) <= 0).mean()))
    p_val_f1 = 2.0 * min(float((np.array(boot_delta_f1) >= 0).mean()), float((np.array(boot_delta_f1) <= 0).mean()))

    return {
        "identical_cohort_samples": N,
        "raw_prices": {
            "metrics": m_raw,
            "daily_ic": raw_nw["mean_ic"],
            "ic_t_stat_naive": raw_nw["t_naive"],
            "ic_t_stat_newey_west": raw_nw["t_nw"],
        },
        "adjusted_prices": {
            "metrics": m_adj,
            "daily_ic": adj_nw["mean_ic"],
            "ic_t_stat_naive": adj_nw["t_naive"],
            "ic_t_stat_newey_west": adj_nw["t_nw"],
        },
        "paired_bootstrap": {
            "delta_log_loss": round(float(np.mean(boot_delta_ll)), 5),
            "delta_log_loss_ci95": ci_ll,
            "p_val_delta_log_loss": round(p_val_ll, 4),
            "is_log_loss_significant": bool(not (ci_ll[0] <= 0 <= ci_ll[1])),
            "delta_daily_ic": round(float(np.mean(boot_delta_ic)), 5),
            "delta_daily_ic_ci95": ci_ic,
            "p_val_delta_daily_ic": round(p_val_ic, 4),
            "is_daily_ic_significant": bool(not (ci_ic[0] <= 0 <= ci_ic[1])),
            "delta_macro_f1": round(float(np.mean(boot_delta_f1)), 5),
            "delta_macro_f1_ci95": ci_f1,
            "p_val_delta_macro_f1": round(p_val_f1, 4),
            "is_macro_f1_significant": bool(not (ci_f1[0] <= 0 <= ci_f1[1])),
        },
    }
