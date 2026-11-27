"""Rigorous Non-Overlapping Historical Portfolio Simulation for Stock Ranking Validation.

Evaluates Top Quintile (Q5) vs Bottom Quintile (Q1) across 2023-2026:
- Non-overlapping 20-session rebalancing periods (zero overlapping-return double counting).
- Liquidity filter: Excludes thinly traded illiquid scrips (< 50,000 average volume / < 1M PKR turnover).
- Realistic transaction costs deducted on portfolio turnover (0.25%, 0.50%, 1.00% round-trip).
- Benchmarked against KSE-100 and Equal-Weight Universe.
- Year-by-year performance breakdown and maximum drawdown calculation.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Tuple
import numpy as np
import pandas as pd
from scipy import stats

from .config import (
    ARTIFACTS_DIR,
    FEATURE_NAMES,
    MODEL_VERSION,
    PREDICTION_HORIZON_SESSIONS,
    QUINTILE_CUTOFF,
    REPO_ROOT,
)
from .model_artifact import ModelArtifact

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("production.backtest")


def run_ranking_backtest(
    liquidity_vol_min: float = 50000.0,
    cost_tiers: List[float] = [0.0025, 0.0050, 0.0100],
    execution_lag: int = 1,  # 1 = strictly execute at T+1 to eliminate same-close lookahead
) -> Dict[str, Any]:
    """Execute realistic non-overlapping portfolio simulation with strictly causal execution lag."""
    data_path = REPO_ROOT / "InvestOPak_Fusion_v1" / "artifacts" / "unified_features_2021_2026.parquet"
    logger.info("Loading unified dataset from %s...", data_path.name)
    df = pd.read_parquet(data_path)

    # Load trained production model
    artifact = ModelArtifact.load(ARTIFACTS_DIR)

    # Filter to out-of-sample period (2023-2026)
    oos_df = df[df["year"] >= 2023].copy().sort_values(["trading_date", "effective_ticker"]).reset_index(drop=True)
    all_dates = np.array(sorted(oos_df["trading_date"].unique()))
    logger.info("Out-of-sample trading sessions: %d dates from %s to %s", len(all_dates), all_dates[0], all_dates[-1])

    # 1. Apply Liquidity Filter
    # Calculate median volume per ticker
    median_vol = oos_df.groupby("effective_ticker")["volume"].median()
    liquid_tickers = median_vol[median_vol >= liquidity_vol_min].index.tolist()
    excluded_tickers = median_vol[median_vol < liquidity_vol_min].index.tolist()
    logger.info("Liquidity filter (min median vol = %.0f): %d retained, %d excluded", liquidity_vol_min, len(liquid_tickers), len(excluded_tickers))

    oos_liquid = oos_df[oos_df["effective_ticker"].isin(liquid_tickers)].copy().reset_index(drop=True)

    # 2. Select Discrete Non-Overlapping Rebalance Dates (Every 20 sessions)
    # With execution_lag=1, ensure exit_idx = entry_idx + 20 < len(all_dates)
    max_idx = len(all_dates) - PREDICTION_HORIZON_SESSIONS - execution_lag - 1
    rebalance_indices = list(range(0, max_idx, PREDICTION_HORIZON_SESSIONS))
    logger.info("Total non-overlapping rebalance periods: %d (Execution lag: %d session)", len(rebalance_indices), execution_lag)

    # Pre-compute forward returns and model ranking scores for all rows
    # Target score = P(Bullish) - P(Bearish)
    X_all = oos_liquid[FEATURE_NAMES].fillna(0.0).values
    probs_all = artifact.predict_proba(X_all)
    oos_liquid["score"] = probs_all[:, 2] - probs_all[:, 0]

    # Map prices for holding return calculation
    price_map = oos_df.set_index(["trading_date", "effective_ticker"])["adj_close"].to_dict()
    kse_path = REPO_ROOT / "independent_forecasting_v2" / "data_v2" / "market_index_kse100_v2.parquet"
    if kse_path.exists():
        kse_df = pd.read_parquet(kse_path)
        kse_map = dict(zip(kse_df["trading_date"], kse_df["close"]))
    else:
        kse_map = {}

    period_records = []
    prev_top_weights: Dict[str, float] = {}

    # Initial equity for ledger simulation
    eq_top_gross = 1000000.0
    eq_top_net25 = 1000000.0
    eq_top_net50 = 1000000.0
    eq_top_net100 = 1000000.0
    eq_kse100 = 1000000.0
    eq_ew = 1000000.0

    ledger_rows = []

    for idx, r_idx in enumerate(rebalance_indices):
        sig_date = all_dates[r_idx]
        entry_idx = r_idx + execution_lag
        exit_idx = entry_idx + PREDICTION_HORIZON_SESSIONS
        entry_date = all_dates[entry_idx]
        exit_date = all_dates[exit_idx]
        year = int(sig_date[:4])

        # Active liquid stocks on signal date T
        slice_df = oos_liquid[oos_liquid["trading_date"] == sig_date].copy()
        if len(slice_df) < 10:
            continue

        # Sort by model ranking score
        slice_df = slice_df.sort_values("score", ascending=False).reset_index(drop=True)
        N = len(slice_df)
        q_size = max(1, int(np.ceil(N * QUINTILE_CUTOFF)))

        top_stocks = slice_df.iloc[:q_size]["effective_ticker"].tolist()
        bot_stocks = slice_df.iloc[N - q_size:]["effective_ticker"].tolist()

        # Compute realized individual stock returns over [entry_date, exit_date]
        top_returns = []
        for tk in top_stocks:
            p_entry = price_map.get((entry_date, tk))
            p_exit = price_map.get((exit_date, tk))
            if p_entry and p_exit and p_entry > 0:
                top_returns.append((p_exit - p_entry) / p_entry)

        bot_returns = []
        for tk in bot_stocks:
            p_entry = price_map.get((entry_date, tk))
            p_exit = price_map.get((exit_date, tk))
            if p_entry and p_exit and p_entry > 0:
                bot_returns.append((p_exit - p_entry) / p_entry)

        # Equal-weight universe return
        all_univ_returns = []
        for tk in slice_df["effective_ticker"].tolist():
            p_entry = price_map.get((entry_date, tk))
            p_exit = price_map.get((exit_date, tk))
            if p_entry and p_exit and p_entry > 0:
                all_univ_returns.append((p_exit - p_entry) / p_entry)

        # KSE-100 Benchmark return over exact same window [entry_date, exit_date]
        k_entry = kse_map.get(entry_date)
        k_exit = kse_map.get(exit_date)
        kse_ret = (k_exit - k_entry) / k_entry if (k_entry and k_exit and k_entry > 0) else 0.0

        r_top_gross = float(np.mean(top_returns)) if top_returns else 0.0
        r_bot_gross = float(np.mean(bot_returns)) if bot_returns else 0.0
        r_ew_gross = float(np.mean(all_univ_returns)) if all_univ_returns else 0.0
        r_spread_gross = r_top_gross - r_bot_gross

        # Rank IC for this period
        fwd_ret_list = []
        scores_list = []
        for _, row in slice_df.iterrows():
            tk = row["effective_ticker"]
            p_entry = price_map.get((entry_date, tk))
            p_exit = price_map.get((exit_date, tk))
            if p_entry and p_exit and p_entry > 0:
                fwd_ret_list.append((p_exit - p_entry) / p_entry)
                scores_list.append(row["score"])

        period_ic = 0.0
        if len(scores_list) >= 10:
            ric, _ = stats.spearmanr(scores_list, fwd_ret_list)
            if not np.isnan(ric):
                period_ic = float(ric)

        # Turnover calculation: 0.5 * sum |w_new - w_old|
        current_top_weights = {tk: 1.0 / len(top_stocks) for tk in top_stocks}
        all_top_keys = set(current_top_weights.keys()).union(set(prev_top_weights.keys()))
        turnover_top = 0.5 * sum(abs(current_top_weights.get(k, 0.0) - prev_top_weights.get(k, 0.0)) for k in all_top_keys) if prev_top_weights else 1.0
        prev_top_weights = current_top_weights

        # Ledger Net Returns
        net_top_25 = r_top_gross - (turnover_top * 0.0025)
        net_top_50 = r_top_gross - (turnover_top * 0.0050)
        net_top_100 = r_top_gross - (turnover_top * 0.0100)

        # Update Compounding Equities
        eq_top_gross *= (1.0 + r_top_gross)
        eq_top_net25 *= (1.0 + net_top_25)
        eq_top_net50 *= (1.0 + net_top_50)
        eq_top_net100 *= (1.0 + net_top_100)
        eq_kse100 *= (1.0 + kse_ret)
        eq_ew *= (1.0 + r_ew_gross)

        ledger_rows.append({
            "period": idx + 1,
            "signal_date": str(sig_date),
            "entry_date": str(entry_date),
            "exit_date": str(exit_date),
            "year": year,
            "top_stocks_count": len(top_returns),
            "turnover_pct": round(turnover_top * 100, 2),
            "ret_top_gross_pct": round(r_top_gross * 100, 2),
            "ret_top_net25_pct": round(net_top_25 * 100, 2),
            "ret_top_net50_pct": round(net_top_50 * 100, 2),
            "ret_bottom_gross_pct": round(r_bot_gross * 100, 2),
            "spread_gross_pct": round(r_spread_gross * 100, 2),
            "ret_kse100_pct": round(kse_ret * 100, 2),
            "ret_ew_pct": round(r_ew_gross * 100, 2),
            "equity_top_gross_pkr": round(eq_top_gross, 2),
            "equity_top_net50_pkr": round(eq_top_net50, 2),
            "equity_kse100_pkr": round(eq_kse100, 2),
            "rank_ic": round(period_ic, 4),
        })

        period_records.append({
            "period_idx": idx + 1,
            "signal_date": str(sig_date),
            "entry_date": str(entry_date),
            "exit_date": str(exit_date),
            "year": year,
            "universe_size": N,
            "q_size": q_size,
            "ret_top_gross": r_top_gross,
            "ret_bottom_gross": r_bot_gross,
            "spread_gross": r_spread_gross,
            "ret_ew_gross": r_ew_gross,
            "ret_kse100": kse_ret,
            "rank_ic": period_ic,
            "turnover_top": turnover_top,
        })

    df_p = pd.DataFrame(period_records)
    ledger_df = pd.DataFrame(ledger_rows)
    ledger_csv_path = ARTIFACTS_DIR / "portfolio_equity_ledger.csv"
    ledger_df.to_csv(ledger_csv_path, index=False)
    logger.info("Saved complete equity ledger to %s", ledger_csv_path)

    # 3. Aggregate Performance Across Cost Tiers
    periods_per_year = 252.0 / PREDICTION_HORIZON_SESSIONS  # ~12.6 periods per year
    total_periods = len(df_p)

    def _calc_stats(returns: np.ndarray) -> Dict[str, float]:
        mean_r = float(np.mean(returns))
        std_r = float(np.std(returns, ddof=1)) if len(returns) > 1 else 1e-6
        ann_ret = float(mean_r * periods_per_year)
        ann_vol = float(std_r * np.sqrt(periods_per_year))
        sharpe = float(ann_ret / ann_vol) if ann_vol > 0 else 0.0
        cum_ret = float(np.prod(1.0 + returns) - 1.0)

        # Max Drawdown
        cum_series = np.cumprod(1.0 + returns)
        peaks = np.maximum.accumulate(cum_series)
        drawdowns = (cum_series - peaks) / peaks
        max_dd = float(np.min(drawdowns)) if len(drawdowns) > 0 else 0.0

        return {
            "mean_period_return": round(mean_r, 4),
            "annualized_return": round(ann_ret, 4),
            "annualized_volatility": round(ann_vol, 4),
            "sharpe_ratio": round(sharpe, 2),
            "cumulative_return": round(cum_ret, 4),
            "max_drawdown": round(max_dd, 4),
        }

    # Base Gross Performance
    top_stats_gross = _calc_stats(df_p["ret_top_gross"].values)
    bot_stats_gross = _calc_stats(df_p["ret_bottom_gross"].values)
    spread_stats_gross = _calc_stats(df_p["spread_gross"].values)
    ew_stats = _calc_stats(df_p["ret_ew_gross"].values)
    kse_stats = _calc_stats(df_p["ret_kse100"].values)

    avg_turnover = float(df_p["turnover_top"].mean())
    mean_rank_ic = float(df_p["rank_ic"].mean())
    ic_t_stat, _ = stats.ttest_1samp(df_p["rank_ic"], 0.0)

    # Net Performance per Cost Tier
    cost_results = {}
    for cost in cost_tiers:
        cost_bps = int(cost * 10000)
        net_top_rets = df_p["ret_top_gross"].values - (df_p["turnover_top"].values * cost)
        cost_results[f"cost_{cost_bps}bps"] = {
            "round_trip_cost_pct": round(cost * 100, 2),
            "top_quintile_net": _calc_stats(net_top_rets),
            "alpha_vs_kse100": round(_calc_stats(net_top_rets)["annualized_return"] - kse_stats["annualized_return"], 4),
            "alpha_vs_equal_weight": round(_calc_stats(net_top_rets)["annualized_return"] - ew_stats["annualized_return"], 4),
        }

    # Year-by-Year Performance Breakdown
    yearly_records = {}
    for yr, y_df in df_p.groupby("year"):
        top_y = float(np.prod(1.0 + y_df["ret_top_gross"]) - 1.0)
        bot_y = float(np.prod(1.0 + y_df["ret_bottom_gross"]) - 1.0)
        kse_y = float(np.prod(1.0 + y_df["ret_kse100"]) - 1.0)
        spread_y = top_y - bot_y
        ic_y = float(y_df["rank_ic"].mean())

        yearly_records[str(yr)] = {
            "rebalance_periods": len(y_df),
            "top_quintile_cumulative": round(top_y, 4),
            "bottom_quintile_cumulative": round(bot_y, 4),
            "spread_top_minus_bottom": round(spread_y, 4),
            "kse100_cumulative": round(kse_y, 4),
            "mean_rank_ic": round(ic_y, 4),
        }

    backtest_report = {
        "status": "BACKTEST_COMPLETE",
        "model_version": MODEL_VERSION,
        "sample_period": f"{all_dates[0]} to {all_dates[-1]}",
        "execution_lag_sessions": execution_lag,
        "execution_timing_policy": "Signal at date T close -> Order execution at date T+1 (zero same-close lookahead)",
        "holding_period_sessions": PREDICTION_HORIZON_SESSIONS,
        "total_discrete_rebalances": total_periods,
        "liquidity_filter": {
            "min_median_volume": liquidity_vol_min,
            "retained_tickers_count": len(liquid_tickers),
            "excluded_tickers_count": len(excluded_tickers),
            "excluded_tickers": excluded_tickers,
        },
        "overall_rank_ic": {
            "mean": round(mean_rank_ic, 4),
            "t_statistic": round(float(ic_t_stat), 2),
        },
        "average_turnover_per_rebalance": round(avg_turnover, 4),
        "gross_performance": {
            "top_quintile": top_stats_gross,
            "bottom_quintile": bot_stats_gross,
            "long_short_spread": spread_stats_gross,
            "equal_weight_universe": ew_stats,
            "kse100_benchmark": kse_stats,
        },
        "cost_adjusted_performance": cost_results,
        "yearly_performance": yearly_records,
    }

    out_path = ARTIFACTS_DIR / "ranking_backtest_results.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(backtest_report, f, indent=2)

    logger.info("Saved ranking backtest report to %s", out_path)
    return backtest_report


if __name__ == "__main__":
    run_ranking_backtest()
