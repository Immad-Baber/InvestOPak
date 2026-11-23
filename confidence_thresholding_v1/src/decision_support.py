"""Investor Decision-Support Interpretation & Practical Abstention Logic.

Implements Phase H:
- Evaluates Bullish and Bearish signals: hit rates, realized returns, win/loss rates.
- Computes monthly signal frequency and ticker/sector concentration.
- Cross-references sector metadata from companies_clean.csv.
- Evaluates performance across PSX liquidity tiers (Tier 1, Tier 2, Tier 3).
- Delivers evidence-based recommendations for InvestOPak frontend abstention display.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger("confidence.decision_support")

TIER_3_TICKERS = {
    "BML",
    "BNWM",
    "FHAM",
    "GADT",
    "HGFA",
    "IBFL",
    "JDWS",
    "MUREB",
    "PAKT",
    "PGLC",
    "PSEL",
    "SCBPL",
    "SSOM",
    "TPLRF1",
}


def load_sector_mapping(companies_csv_path: Path) -> Dict[str, str]:
    """Load symbol to sector mapping from companies_clean.csv."""
    mapping = {}
    if companies_csv_path.exists():
        comp_df = pd.read_csv(companies_csv_path)
        for _, row in comp_df.iterrows():
            sym = str(row.get("symbol", "")).strip().upper()
            sec = str(row.get("sector", "")).strip()
            if sym and sec and sec != "nan":
                mapping[sym] = sec

    # Add known unmapped tickers
    mapping["FFBL"] = "FERTILIZER"
    mapping["NIB"] = "COMMERCIAL BANKS"
    return mapping


def evaluate_signal_realized_returns(
    df: pd.DataFrame,
    thresholds: Optional[List[float]] = None,
) -> pd.DataFrame:
    """Evaluate realized 20-session returns and hit rates for accepted signals per class."""
    if thresholds is None:
        thresholds = [0.0, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60]

    y_true = df["y_true"].to_numpy().astype(int)
    y_pred = df["y_pred"].to_numpy().astype(int)
    conf = df["conf"].to_numpy()
    fwd_ret = df["fwd_ret_20d"].to_numpy()
    dates = pd.to_datetime(df["trading_date"])
    n_months = max(1, (dates.max().year - dates.min().year) * 12 + (dates.max().month - dates.min().month) + 1)

    records = []

    for th in thresholds:
        mask = conf >= th
        n_acc = int(mask.sum())
        if n_acc == 0:
            continue

        # Class 0: Bearish
        m_bear = mask & (y_pred == 0)
        n_bear = int(m_bear.sum())
        if n_bear > 0:
            hr_bear = float(np.mean(y_true[m_bear] == 0))
            mr_bear = float(np.mean(fwd_ret[m_bear]))
            med_bear = float(np.median(fwd_ret[m_bear]))
            lr_bear = float(np.mean(fwd_ret[m_bear] < 0.0))
            freq_bear = round(n_bear / n_months, 1)
        else:
            hr_bear, mr_bear, med_bear, lr_bear, freq_bear = np.nan, np.nan, np.nan, np.nan, 0.0

        # Class 1: Sideways
        m_side = mask & (y_pred == 1)
        n_side = int(m_side.sum())
        if n_side > 0:
            hr_side = float(np.mean(y_true[m_side] == 1))
            mr_side = float(np.mean(fwd_ret[m_side]))
            med_side = float(np.median(fwd_ret[m_side]))
            freq_side = round(n_side / n_months, 1)
        else:
            hr_side, mr_side, med_side, freq_side = np.nan, np.nan, np.nan, 0.0

        # Class 2: Bullish
        m_bull = mask & (y_pred == 2)
        n_bull = int(m_bull.sum())
        if n_bull > 0:
            hr_bull = float(np.mean(y_true[m_bull] == 2))
            mr_bull = float(np.mean(fwd_ret[m_bull]))
            med_bull = float(np.median(fwd_ret[m_bull]))
            wr_bull = float(np.mean(fwd_ret[m_bull] > 0.0))
            freq_bull = round(n_bull / n_months, 1)
        else:
            hr_bull, mr_bull, med_bull, wr_bull, freq_bull = np.nan, np.nan, np.nan, np.nan, 0.0

        records.append({
            "threshold": th,
            "total_accepted": n_acc,
            "bull_signals": n_bull,
            "bull_signals_per_month": freq_bull,
            "bull_hit_rate": round(hr_bull, 4) if not np.isnan(hr_bull) else np.nan,
            "bull_mean_return_pct": round(mr_bull, 2) if not np.isnan(mr_bull) else np.nan,
            "bull_median_return_pct": round(med_bull, 2) if not np.isnan(med_bull) else np.nan,
            "bull_win_rate_pct": round(wr_bull * 100.0, 2) if not np.isnan(wr_bull) else np.nan,
            "bear_signals": n_bear,
            "bear_signals_per_month": freq_bear,
            "bear_hit_rate": round(hr_bear, 4) if not np.isnan(hr_bear) else np.nan,
            "bear_mean_return_pct": round(mr_bear, 2) if not np.isnan(mr_bear) else np.nan,
            "bear_median_return_pct": round(med_bear, 2) if not np.isnan(med_bear) else np.nan,
            "bear_loss_rate_pct": round(lr_bear * 100.0, 2) if not np.isnan(lr_bear) else np.nan,
            "side_signals": n_side,
            "side_signals_per_month": freq_side,
            "side_hit_rate": round(hr_side, 4) if not np.isnan(hr_side) else np.nan,
            "side_mean_return_pct": round(mr_side, 2) if not np.isnan(mr_side) else np.nan,
            "side_median_return_pct": round(med_side, 2) if not np.isnan(med_side) else np.nan,
        })

    return pd.DataFrame(records)


def evaluate_sector_and_liquidity_breakdown(
    df: pd.DataFrame,
    sector_map: Dict[str, str],
    threshold: float = 0.40,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """Evaluate sector concentration and liquidity tiers at the primary confidence threshold."""
    df_eval = df.copy()
    df_eval["sector"] = df_eval["effective_ticker"].map(sector_map).fillna("OTHER / UNCLASSIFIED")

    # Liquidity tier assignment
    def get_tier(tk: str) -> str:
        if tk in TIER_3_TICKERS:
            return "Tier 3: Illiquid"
        return "Tier 1 & 2: Liquid"

    df_eval["liquidity_tier"] = df_eval["effective_ticker"].apply(get_tier)
    df_eval["is_accepted"] = df_eval["conf"] >= threshold
    df_eval["is_correct"] = (df_eval["y_pred"] == df_eval["y_true"]).astype(int)

    # 1. Sector Table
    sector_records = []
    tot_acc = int(df_eval["is_accepted"].sum())

    for sec, grp in df_eval.groupby("sector"):
        n_all = len(grp)
        grp_acc = grp[grp["is_accepted"]]
        n_sel = len(grp_acc)
        cov = (n_sel / n_all * 100.0) if n_all > 0 else 0.0
        acc = float(grp_acc["is_correct"].mean()) if n_sel > 0 else np.nan
        share_of_accepted = (n_sel / tot_acc * 100.0) if tot_acc > 0 else 0.0

        # Mean bullish and bearish returns
        bull_grp = grp_acc[grp_acc["y_pred"] == 2]
        mr_bull = float(bull_grp["fwd_ret_20d"].mean()) if len(bull_grp) > 0 else np.nan

        sector_records.append({
            "sector": sec,
            "total_observations": n_all,
            "accepted_signals": n_sel,
            "share_of_all_accepted_pct": round(share_of_accepted, 2),
            "coverage_pct": round(cov, 2),
            "selective_accuracy": round(acc, 4) if not np.isnan(acc) else np.nan,
            "bull_mean_return_pct": round(mr_bull, 2) if not np.isnan(mr_bull) else np.nan,
        })

    sector_df = pd.DataFrame(sector_records).sort_values("accepted_signals", ascending=False).reset_index(drop=True)

    # 2. Liquidity Tier Table
    tier_records = []
    for tier, grp in df_eval.groupby("liquidity_tier"):
        n_all = len(grp)
        grp_acc = grp[grp["is_accepted"]]
        n_sel = len(grp_acc)
        cov = (n_sel / n_all * 100.0) if n_all > 0 else 0.0
        acc = float(grp_acc["is_correct"].mean()) if n_sel > 0 else np.nan
        base_acc = float(grp["is_correct"].mean()) if n_all > 0 else np.nan

        bull_grp = grp_acc[grp_acc["y_pred"] == 2]
        mr_bull = float(bull_grp["fwd_ret_20d"].mean()) if len(bull_grp) > 0 else np.nan
        hr_bull = float((bull_grp["y_true"] == 2).mean()) if len(bull_grp) > 0 else np.nan

        tier_records.append({
            "liquidity_tier": tier,
            "total_observations": n_all,
            "accepted_signals": n_sel,
            "coverage_pct": round(cov, 2),
            "baseline_accuracy": round(base_acc, 4),
            "selective_accuracy": round(acc, 4) if not np.isnan(acc) else np.nan,
            "bull_signals": len(bull_grp),
            "bull_hit_rate": round(hr_bull, 4) if not np.isnan(hr_bull) else np.nan,
            "bull_mean_return_pct": round(mr_bull, 2) if not np.isnan(mr_bull) else np.nan,
        })
    tier_df = pd.DataFrame(tier_records)

    # 3. Top-10 Ticker Concentration
    top_tickers = df_eval[df_eval["is_accepted"]]["effective_ticker"].value_counts().head(10)
    top10_share = float(top_tickers.sum() / tot_acc * 100.0) if tot_acc > 0 else 0.0

    concentration_summary = {
        "threshold": threshold,
        "total_accepted_signals": tot_acc,
        "top10_tickers_share_pct": round(top10_share, 2),
        "top_ticker_counts": top_tickers.to_dict(),
        "top_3_sectors_share_pct": round(float(sector_df["share_of_all_accepted_pct"].head(3).sum()), 2),
    }

    return sector_df, tier_df, concentration_summary
