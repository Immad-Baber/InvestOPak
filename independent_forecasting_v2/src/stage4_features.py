"""Stage 4: Strictly Causal, Independent Feature Construction for Tracks A, B, and C.

Enforces Part 5 strict track separation:
- Track A (Technical-Only): Stock OHLCV technicals + KSE-100 market context ONLY.
  ZERO fundamental features, ZERO news features, ZERO HMM outputs.
- Track B (Fundamental-Only): Remediated PIT accounting statements, ratios, growth,
  health, cash flow, freshness & metadata — explicitly separated into Accounting-Only
  vs Accounting + Market-Price Valuation (P/E, Earnings Yield).
  ZERO stock technical indicators, ZERO KSE-100 technical indicators, ZERO news.
- Track C (News-Only): Strictly PIT Module 2 FinBERT company-day & market-day sentiment,
  volume, novelty, dispersion, trend, and explicit coverage flags (distinguishing
  no-coverage from neutral sentiment).
  ZERO technical features, ZERO fundamental features, ZERO HMM outputs.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

import config as cfg


# ---------------------------------------------------------------------------
# Track A Feature Groups (Part 3.3 — Purely Technical + Market Context)
# ---------------------------------------------------------------------------
TRACK_A_GROUPS: Dict[str, List[str]] = {
    "price_trend": [
        "ret_1d", "ret_5d", "ret_10d", "ret_20d", "ret_60d", "ret_120d",
        "dist_sma_10_pct", "dist_sma_20_pct", "dist_sma_50_pct", "dist_sma_100_pct", "dist_sma_200_pct",
        "dist_ema_12_pct", "dist_ema_26_pct", "dist_ema_50_pct",
        "sma_20_slope_5d_pct", "sma_50_200_spread_pct", "ema_12_26_spread_pct",
        "macd_rel_pct", "macd_signal_rel_pct", "macd_diff_rel_pct",
    ],
    "momentum": [
        "rsi_14", "roc_10d", "stoch_k_14", "stoch_d_3",
        "close_pct_rank_60d", "close_pct_rank_200d",
    ],
    "volatility": [
        "vol_10d", "vol_20d", "vol_60d", "vol_ratio_10_60",
        "downside_vol_20d", "atr_14_pct", "bb_position", "bb_width_pct", "hl_range_pct",
    ],
    "volume": [
        "rel_vol_20d", "rel_vol_60d", "obv_slope_20d", "vol_momentum_5_20", "vol_std_20d_ratio",
    ],
    "market_context": [
        "mkt_kse100_ret_5d", "mkt_kse100_ret_20d", "mkt_kse100_ret_60d",
        "mkt_kse100_dist_sma50_pct", "mkt_kse100_dist_sma200_pct", "mkt_kse100_vol_20d",
        "rel_ret_20d_vs_kse100", "rel_ret_60d_vs_kse100", "rolling_beta_60d",
        "mkt_breadth_above_sma50",
    ],
}

TRACK_A_ALL_FEATURES: List[str] = [f for grp in TRACK_A_GROUPS.values() for f in grp]
TRACK_A_STOCK_ONLY_FEATURES: List[str] = [
    f for gname, grp in TRACK_A_GROUPS.items() if gname != "market_context" for f in grp
]

# ---------------------------------------------------------------------------
# Track B Feature Groups (Part 4.3 — Purely Fundamental; Accounting vs Valuation separated)
# ---------------------------------------------------------------------------
TRACK_B_GROUPS: Dict[str, List[str]] = {
    "profitability": [
        "fund_roa_v2", "fund_roe_v2", "fund_net_profit_margin_v2",
        "fund_operating_margin_v2", "fund_gross_margin_v2", "fund_is_loss_making",
    ],
    "growth": [
        "fund_revenue_growth_yoy", "fund_earnings_growth_yoy",
        "fund_eps_growth_yoy_v2", "fund_asset_growth_yoy_v2",
        "fund_ocf_growth_yoy_v2", "fund_net_income_seq_growth_v2",
    ],
    "financial_health": [
        "fund_debt_to_assets_v2", "fund_debt_to_equity_v2", "fund_equity_ratio_v2",
        "fund_ocf_to_liabilities_v2", "fund_is_negative_equity_v2",
    ],
    "cash_flow": [
        "fund_operating_cash_flow_pkr_millions", "fund_ocf_to_net_income_v2",
        "fund_fcf_to_revenue_v2",
    ],
    "scale_and_core": [
        "fund_eps", "fund_revenue_pkr_millions", "fund_net_income_pkr_millions",
        "fund_total_assets_pkr_millions", "fund_shareholders_equity_v2_pkr_millions",
    ],
    "freshness_and_meta": [
        "fund_statement_age_days", "fund_is_annual", "fund_is_quarterly",
        "fund_company_verified_filing_count",
        "fund_missing_equity_v2", "fund_missing_ocf", "fund_missing_rev_growth",
        "fund_missing_earn_growth", "fund_missing_op_margin",
        "is_financial_sector", "sector_code",
    ],
    "valuation_with_price": [
        "fund_pe_ratio", "fund_earnings_yield_pct",
    ],
}

TRACK_B_ACCOUNTING_ONLY_FEATURES: List[str] = [
    f for gname, grp in TRACK_B_GROUPS.items() if gname != "valuation_with_price" for f in grp
]
TRACK_B_ALL_WITH_VALUATION_FEATURES: List[str] = [f for grp in TRACK_B_GROUPS.values() for f in grp]

# ---------------------------------------------------------------------------
# Track C Feature Groups (Part 10.3 — Purely News Sentiment & Coverage)
# ---------------------------------------------------------------------------
TRACK_C_GROUPS: Dict[str, List[str]] = {
    "company_sentiment": [
        "news_comp_latest_sent", "news_comp_sent_1d", "news_comp_sent_3d",
        "news_comp_sent_7d", "news_comp_sent_30d",
        "news_comp_pos_ratio_7d", "news_comp_neg_ratio_7d",
        "news_comp_pos_ratio_30d", "news_comp_neg_ratio_30d",
        "news_comp_sent_change_7v30", "news_comp_sent_dispersion_30d",
    ],
    "company_frequency_novelty": [
        "news_comp_count_1d", "news_comp_count_7d", "news_comp_count_30d",
        "news_comp_novelty_7v30", "news_comp_has_coverage_7d", "news_comp_has_coverage_30d",
        "news_comp_days_since_article", "news_comp_fulltext_ratio_30d",
    ],
    "market_sentiment": [
        "news_mkt_sent_1d", "news_mkt_sent_3d", "news_mkt_sent_7d", "news_mkt_sent_30d",
        "news_mkt_pos_ratio_7d", "news_mkt_neg_ratio_7d",
        "news_mkt_sent_change_7v30", "news_mkt_sent_dispersion_7d",
        "news_mkt_count_1d", "news_mkt_count_7d", "news_mkt_novelty_7v30",
    ],
}

TRACK_C_ALL_FEATURES: List[str] = [f for grp in TRACK_C_GROUPS.values() for f in grp]


def _window_has_discontinuity(flag_s: pd.Series, horizon: int) -> pd.Series:
    rev = flag_s.iloc[::-1].astype(int)
    fut_sum = rev.shift(1).rolling(horizon, min_periods=1).sum().fillna(0).iloc[::-1]
    return (fut_sum > 0) | flag_s.astype(bool)


def attach_horizon_targets(df: pd.DataFrame, horizons: List[int]) -> pd.DataFrame:
    """Attach strictly within-effective_ticker forward raw-price targets & discontinuity masks for each horizon."""
    work = df.sort_values(["effective_ticker", "trading_date"]).reset_index(drop=True)
    work["_td"] = pd.to_datetime(work["trading_date"])
    grp = work.groupby("effective_ticker", sort=False)
    safe_close = pd.to_numeric(work["close"], errors="coerce").replace(0.0, np.nan)

    for h in horizons:
        fut_c = grp["close"].shift(-h)
        fut_td = grp["_td"].shift(-h)
        fut_d = grp["trading_date"].shift(-h)
        ret = ((fut_c / safe_close) - 1.0) * 100.0
        span = (fut_td - work["_td"]).dt.days
        max_span = max(14.0, h * cfg.MAX_CALENDAR_SPAN_MULTIPLIER)
        disc_win = grp["is_discontinuity_bar"].transform(lambda s: _window_has_discontinuity(s, h))

        bear_thr, bull_thr = cfg.HORIZON_THRESHOLDS[h]
        cls = pd.Series(pd.NA, index=work.index, dtype="Int64")
        valid = ret.notna()
        cls.loc[valid & (ret < bear_thr)] = 0
        cls.loc[valid & (ret >= bear_thr) & (ret <= bull_thr)] = 1
        cls.loc[valid & (ret > bull_thr)] = 2

        work[f"target_end_date_{h}d"] = fut_d
        work[f"target_ret_{h}d_pct"] = ret
        work[f"target_cls_{h}d"] = cls
        work[f"target_clean_{h}d"] = valid & (~disc_win) & (span <= max_span)

    return work.drop(columns=["_td"])


def attach_kse100_excess_targets(
    df: pd.DataFrame,
    kse100_v2: pd.DataFrame,
    horizons: List[int] = [20, 60, 120],
) -> pd.DataFrame:
    """Attach KSE-100 benchmark-adjusted excess-return targets for each horizon.

    For each row (trading_date -> target_end_date_{h}d), computes:
        target_kse100_ret_{h}d_pct = (KSE100(target_end_date) / KSE100(trading_date) - 1) * 100
        target_excess_ret_{h}d_pct = target_ret_{h}d_pct - target_kse100_ret_{h}d_pct
        target_excess_cls_{h}d     = 3-class direction using cfg.HORIZON_THRESHOLDS[h]
    """
    work = df.copy()
    work["_orig_idx"] = np.arange(len(work))
    work["_td"] = pd.to_datetime(work["trading_date"])

    idx = kse100_v2[["trading_date", "close"]].copy()
    idx["_kdt"] = pd.to_datetime(idx["trading_date"])
    idx["_kclose"] = pd.to_numeric(idx["close"], errors="coerce")
    idx = idx.dropna(subset=["_kdt", "_kclose"]).sort_values("_kdt").drop_duplicates("_kdt")

    # Match KSE-100 start close strictly backward (<= trading_date)
    work = work.sort_values("_td").reset_index(drop=True)
    work = pd.merge_asof(
        work,
        idx[["_kdt", "_kclose"]].rename(columns={"_kclose": "_kse_start"}),
        left_on="_td",
        right_on="_kdt",
        direction="backward",
        tolerance=pd.Timedelta(days=5),
    ).drop(columns=["_kdt"])

    for h in horizons:
        end_col = f"target_end_date_{h}d"
        ret_col = f"target_ret_{h}d_pct"
        if end_col not in work.columns or ret_col not in work.columns:
            continue
        work["_end_dt"] = pd.to_datetime(work[end_col], errors="coerce")
        valid_end = work["_end_dt"].notna()
        end_sub = work.loc[valid_end, ["_orig_idx", "_end_dt"]].sort_values("_end_dt")
        end_merged = pd.merge_asof(
            end_sub,
            idx[["_kdt", "_kclose"]].rename(columns={"_kclose": "_kse_end"}),
            left_on="_end_dt",
            right_on="_kdt",
            direction="backward",
            tolerance=pd.Timedelta(days=5),
        )
        end_map = end_merged.set_index("_orig_idx")["_kse_end"]
        kse_end = work["_orig_idx"].map(end_map)
        kse_start = work["_kse_start"].replace(0.0, np.nan)
        kse_ret = ((kse_end / kse_start) - 1.0) * 100.0
        excess_ret = pd.to_numeric(work[ret_col], errors="coerce") - kse_ret

        bear_thr, bull_thr = cfg.HORIZON_THRESHOLDS[h]
        cls = pd.Series(pd.NA, index=work.index, dtype="Int64")
        valid = excess_ret.notna()
        cls.loc[valid & (excess_ret < bear_thr)] = 0
        cls.loc[valid & (excess_ret >= bear_thr) & (excess_ret <= bull_thr)] = 1
        cls.loc[valid & (excess_ret > bull_thr)] = 2

        work[f"target_kse100_ret_{h}d_pct"] = kse_ret
        work[f"target_excess_ret_{h}d_pct"] = excess_ret
        work[f"target_excess_cls_{h}d"] = cls
        work = work.drop(columns=["_end_dt"])

    work = work.sort_values("_orig_idx").drop(columns=["_orig_idx", "_td", "_kse_start"]).reset_index(drop=True)
    return work


def build_track_a_technical_dataset(
    ohlcv_v2: pd.DataFrame,
    kse100_v2: pd.DataFrame,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Recompute all strictly causal Track A technical & KSE-100 features from OHLCV v2 (2001-2026)."""
    # 1. Causal KSE-100 market context
    idx = kse100_v2.sort_values("trading_date").reset_index(drop=True).copy()
    ic = pd.to_numeric(idx["close"], errors="coerce")
    ir1 = ic.pct_change()
    isma50 = ic.rolling(50, min_periods=50).mean()
    isma200 = ic.rolling(200, min_periods=200).mean()
    mkt = pd.DataFrame(
        {
            "trading_date": idx["trading_date"],
            "kse100_close": ic,
            "kse100_ret_1d": ir1,
            "mkt_kse100_ret_5d": ic.pct_change(5) * 100.0,
            "mkt_kse100_ret_20d": ic.pct_change(20) * 100.0,
            "mkt_kse100_ret_60d": ic.pct_change(60) * 100.0,
            "mkt_kse100_dist_sma50_pct": ((ic / isma50) - 1.0) * 100.0,
            "mkt_kse100_dist_sma200_pct": ((ic / isma200) - 1.0) * 100.0,
            "mkt_kse100_vol_20d": ir1.rolling(20, min_periods=20).std() * np.sqrt(252.0) * 100.0,
        }
    )
    mkt["_mtd"] = pd.to_datetime(mkt["trading_date"])

    # 2. Compute strictly causal stock technicals within each effective_ticker
    df = ohlcv_v2.sort_values(["effective_ticker", "trading_date"]).reset_index(drop=True).copy()
    df["_td"] = pd.to_datetime(df["trading_date"])

    # Merge backward KSE-100 context (strictly <= trading_date)
    df_d = df.sort_values("_td").reset_index(drop=False).rename(columns={"index": "_oid"})
    df = (
        pd.merge_asof(df_d, mkt.drop(columns=["trading_date"]).sort_values("_mtd"), left_on="_td", right_on="_mtd", direction="backward", tolerance=pd.Timedelta(days=5))
        .sort_values("_oid")
        .drop(columns=["_oid", "_mtd"])
        .reset_index(drop=True)
    )

    # Re-sort by effective_ticker, trading_date for strictly causal rolling ops
    df = df.sort_values(["effective_ticker", "_td"]).reset_index(drop=True)

    frames = []
    for tkr, g in df.groupby("effective_ticker", sort=False):
        g = g.copy()
        c = pd.to_numeric(g["close"], errors="coerce")
        h = pd.to_numeric(g["high"], errors="coerce")
        l = pd.to_numeric(g["low"], errors="coerce")
        v = pd.to_numeric(g["volume"], errors="coerce").clip(lower=0.0)
        sc = c.replace(0.0, np.nan)

        r1 = c.pct_change()
        g["ret_1d"] = r1 * 100.0
        g["ret_5d"] = c.pct_change(5) * 100.0
        g["ret_10d"] = c.pct_change(10) * 100.0
        g["ret_20d"] = c.pct_change(20) * 100.0
        g["ret_60d"] = c.pct_change(60) * 100.0
        g["ret_120d"] = c.pct_change(120) * 100.0

        sma10 = c.rolling(10, min_periods=10).mean()
        sma20 = c.rolling(20, min_periods=20).mean()
        sma50 = c.rolling(50, min_periods=50).mean()
        sma100 = c.rolling(100, min_periods=100).mean()
        sma200 = c.rolling(200, min_periods=200).mean()
        ema12 = c.ewm(span=12, adjust=False, min_periods=12).mean()
        ema26 = c.ewm(span=26, adjust=False, min_periods=26).mean()
        ema50 = c.ewm(span=50, adjust=False, min_periods=50).mean()

        g["dist_sma_10_pct"] = ((c / sma10) - 1.0) * 100.0
        g["dist_sma_20_pct"] = ((c / sma20) - 1.0) * 100.0
        g["dist_sma_50_pct"] = ((c / sma50) - 1.0) * 100.0
        g["dist_sma_100_pct"] = ((c / sma100) - 1.0) * 100.0
        g["dist_sma_200_pct"] = ((c / sma200) - 1.0) * 100.0
        g["dist_ema_12_pct"] = ((c / ema12) - 1.0) * 100.0
        g["dist_ema_26_pct"] = ((c / ema26) - 1.0) * 100.0
        g["dist_ema_50_pct"] = ((c / ema50) - 1.0) * 100.0
        g["sma_20_slope_5d_pct"] = sma20.pct_change(5) * 100.0
        g["sma_50_200_spread_pct"] = ((sma50 - sma200) / sma200.replace(0.0, np.nan)) * 100.0
        g["ema_12_26_spread_pct"] = ((ema12 - ema26) / sc) * 100.0

        macd = ema12 - ema26
        macd_sig = macd.ewm(span=9, adjust=False, min_periods=9).mean()
        macd_diff = macd - macd_sig
        g["macd_rel_pct"] = (macd / sc) * 100.0
        g["macd_signal_rel_pct"] = (macd_sig / sc) * 100.0
        g["macd_diff_rel_pct"] = (macd_diff / sc) * 100.0

        # Momentum
        delta = c.diff()
        gain = delta.clip(lower=0.0).ewm(alpha=1.0 / 14.0, adjust=False, min_periods=14).mean()
        loss = (-delta.clip(upper=0.0)).ewm(alpha=1.0 / 14.0, adjust=False, min_periods=14).mean()
        rs = gain / loss.replace(0.0, np.nan)
        g["rsi_14"] = 100.0 - (100.0 / (1.0 + rs))
        g["roc_10d"] = g["ret_10d"]

        low14 = l.rolling(14, min_periods=14).min()
        high14 = h.rolling(14, min_periods=14).max()
        stoch_k = ((c - low14) / (high14 - low14).replace(0.0, np.nan)) * 100.0
        g["stoch_k_14"] = stoch_k
        g["stoch_d_3"] = stoch_k.rolling(3, min_periods=3).mean()

        # Causal rolling percentile rank of close within trailing 60d & 200d range
        g["close_pct_rank_60d"] = (c - c.rolling(60, min_periods=60).min()) / (c.rolling(60, min_periods=60).max() - c.rolling(60, min_periods=60).min()).replace(0.0, np.nan)
        g["close_pct_rank_200d"] = (c - c.rolling(200, min_periods=200).min()) / (c.rolling(200, min_periods=200).max() - c.rolling(200, min_periods=200).min()).replace(0.0, np.nan)

        # Volatility
        vol10 = r1.rolling(10, min_periods=10).std() * np.sqrt(252.0) * 100.0
        vol20 = r1.rolling(20, min_periods=20).std() * np.sqrt(252.0) * 100.0
        vol60 = r1.rolling(60, min_periods=60).std() * np.sqrt(252.0) * 100.0
        g["vol_10d"] = vol10
        g["vol_20d"] = vol20
        g["vol_60d"] = vol60
        g["vol_ratio_10_60"] = vol10 / vol60.replace(0.0, np.nan)
        neg_r = r1.clip(upper=0.0)
        g["downside_vol_20d"] = np.sqrt((neg_r ** 2).rolling(20, min_periods=20).mean()) * np.sqrt(252.0) * 100.0

        prev_c = c.shift(1)
        tr = pd.concat([(h - l), (h - prev_c).abs(), (l - prev_c).abs()], axis=1).max(axis=1)
        atr14 = tr.ewm(alpha=1.0 / 14.0, adjust=False, min_periods=14).mean()
        g["atr_14_pct"] = (atr14 / sc) * 100.0

        bb_std = c.rolling(20, min_periods=20).std()
        bb_up = sma20 + 2.0 * bb_std
        bb_lo = sma20 - 2.0 * bb_std
        g["bb_position"] = (c - bb_lo) / (bb_up - bb_lo).replace(0.0, np.nan)
        g["bb_width_pct"] = ((bb_up - bb_lo) / sma20.replace(0.0, np.nan)) * 100.0
        g["hl_range_pct"] = ((h - l) / sc) * 100.0

        # Volume
        v_sma5 = v.rolling(5, min_periods=5).mean()
        v_sma20 = v.rolling(20, min_periods=20).mean()
        v_sma60 = v.rolling(60, min_periods=60).mean()
        g["rel_vol_20d"] = v / v_sma20.replace(0.0, np.nan)
        g["rel_vol_60d"] = v / v_sma60.replace(0.0, np.nan)
        obv = (np.sign(c.diff().fillna(0.0)) * v).cumsum()
        g["obv_slope_20d"] = (obv - obv.shift(20)) / (v_sma20.replace(0.0, np.nan) * 20.0)
        g["vol_momentum_5_20"] = v_sma5 / v_sma20.replace(0.0, np.nan)
        g["vol_std_20d_ratio"] = v.rolling(20, min_periods=20).std() / v_sma20.replace(0.0, np.nan)

        # Market-relative & causal 60d rolling beta
        g["rel_ret_20d_vs_kse100"] = g["ret_20d"] - g["mkt_kse100_ret_20d"]
        g["rel_ret_60d_vs_kse100"] = g["ret_60d"] - g["mkt_kse100_ret_60d"]
        mr = pd.to_numeric(g["kse100_ret_1d"], errors="coerce")
        cov60 = r1.rolling(60, min_periods=60).cov(mr)
        var60 = mr.rolling(60, min_periods=60).var().replace(0.0, np.nan)
        g["rolling_beta_60d"] = cov60 / var60

        g["is_warmup_200d_v2"] = sma200.notna() & g["mkt_kse100_dist_sma200_pct"].notna()
        frames.append(g)

    full = pd.concat(frames, ignore_index=True)

    # Strictly causal same-day cross-sectional market breadth (% of active panel stocks above their own 50D SMA at close t)
    above50 = (full["dist_sma_50_pct"] > 0).where(full["dist_sma_50_pct"].notna(), np.nan)
    full["_above50"] = above50
    breadth = full.groupby("trading_date")["_above50"].mean().rename("mkt_breadth_above_sma50")
    full = full.merge(breadth, on="trading_date", how="left").drop(columns=["_above50", "_td"])

    # Attach targets for all Technical horizons: 5d, 10d, 20d, 60d
    full = attach_horizon_targets(full, horizons=[5, 10, 20, 60])

    # Also attach forward KSE-100 20d return for exploratory market-relative target
    idx_map = dict(zip(mkt["trading_date"], mkt["kse100_close"]))
    full["target_kse100_fwd_ret_20d_pct"] = ((full["target_end_date_20d"].map(idx_map) / full["trading_date"].map(idx_map)) - 1.0) * 100.0
    full["target_excess_20d_pct"] = full["target_ret_20d_pct"] - full["target_kse100_fwd_ret_20d_pct"]

    # Sort chronologically
    full = full.sort_values(["trading_date", "effective_ticker"]).reset_index(drop=True)
    full["prediction_timestamp"] = full["available_from_timestamp"]
    full.to_parquet(cfg.DATA_V2_DIR / "track_a_technical_panel.parquet", index=False)

    eligible_20d = full[full["is_warmup_200d_v2"] & full["target_clean_20d"]]
    stats = {
        "total_rows": int(len(full)),
        "eligible_20d_clean_rows": int(len(eligible_20d)),
        "eligible_20d_tickers": int(eligible_20d["effective_ticker"].nunique()),
        "eligible_20d_date_range": [str(eligible_20d["trading_date"].min()), str(eligible_20d["trading_date"].max())],
        "feature_count": len(TRACK_A_ALL_FEATURES),
        "stock_only_feature_count": len(TRACK_A_STOCK_ONLY_FEATURES),
        "missingness_pct_on_eligible_20d": {
            c: round(float(eligible_20d[c].isna().mean() * 100.0), 2) for c in TRACK_A_ALL_FEATURES
        },
    }
    return full, stats


def build_track_b_fundamental_dataset(
    ohlcv_v2: pd.DataFrame,
    fund_pit_v2: pd.DataFrame,
    kse100_v2: Optional[pd.DataFrame] = None,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Build strictly PIT Track B Fundamental-Only panel (zero technical indicators!).

    Enforces `fund_available_from_timestamp <= prediction_timestamp` strictly in UTC,
    with conservative availability and explicit separation of accounting-only vs valuation features.
    """
    base = ohlcv_v2[
        [
            "effective_ticker",
            "canonical_ticker",
            "sector_canonical",
            "is_financial_sector",
            "trading_date",
            "available_from_timestamp",
            "close",
            "is_discontinuity_bar",
        ]
    ].copy()
    base["prediction_timestamp"] = base["available_from_timestamp"]
    base = attach_horizon_targets(base, horizons=[20, 60, 120])
    if kse100_v2 is None:
        kse_path = cfg.DATA_V2_DIR / "market_index_kse100_v2.parquet"
        if not kse_path.exists():
            kse_path = Path(__file__).resolve().parents[2] / "InvestOPak" / "backend" / "data" / "market_index_kse100_v2.parquet"
        if kse_path.exists():
            kse100_v2 = pd.read_parquet(kse_path)
    if kse100_v2 is not None:
        base = attach_kse100_excess_targets(base, kse100_v2, horizons=[20, 60, 120])

    # Prepare PIT fundamentals sorted strictly by available_from_timestamp (UTC)
    f = fund_pit_v2.copy()
    f["canonical_ticker"] = f["canonical_ticker"].fillna(f["original_ticker"]).astype(str)
    f["_f_ts"] = pd.to_datetime(f["available_from_timestamp"], utc=True)
    # Conservative rule: if publication timestamp is midnight (date-only), shift to next day 09:00 PKT so no intraday leakage
    is_midnight = (f["_f_ts"].dt.hour == 0) & (f["_f_ts"].dt.minute == 0)
    f.loc[is_midnight, "_f_ts"] = f.loc[is_midnight, "_f_ts"] + pd.Timedelta(days=1)

    keep_fund_map = {
        "eps": "fund_eps",
        "revenue_pkr_millions": "fund_revenue_pkr_millions",
        "net_income_pkr_millions": "fund_net_income_pkr_millions",
        "total_assets_pkr_millions": "fund_total_assets_pkr_millions",
        "shareholders_equity_v2_pkr_millions": "fund_shareholders_equity_v2_pkr_millions",
        "operating_cash_flow_pkr_millions": "fund_operating_cash_flow_pkr_millions",
        "roa_v2": "fund_roa_v2",
        "roe_v2": "fund_roe_v2",
        "net_profit_margin_v2": "fund_net_profit_margin_v2",
        "operating_margin_v2": "fund_operating_margin_v2",
        "gross_margin_v2": "fund_gross_margin_v2",
        "revenue_growth_yoy": "fund_revenue_growth_yoy",
        "earnings_growth_yoy": "fund_earnings_growth_yoy",
        "eps_growth_yoy_v2": "fund_eps_growth_yoy_v2",
        "asset_growth_yoy_v2": "fund_asset_growth_yoy_v2",
        "ocf_growth_yoy_v2": "fund_ocf_growth_yoy_v2",
        "net_income_seq_growth_v2": "fund_net_income_seq_growth_v2",
        "debt_to_assets_v2": "fund_debt_to_assets_v2",
        "debt_to_equity_v2": "fund_debt_to_equity_v2",
        "equity_ratio_v2": "fund_equity_ratio_v2",
        "ocf_to_liabilities_v2": "fund_ocf_to_liabilities_v2",
        "ocf_to_net_income_v2": "fund_ocf_to_net_income_v2",
        "fcf_to_revenue_v2": "fund_fcf_to_revenue_v2",
        "is_negative_equity_v2": "fund_is_negative_equity_v2",
        "company_verified_filing_count": "fund_company_verified_filing_count",
        "periodicity": "fund_periodicity",
        "publication_date": "fund_publication_date",
        "period_end_date": "fund_period_end_date",
    }
    f_sub = f[["canonical_ticker", "_f_ts"] + list(keep_fund_map.keys())].rename(columns=keep_fund_map)
    f_sub["fund_available_from_timestamp"] = f_sub["_f_ts"].astype(str)
    f_sub = f_sub.sort_values(["_f_ts", "canonical_ticker"]).reset_index(drop=True)

    base["_p_ts"] = pd.to_datetime(base["prediction_timestamp"], utc=True)
    base = base.sort_values(["_p_ts", "canonical_ticker"]).reset_index(drop=True)

    merged = pd.merge_asof(
        base,
        f_sub,
        left_on="_p_ts",
        right_on="_f_ts",
        by="canonical_ticker",
        direction="backward",
        tolerance=pd.Timedelta(days=400),
    )

    # Strict PIT check: ZERO rows may have _f_ts > _p_ts
    valid_f = merged["_f_ts"].notna()
    if (merged.loc[valid_f, "_f_ts"] > merged.loc[valid_f, "_p_ts"]).any():
        raise ValueError("TRACK B PIT LEAKAGE DETECTED!")

    merged["fund_statement_age_days"] = (merged["_p_ts"] - merged["_f_ts"]).dt.total_seconds() / 86400.0
    merged["has_verified_pit_fundamental"] = valid_f

    # Derived binary/meta flags (no zero-imputation of unavailable accounting data!)
    ni = pd.to_numeric(merged["fund_net_income_pkr_millions"], errors="coerce")
    merged["fund_is_loss_making"] = np.where(ni.notna(), (ni < 0).astype(float), np.nan)
    merged["fund_is_annual"] = (merged["fund_periodicity"] == "ANN").astype(float)
    merged["fund_is_quarterly"] = merged["fund_periodicity"].isin(["QTR", "QTR_OR_INTERIM"]).astype(float)
    merged["fund_missing_equity_v2"] = merged["fund_shareholders_equity_v2_pkr_millions"].isna().astype(float)
    merged["fund_missing_ocf"] = merged["fund_operating_cash_flow_pkr_millions"].isna().astype(float)
    merged["fund_missing_rev_growth"] = merged["fund_revenue_growth_yoy"].isna().astype(float)
    merged["fund_missing_earn_growth"] = merged["fund_earnings_growth_yoy"].isna().astype(float)
    merged["fund_missing_op_margin"] = merged["fund_operating_margin_v2"].isna().astype(float)
    merged["is_financial_sector"] = merged["is_financial_sector"].astype(float)
    merged["sector_code"] = np.nan  # Populated strictly inside TrainOnlyPreprocessor

    # Explicit market-price valuation ratios (kept isolated from accounting-only experiment!)
    sc = pd.to_numeric(merged["close"], errors="coerce").replace(0.0, np.nan)
    eps = pd.to_numeric(merged["fund_eps"], errors="coerce")
    merged["fund_earnings_yield_pct"] = (eps / sc) * 100.0
    merged["fund_pe_ratio"] = np.where(eps > 0, sc / eps, np.nan)

    # Filing identity key (counts truly distinct filings, not forward-carried market days)
    merged["filing_uid"] = (
        merged["canonical_ticker"].astype(str)
        + "|"
        + merged["fund_period_end_date"].astype(str)
        + "|"
        + merged["fund_publication_date"].astype(str)
    )

    merged = merged.drop(columns=["_p_ts", "_f_ts"]).sort_values(["trading_date", "effective_ticker"]).reset_index(drop=True)
    merged.to_parquet(cfg.DATA_V2_DIR / "track_b_fundamental_panel.parquet", index=False)

    elig_365 = merged[merged["has_verified_pit_fundamental"] & (merged["fund_statement_age_days"] <= 365.0) & merged["target_clean_20d"]]
    stats = {
        "total_rows": int(len(merged)),
        "eligible_365d_20d_rows": int(len(elig_365)),
        "eligible_365d_tickers": int(elig_365["effective_ticker"].nunique()),
        "distinct_filings_represented_in_365d_panel": int(elig_365["filing_uid"].nunique()),
        "eligible_365d_date_range": [str(elig_365["trading_date"].min()), str(elig_365["trading_date"].max())],
        "accounting_only_feature_count": len(TRACK_B_ACCOUNTING_ONLY_FEATURES),
        "all_with_valuation_feature_count": len(TRACK_B_ALL_WITH_VALUATION_FEATURES),
        "missingness_pct_on_365d_panel": {
            c: round(float(elig_365[c].isna().mean() * 100.0), 2)
            for c in TRACK_B_ALL_WITH_VALUATION_FEATURES
            if c != "sector_code"
        },
    }
    return merged, stats


def build_track_c_news_dataset(
    ohlcv_v2: pd.DataFrame,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Build strictly PIT Track C News-Only panel from Module 2 FinBERT outputs (ZERO technical/fundamental features).

    Applies conservative next-session availability (`article_date < trading_date`, +1 calendar day lag)
    so no intraday post-close news can leak into same-day targets. Explicitly distinguishes
    NO_COVERAGE (NaN sentiment + `has_coverage == 0`) from NEUTRAL sentiment (`0.0` + `has_coverage == 1`).
    """
    m2_proc = cfg.MODULE2_DIR / "artifacts/processed_data"
    art = pd.read_parquet(m2_proc / "processed_articles.parquet")

    # Compute continuous sentiment score = P(pos) - P(neg) in [-1, +1]
    art = art.copy()
    art["pub_dt"] = pd.to_datetime(art["publication_date"], errors="coerce")
    art = art.dropna(subset=["pub_dt"]).copy()
    art["avail_dt"] = art["pub_dt"] + pd.Timedelta(days=1)  # Conservative next-day availability
    art["sent_score"] = pd.to_numeric(art["prob_positive"], errors="coerce") - pd.to_numeric(art["prob_negative"], errors="coerce")
    art["is_pos"] = (art["sentiment"] == "POSITIVE").astype(float)
    art["is_neg"] = (art["sentiment"] == "NEGATIVE").astype(float)
    art["is_fulltext"] = (art["text_coverage"] == "FULL_TEXT").astype(float)

    # 1. Market-wide daily FinBERT aggregates (strictly causal rolling windows on avail_dt)
    mkt_daily = (
        art.groupby("avail_dt")
        .agg(
            mkt_cnt=("article_id", "count"),
            mkt_sent_mean=("sent_score", "mean"),
            mkt_sent_std=("sent_score", "std"),
            mkt_pos_sum=("is_pos", "sum"),
            mkt_neg_sum=("is_neg", "sum"),
        )
        .sort_index()
    )
    # Reindex to full calendar grid for exact 1d, 3d, 7d, 30d calendar rolling windows
    full_cal = pd.date_range(mkt_daily.index.min(), mkt_daily.index.max(), freq="D")
    md = mkt_daily.reindex(full_cal)
    md["mkt_cnt"] = md["mkt_cnt"].fillna(0.0)
    md["mkt_pos_sum"] = md["mkt_pos_sum"].fillna(0.0)
    md["mkt_neg_sum"] = md["mkt_neg_sum"].fillna(0.0)
    md["mkt_sent_sum"] = (md["mkt_sent_mean"].fillna(0.0) * md["mkt_cnt"])

    def _roll_mean(sum_s: pd.Series, cnt_s: pd.Series, w: int) -> pd.Series:
        c_sum = cnt_s.rolling(w, min_periods=1).sum()
        return np.where(c_sum > 0, sum_s.rolling(w, min_periods=1).sum() / c_sum, np.nan)

    mkt_feat = pd.DataFrame(index=full_cal)
    mkt_feat["news_mkt_count_1d"] = md["mkt_cnt"]
    mkt_feat["news_mkt_count_7d"] = md["mkt_cnt"].rolling(7, min_periods=1).sum()
    c30 = md["mkt_cnt"].rolling(30, min_periods=1).sum()
    mkt_feat["news_mkt_novelty_7v30"] = mkt_feat["news_mkt_count_7d"] / ((c30 / 30.0) * 7.0 + 1e-6)
    mkt_feat["news_mkt_sent_1d"] = md["mkt_sent_mean"]
    mkt_feat["news_mkt_sent_3d"] = _roll_mean(md["mkt_sent_sum"], md["mkt_cnt"], 3)
    mkt_feat["news_mkt_sent_7d"] = _roll_mean(md["mkt_sent_sum"], md["mkt_cnt"], 7)
    mkt_feat["news_mkt_sent_30d"] = _roll_mean(md["mkt_sent_sum"], md["mkt_cnt"], 30)
    mkt_feat["news_mkt_pos_ratio_7d"] = _roll_mean(md["mkt_pos_sum"], md["mkt_cnt"], 7)
    mkt_feat["news_mkt_neg_ratio_7d"] = _roll_mean(md["mkt_neg_sum"], md["mkt_cnt"], 7)
    mkt_feat["news_mkt_sent_change_7v30"] = mkt_feat["news_mkt_sent_7d"] - mkt_feat["news_mkt_sent_30d"]
    mkt_feat["news_mkt_sent_dispersion_7d"] = md["mkt_sent_mean"].rolling(7, min_periods=2).std()
    mkt_feat = mkt_feat.reset_index().rename(columns={"index": "_td"})

    # 2. Explode company-linked articles (tickers_pipe) for company-day PIT features
    linked = art[art["tickers_pipe"].notna() & (art["tickers_pipe"].astype(str).str.strip() != "")].copy()
    linked["ticker_list"] = linked["tickers_pipe"].astype(str).str.split("|")
    comp_art = linked.explode("ticker_list").rename(columns={"ticker_list": "canonical_ticker"})
    comp_art["canonical_ticker"] = comp_art["canonical_ticker"].astype(str).str.strip().str.upper()
    comp_art = comp_art[comp_art["canonical_ticker"] != ""].copy()

    # Pre-index per ticker for vectorized causal rolling queries
    comp_index = {}
    for sym, g in comp_art.groupby("canonical_ticker"):
        g = g.sort_values("avail_dt")
        comp_index[sym] = (
            (g["avail_dt"].astype("int64").to_numpy() // 86_400_000_000_000),
            g["sent_score"].to_numpy(dtype=float),
            g["is_pos"].to_numpy(dtype=float),
            g["is_neg"].to_numpy(dtype=float),
            g["is_fulltext"].to_numpy(dtype=float),
        )

    # Restrict Track C base panel strictly to dates where Module 2 news corpus actually exists
    news_min_date = str(art["avail_dt"].min().date())
    news_max_date = str(art["avail_dt"].max().date())
    base = ohlcv_v2[
        ["effective_ticker", "canonical_ticker", "sector_canonical", "trading_date", "available_from_timestamp", "close", "is_discontinuity_bar"]
    ].copy()
    base["prediction_timestamp"] = base["available_from_timestamp"]
    base = attach_horizon_targets(base, horizons=[1, 5, 10, 20])
    base = base[(base["trading_date"] >= news_min_date) & (base["trading_date"] <= news_max_date)].copy().reset_index(drop=True)
    base["_td"] = pd.to_datetime(base["trading_date"])
    base = base.merge(mkt_feat, on="_td", how="left")

    n = len(base)
    td_days = base["_td"].astype("int64").to_numpy() // 86_400_000_000_000

    arrs = {
        "news_comp_latest_sent": np.full(n, np.nan),
        "news_comp_sent_1d": np.full(n, np.nan),
        "news_comp_sent_3d": np.full(n, np.nan),
        "news_comp_sent_7d": np.full(n, np.nan),
        "news_comp_sent_30d": np.full(n, np.nan),
        "news_comp_pos_ratio_7d": np.full(n, np.nan),
        "news_comp_neg_ratio_7d": np.full(n, np.nan),
        "news_comp_pos_ratio_30d": np.full(n, np.nan),
        "news_comp_neg_ratio_30d": np.full(n, np.nan),
        "news_comp_sent_change_7v30": np.full(n, np.nan),
        "news_comp_sent_dispersion_30d": np.full(n, np.nan),
        "news_comp_count_1d": np.zeros(n),
        "news_comp_count_7d": np.zeros(n),
        "news_comp_count_30d": np.zeros(n),
        "news_comp_novelty_7v30": np.zeros(n),
        "news_comp_has_coverage_7d": np.zeros(n),
        "news_comp_has_coverage_30d": np.zeros(n),
        "news_comp_days_since_article": np.full(n, np.nan),
        "news_comp_fulltext_ratio_30d": np.full(n, np.nan),
    }

    for sym, idx_arr in base.groupby("canonical_ticker").groups.items():
        if sym not in comp_index:
            continue
        d_arr, s_arr, p_arr, n_arr, ft_arr = comp_index[sym]
        pos = np.asarray(idx_arr, dtype=int)
        t_days = td_days[pos]
        hi = np.searchsorted(d_arr, t_days, side="right")
        lo1 = np.searchsorted(d_arr, t_days - 1, side="left")
        lo3 = np.searchsorted(d_arr, t_days - 3, side="left")
        lo7 = np.searchsorted(d_arr, t_days - 7, side="left")
        lo30 = np.searchsorted(d_arr, t_days - 30, side="left")

        for k_i, row_i in enumerate(pos):
            h_i = int(hi[k_i])
            if h_i > 0:
                arrs["news_comp_latest_sent"][row_i] = s_arr[h_i - 1]
                arrs["news_comp_days_since_article"][row_i] = float((t_days[k_i] - d_arr[h_i - 1]) + 1)
            c1 = h_i - int(lo1[k_i])
            c3 = h_i - int(lo3[k_i])
            c7 = h_i - int(lo7[k_i])
            c30 = h_i - int(lo30[k_i])
            arrs["news_comp_count_1d"][row_i] = float(c1)
            arrs["news_comp_count_7d"][row_i] = float(c7)
            arrs["news_comp_count_30d"][row_i] = float(c30)
            arrs["news_comp_has_coverage_7d"][row_i] = 1.0 if c7 > 0 else 0.0
            arrs["news_comp_has_coverage_30d"][row_i] = 1.0 if c30 > 0 else 0.0
            if c1 > 0:
                arrs["news_comp_sent_1d"][row_i] = float(np.mean(s_arr[int(lo1[k_i]):h_i]))
            if c3 > 0:
                arrs["news_comp_sent_3d"][row_i] = float(np.mean(s_arr[int(lo3[k_i]):h_i]))
            if c7 > 0:
                sl7 = slice(int(lo7[k_i]), h_i)
                arrs["news_comp_sent_7d"][row_i] = float(np.mean(s_arr[sl7]))
                arrs["news_comp_pos_ratio_7d"][row_i] = float(np.mean(p_arr[sl7]))
                arrs["news_comp_neg_ratio_7d"][row_i] = float(np.mean(n_arr[sl7]))
            if c30 > 0:
                sl30 = slice(int(lo30[k_i]), h_i)
                s30 = s_arr[sl30]
                arrs["news_comp_sent_30d"][row_i] = float(np.mean(s30))
                arrs["news_comp_pos_ratio_30d"][row_i] = float(np.mean(p_arr[sl30]))
                arrs["news_comp_neg_ratio_30d"][row_i] = float(np.mean(n_arr[sl30]))
                arrs["news_comp_fulltext_ratio_30d"][row_i] = float(np.mean(ft_arr[sl30]))
                arrs["news_comp_sent_dispersion_30d"][row_i] = float(np.std(s30)) if len(s30) >= 2 else 0.0
                arrs["news_comp_novelty_7v30"][row_i] = float(c7 / ((c30 / 30.0) * 7.0 + 1e-6))
            if c7 > 0 and c30 > 0:
                arrs["news_comp_sent_change_7v30"][row_i] = arrs["news_comp_sent_7d"][row_i] - arrs["news_comp_sent_30d"][row_i]

    for col, vals in arrs.items():
        base[col] = vals

    # Strict PIT check
    valid_ds = base["news_comp_days_since_article"].dropna()
    if len(valid_ds) > 0 and float(valid_ds.min()) < 1.0:
        raise ValueError("TRACK C NEWS PIT LEAKAGE DETECTED!")

    base = base.drop(columns=["_td"]).sort_values(["trading_date", "effective_ticker"]).reset_index(drop=True)
    base.to_parquet(cfg.DATA_V2_DIR / "track_c_news_panel.parquet", index=False)

    stats = {
        "news_corpus_date_range": [news_min_date, news_max_date],
        "total_canonical_articles": int(len(art)),
        "company_linked_article_mentions": int(len(comp_art)),
        "distinct_tickers_with_news": int(comp_art["canonical_ticker"].nunique()),
        "panel_rows_in_news_era": int(len(base)),
        "rows_with_company_news_30d": int((base["news_comp_has_coverage_30d"] == 1.0).sum()),
        "rows_with_company_news_30d_pct": round(float((base["news_comp_has_coverage_30d"] == 1.0).mean() * 100.0), 2),
        "rows_with_market_news_7d_pct": round(float((base["news_mkt_count_7d"] > 0).mean() * 100.0), 2),
        "feature_count": len(TRACK_C_ALL_FEATURES),
    }
    return base, stats
