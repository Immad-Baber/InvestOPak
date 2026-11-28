"""InvestOPak Dedicated Investment Risk Engine (FYP1 Final).

Computes strictly point-in-time (<= as_of_date) investment risk metrics from
OHLCV price history and KSE-100 benchmark returns without touching ML feature
schemas or retraining models.
"""
from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from . import indicators

logger = logging.getLogger("investopak.risk_engine")

TRADING_DAYS = 252
METHODOLOGY_VERSION = "1.0.0-fyp1-heuristic"
_BACKEND_DIR = Path(__file__).resolve().parent
_STOCKS_DIR = _BACKEND_DIR / "data" / "stocks"


def _clean_float(val: Any, digits: int = 4) -> Optional[float]:
    if val is None:
        return None
    try:
        f = float(val)
        if math.isnan(f) or math.isinf(f):
            return None
        return round(f, digits)
    except (TypeError, ValueError):
        return None


def _load_price_series(ticker: str, as_of_date: Optional[str] = None) -> Tuple[pd.DataFrame, str]:
    """Load clean OHLCV DataFrame for ticker truncated strictly <= as_of_date."""
    t_clean = ticker.upper().strip()
    aliases = [t_clean]
    if t_clean == "ENGRO":
        aliases.append("ENGROH")
    elif t_clean == "ENGROH":
        aliases.append("ENGRO")

    csv_path = None
    for a in aliases:
        cand = _STOCKS_DIR / f"{a}.csv"
        if cand.exists():
            csv_path = cand
            break

    if csv_path is None:
        return pd.DataFrame(), "missing"

    try:
        df = pd.read_csv(csv_path)
    except Exception:
        return pd.DataFrame(), "empty_or_corrupt"
    if df.empty:
        return pd.DataFrame(), "empty"
    df.columns = [str(c).strip().lower() for c in df.columns]
    if "date" not in df.columns or "close" not in df.columns:
        return pd.DataFrame(), "malformed"

    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    for col in ["open", "high", "low", "close", "volume"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["date", "close"]).sort_values("date").drop_duplicates(subset=["date"]).reset_index(drop=True)
    df = df[df["close"] > 0].reset_index(drop=True)

    for col in ["open", "high", "low"]:
        if col not in df.columns:
            df[col] = df["close"]
        else:
            df[col] = df[col].fillna(df["close"])
    if "volume" not in df.columns:
        df["volume"] = 0.0
    else:
        df["volume"] = df["volume"].fillna(0.0)

    if as_of_date:
        cutoff = pd.to_datetime(as_of_date)
        df = df[df["date"] <= cutoff].reset_index(drop=True)

    return df, f"csv:{csv_path.name}"


def compute_risk_metrics(ticker: str, as_of_date: Optional[str] = None) -> Dict[str, Any]:
    """Compute comprehensive investment risk metrics for `ticker` on or before `as_of_date`."""
    t_clean = ticker.upper().strip()
    df, source_tag = _load_price_series(t_clean, as_of_date=as_of_date)
    if df.empty or len(df) < 5:
        return {
            "status": "insufficient_data",
            "ticker": t_clean,
            "requested_as_of_date": as_of_date,
            "analysis_date": None,
            "metrics": {},
            "risk_classification": "Unavailable",
            "heuristic_risk_score": None,
            "is_heuristic_score": True,
            "missing_metrics": ["all_metrics_insufficient_history"],
            "data_coverage": {"sessions_available": len(df), "source": source_tag},
            "methodology_version": METHODOLOGY_VERSION,
            "explanations": ["Insufficient historical price observations (< 5 sessions) to compute investment risk."],
        }

    actual_date = df["date"].iloc[-1].strftime("%Y-%m-%d")
    close = df["close"].astype(float)
    simple_ret = close.pct_change().replace([np.inf, -np.inf], np.nan)
    log_ret = np.log(close / close.shift(1)).replace([np.inf, -np.inf], np.nan)

    missing_metrics: List[str] = []

    # 1. Historical Annualized Volatility (20D, 60D, 252D) using log returns & sqrt(252)
    def _ann_vol(window: int) -> Optional[float]:
        s = log_ret.dropna().tail(window)
        if len(s) < max(10, window // 2):
            return None
        val = float(s.std(ddof=1)) * math.sqrt(TRADING_DAYS) * 100.0
        return _clean_float(val, 2)

    vol_20d = _ann_vol(20)
    vol_60d = _ann_vol(60)
    vol_252d = _ann_vol(252)
    for k, v in [("vol_20d_ann_pct", vol_20d), ("vol_60d_ann_pct", vol_60d), ("vol_252d_ann_pct", vol_252d)]:
        if v is None:
            missing_metrics.append(k)

    # 2. ATR & Normalized ATR (14D, Wilder RMA via indicators.atr)
    atr_14_val, natr_14_val = None, None
    if len(df) >= 15:
        atr_s = indicators.atr(df, 14).dropna()
        if len(atr_s) > 0:
            atr_14_val = _clean_float(atr_s.iloc[-1], 2)
            last_c = float(close.iloc[-1])
            if last_c > 0 and atr_14_val is not None:
                natr_14_val = _clean_float((float(atr_s.iloc[-1]) / last_c) * 100.0, 2)
    if atr_14_val is None:
        missing_metrics.extend(["atr_14", "natr_14_pct"])

    # 3. Maximum Drawdown (252D peak-to-trough)
    max_dd_252d = None
    if len(close) >= 20:
        w_close = close.tail(min(len(close), 252))
        peak = w_close.cummax()
        dd = (w_close / peak) - 1.0
        max_dd_252d = _clean_float(float(dd.min()) * 100.0, 2)
    else:
        missing_metrics.append("max_drawdown_252d_pct")

    # 4. Market Beta (60D aligned daily simple returns vs KSE100)
    beta_60d = None
    kse_df, _ = _load_price_series("KSE100", as_of_date=actual_date)
    if not kse_df.empty and len(kse_df) >= 30 and len(df) >= 30:
        s_ret_df = pd.DataFrame({"date": df["date"], "r_stock": simple_ret}).dropna()
        k_ret_df = pd.DataFrame({"date": kse_df["date"], "r_mkt": kse_df["close"].pct_change()}).dropna()
        aligned = pd.merge(s_ret_df, k_ret_df, on="date", how="inner").tail(60)
        if len(aligned) >= 30:
            var_m = float(aligned["r_mkt"].var(ddof=1))
            if var_m > 1e-12:
                cov_sm = float(aligned["r_stock"].cov(aligned["r_mkt"]))
                beta_60d = _clean_float(cov_sm / var_m, 3)
    if beta_60d is None:
        missing_metrics.append("market_beta_60d")

    # 5. Downside Deviation (252D, target = 0.0 daily return, annualized)
    downside_dev_252d = None
    r_252 = simple_ret.dropna().tail(252)
    if len(r_252) >= 60:
        neg_part = np.minimum(r_252.to_numpy(dtype=float), 0.0)
        dd_daily = float(np.sqrt(np.mean(neg_part ** 2)))
        downside_dev_252d = _clean_float(dd_daily * math.sqrt(TRADING_DAYS) * 100.0, 2)
    else:
        missing_metrics.append("downside_deviation_252d_pct")

    # 6. Historical VaR (95%, 1-day, 252D) & Expected Shortfall / CVaR (95%, 1-day, 252D)
    # Convention: positive percentage representing tail loss magnitude
    var_95_1d, es_95_1d = None, None
    if len(r_252) >= 60:
        arr = r_252.to_numpy(dtype=float)
        q05 = float(np.percentile(arr, 5.0))
        var_95_1d = _clean_float(max(0.0, -q05 * 100.0), 2)
        tail = arr[arr <= q05]
        if len(tail) > 0:
            es_95_1d = _clean_float(max(0.0, -float(np.mean(tail)) * 100.0), 2)
    if var_95_1d is None:
        missing_metrics.extend(["var_95_1d_pct", "expected_shortfall_95_1d_pct"])

    # 7. Sharpe & Sortino Ratios (252D, annualized, target/rf = 0.0% excess return baseline)
    sharpe_252d, sortino_252d = None, None
    if len(r_252) >= 60:
        mean_ann = float(r_252.mean()) * TRADING_DAYS
        std_ann = float(r_252.std(ddof=1)) * math.sqrt(TRADING_DAYS)
        if std_ann > 1e-9:
            sharpe_252d = _clean_float(mean_ann / std_ann, 2)
        if downside_dev_252d is not None and (downside_dev_252d / 100.0) > 1e-9:
            sortino_252d = _clean_float(mean_ann / (downside_dev_252d / 100.0), 2)
    if sharpe_252d is None:
        missing_metrics.append("sharpe_252d")
    if sortino_252d is None:
        missing_metrics.append("sortino_252d")

    # 8. Liquidity Metrics
    vol_s = df["volume"].astype(float)
    turnover_20d_pkr = None
    if len(df) >= 20:
        t_20 = (close.tail(20) * vol_s.tail(20))
        turnover_20d_pkr = _clean_float(float(t_20.median()), 0)
    else:
        missing_metrics.append("median_turnover_20d_pkr")

    zero_vol_ratio_60d = None
    rel_vol_5_60 = None
    if len(vol_s) >= 20:
        w60 = vol_s.tail(min(len(vol_s), 60))
        zero_vol_ratio_60d = _clean_float(float((w60 <= 0).mean()) * 100.0, 1)
        mean_60 = float(w60.mean())
        mean_5 = float(vol_s.tail(5).mean())
        if mean_60 > 0:
            rel_vol_5_60 = _clean_float(mean_5 / mean_60, 2)
    if zero_vol_ratio_60d is None:
        missing_metrics.append("zero_volume_ratio_60d_pct")

    # Transparent Heuristic Composite Risk Score (0 = lowest risk, 100 = highest risk)
    # Weights: Volatility(30%) + Drawdown(25%) + Tail Risk ES(25%) + Liquidity(20%)
    def _norm(val: Optional[float], lo: float, hi: float, default: float = 50.0) -> float:
        if val is None:
            return default
        return float(np.clip((val - lo) / max(hi - lo, 1e-9) * 100.0, 0.0, 100.0))

    comp_vol = _norm(vol_252d or vol_60d or vol_20d, 15.0, 65.0)
    comp_dd = _norm(abs(max_dd_252d) if max_dd_252d is not None else None, 5.0, 50.0)
    comp_es = _norm(es_95_1d, 2.0, 8.0)
    comp_liq = 50.0
    if turnover_20d_pkr is not None:
        # < 1M PKR -> high illiquidity risk (90); > 100M PKR -> low risk (10)
        log_t = math.log10(max(turnover_20d_pkr, 1.0))
        comp_liq = float(np.clip((8.0 - log_t) / 2.5 * 80.0 + 10.0, 10.0, 95.0))
        if zero_vol_ratio_60d is not None and zero_vol_ratio_60d > 20.0:
            comp_liq = min(100.0, comp_liq + 15.0)

    if len(df) < 20 or (vol_20d is None and vol_60d is None and vol_252d is None):
        heuristic_score = None
        risk_tier = "Unavailable"
    else:
        heuristic_score = round(0.30 * comp_vol + 0.25 * comp_dd + 0.25 * comp_es + 0.20 * comp_liq, 1)
        if heuristic_score < 30.0:
            risk_tier = "Low"
        elif heuristic_score < 55.0:
            risk_tier = "Moderate"
        elif heuristic_score < 75.0:
            risk_tier = "Elevated"
        else:
            risk_tier = "High"

    explanations = []
    if vol_252d is not None:
        explanations.append(f"252D annualized volatility is {vol_252d:.1f}% (20D: {vol_20d or 'N/A'}%).")
    if max_dd_252d is not None:
        explanations.append(f"Worst 252D peak-to-trough drawdown is {max_dd_252d:.1f}%.")
    if var_95_1d is not None and es_95_1d is not None:
        explanations.append(f"Daily 95% VaR is {var_95_1d:.2f}% loss; Expected Shortfall (CVaR) averages {es_95_1d:.2f}% in worst 5% sessions.")
    if zero_vol_ratio_60d is not None and zero_vol_ratio_60d > 15.0:
        explanations.append(f"Liquidity caution: {zero_vol_ratio_60d:.1f}% zero-volume sessions over last 60 days.")

    return {
        "status": "ok",
        "ticker": t_clean,
        "requested_as_of_date": as_of_date or actual_date,
        "analysis_date": actual_date,
        "risk_classification": risk_tier,
        "heuristic_risk_score": heuristic_score,
        "is_heuristic_score": True,
        "metrics": {
            "vol_20d_ann_pct": vol_20d,
            "vol_60d_ann_pct": vol_60d,
            "vol_252d_ann_pct": vol_252d,
            "atr_14": atr_14_val,
            "natr_14_pct": natr_14_val,
            "max_drawdown_252d_pct": max_dd_252d,
            "market_beta_60d": beta_60d,
            "downside_deviation_252d_pct": downside_dev_252d,
            "var_95_1d_pct": var_95_1d,
            "expected_shortfall_95_1d_pct": es_95_1d,
            "sharpe_252d": sharpe_252d,
            "sortino_252d": sortino_252d,
            "median_turnover_20d_pkr": turnover_20d_pkr,
            "zero_volume_ratio_60d_pct": zero_vol_ratio_60d,
            "rel_volume_5d_vs_60d": rel_vol_5_60,
        },
        "units": {
            "volatility_drawdown_var_es": "percent (%)",
            "atr_14": "PKR",
            "median_turnover_20d_pkr": "PKR",
            "ratios_beta": "dimensionless",
        },
        "lookbacks": {
            "volatility": "20D, 60D, 252D (log returns, sqrt(252))",
            "atr": "14D Wilder RMA",
            "drawdown_var_es_sharpe_sortino": "252D (rf=0.0% excess baseline)",
            "beta": "60D aligned vs KSE-100",
            "liquidity": "20D median turnover, 60D zero-volume ratio, 5D vs 60D volume",
        },
        "missing_metrics": missing_metrics,
        "data_coverage": {
            "sessions_available": len(df),
            "last_session": actual_date,
            "source": source_tag,
        },
        "methodology_version": METHODOLOGY_VERSION,
        "explanations": explanations,
    }
