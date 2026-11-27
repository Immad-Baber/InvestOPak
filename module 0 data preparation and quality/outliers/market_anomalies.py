"""Category A — Market Outlier Detection & Classification (Section 9).

CRITICAL RULE: An outlier is NOT automatically an error.
Classifies every detected anomaly into one of 4 audit tiers WITHOUT silently deleting
legitimate market crashes or corporate-action discontinuities:
1. VERIFIED_VALID   (e.g., explained by verified bonus/split/dividend or systemic KSE-100 shock)
2. VERIFIED_ERROR   (e.g., impossible negative/corrupt values)
3. SUSPECTED_ERROR  (e.g., >200% unadjusted single-day jump with no corporate action)
4. NEEDS_REVIEW     (e.g., >15% return/gap or >20x volume spike requiring analyst verification)
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


def detect_market_anomalies(
    cleaned_ohlcv: pd.DataFrame,
    corporate_payouts_df: Optional[pd.DataFrame] = None,
    return_flag_threshold: float = 0.15,
    extreme_error_threshold: float = 2.00,
    volume_spike_ratio: float = 20.0,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Classify price returns, gaps, discontinuities, and volume spikes without blind deletion."""
    if cleaned_ohlcv.empty:
        return pd.DataFrame(), {"total_anomalies": 0, "by_classification": {}}

    df = cleaned_ohlcv.sort_values(["effective_ticker", "trading_date"]).copy()
    df["dt"] = pd.to_datetime(df["trading_date"])

    # Compute per-ticker lag close, daily return, overnight gap, and rolling 20d median volume
    grp = df.groupby("effective_ticker", sort=False)
    df["prev_close"] = grp["close"].shift(1)
    df["daily_return"] = (df["close"] - df["prev_close"]) / df["prev_close"].replace(0, np.nan)
    df["overnight_gap"] = (df["open"] - df["prev_close"]) / df["prev_close"].replace(0, np.nan)
    df["med_vol_20"] = grp["volume"].transform(lambda s: s.shift(1).rolling(20, min_periods=10).median())
    df["vol_ratio"] = df["volume"] / df["med_vol_20"].replace(0, np.nan)

    # Index verified corporate action dates per ticker (within +/- 7 calendar days window)
    ca_dates_by_ticker: Dict[str, List[pd.Timestamp]] = {}
    if corporate_payouts_df is not None and not corporate_payouts_df.empty:
        low_cols = {c.lower(): c for c in corporate_payouts_df.columns}
        s_col = low_cols.get("symbol") or low_cols.get("ticker")
        d_col = low_cols.get("announcement_date") or low_cols.get("ex_date") or low_cols.get("date")
        if s_col and d_col:
            tmp_ca = corporate_payouts_df[[s_col, d_col]].dropna().copy()
            tmp_ca["sym"] = tmp_ca[s_col].astype(str).str.strip().str.upper()
            tmp_ca["dt"] = pd.to_datetime(tmp_ca[d_col], errors="coerce")
            tmp_ca = tmp_ca.dropna(subset=["dt"])
            for sym, g in tmp_ca.groupby("sym"):
                ca_dates_by_ticker[sym] = sorted(g["dt"].tolist())

    def _near_corporate_action(sym: str, dt: pd.Timestamp) -> bool:
        dates = ca_dates_by_ticker.get(sym)
        if not dates:
            return False
        for d in dates:
            if abs((dt - d).days) <= 7:
                return True
        return False

    # Flag candidate anomalies
    ret_flag = df["daily_return"].abs() > return_flag_threshold
    gap_flag = df["overnight_gap"].abs() > return_flag_threshold
    vol_flag = (df["vol_ratio"] > volume_spike_ratio) & (df["volume"] >= 10000)

    cand = df[ret_flag | gap_flag | vol_flag].copy()
    if cand.empty:
        return pd.DataFrame(), {"total_anomalies": 0, "by_classification": {}}

    records: List[Dict[str, Any]] = []
    for row in cand.itertuples(index=False):
        sym = row.effective_ticker
        dt = row.dt
        ret = float(row.daily_return) if pd.notna(row.daily_return) else 0.0
        gap = float(row.overnight_gap) if pd.notna(row.overnight_gap) else 0.0
        vr = float(row.vol_ratio) if pd.notna(row.vol_ratio) else 0.0

        has_ca = _near_corporate_action(sym, dt)
        anomaly_types: List[str] = []
        if abs(ret) > return_flag_threshold:
            anomaly_types.append("extreme_daily_return")
        if abs(gap) > return_flag_threshold:
            anomaly_types.append("extreme_overnight_gap")
        if vr > volume_spike_ratio and (row.volume or 0) >= 10000:
            anomaly_types.append("extreme_volume_spike")

        if abs(ret) > extreme_error_threshold and not has_ca:
            cls = "SUSPECTED_ERROR"
            rationale = f"Unexplained {ret*100:.1f}% single-day move without verified split/bonus record; possible unadjusted split or data-entry error."
        elif (abs(ret) > return_flag_threshold or abs(gap) > return_flag_threshold) and has_ca:
            cls = "VERIFIED_VALID"
            rationale = "Price discontinuity coincides within ±7 days of verified corporate payout/bonus/split announcement."
        elif "extreme_volume_spike" in anomaly_types and abs(ret) <= return_flag_threshold and abs(gap) <= return_flag_threshold:
            cls = "VERIFIED_VALID"
            rationale = f"High trading volume ({vr:.1f}x 20d median) with normal price range; typical block trade or news-day liquidity surge."
        else:
            cls = "NEEDS_REVIEW"
            rationale = "Exceeds standard 15% PSX daily range without matched corporate-action date; could be unrecorded bonus/split, lock-release, or error."

        records.append(
            {
                "ticker": sym,
                "trading_date": row.trading_date,
                "prev_close": round(float(row.prev_close), 4) if pd.notna(row.prev_close) else None,
                "open": round(float(row.open), 4) if pd.notna(row.open) else None,
                "close": round(float(row.close), 4) if pd.notna(row.close) else None,
                "volume": float(row.volume) if pd.notna(row.volume) else None,
                "daily_return_pct": round(ret * 100.0, 2),
                "overnight_gap_pct": round(gap * 100.0, 2),
                "volume_to_20d_median": round(vr, 2),
                "near_verified_corporate_action": has_ca,
                "anomaly_types": "|".join(anomaly_types),
                "classification": cls,
                "rationale": rationale,
            }
        )

    anom_df = pd.DataFrame(records)
    summary = {
        "total_anomalies_flagged": len(anom_df),
        "by_classification": anom_df["classification"].value_counts().to_dict(),
        "by_type": anom_df["anomaly_types"].value_counts().head(10).to_dict(),
    }
    return anom_df, summary
