"""Category A — Market Data Validator (OHLCV integrity, calendar alignment, corporate actions)."""

from __future__ import annotations

from typing import Any, Dict

import pandas as pd


def validate_market_ohlcv(cleaned_df: pd.DataFrame) -> Dict[str, Any]:
    """Run structural, calendar, uniqueness, and range validation checks on cleaned OHLCV data."""
    if cleaned_df.empty:
        return {"passed": False, "row_count": 0, "critical_failures": ["Empty market dataset"]}

    o, h, l, c, v = cleaned_df["open"], cleaned_df["high"], cleaned_df["low"], cleaned_df["close"], cleaned_df["volume"]

    invalid_hl = int((h < l).fillna(False).sum())
    nonpos_close = int((c <= 0).fillna(True).sum())
    neg_vol = int((v < 0).fillna(False).sum())
    out_of_range_open = int(((o < l) | (o > h)).fillna(False).sum())
    out_of_range_close = int(((c < l) | (c > h)).fillna(False).sum())
    dup_keys = int(cleaned_df.duplicated(subset=["effective_ticker", "trading_date"]).sum())
    flat_pct = round(float(cleaned_df["is_flat_ohlc"].mean() * 100.0), 2) if "is_flat_ohlc" in cleaned_df.columns else 0.0
    non_cal_cnt = int(cleaned_df["non_calendar_day_flag"].sum()) if "non_calendar_day_flag" in cleaned_df.columns else 0

    critical: list[str] = []
    if invalid_hl > 0:
        critical.append(f"{invalid_hl} rows with high < low")
    if nonpos_close > 0:
        critical.append(f"{nonpos_close} rows with close <= 0 or NaN")
    if neg_vol > 0:
        critical.append(f"{neg_vol} rows with negative volume")
    if out_of_range_open > 0 or out_of_range_close > 0:
        critical.append(f"{out_of_range_open} open / {out_of_range_close} close rows outside [low, high]")
    if dup_keys > 0:
        critical.append(f"{dup_keys} duplicate (ticker, trading_date) keys")

    return {
        "passed": len(critical) == 0,
        "row_count": int(len(cleaned_df)),
        "unique_tickers": int(cleaned_df["effective_ticker"].nunique()),
        "invalid_high_lt_low": invalid_hl,
        "non_positive_close": nonpos_close,
        "negative_volume": neg_vol,
        "open_outside_range": out_of_range_open,
        "close_outside_range": out_of_range_close,
        "duplicate_ticker_date_keys": dup_keys,
        "flat_ohlc_pct": flat_pct,
        "non_calendar_day_rows": non_cal_cnt,
        "critical_failures": critical,
    }
