"""Remove corporate-action price jumps (splits, bonus shares, data errors) before modelling.

WHY
---
The per-stock CSVs are not adjusted for splits or bonus issues. LUCK falls 79% in one day on
2025-04-28 (a stock split) and SYS has two such days. Untreated, these fake crashes:
  * put a huge negative return into the HMM's momentum inputs (a fake "Bearish" regime for weeks),
  * put a fake Bearish answer into the regime walk-forward answer key, and
  * make the GA backtest lose 70-80% "on the split day", ruining its fitness and holdout results.

HOW
---
PSX limits a stock's daily move with a circuit breaker (about +/-10%, or Rs 1 for very cheap stocks;
5-7.5% in some earlier years). A close-to-close move far beyond that limit cannot be a normal trading
day, so it is treated as a discontinuity: the return on that day is set to zero and all EARLIER prices
are multiplied by the same factor (backward adjustment, the standard way adjusted prices are built).
Real moves are never touched: a day is a discontinuity only if
    |simple return| > max(JUMP_MIN, CIRCUIT_RS / previous close + JUMP_MIN)
so the Rs 1 floor of cheap stocks is respected.

Only modelling code calls this (regime HMM, regime walk-forward, GA). Charts keep the raw prices.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

JUMP_MIN = 0.25         # 25%: 2.5x the modern +/-10% circuit limit, so no ordinary day is touched
CIRCUIT_RS = 1.0        # PSX lets very cheap stocks move by at least Rs 1 per day


def discontinuity_days(close: pd.Series) -> pd.Series:
    """Boolean Series: True on days whose close-to-close move is impossible for a trading day."""
    c = pd.to_numeric(close, errors="coerce").astype(float)
    prev = c.shift(1)
    ret = c / prev - 1
    limit = np.maximum(JUMP_MIN, CIRCUIT_RS / prev + JUMP_MIN)
    return (ret.abs() > limit) & prev.notna() & (prev > 0) & c.notna()


def adjust_prices(df: pd.DataFrame) -> pd.DataFrame:
    """Copy of df with open/high/low/close back-adjusted at discontinuity days.

    Adds column 'adj_factor' (1.0 = untouched) and keeps the original close as 'raw_close'.
    Volume is left as reported. The last price is always unchanged (adjustment goes backwards).
    """
    out = df.copy()
    if out.empty or "close" not in out:
        return out
    close = pd.to_numeric(out["close"], errors="coerce").astype(float)
    jump = discontinuity_days(close)
    ratio = (close / close.shift(1)).where(jump, 1.0).fillna(1.0)     # e.g. 0.2 for a 5-for-1 split
    # factor for day t = product of ratios of all jump days AFTER t
    factor = ratio[::-1].cumprod()[::-1].shift(-1).fillna(1.0)
    out["raw_close"] = close
    for col in ("open", "high", "low", "close"):
        if col in out:
            out[col] = pd.to_numeric(out[col], errors="coerce").astype(float) * factor
    out["adj_factor"] = factor
    out.attrs = dict(df.attrs)
    out.attrs["n_discontinuities"] = int(jump.sum())
    return out
