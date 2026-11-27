"""Category B — Technical Indicator Validation & Future-Leakage Audit (Section 5).

Audits existing `psx_technical_indicators_dataset.csv` and verifies:
- Warm-up period NaN compliance (e.g. sma_20 must be NaN for first 19 rows per ticker,
  sma_50 for first 49 rows, sma_200 for first 199 rows).
- Mathematical invariants: RSI in [0, 100], BB upper >= middle >= lower, ATR >= 0,
  MACD histogram ≈ MACD line - MACD signal.
- NaN / Infinity counts.
- Perturbation-based future-leakage verification on Module 0's technical feature function.
"""

from __future__ import annotations

from typing import Any, Callable, Dict

import numpy as np
import pandas as pd


def audit_existing_technical_dataset(df: pd.DataFrame) -> Dict[str, Any]:
    """Audit pre-computed technical indicators dataset without mutating it."""
    if df.empty:
        return {"passed": False, "row_count": 0, "issues": ["Empty technical dataset"]}

    low = {str(c).lower(): str(c) for c in df.columns}
    sym_col = low.get("symbol") or low.get("effective_ticker") or low.get("ticker")
    date_col = low.get("trading_date") or low.get("date")

    work = df.copy()
    if sym_col and date_col:
        work = work.sort_values([sym_col, date_col]).reset_index(drop=True)

    # 1. Infinity checks
    num_cols = work.select_dtypes(include=[np.number]).columns
    inf_count = int(np.isinf(work[num_cols].to_numpy(dtype=float, na_value=0.0)).sum()) if len(num_cols) else 0

    # 2. Warm-up period check per ticker
    warmup_violations: Dict[str, int] = {}
    if sym_col:
        for ind_col, min_rows in (("sma_20", 20), ("sma_50", 50), ("sma_200", 200), ("rsi_14", 14), ("atr_14", 14)):
            col_actual = low.get(ind_col)
            if not col_actual:
                continue
            bad_cnt = 0
            for _, g in work.groupby(sym_col, sort=False):
                head_slice = g[col_actual].iloc[: min(len(g), min_rows - 1)]
                bad_cnt += int(head_slice.notna().sum())
            warmup_violations[ind_col] = bad_cnt

    # 3. Mathematical invariants
    rsi_out_of_bounds = 0
    for rc in ("rsi_14", "rsi_14_ta"):
        if rc in low:
            s = pd.to_numeric(work[low[rc]], errors="coerce")
            rsi_out_of_bounds += int(((s < 0) | (s > 100)).fillna(False).sum())

    bb_order_violations = 0
    if {"bb_upper", "bb_middle", "bb_lower"}.issubset(low.keys()):
        u = pd.to_numeric(work[low["bb_upper"]], errors="coerce")
        m = pd.to_numeric(work[low["bb_middle"]], errors="coerce")
        l = pd.to_numeric(work[low["bb_lower"]], errors="coerce")
        bb_order_violations = int(((u + 1e-6 < m) | (m + 1e-6 < l)).fillna(False).sum())

    macd_diff_violations = 0
    if {"macd_line", "macd_signal", "macd_diff"}.issubset(low.keys()):
        ml = pd.to_numeric(work[low["macd_line"]], errors="coerce")
        ms = pd.to_numeric(work[low["macd_signal"]], errors="coerce")
        md = pd.to_numeric(work[low["macd_diff"]], errors="coerce")
        macd_diff_violations = int(((ml - ms - md).abs() > 1e-3).fillna(False).sum())

    atr_negative = 0
    for ac in ("atr_14", "atr"):
        if ac in low:
            s = pd.to_numeric(work[low[ac]], errors="coerce")
            atr_negative += int((s < 0).fillna(False).sum())

    dup_keys = int(work.duplicated(subset=[sym_col, date_col]).sum()) if (sym_col and date_col) else 0

    issues = []
    if inf_count > 0:
        issues.append(f"{inf_count} infinite values detected")
    if any(v > 0 for v in warmup_violations.values()):
        issues.append(f"Warm-up NaN violations (min_periods=1 distortion): {warmup_violations}")
    if rsi_out_of_bounds > 0:
        issues.append(f"{rsi_out_of_bounds} RSI values outside [0, 100]")
    if bb_order_violations > 0:
        issues.append(f"{bb_order_violations} Bollinger Band ordering violations")
    if macd_diff_violations > 0:
        issues.append(f"{macd_diff_violations} MACD histogram arithmetic mismatches")
    if atr_negative > 0:
        issues.append(f"{atr_negative} negative ATR values")
    if dup_keys > 0:
        issues.append(f"{dup_keys} duplicate (symbol, date) rows")

    return {
        "passed": len(issues) == 0,
        "row_count": int(len(work)),
        "unique_tickers": int(work[sym_col].nunique()) if sym_col else 0,
        "infinite_values": inf_count,
        "warmup_nan_violations": warmup_violations,
        "rsi_out_of_bounds": rsi_out_of_bounds,
        "bb_order_violations": bb_order_violations,
        "macd_diff_violations": macd_diff_violations,
        "atr_negative": atr_negative,
        "duplicate_keys": dup_keys,
        "issues": issues,
    }


def verify_no_future_price_leakage(
    sample_ohlcv: pd.DataFrame,
    compute_fn: Callable[[pd.DataFrame], pd.DataFrame],
    feature_cols: list[str],
) -> Dict[str, Any]:
    """Perturbation test: drastically alter future prices on the final 10 rows and confirm
    that ALL indicator values prior to the perturbation window remain bit-for-bit identical.
    """
    if len(sample_ohlcv) < 60:
        return {"passed": False, "reason": "Need >= 60 rows for perturbation leakage test"}

    base_out = compute_fn(sample_ohlcv.copy()).reset_index(drop=True)

    perturbed = sample_ohlcv.copy().reset_index(drop=True)
    cutoff = len(perturbed) - 10
    for col in ("open", "high", "low", "close"):
        if col in perturbed.columns:
            perturbed.loc[cutoff:, col] = perturbed.loc[cutoff:, col] * 10.0
    if "volume" in perturbed.columns:
        perturbed.loc[cutoff:, "volume"] = perturbed.loc[cutoff:, "volume"] * 50.0

    pert_out = compute_fn(perturbed).reset_index(drop=True)

    leaked_cols: list[str] = []
    for col in feature_cols:
        if col not in base_out.columns or col not in pert_out.columns:
            continue
        s1 = base_out.loc[: cutoff - 1, col]
        s2 = pert_out.loc[: cutoff - 1, col]
        both_na = s1.isna() & s2.isna()
        close_eq = np.isclose(s1.fillna(0.0), s2.fillna(0.0), rtol=1e-9, atol=1e-12)
        if not bool((both_na | close_eq).all()):
            leaked_cols.append(col)

    return {
        "passed": len(leaked_cols) == 0,
        "checked_rows_before_perturbation": cutoff,
        "checked_feature_count": len(feature_cols),
        "leaked_columns": leaked_cols,
    }
