"""Category A — Historical PSX Market Data (OHLCV & Index) Cleaning Pipeline (Section 4).

Key guarantees:
- Strictly non-destructive (reads original files only; outputs versioned cleaned & quarantined tables).
- Never fabricates missing trading-day prices or forward-fills across closures.
- Detects & quarantines invalid OHLCV rows, mis-ingested filename tickers, and impossible values.
- Distinguishes true OHLCV bars from flat close-only bars (`O=H=L=C`).
- Preserves raw prices when `adj_factor` is missing or corrupted (never invents adjustment factors).
- Logs exact cross-source conflicts rather than silently picking an arbitrary price.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from alignment.ticker_registry import PSXTickerRegistry
from config.settings import Module0Settings, get_settings


def load_verified_psx_calendar(settings: Optional[Module0Settings] = None) -> pd.DatetimeIndex:
    """Derive verified PSX exchange trading dates from KSE-100 historical sessions."""
    settings = settings or get_settings()
    idx_path = settings.key_source_paths().get("market_indices_clean")
    if not idx_path or not idx_path.exists():
        return pd.DatetimeIndex([])
    df = pd.read_csv(idx_path, usecols=["trading_date"], low_memory=False)
    dts = pd.to_datetime(df["trading_date"], errors="coerce").dropna().dt.normalize().unique()
    return pd.DatetimeIndex(sorted(dts))


def clean_market_indices(
    settings: Optional[Module0Settings] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """Clean and validate KSE-100 market index historical series."""
    settings = settings or get_settings()
    idx_path = settings.key_source_paths().get("market_indices_clean")
    if not idx_path or not idx_path.exists():
        return pd.DataFrame(), pd.DataFrame(), {"error": "market_indices_clean not found"}

    raw = pd.read_csv(idx_path, low_memory=False)
    orig_cnt = len(raw)
    df = raw.copy()
    df["index_symbol"] = df["index_symbol"].astype(str).str.strip().str.upper()
    df["trading_date_dt"] = pd.to_datetime(df["trading_date"], errors="coerce")

    for col in ("open", "high", "low", "close", "volume", "point_change", "pct_change"):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    reasons: List[str] = []
    quarantine_mask = pd.Series(False, index=df.index)
    q_reason = pd.Series("", index=df.index)

    def _flag(mask: pd.Series, reason: str) -> None:
        nonlocal quarantine_mask, q_reason
        new_m = mask.fillna(False) & (~quarantine_mask)
        quarantine_mask = quarantine_mask | new_m
        q_reason = q_reason.where(~new_m, reason)

    _flag(df["trading_date_dt"].isna(), "invalid_date")
    _flag(df["close"].isna() | (df["close"] <= 0), "invalid_or_nonpositive_close")
    _flag(df["high"] < df["low"], "high_below_low")
    _flag(df["volume"] < 0, "negative_volume")

    quarantined = df[quarantine_mask].copy()
    quarantined["quarantine_reason"] = q_reason[quarantine_mask]
    quarantined["source_file"] = str(idx_path)

    valid = df[~quarantine_mask].copy()
    exact_dups = int(valid.duplicated(subset=["index_symbol", "trading_date_dt"]).sum())
    valid = valid.drop_duplicates(subset=["index_symbol", "trading_date_dt"], keep="first")
    valid = valid.sort_values(["index_symbol", "trading_date_dt"]).reset_index(drop=True)

    valid["trading_date"] = valid["trading_date_dt"].dt.strftime("%Y-%m-%d")
    valid["available_from_timestamp"] = valid["trading_date"] + f"T{settings.psx_market_close_pkt}{settings.utc_offset}"
    valid["availability_session"] = "POST_CLOSE"
    valid["is_flat_ohlc"] = (valid["open"] == valid["high"]) & (valid["high"] == valid["low"]) & (valid["low"] == valid["close"])
    valid = valid.drop(columns=["trading_date_dt"])

    stats = {
        "source_file": str(idx_path),
        "original_rows": orig_cnt,
        "cleaned_rows": len(valid),
        "quarantined_rows": len(quarantined),
        "exact_duplicates_removed": exact_dups,
        "flat_ohlc_rows": int(valid["is_flat_ohlc"].sum()),
        "earliest_date": valid["trading_date"].min() if not valid.empty else None,
        "latest_date": valid["trading_date"].max() if not valid.empty else None,
    }
    return valid, quarantined, stats


def clean_ohlcv_dataframe(
    df: pd.DataFrame,
    source_name: str,
    registry: PSXTickerRegistry,
    verified_calendar: Optional[pd.DatetimeIndex] = None,
    settings: Optional[Module0Settings] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """Core OHLCV cleaning & validation function usable on both real data and synthetic test fixtures.

    Returns: (cleaned_df, quarantined_df, conflicts_df, stats_dict)
    """
    settings = settings or get_settings()
    orig_cnt = len(df)
    if df.empty:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), {"original_rows": 0, "cleaned_rows": 0}

    work = df.copy()
    low_map = {str(c).lower(): c for c in work.columns}

    # Standardize column names
    sym_col = low_map.get("symbol") or low_map.get("ticker")
    date_col = low_map.get("trading_date") or low_map.get("date")
    if not sym_col or not date_col:
        quar = work.copy()
        quar["quarantine_reason"] = "missing_required_symbol_or_date_column"
        quar["source_name"] = source_name
        return pd.DataFrame(), quar, pd.DataFrame(), {
            "original_rows": orig_cnt, "cleaned_rows": 0, "quarantined_rows": orig_cnt,
            "error": "Missing symbol or date column",
        }

    work["original_ticker"] = work[sym_col].astype(str).str.strip().str.upper()
    work["trading_date_dt"] = pd.to_datetime(work[date_col], errors="coerce").dt.normalize()

    for col in ("open", "high", "low", "close", "volume", "adj_factor", "adj_close", "market_cap"):
        src_c = low_map.get(col)
        if src_c:
            work[col] = pd.to_numeric(work[src_c], errors="coerce")
        elif col in ("open", "high", "low", "close", "volume"):
            work[col] = np.nan

    # Resolve tickers through canonical registry (historically aware)
    unique_syms = work["original_ticker"].unique()
    res_map = {s: registry.resolve(s) for s in unique_syms}
    work["canonical_ticker"] = work["original_ticker"].map(lambda s: res_map[s].get("canonical_ticker"))
    work["canonical_company_id"] = work["original_ticker"].map(lambda s: res_map[s].get("canonical_company_id"))
    work["ticker_resolution_status"] = work["original_ticker"].map(lambda s: res_map[s].get("status"))

    # Quarantine rules (structural / impossible OHLCV values)
    q_mask = pd.Series(False, index=work.index)
    q_reason = pd.Series("", index=work.index)

    def _quarantine(cond: pd.Series, reason: str) -> None:
        nonlocal q_mask, q_reason
        m = cond.fillna(False) & (~q_mask)
        q_mask = q_mask | m
        q_reason = q_reason.where(~m, reason)

    _quarantine(work["ticker_resolution_status"] == "INVALID_FILENAME_SYMBOL", "invalid_filename_as_ticker")
    _quarantine(work["original_ticker"].isin(["", "NAN", "NONE"]), "missing_ticker")
    _quarantine(work["trading_date_dt"].isna(), "invalid_or_missing_date")
    _quarantine(work["close"].isna() | (work["close"] <= 0), "non_positive_or_missing_close")
    _quarantine(work["open"].notna() & (work["open"] <= 0), "non_positive_open")
    _quarantine(work["high"].notna() & (work["high"] <= 0), "non_positive_high")
    _quarantine(work["low"].notna() & (work["low"] <= 0), "non_positive_low")
    _quarantine(work["volume"].notna() & (work["volume"] < 0), "negative_volume")
    _quarantine(work["high"].notna() & work["low"].notna() & (work["high"] < work["low"]), "high_below_low")
    _quarantine(
        work["open"].notna() & work["low"].notna() & work["high"].notna() & ((work["open"] < work["low"]) | (work["open"] > work["high"])),
        "open_outside_high_low_range",
    )
    _quarantine(
        work["close"].notna() & work["low"].notna() & work["high"].notna() & ((work["close"] < work["low"]) | (work["close"] > work["high"])),
        "close_outside_high_low_range",
    )

    quarantined = work[q_mask].copy()
    quarantined["quarantine_reason"] = q_reason[q_mask]
    quarantined["source_name"] = source_name

    valid = work[~q_mask].copy()
    # Keep original_ticker as fallback key for unknown-but-syntactically-valid symbols so nothing is silently dropped
    valid["effective_ticker"] = valid["canonical_ticker"].fillna(valid["original_ticker"])

    # Duplicate & conflict handling on (effective_ticker, trading_date_dt)
    exact_dups = int(valid.duplicated(subset=["effective_ticker", "trading_date_dt", "open", "high", "low", "close", "volume"]).sum())
    valid = valid.drop_duplicates(subset=["effective_ticker", "trading_date_dt", "open", "high", "low", "close", "volume"], keep="first")

    # Conflicting records: same (effective_ticker, trading_date_dt) with different OHLCV values!
    conflict_mask = valid.duplicated(subset=["effective_ticker", "trading_date_dt"], keep=False)
    conflicts = valid[conflict_mask].copy()
    if not conflicts.empty:
        conflicts["conflict_reason"] = "conflicting_ohlcv_same_ticker_date"
        conflicts["source_name"] = source_name
        # Do NOT silently pick an arbitrary price -> quarantine conflicting keys from strict cleaned output
        valid = valid[~conflict_mask].copy()

    # Check calendar & weekend alignment (flag, do NOT fabricate or silently drop verified exchange records)
    valid["is_weekend"] = valid["trading_date_dt"].dt.dayofweek >= 5
    if verified_calendar is not None and len(verified_calendar) > 0:
        cal_min, cal_max = verified_calendar.min(), verified_calendar.max()
        in_cal_span = (valid["trading_date_dt"] >= cal_min) & (valid["trading_date_dt"] <= cal_max)
        valid["is_verified_psx_trading_day"] = valid["trading_date_dt"].isin(verified_calendar)
        valid["non_calendar_day_flag"] = in_cal_span & (~valid["is_verified_psx_trading_day"])
    else:
        valid["is_verified_psx_trading_day"] = ~valid["is_weekend"]
        valid["non_calendar_day_flag"] = valid["is_weekend"]

    # Flat-bar flag (close-only synthetic bars where O=H=L=C)
    valid["is_flat_ohlc"] = (
        valid["open"].notna()
        & valid["high"].notna()
        & valid["low"].notna()
        & (valid["open"] == valid["high"])
        & (valid["high"] == valid["low"])
        & (valid["low"] == valid["close"])
    )

    # Corporate-action adjustment integrity check (preserve raw, flag corrupted adj_factor)
    if "adj_factor" in valid.columns and "adj_close" in valid.columns:
        corrupt_adj = (
            valid["adj_factor"].isna()
            | (valid["adj_factor"] <= 0)
            | (valid["adj_factor"] > 100.0)
            | (valid["adj_close"].isna())
            | (valid["adj_close"] <= 0)
        )
        valid["adjustment_status"] = np.where(
            corrupt_adj,
            "RAW_PRESERVED_UNVERIFIED_OR_CORRUPT_ADJ",
            np.where(np.isclose(valid["adj_factor"], 1.0, atol=1e-6), "RAW_UNADJUSTED_FACTOR_1", "ADJUSTED_PRESENT_UNVERIFIED"),
        )
        # Never expose corrupt adj_close=0.0 as valid adjusted price
        valid.loc[corrupt_adj, "adj_close"] = np.nan
        valid.loc[corrupt_adj, "adj_factor"] = np.nan
    else:
        valid["adj_factor"] = np.nan
        valid["adj_close"] = np.nan
        valid["adjustment_status"] = "RAW_UNADJUSTED_ONLY"

    valid["trading_date"] = valid["trading_date_dt"].dt.strftime("%Y-%m-%d")
    valid["available_from_timestamp"] = valid["trading_date"] + f"T{settings.psx_market_close_pkt}{settings.utc_offset}"
    valid["availability_session"] = "POST_CLOSE"
    valid["source_name"] = source_name

    keep_cols = [
        "canonical_company_id",
        "original_ticker",
        "canonical_ticker",
        "effective_ticker",
        "ticker_resolution_status",
        "trading_date",
        "available_from_timestamp",
        "availability_session",
        "open",
        "high",
        "low",
        "close",
        "volume",
        "adj_factor",
        "adj_close",
        "adjustment_status",
        "is_flat_ohlc",
        "is_weekend",
        "is_verified_psx_trading_day",
        "non_calendar_day_flag",
        "source_name",
    ]
    if "market_cap" in valid.columns:
        keep_cols.append("market_cap")

    valid = valid[[c for c in keep_cols if c in valid.columns]].sort_values(["effective_ticker", "trading_date"]).reset_index(drop=True)

    stats = {
        "source_name": source_name,
        "original_rows": orig_cnt,
        "cleaned_rows": len(valid),
        "quarantined_rows": len(quarantined),
        "exact_duplicates_removed": exact_dups,
        "conflicting_ticker_date_rows_quarantined": len(conflicts),
        "unique_tickers_cleaned": int(valid["effective_ticker"].nunique()) if not valid.empty else 0,
        "flat_ohlc_rows": int(valid["is_flat_ohlc"].sum()) if not valid.empty else 0,
        "non_calendar_day_rows": int(valid["non_calendar_day_flag"].sum()) if not valid.empty else 0,
        "quarantine_breakdown": quarantined["quarantine_reason"].value_counts().to_dict() if not quarantined.empty else {},
        "earliest_date": valid["trading_date"].min() if not valid.empty else None,
        "latest_date": valid["trading_date"].max() if not valid.empty else None,
    }
    return valid, quarantined, conflicts, stats


def build_clean_kse100_true_ohlcv(
    registry: PSXTickerRegistry,
    verified_calendar: pd.DatetimeIndex,
    settings: Optional[Module0Settings] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """Build clean true-OHLCV dataset for KSE-100 stocks from `individual_stocks_history/*.csv`
    and cross-check against `stock_prices_clean.csv` (reporting cross-source close price discrepancies!).
    """
    settings = settings or get_settings()
    paths = settings.key_source_paths()
    indiv_dir = paths.get("individual_stocks_dir")
    kse_tickers = {c.canonical_ticker for c in registry.companies.values() if c.is_kse100}

    frames: List[pd.DataFrame] = []
    source_files_used: List[Path] = []
    corrupt_files_skipped: List[str] = []

    if indiv_dir and indiv_dir.is_dir():
        for csv_p in sorted(indiv_dir.glob("*.csv")):
            stem_u = csv_p.stem.upper()
            if stem_u.startswith("PSX_") and "FULL_DATA" in stem_u:
                corrupt_files_skipped.append(csv_p.name)
                continue
            # Include all KSE-100 constituents + any historical aliases
            res = registry.resolve(stem_u)
            if res.get("canonical_ticker") in kse_tickers or stem_u in kse_tickers:
                try:
                    part = pd.read_csv(csv_p, low_memory=False)
                    if not part.empty:
                        if "symbol" not in [c.lower() for c in part.columns]:
                            part["symbol"] = stem_u
                        frames.append(part)
                        source_files_used.append(csv_p)
                except Exception:
                    corrupt_files_skipped.append(csv_p.name)

    if frames:
        raw_df = pd.concat(frames, ignore_index=True)
        cleaned, quarantined, conflicts, stats = clean_ohlcv_dataframe(
            raw_df,
            source_name="individual_stocks_history_kse100",
            registry=registry,
            verified_calendar=verified_calendar,
            settings=settings,
        )
    else:
        # Fallback to stock_prices_clean.csv if individual files are absent
        sp = paths["stock_prices_clean"]
        raw_df = pd.read_csv(sp, low_memory=False)
        cleaned, quarantined, conflicts, stats = clean_ohlcv_dataframe(
            raw_df,
            source_name="stock_prices_clean",
            registry=registry,
            verified_calendar=verified_calendar,
            settings=settings,
        )
        source_files_used = [sp]

    # Cross-source discrepancy audit against `stock_prices_clean.csv`
    cross_source_conflicts = 0
    sp_path = paths.get("stock_prices_clean")
    if sp_path and sp_path.exists() and not cleaned.empty:
        sp_df = pd.read_csv(sp_path, usecols=["symbol", "trading_date", "close"], low_memory=False)
        sp_df["effective_ticker"] = sp_df["symbol"].astype(str).str.strip().str.upper()
        sp_df["trading_date"] = pd.to_datetime(sp_df["trading_date"], errors="coerce").dt.strftime("%Y-%m-%d")
        sp_df["sp_close"] = pd.to_numeric(sp_df["close"], errors="coerce")
        sp_df = sp_df.dropna(subset=["trading_date", "sp_close"]).drop_duplicates(["effective_ticker", "trading_date"])

        merged = cleaned[["effective_ticker", "trading_date", "close"]].merge(
            sp_df[["effective_ticker", "trading_date", "sp_close"]],
            on=["effective_ticker", "trading_date"],
            how="inner",
        )
        if not merged.empty:
            rel_diff = (merged["close"] - merged["sp_close"]).abs() / merged["sp_close"].clip(lower=1e-6)
            disc = merged[rel_diff > 0.02].copy()
            disc["rel_diff_pct"] = (rel_diff[rel_diff > 0.02] * 100.0).round(2)
            disc["conflict_reason"] = "cross_source_close_diff_gt_2pct_vs_stock_prices_clean"
            cross_source_conflicts = len(disc)
            if not disc.empty:
                conflicts = pd.concat([conflicts, disc.head(5000)], ignore_index=True)

    stats["source_files_loaded"] = len(source_files_used)
    stats["corrupt_or_skipped_files"] = corrupt_files_skipped
    stats["cross_source_close_discrepancies_gt_2pct"] = cross_source_conflicts
    return cleaned, quarantined, conflicts, stats
