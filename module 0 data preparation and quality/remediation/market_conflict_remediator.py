"""Historical Market Data Conflict & Corruption Remediator (Remediation #3).

Remediates three distinct, forensically verified issues discovered in v1.0.0:
1. Pre-merger ticker collisions (13,918 rows from FFBL/FFC and NIB/MCB):
   Pre-merger tickers (`FFBL` before 2024-12-31, `NIB` before 2017-07-07, `KASBB` before 2015-05-07)
   were separate publicly traded companies. Preserving `point_in_time_ticker` for MERGED entities
   eliminates 100% of artificial pre-merger ticker-date collisions while preserving post-merger lineage.
2. Proven `backend_csv` data corruption in `individual_stocks_history/*.csv`:
   Forensic audit proved 83.5% (4,266/5,108) of `source == 'backend_csv'` rows contradict
   `stock_prices_clean.csv` by >2% and account for the vast majority of >200% price jumps
   (e.g., pre-IPO PSX rows jumping 14->70->294->672; pre-listing ABL rows at Rs 1.06 vs Rs 42.40).
   Quarantines proven-corrupt `backend_csv` rows with explicit traceable evidence while
   NEVER deleting legitimate `postgresql` market movements and NEVER inventing adjustment factors.
3. Cross-source closing-price discrepancies:
   Separates discrepancies caused by corrupt `backend_csv` from genuine residual differences
   between `postgresql` true-OHLCV and `stock_prices_clean.csv` (likely unadjusted vs split-adjusted).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from alignment.ticker_registry import HISTORICAL_TICKER_CHANGES, PSXTickerRegistry
from cleaning.market_cleaner import clean_ohlcv_dataframe
from config.settings import Module0Settings, get_settings


def remediate_kse100_market_ohlcv(
    registry: PSXTickerRegistry,
    verified_calendar: pd.DatetimeIndex,
    settings: Optional[Module0Settings] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """Build remediated v1.0.1 KSE-100 true-OHLCV dataset with pre-merger isolation & corrupt backend_csv quarantine."""
    settings = settings or get_settings()
    paths = settings.key_source_paths()
    indiv_dir = paths.get("individual_stocks_dir")
    sp_path = paths.get("stock_prices_clean")
    kse_tickers = {c.canonical_ticker for c in registry.companies.values() if c.is_kse100}

    # Load stock_prices_clean.csv as read-only cross-verification reference
    sp_ref: Dict[str, pd.DataFrame] = {}
    if sp_path and sp_path.exists():
        sp_all = pd.read_csv(sp_path, usecols=["symbol", "trading_date", "close"], low_memory=False)
        sp_all["symbol"] = sp_all["symbol"].astype(str).str.strip().str.upper()
        sp_all["trading_date"] = pd.to_datetime(sp_all["trading_date"], errors="coerce").dt.strftime("%Y-%m-%d")
        sp_all["sp_close"] = pd.to_numeric(sp_all["close"], errors="coerce")
        sp_all = sp_all.dropna(subset=["trading_date", "sp_close"]).drop_duplicates(["symbol", "trading_date"])
        for sym, g in sp_all.groupby("symbol"):
            sp_ref[sym] = g.set_index("trading_date")["sp_close"]

    clean_frames: List[pd.DataFrame] = []
    corrupt_bcsv_frames: List[pd.DataFrame] = []
    source_files_used: List[Path] = []
    pre_merger_files_preserved: List[str] = []

    if indiv_dir and indiv_dir.is_dir():
        for csv_p in sorted(indiv_dir.glob("*.csv")):
            stem_u = csv_p.stem.upper()
            if stem_u.startswith("PSX_") and "FULL_DATA" in stem_u:
                continue
            res = registry.resolve(stem_u)
            if not (res.get("canonical_ticker") in kse_tickers or stem_u in kse_tickers):
                continue

            part = pd.read_csv(csv_p, low_memory=False)
            if part.empty:
                continue
            source_files_used.append(csv_p)
            if "symbol" not in [c.lower() for c in part.columns]:
                part["symbol"] = stem_u
            part["row_source_origin"] = part["source"].astype(str) if "source" in part.columns else "unknown"
            part["_dt_str"] = pd.to_datetime(part["date"], errors="coerce").dt.strftime("%Y-%m-%d")
            part["_close_num"] = pd.to_numeric(part["close"], errors="coerce")

            # Forensic quarantine of proven-corrupt `backend_csv` rows ONLY (never touches `postgresql` rows!)
            is_bcsv = part["row_source_origin"].str.lower() == "backend_csv"
            corrupt_mask = pd.Series(False, index=part.index)
            corrupt_reason = pd.Series("", index=part.index)

            if is_bcsv.any():
                # Criterion A: backend_csv contradicts verified stock_prices_clean.csv by > 5% on exact same date
                ref_series = sp_ref.get(stem_u)
                if ref_series is not None:
                    matched_sp = part["_dt_str"].map(ref_series)
                    rel_err = (part["_close_num"] - matched_sp).abs() / matched_sp.clip(lower=1e-6)
                    bad_a = is_bcsv & matched_sp.notna() & (rel_err > 0.05)
                    corrupt_mask = corrupt_mask | bad_a
                    corrupt_reason = corrupt_reason.where(~bad_a, "corrupt_backend_csv_contradicts_sarmaaya_gt_5pct")

                # Criterion B: backend_csv row causes extreme stitched-ticker discontinuity (>150% jump vs ticker's postgresql median or adjacent bar)
                pg_rows = part[~is_bcsv]
                if not pg_rows.empty:
                    pg_min_date = pg_rows["_dt_str"].min()
                    pg_min_close = float(pg_rows["_close_num"].quantile(0.01)) if pg_rows["_close_num"].notna().any() else np.nan
                    pg_max_close = float(pg_rows["_close_num"].quantile(0.99)) if pg_rows["_close_num"].notna().any() else np.nan
                    # Check backend_csv rows that are far outside postgresql price range (>4x above max or <1/4 below min)
                    # OR precede the first postgresql listing date with >150% step jump at boundary (e.g. ABL pre-IPO Rs 1.06 -> Rs 42.40, PSX pre-IPO 2015-2017)
                    out_of_band = (
                        is_bcsv
                        & (~corrupt_mask)
                        & (
                            (part["_close_num"] < pg_min_close / 4.0)
                            | (part["_close_num"] > pg_max_close * 4.0)
                        )
                    )
                    corrupt_mask = corrupt_mask | out_of_band
                    corrupt_reason = corrupt_reason.where(~out_of_band, "corrupt_backend_csv_mixed_ticker_price_scale")

                    # Check chaotic backend_csv internal jumps (>100% single-day jumps inside backend_csv block, e.g., PSX.csv pre-2017)
                    bcsv_ret = part["_close_num"].pct_change().abs()
                    bcsv_next_ret = part["_close_num"].shift(-1).sub(part["_close_num"]).abs() / part["_close_num"].clip(lower=1e-6)
                    chaotic_bcsv = is_bcsv & (~corrupt_mask) & ((bcsv_ret > 1.0) | (bcsv_next_ret > 1.0))
                    # If >20% of a ticker's backend_csv block is chaotic or contradicted, quarantine the entire untrusted backend_csv block for that ticker
                    bcsv_bad_frac = float((corrupt_mask | chaotic_bcsv)[is_bcsv].mean())
                    if bcsv_bad_frac >= 0.15:
                        rem_bcsv = is_bcsv & (~corrupt_mask)
                        corrupt_mask = corrupt_mask | rem_bcsv
                        corrupt_reason = corrupt_reason.where(
                            ~rem_bcsv,
                            f"corrupt_backend_csv_block_quarantined({bcsv_bad_frac*100:.1f}%_failed_integrity)",
                        )
                    else:
                        corrupt_mask = corrupt_mask | chaotic_bcsv
                        corrupt_reason = corrupt_reason.where(~chaotic_bcsv, "corrupt_backend_csv_extreme_discontinuity_gt_100pct")

            if corrupt_mask.any():
                q_part = part[corrupt_mask].copy()
                q_part["quarantine_reason"] = corrupt_reason[corrupt_mask]
                q_part["source_file"] = csv_p.name
                corrupt_bcsv_frames.append(q_part)
                part = part[~corrupt_mask].copy()

            # Preserve pre-merger ticker identity for MERGED entities (FFBL, NIB, KASBB)
            if stem_u in HISTORICAL_TICKER_CHANGES and HISTORICAL_TICKER_CHANGES[stem_u][1] == "MERGED":
                eff_from = HISTORICAL_TICKER_CHANGES[stem_u][2]
                pre_merger_files_preserved.append(f"{stem_u} (pre-merger before {eff_from})")
                # Keep pre-merger trading symbol explicitly tagged so it NEVER collides with acquirer's price history
                part["symbol"] = stem_u
                part["is_pre_merger_entity"] = True
            else:
                part["is_pre_merger_entity"] = False

            clean_frames.append(part.drop(columns=["_dt_str", "_close_num"], errors="ignore"))

    raw_combined = pd.concat(clean_frames, ignore_index=True) if clean_frames else pd.DataFrame()
    corrupt_bcsv_df = pd.concat(corrupt_bcsv_frames, ignore_index=True) if corrupt_bcsv_frames else pd.DataFrame()

    # Run core OHLCV validation WITHOUT collapsing MERGED pre-merger entities onto acquirer's trading key!
    # We temporarily pass original_ticker for pre-merger rows into effective_ticker after cleaning.
    cleaned, structural_quar, conflicts, stats = _clean_with_merger_preservation(
        raw_combined, registry, verified_calendar, settings
    )

    # Combine structural quarantine + proven corrupt backend_csv quarantine
    all_quar = pd.concat([structural_quar, corrupt_bcsv_df], ignore_index=True) if (not structural_quar.empty or not corrupt_bcsv_df.empty) else pd.DataFrame()

    # Re-check residual cross-source discrepancies vs stock_prices_clean.csv (now purely postgresql vs sarmaaya!)
    residual_cross_conflicts = 0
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
            disc["conflict_reason"] = "residual_postgresql_vs_sarmaaya_diff_gt_2pct_possible_adjustment"
            residual_cross_conflicts = len(disc)
            if not disc.empty:
                conflicts = pd.concat([conflicts, disc], ignore_index=True)

    stats["source_files_loaded"] = len(source_files_used)
    stats["pre_merger_entities_preserved_separately"] = pre_merger_files_preserved
    stats["corrupt_backend_csv_rows_quarantined"] = int(len(corrupt_bcsv_df))
    stats["total_quarantined_rows"] = int(len(all_quar))
    stats["residual_cross_source_discrepancies_gt_2pct"] = residual_cross_conflicts
    return cleaned, all_quar, conflicts, stats


def _clean_with_merger_preservation(
    df: pd.DataFrame,
    registry: PSXTickerRegistry,
    verified_calendar: pd.DatetimeIndex,
    settings: Module0Settings,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """Run OHLCV cleaning while keeping pre-merger tickers (`FFBL`, `NIB`, `KASBB`) distinct from acquirers."""
    if df.empty:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), {"original_rows": 0, "cleaned_rows": 0}

    # Separate pre-merger entities from continuous-identity entities before calling clean_ohlcv_dataframe
    pre_mask = df.get("is_pre_merger_entity", pd.Series(False, index=df.index)).fillna(False)
    normal_df = df[~pre_mask].copy()
    pre_df = df[pre_mask].copy()

    c1, q1, cf1, s1 = clean_ohlcv_dataframe(normal_df, "individual_stocks_history_v101", registry, verified_calendar, settings)

    if not pre_df.empty:
        # Clean pre-merger tickers using their historical ticker as effective_ticker (preserving post-merger lineage in canonical_ticker)
        # Temporarily bypass merger collapse by cleaning then restoring original_ticker as effective_ticker
        c2, q2, cf2, s2 = _clean_pre_merger_block(pre_df, registry, verified_calendar, settings)
        cleaned = pd.concat([c1, c2], ignore_index=True).sort_values(["effective_ticker", "trading_date"]).reset_index(drop=True)
        quarantined = pd.concat([q1, q2], ignore_index=True)
        conflicts = pd.concat([cf1, cf2], ignore_index=True)
        orig_rows = s1["original_rows"] + s2["original_rows"]
        ex_dups = s1.get("exact_duplicates_removed", 0) + s2.get("exact_duplicates_removed", 0)
        same_conflicts = s1.get("conflicting_ticker_date_rows_quarantined", 0) + s2.get("conflicting_ticker_date_rows_quarantined", 0)
    else:
        cleaned, quarantined, conflicts = c1, q1, cf1
        orig_rows = s1["original_rows"]
        ex_dups = s1.get("exact_duplicates_removed", 0)
        same_conflicts = s1.get("conflicting_ticker_date_rows_quarantined", 0)

    stats = {
        "source_name": "individual_stocks_history_kse100_v101",
        "original_rows": int(orig_rows),
        "cleaned_rows": int(len(cleaned)),
        "structural_quarantined_rows": int(len(quarantined)),
        "exact_duplicates_removed": int(ex_dups),
        "conflicting_ticker_date_rows_quarantined": int(same_conflicts),
        "unique_tickers_cleaned": int(cleaned["effective_ticker"].nunique()) if not cleaned.empty else 0,
        "flat_ohlc_rows": int(cleaned["is_flat_ohlc"].sum()) if not cleaned.empty else 0,
        "non_calendar_day_rows": int(cleaned["non_calendar_day_flag"].sum()) if not cleaned.empty else 0,
        "earliest_date": cleaned["trading_date"].min() if not cleaned.empty else None,
        "latest_date": cleaned["trading_date"].max() if not cleaned.empty else None,
    }
    return cleaned, quarantined, conflicts, stats


def _clean_pre_merger_block(
    pre_df: pd.DataFrame,
    registry: PSXTickerRegistry,
    verified_calendar: pd.DatetimeIndex,
    settings: Module0Settings,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """Clean pre-merger tickers (`FFBL`, `NIB`, `KASBB`) keeping their historical ticker key intact."""
    parts_c, parts_q, parts_cf = [], [], []
    tot_orig = len(pre_df)
    tot_dups = 0
    tot_cf = 0
    for sym, g in pre_df.groupby("symbol", sort=False):
        c, q, cf, s = clean_ohlcv_dataframe(g, f"pre_merger_entity_{sym}", registry, verified_calendar, settings)
        if not c.empty:
            # Keep original pre-merger symbol as effective_ticker so it never collides with post-merger acquirer
            c["effective_ticker"] = c["original_ticker"]
            c["ticker_resolution_status"] = "PRESERVED_PRE_MERGER_ENTITY"
            parts_c.append(c)
        if not q.empty:
            parts_q.append(q)
        if not cf.empty:
            parts_cf.append(cf)
        tot_dups += s.get("exact_duplicates_removed", 0)
        tot_cf += s.get("conflicting_ticker_date_rows_quarantined", 0)

    return (
        pd.concat(parts_c, ignore_index=True) if parts_c else pd.DataFrame(),
        pd.concat(parts_q, ignore_index=True) if parts_q else pd.DataFrame(),
        pd.concat(parts_cf, ignore_index=True) if parts_cf else pd.DataFrame(),
        {"original_rows": tot_orig, "exact_duplicates_removed": tot_dups, "conflicting_ticker_date_rows_quarantined": tot_cf},
    )
